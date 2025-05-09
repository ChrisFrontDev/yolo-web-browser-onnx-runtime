import * as ort from "onnxruntime-web/webgpu";

// Track initialization state
let isOrtInitialized = false;

/**
 * Initialize ONNX Runtime with the specified backend
 * @param {string} backend - The backend to use ('webgpu' or 'wasm')
 */
async function initializeOrt(backend) {
  if (isOrtInitialized) {
    return;
  }

  try {
    if (backend === 'wasm') {
      ort.env.wasm.wasmPaths = `./`;
      ort.env.wasm.numThreads = 2;
    }
    
    // Set this before any other ONNX operations
    isOrtInitialized = true;
  } catch (error) {
    console.error('Failed to initialize ONNX runtime:', error);
    throw error;
  }
}

/**
 * Check WebGPU and Float16 support
 * @returns {Promise<{hasWebGPU: boolean, hasFloat16: boolean}>}
 */
async function checkGPUCapabilities() {
  if (!navigator.gpu) {
    return { hasWebGPU: false, hasFloat16: false };
  }
  try {
    const adapter = await navigator.gpu.requestAdapter();
    if (!adapter) {
      return { hasWebGPU: false, hasFloat16: false };
    }
    
    // Check for Float16 support
    const device = await adapter.requestDevice({
      requiredFeatures: ['shader-f16']
    }).catch(() => null);
    
    return {
      hasWebGPU: true,
      hasFloat16: device !== null
    };
  } catch {
    return { hasWebGPU: false, hasFloat16: false };
  }
}

export async function model_loader(device, model_path, nms_path, config) {
  // Initialize ONNX Runtime first
  await initializeOrt(device);
  
  // Check WebGPU and Float16 support if GPU backend is selected
  let useFloat16 = false;
  if (device === 'webgpu') {
    const { hasWebGPU, hasFloat16 } = await checkGPUCapabilities();
    if (!hasWebGPU) {
      throw new Error('WebGPU is not available in this browser. Please use WASM backend instead.');
    }
    useFloat16 = hasFloat16;
    
    // Select appropriate NMS decoder model
    if (!hasFloat16) {
      console.log('Using Float32 decoder model as Float16 is not supported');
      nms_path = nms_path.replace('yolo-decoder.onnx', 'yolo-decoder-fp32-backup.onnx');
    }
  }

  // Configure memory handler
  const memoryHandler = {
    initializer: () => {},
    dispose: () => {
      // Request browser to perform garbage collection when possible
      if (window.performance && window.performance.memory) {
        window.performance.memory.usedJSHeapSize = 0;
      }
    }
  };

  // load model with optimized settings
  const sessionOptions = {
    executionProviders: [device],
    graphOptimizationLevel: 'all',
    enableMemPattern: true,
    executionMode: 'sequential',
    memoryHandler: memoryHandler
  };

  try {
    const yolo_model = await ort.InferenceSession.create(model_path, sessionOptions);
    const nms = await ort.InferenceSession.create(nms_path, sessionOptions);

    // Create dummy tensor for warm-up using appropriate data type
    const tensorDataType = useFloat16 ? "float16" : "float32";
    const DataArrayConstructor = useFloat16 ? Uint16Array : Float32Array;
    const dummyData = new DataArrayConstructor(config.input_shape.reduce((a, b) => a * b));
    const dummy_input_tensor = new ort.Tensor(
      tensorDataType,
      dummyData,
      config.input_shape
    );
  
    try {
      const { output0 } = await yolo_model.run({ images: dummy_input_tensor });
      
      // Pass output to NMS model
      const { output_selected } = await nms.run({
        input: output0,
        topk: config.tensor_topk,
        iou_threshold: config.tensor_iou_threshold,
        score_threshold: config.tensor_score_threshold,
      });
      
      // Clean up tensors immediately
      output0.dispose();
      output_selected.dispose();
      dummy_input_tensor.dispose();
    } catch (error) {
      console.error("Warm-up failed:", error);
      dummy_input_tensor.dispose();
      throw new Error(`Model warm-up failed: ${error.message}`);
    }

    return { yolo_model, nms };
  } catch (error) {
    if (device === 'webgpu') {
      throw new Error(`WebGPU backend initialization failed: ${error.message}. Try using WASM backend instead.`);
    }
    throw error;
  }
}
