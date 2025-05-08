import * as ort from "onnxruntime-web/webgpu";

export async function model_loader(device, model_path, nms_path, config) {
  ort.env.wasm.wasmPaths = `./`;
  
  // Set thread count for CPU execution
  if (device === 'wasm') {
    ort.env.wasm.numThreads = 2; // Limit threads for mobile devices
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

  const yolo_model = await ort.InferenceSession.create(model_path, sessionOptions);
  const nms = await ort.InferenceSession.create(nms_path, sessionOptions);

  // warm up with minimal tensor
  const dummy_input_tensor = new ort.Tensor(
    "float32",
    new Float32Array(config.input_shape.reduce((a, b) => a * b)),
    config.input_shape
  );
  
  try {
    const { output0 } = await yolo_model.run({ images: dummy_input_tensor });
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
  }

  return { yolo_model, nms };
}
