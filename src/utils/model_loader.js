// Utility: Detect WebAssembly SIMD support
async function detectWasmSimd() {
  if (typeof WebAssembly === 'object' && WebAssembly.validate) {
    // Try to compile a SIMD-enabled WASM module
    // This is a minimal SIMD detection snippet
    const simdModule = new Uint8Array([
      0,97,115,109,1,0,0,0,1,9,2,96,0,0,96,0,1,118,128,128,128,0,3,3,2,0,1,7,17,2,6,109,101,109,111,114,121,2,0,3,102,111,111,0,1,10,11,2,4,0,65,0,11,5,0,253,98,11
    ]);
    try {
      await WebAssembly.compile(simdModule);
      return true;
    } catch {
      return false;
    }
  }
  return false;
}

export async function model_loader(ort, device, model_path, nms_path, config) {
  ort.env.wasm.wasmPaths = `./`;
  
  // Set thread count and SIMD for WASM backend
  if (device === 'wasm') {
    // Use hardware concurrency, cap at 4 for mobile/desktop
    const maxThreads = Math.min(navigator.hardwareConcurrency || 2, 4);
    ort.env.wasm.numThreads = maxThreads;
    // SIMD detection
    ort.env.wasm.simd = await detectWasmSimd();
  }

  // Configure memory handler (no-op, just for API completeness)
  const memoryHandler = {
    initializer: () => {},
    dispose: () => {
      // No manual GC possible in browsers; just ensure tensors are disposed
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
