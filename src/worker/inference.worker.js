// Inference Web Worker for ONNX Runtime Web + Canvas preprocessing

import * as ort from 'onnxruntime-web';

// Import canvas preprocessing utility (inline for worker)
function preprocessWithCanvasData(imageData, targetW, targetH) {
  // Create an offscreen canvas
  const canvas = new OffscreenCanvas(targetW, targetH);
  const ctx = canvas.getContext('2d');
  ctx.putImageData(imageData, 0, 0);
  // Resize
  ctx.drawImage(canvas, 0, 0, imageData.width, imageData.height, 0, 0, targetW, targetH);
  const resized = ctx.getImageData(0, 0, targetW, targetH);
  const { data } = resized;
  const chw = new Float32Array(3 * targetH * targetW);
  for (let y = 0; y < targetH; y++) {
    for (let x = 0; x < targetW; x++) {
      const idx = (y * targetW + x) * 4;
      const r = data[idx] / 255;
      const g = data[idx + 1] / 255;
      const b = data[idx + 2] / 255;
      chw[0 * targetH * targetW + y * targetW + x] = r;
      chw[1 * targetH * targetW + y * targetW + x] = g;
      chw[2 * targetH * targetW + y * targetW + x] = b;
    }
  }
  return chw;
}

let yoloModel = null;
let nmsModel = null;
let inputShape = null;
let tensorTopk, tensorIou, tensorScore;

self.onmessage = async (e) => {
  console.log('Worker received:', e.data);
  const { type, data } = e.data;
  if (type === 'load') {
    // Load models
    const { modelPath, nmsPath, config } = data;
    try {
      inputShape = config.input_shape;
      tensorTopk = new ort.Tensor('int32', new Int32Array([config.topk]));
      tensorIou = new ort.Tensor('float32', new Float32Array([config.iou_threshold]));
      tensorScore = new ort.Tensor('float32', new Float32Array([config.score_threshold]));
      yoloModel = await ort.InferenceSession.create(modelPath);
      nmsModel = await ort.InferenceSession.create(nmsPath);
      console.log('Worker loaded models:', modelPath, nmsPath);
      self.postMessage({ type: 'loaded' });
    } catch (err) {
      console.error('Worker model load error:', err);
      self.postMessage({ type: 'error', error: err.message });
    }
  } else if (type === 'infer') {
    try {
      console.log('Worker running inference');
      const { imageData } = data;
      console.log('Worker received ImageData:', imageData.width, imageData.height);
      const [targetW, targetH] = [inputShape[3], inputShape[2]];
      const chw = preprocessWithCanvasData(imageData, targetW, targetH);
      const inputTensor = new ort.Tensor('float32', chw, [1, 3, targetH, targetW]);
      const start = performance.now();
      const { output0 } = await yoloModel.run({ images: inputTensor });
      const { output_selected } = await nmsModel.run({
        input: output0,
        topk: tensorTopk,
        iou_threshold: tensorIou,
        score_threshold: tensorScore,
      });
      const end = performance.now();
      // Parse results
      const results = [];
      for (let i = 0; i < output_selected.dims[1]; i++) {
        const raw = output_selected.data.slice(i * output_selected.dims[2], (i + 1) * output_selected.dims[2]);
        const [x_center, y_center, width, height] = raw.slice(0, 4);
        const scores = raw.slice(4);
        const score = Math.max(...scores);
        const classIdx = scores.indexOf(score);
        results.push({
          bbox: [x_center, y_center, width, height],
          class_idx: classIdx,
          score: score,
        });
      }
      console.log('Worker inference results:', results, (end - start).toFixed(2));
      self.postMessage({ type: 'result', results, inferenceTime: (end - start).toFixed(2) });
    } catch (err) {
      console.error('Worker inference error:', err);
      self.postMessage({ type: 'error', error: err.message });
    }
  }
}; 