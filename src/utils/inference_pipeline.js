// Canvas-based YOLO preprocessing only
import { preprocessWithCanvas, getDivisibleSize } from './preprocess_canvas';

/**
 * @typedef {Object} sessionsConfig
 * @property {ort.InferenceSession} yolo_model - YOLO session.
 * @property {ort.InferenceSession} nms - nms session.
 * @property {[Number]} input_shape  - input shape of the model.
 * @property {ort.Tensor<Int32Array>} tensor_topk - Topk value for nms, must be Int32Array.
 * @property {ort.Tensor<Float32Array>} tensor_iou_threshold - IOU threshold for nms.
 * @property {ort.Tensor<Float32Array>} tensor_score_threshold - Score threshold for nms.
 */
/**
 * Yolov11 inference pipeline.
 * @param {ort.InferenceSession} ort - ort session.
 * @param {(HTMLImageElement|HTMLCanvasElement)} input_el - Input <img> or <canvas> element for detect.
 * @param {sessionsConfig} sessionsConfig - Configuration for the model.
 *
 * @returns {[Array[Object], Number]} - Array of predictions and inference time.
 */
export const inference_pipeline = async (ort, input_el, sessionsConfig) => {
  // Use Canvas-based preprocessing only
  const [targetW, targetH] = getDivisibleSize(input_el.width, input_el.height, 32);
  const { data, width, height } = preprocessWithCanvas(input_el, targetW, targetH);
  const div_width = width;
  const div_height = height;
  const xRatio = input_el.width / div_width;
  const yRatio = input_el.height / div_height;
  const input_tensor = new ort.Tensor('float32', data, [1, 3, div_height, div_width]);

  // inference
  const start = performance.now();
  const { output0 } = await sessionsConfig.yolo_model.run({
    images: input_tensor,
  });
  const { output_selected } = await sessionsConfig.nms.run({
    input: output0,
    topk: sessionsConfig.tensor_topk,
    iou_threshold: sessionsConfig.tensor_iou_threshold,
    score_threshold: sessionsConfig.tensor_score_threshold,
  });
  const end = performance.now();
  output0.dispose();

  // post process
  const results = [];

  // post process
  for (let i = 0; i < output_selected.dims[1]; i++) {
    const raw_data = output_selected.data.slice(
      i * output_selected.dims[2],
      (i + 1) * output_selected.dims[2]
    ); // every 84 values are [x_center, y_center, width, height, scores....]
    const [x_center, y_center, width, height] = raw_data.slice(0, 4);
    const scores = raw_data.slice(4);
    const score = Math.max(...scores);
    const class_index = scores.indexOf(score);

    // [x_center, y_center, width, height] -> [x, y, w, h] and scale to image size
    const [x, y, w, h] = [
      (x_center - 0.5 * width) * xRatio,
      (y_center - 0.5 * height) * yRatio,
      width * xRatio,
      height * yRatio,
    ];

    results.push({
      bbox: [x, y, w, h],
      class_idx: class_index,
      score: score,
    }); // push predictions
  }
  output_selected.dispose();
  return [results, (end - start).toFixed(2)];
};
