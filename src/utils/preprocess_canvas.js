// Canvas-based preprocessing for YOLO models
// Resize to nearest multiple of 32, normalize to [0,1], and convert to CHW Float32Array

/**
 * Preprocess an image/canvas for YOLO input using Canvas API (no OpenCV.js).
 * @param {HTMLImageElement|HTMLCanvasElement} inputEl - Source image or canvas.
 * @param {number} targetW - Target width (divisible by 32).
 * @param {number} targetH - Target height (divisible by 32).
 * @returns {{data: Float32Array, width: number, height: number}}
 */
export function preprocessWithCanvas(inputEl, targetW, targetH) {
  // Create an offscreen canvas
  const canvas = document.createElement('canvas');
  canvas.width = targetW;
  canvas.height = targetH;
  const ctx = canvas.getContext('2d');
  ctx.drawImage(inputEl, 0, 0, targetW, targetH);

  // Get image data (RGBA)
  const imageData = ctx.getImageData(0, 0, targetW, targetH);
  const { data } = imageData;

  // Convert to Float32Array, normalize to [0,1], and arrange as CHW
  // YOLO expects [1, 3, H, W]
  const chw = new Float32Array(3 * targetH * targetW);
  for (let y = 0; y < targetH; y++) {
    for (let x = 0; x < targetW; x++) {
      const idx = (y * targetW + x) * 4; // RGBA
      // Normalize to [0,1]
      const r = data[idx] / 255;
      const g = data[idx + 1] / 255;
      const b = data[idx + 2] / 255;
      // CHW: [C, H, W]
      chw[0 * targetH * targetW + y * targetW + x] = r;
      chw[1 * targetH * targetW + y * targetW + x] = g;
      chw[2 * targetH * targetW + y * targetW + x] = b;
    }
  }
  return { data: chw, width: targetW, height: targetH };
}

/**
 * Utility to get nearest multiple of stride (default 32) for width/height.
 */
export function getDivisibleSize(width, height, stride = 32) {
  const divW = width % stride >= stride / 2
    ? (Math.floor(width / stride) + 1) * stride
    : Math.floor(width / stride) * stride;
  const divH = height % stride >= stride / 2
    ? (Math.floor(height / stride) + 1) * stride
    : Math.floor(height / stride) * stride;
  return [divW, divH];
} 