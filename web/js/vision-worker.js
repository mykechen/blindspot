// Face detection (YuNet) and recognition (SFace) in a Web Worker, so the page stays
// smooth while the models run. Everything happens on this device: frames arrive as
// ImageBitmaps from the page and never leave the browser.
//
// The pre/post-processing mirrors OpenCV's FaceDetectorYN / FaceRecognizerSF and was
// checked against them in Python: the decode matches OpenCV exactly on the same input,
// and alignment + embedding match to cosine 1.0000.

// onnxruntime-web is imported in load(): the WebGPU and CPU builds are different files,
// and the engine tells the worker which one this browser gets.
const RUNTIMES = {
  webgpu: "../vendor/ort/ort.webgpu.min.mjs",
  wasm: "../vendor/ort/ort.wasm.min.mjs",
};

const DETECT_SIZE = 640;          // the YuNet export has a fixed 640×640 input
const STRIDES = [8, 16, 32];
const NMS_IOU = 0.3;
const ALIGNED = 112;
// Where SFace expects the eyes, nose tip and mouth corners in its 112×112 crop.
const REFERENCE_POINTS = [
  [38.2946, 51.6963], [73.5318, 51.5014], [56.0252, 71.7366], [41.5493, 92.3655], [70.7299, 92.2041],
];

let ort = null;
let detector = null;
let recognizer = null;
const letterboxCanvas = new OffscreenCanvas(DETECT_SIZE, DETECT_SIZE);
const letterboxContext = letterboxCanvas.getContext("2d", { willReadFrequently: true });
const alignCanvas = new OffscreenCanvas(ALIGNED, ALIGNED);
const alignContext = alignCanvas.getContext("2d", { willReadFrequently: true });

// A frame is handled in two steps so the page can decide which faces need recognizing:
//   "frame" → detect, keep the bitmap, reply with the faces
//   "embed" → embed the chosen faces of that frame, then free the bitmap
let held = null;  // { id, bitmap, faces } between the two steps

self.onmessage = async ({ data }) => {
  try {
    if (data.type === "load") {
      await load(data);
      self.postMessage({ type: "ready" });
    } else if (data.type === "frame") {
      release();
      const started = performance.now();
      const faces = await detect(data.bitmap, data.scoreThreshold);
      held = { id: data.id, bitmap: data.bitmap, faces };
      self.postMessage({ type: "result", id: data.id, faces, detectMs: performance.now() - started });
    } else if (data.type === "embed") {
      if (held?.id !== data.frameId) throw new Error("that frame is no longer held");
      const started = performance.now();
      const embeddings = [];
      for (const index of data.indices) embeddings.push(await embed(held.bitmap, held.faces[index].landmarks));
      release();
      self.postMessage({ type: "result", id: data.id, embeddings, embedMs: performance.now() - started });
    }
  } catch (error) {
    data.bitmap?.close?.();
    release();
    self.postMessage({ type: "error", id: data.id, message: describe(error) });
  }
};

function release() {
  held?.bitmap.close();
  held = null;
}

// onnxruntime's WebAssembly code throws C++ exceptions as bare numbers.
function describe(error) {
  if (typeof error === "number") return `onnxruntime internal error (${error})`;
  return String(error?.message ?? error);
}

async function load({ backend, wasmBinary, detectorModel, recognizerModel }) {
  if (!(backend in RUNTIMES)) throw new Error(`unknown backend ${backend}`);
  ort = await import(RUNTIMES[backend]);
  ort.env.wasm.wasmPaths = new URL("../vendor/ort/", import.meta.url).href;
  ort.env.wasm.wasmBinary = wasmBinary;
  // One thread: onnxruntime's thread pool hangs when started from inside a worker, and
  // both models fit comfortably in a frame on one core (or run on the GPU).
  ort.env.wasm.numThreads = 1;
  const options = { executionProviders: [backend], graphOptimizationLevel: "all" };
  detector = await ort.InferenceSession.create(detectorModel, options);
  recognizer = await ort.InferenceSession.create(recognizerModel, options);
  // Run each model once now: a backend that loads but can't run fails here, where the
  // engine can still fall back, and the GPU compiles its shaders before the first frame.
  await detector.run({ input: new ort.Tensor("float32", new Float32Array(3 * DETECT_SIZE * DETECT_SIZE), [1, 3, DETECT_SIZE, DETECT_SIZE]) });
  await recognizer.run({ data: new ort.Tensor("float32", new Float32Array(3 * ALIGNED * ALIGNED), [1, 3, ALIGNED, ALIGNED]) });
}

// ------------------------------------------------------------------ detection

async function detect(bitmap, scoreThreshold) {
  // Letterbox: scale the frame to fit 640×640, top-left aligned, black padding.
  const scale = DETECT_SIZE / Math.max(bitmap.width, bitmap.height);
  letterboxContext.fillStyle = "#000";
  letterboxContext.fillRect(0, 0, DETECT_SIZE, DETECT_SIZE);
  letterboxContext.drawImage(bitmap, 0, 0, Math.round(bitmap.width * scale), Math.round(bitmap.height * scale));
  const rgba = letterboxContext.getImageData(0, 0, DETECT_SIZE, DETECT_SIZE).data;

  // YuNet takes BGR planes in 0..255, no normalization.
  const plane = DETECT_SIZE * DETECT_SIZE;
  const input = new Float32Array(plane * 3);
  for (let i = 0, p = 0; i < plane; i++, p += 4) {
    input[i] = rgba[p + 2];
    input[i + plane] = rgba[p + 1];
    input[i + plane * 2] = rgba[p];
  }
  const out = await detector.run({ input: new ort.Tensor("float32", input, [1, 3, DETECT_SIZE, DETECT_SIZE]) });

  const candidates = [];
  for (const stride of STRIDES) {
    const cols = DETECT_SIZE / stride;
    const cls = out[`cls_${stride}`].data;
    const obj = out[`obj_${stride}`].data;
    const bbox = out[`bbox_${stride}`].data;
    const kps = out[`kps_${stride}`].data;
    for (let i = 0; i < cls.length; i++) {
      const score = Math.sqrt(clamp01(cls[i]) * clamp01(obj[i]));
      if (score < scoreThreshold) continue;
      const row = Math.floor(i / cols);
      const col = i % cols;
      const cx = (col + bbox[i * 4]) * stride;
      const cy = (row + bbox[i * 4 + 1]) * stride;
      const w = Math.exp(bbox[i * 4 + 2]) * stride;
      const h = Math.exp(bbox[i * 4 + 3]) * stride;
      const landmarks = [];
      for (let n = 0; n < 5; n++) {
        landmarks.push([((col + kps[i * 10 + n * 2]) * stride) / scale, ((row + kps[i * 10 + n * 2 + 1]) * stride) / scale]);
      }
      candidates.push({ box: [(cx - w / 2) / scale, (cy - h / 2) / scale, w / scale, h / scale], landmarks, score });
    }
  }
  return nonMaxSuppression(candidates);
}

const clamp01 = (v) => Math.min(Math.max(v, 0), 1);

function nonMaxSuppression(candidates) {
  candidates.sort((a, b) => b.score - a.score);
  const kept = [];
  for (const candidate of candidates) {
    if (kept.every((k) => iou(k.box, candidate.box) <= NMS_IOU)) kept.push(candidate);
  }
  return kept.map((face) => ({ ...face, box: face.box.map(Math.round) }));
}

function iou([ax, ay, aw, ah], [bx, by, bw, bh]) {
  const iw = Math.max(0, Math.min(ax + aw, bx + bw) - Math.max(ax, bx));
  const ih = Math.max(0, Math.min(ay + ah, by + bh) - Math.max(ay, by));
  const inter = iw * ih;
  return inter / (aw * ah + bw * bh - inter + 1e-9);
}

// ------------------------------------------------------------------ recognition

async function embed(bitmap, landmarks) {
  // Rotate, scale and crop the face so the 5 landmarks land on SFace's reference points.
  const [a, b, tx, c, d, ty] = similarityTransform(landmarks, REFERENCE_POINTS);
  alignContext.setTransform(1, 0, 0, 1, 0, 0);
  alignContext.fillStyle = "#000";
  alignContext.fillRect(0, 0, ALIGNED, ALIGNED);
  alignContext.imageSmoothingQuality = "high";
  // Canvas transform order: (a, b, c, d, e, f) maps x' = a·x + c·y + e, y' = b·x + d·y + f.
  alignContext.setTransform(a, c, b, d, tx, ty);
  alignContext.drawImage(bitmap, 0, 0);
  alignContext.setTransform(1, 0, 0, 1, 0, 0);
  const rgba = alignContext.getImageData(0, 0, ALIGNED, ALIGNED).data;

  // SFace takes RGB planes in 0..255; it normalizes internally.
  const plane = ALIGNED * ALIGNED;
  const input = new Float32Array(plane * 3);
  for (let i = 0, p = 0; i < plane; i++, p += 4) {
    input[i] = rgba[p];
    input[i + plane] = rgba[p + 1];
    input[i + plane * 2] = rgba[p + 2];
  }
  const out = await recognizer.run({ data: new ort.Tensor("float32", input, [1, 3, ALIGNED, ALIGNED]) });
  return normalize(out.fc1.data);
}

function normalize(vector) {
  let norm = 0;
  for (const v of vector) norm += v * v;
  norm = Math.sqrt(norm) || 1;
  return Float32Array.from(vector, (v) => v / norm);
}

/**
 * Least-squares similarity transform (rotation + uniform scale + translation) taking
 * `src` points onto `dst` (Umeyama). Returns the 2×3 matrix as [a, b, tx, c, d, ty]:
 * x' = a·x + b·y + tx, y' = c·x + d·y + ty.
 */
function similarityTransform(src, dst) {
  const n = src.length;
  const mean = (pts) => pts.reduce(([sx, sy], [x, y]) => [sx + x / n, sy + y / n], [0, 0]);
  const [msx, msy] = mean(src);
  const [mdx, mdy] = mean(dst);
  // For 2-D similarity transforms the closed form reduces to these sums.
  let sxx = 0, sxy = 0, variance = 0;
  for (let i = 0; i < n; i++) {
    const x = src[i][0] - msx, y = src[i][1] - msy;
    const u = dst[i][0] - mdx, v = dst[i][1] - mdy;
    sxx += x * u + y * v;   // Σ (src · dst)
    sxy += x * v - y * u;   // Σ (src × dst)
    variance += x * x + y * y;
  }
  const a = sxx / variance;   // s·cosθ
  const b = sxy / variance;   // s·sinθ
  return [a, -b, mdx - (a * msx - b * msy), b, a, mdy - (b * msx + a * msy)];
}
