// The Blindspot engine: everything the Python server used to do, now in the browser.
//
// detect + embed (worker) → match against your enrollment → track → anonymize.
// Your enrollment is 10+ embeddings of 128 numbers, kept in this browser's localStorage.
// No frame, photo or number ever leaves the device.

import { FaceTracker } from "./tracker.js";
import { EffectRenderer } from "./effects.js";

const ENROLLMENT_KEY = "blindspot.enrollment";
const DETECT_SCORE = 0.6;
const MIN_REFERENCE_SCORE = 0.85;     // enrollment skips blurry / mid-motion detections
const SAMPLES_NEEDED = 10;
const FRAMES_BETWEEN_SAMPLES = 3;
const MAX_LOST_FRAMES = 15;
const REFRESH_FRAMES = 4;             // re-recognize each face at least this often
// What each onnxruntime backend downloads. SFace needs its own copy per backend (see
// web/models/README.md); a browser fetches one set, never both. `bytes` is each file's
// real size: progress uses it when Content-Length can't be trusted (a host that
// compresses in transit reports the compressed size, while we count unpacked bytes).
const asset = (path, bytes) => ({ url: new URL(path, import.meta.url), bytes });
const ASSETS = {
  webgpu: {
    wasmBinary: asset("../vendor/ort/ort-wasm-simd-threaded.asyncify.wasm", 25_499_390),
    detectorModel: asset("../models/yunet_2023mar.onnx", 232_589),
    recognizerModel: asset("../models/sface_2021dec_fp16w_gpu.onnx", 19_361_037),
  },
  wasm: {
    wasmBinary: asset("../vendor/ort/ort-wasm-simd-threaded.wasm", 11_905_541),
    detectorModel: asset("../models/yunet_2023mar.onnx", 232_589),
    recognizerModel: asset("../models/sface_2021dec_int8w.onnx", 9_821_804),
  },
};

export class Engine {
  constructor() {
    this.worker = null;
    this.backend = null;              // "webgpu" or "wasm" (CPU), once loaded
    this.pending = new Map();
    this.nextId = 1;
    this.canvas = document.createElement("canvas");  // the current frame, unmirrored, with the effect
    this.context = this.canvas.getContext("2d", { willReadFrequently: true });
    this.tracker = new FaceTracker();
    this.effects = new EffectRenderer();
    this.settings = { method: "ascii", pixelBlocks: 14, threshold: 0.36, padding: 0.05 };
    this.references = loadReferences();
    this.known = [];                  // last frame's faces: [{box, embedding, age}]
    this.session = null;
    this.pendingEnrollment = null;    // null, or { add: boolean }
    this.message = "";
    this.messageIsError = false;
    this.revision = 0;
  }

  // ---------------------------------------------------------------- loading

  /**
   * Download the runtime and models (with progress) and start the worker: on the GPU
   * (WebGPU) when the browser has one, otherwise on the CPU. If the GPU path fails to
   * load, start over on the CPU in a fresh worker; a failed WebGPU session can leave
   * onnxruntime unusable in the worker it ran in.
   */
  async load(onProgress) {
    const preferred = await preferredBackend();
    try {
      await this.start(preferred, onProgress);
    } catch (error) {
      if (preferred === "wasm") throw error;
      console.warn(`Blindspot: WebGPU failed (${error.message}); using the CPU instead.`);
      this.worker?.terminate();  // null if it failed while downloading
      this.worker = null;
      this.failAll(error);
      await this.start("wasm", onProgress);
    }
  }

  /**
   * onProgress receives { backend, phase, files } as loading goes on:
   *   phase "download": files = [{ key, loaded, total }] in bytes, updated per chunk
   *   phase "starting": everything is downloaded; the models are starting up
   */
  async start(backend, onProgress) {
    const assets = Object.entries(ASSETS[backend]);
    const files = new Map(assets.map(([key, { bytes }]) => [key, { key, loaded: 0, total: bytes }]));
    // One failed file cancels the rest, so a CPU fallback doesn't race the
    // abandoned downloads for bandwidth or have its progress overwritten by them.
    const downloads = new AbortController();
    const report = (phase = "download") => {
      if (!downloads.signal.aborted) onProgress?.({ backend, phase, files: [...files.values()] });
    };
    report();
    const buffers = await Promise.all(assets.map(async ([key, { url, bytes }]) => {
      const response = await fetch(url, { signal: downloads.signal });
      if (!response.ok) throw new Error(`couldn't download ${url.pathname} (HTTP ${response.status})`);
      const length = Number(response.headers.get("content-length"));
      if (length && !response.headers.get("content-encoding")) files.get(key).total = length;
      else files.get(key).total = bytes;
      const reader = response.body.getReader();
      const chunks = [];
      let received = 0;
      for (;;) {
        const { done, value } = await reader.read();
        if (done) break;
        chunks.push(value);
        received += value.length;
        files.get(key).loaded = received;
        report();
      }
      const buffer = new Uint8Array(received);
      let offset = 0;
      for (const chunk of chunks) { buffer.set(chunk, offset); offset += chunk.length; }
      files.get(key).total = received;  // exact, whatever the headers said
      return [key, buffer.buffer];
    })).catch((error) => {
      downloads.abort();
      throw error;
    });
    report("starting");

    this.worker = new Worker(new URL("./vision-worker.js", import.meta.url), { type: "module" });
    this.worker.onmessage = ({ data }) => this.onWorkerMessage(data);
    this.worker.onerror = (event) => this.failAll(new Error(event.message || "the vision worker crashed"));
    const ready = new Promise((resolve, reject) => { this.pending.set("load", { resolve, reject }); });
    const message = { type: "load", backend, ...Object.fromEntries(buffers) };
    this.worker.postMessage(message, buffers.map(([, buffer]) => buffer));
    await ready;
    this.backend = backend;
  }

  onWorkerMessage(data) {
    const key = data.type === "ready" ? "load" : data.id;
    const waiter = this.pending.get(key) ?? (data.type === "error" ? this.pending.get("load") : null);
    if (!waiter) return;
    this.pending.delete(key);
    if (data.type === "error") waiter.reject(new Error(data.message));
    else waiter.resolve(data);
  }

  failAll(error) {
    for (const waiter of this.pending.values()) waiter.reject(error);
    this.pending.clear();
  }

  // ---------------------------------------------------------------- per frame

  /** Process one video frame. Draws into this.canvas; returns metadata for the UI. */
  async process(video) {
    const started = performance.now();
    const width = video.videoWidth;
    const height = video.videoHeight;
    if (this.canvas.width !== width || this.canvas.height !== height) {
      this.canvas.width = width;
      this.canvas.height = height;
    }
    this.context.drawImage(video, 0, 0, width, height);
    const bitmap = await createImageBitmap(this.canvas);

    const frameId = this.nextId++;
    const detection = await this.request({ type: "frame", id: frameId, bitmap, scoreThreshold: DETECT_SCORE }, [bitmap]);
    const faces = detection.faces;
    const enrolling = this.pendingEnrollment !== null || this.session !== null;
    const recognizing = enrolling || this.references.length > 0;
    const carried = recognizing ? carryForward(faces, this.known) : faces.map(() => null);
    const indices = recognizing ? facesToEmbed(carried, enrolling) : [];
    const { embeddings, embedMs } = await this.request({ type: "embed", id: this.nextId++, frameId, indices });
    faces.forEach((face, i) => {
      face.embedding = carried[i]?.embedding ?? null;
      face.age = carried[i] ? carried[i].age + 1 : 0;
    });
    indices.forEach((faceIndex, i) => {
      faces[faceIndex].embedding = embeddings[i];
      faces[faceIndex].age = 0;
    });
    this.known = faces.map(({ box, embedding, age }) => ({ box, embedding, age }));

    const candidates = faces.map((face) => {
      if (!this.references.length || !face.embedding) return { face, similarity: null, isMe: false };
      const similarity = bestSimilarity(face.embedding, this.references);
      return { face, similarity, isMe: similarity >= this.settings.threshold };
    });
    const track = this.tracker.update(candidates);
    this.advanceEnrollment(faces);

    if (track.box) this.effects.render(this.context, this.settings.method, track.box, track.tracked, this.settings);
    else this.effects.reset();

    const display = (box) => {
      const [x, y, w, h] = box;
      // The page shows a mirrored (selfie) view, so boxes are mirrored too.
      return [1 - (x + w) / width, y / height, w / width, h / height].map((v) => Math.round(v * 1e4) / 1e4);
    };
    return {
      faces: candidates.map((c) => ({
        box: display(c.face.box),
        similarity: c.similarity === null ? null : Math.round(c.similarity * 1000) / 1000,
        isMe: c.face === track.tracked,
      })),
      track: { state: track.state, box: track.box ? display(track.box) : null },
      enrollBox: this.session ? display(this.session.box) : null,
      processingMs: performance.now() - started,
      modelMs: detection.detectMs + embedMs,
    };
  }

  request(message, transfer = []) {
    return new Promise((resolve, reject) => {
      this.pending.set(message.id, { resolve, reject });
      this.worker.postMessage(message, transfer);
    });
  }

  // ---------------------------------------------------------------- enrollment

  status() {
    return {
      enrolledSamples: this.references.length,
      enrolling: this.session !== null || this.pendingEnrollment !== null,
      progress: this.session ? this.session.samples.length / SAMPLES_NEEDED : 0,
      message: this.message,
      messageIsError: this.messageIsError,
      revision: this.revision,
    };
  }

  startEnrollment(add) {
    this.pendingEnrollment = { add };
    this.say("Hold still, then turn your head slightly...");
  }

  forget() {
    localStorage.removeItem(ENROLLMENT_KEY);
    this.references = [];
    this.tracker.reset();
    this.session = null;
    this.revision += 1;
    this.say("Enrollment deleted.");
  }

  advanceEnrollment(faces) {
    if (this.pendingEnrollment) {
      const { add } = this.pendingEnrollment;
      this.pendingEnrollment = null;
      // "Which face is you?" is answered by requiring you to be alone in frame;
      // guessing (e.g. the largest face) could silently enroll someone else.
      if (faces.length !== 1) {
        const found = faces.length ? `${faces.length} faces` : "No face";
        this.say(`${found} in frame. Make sure only you are visible, then try again.`, true);
        return;
      }
      this.session = { box: faces[0].box, samples: [], sinceSample: FRAMES_BETWEEN_SAMPLES, lost: 0, add: add && this.references.length > 0 };
    }
    const session = this.session;
    if (!session) return;

    const face = closestFace(faces, session.box);
    if (!face) {
      session.lost += 1;
      if (session.lost > MAX_LOST_FRAMES) {
        this.session = null;
        this.say("Lost track of your face. Stay in frame and try again.", true);
      }
      return;
    }
    session.lost = 0;
    session.box = face.box;
    session.sinceSample += 1;
    if (session.sinceSample < FRAMES_BETWEEN_SAMPLES || face.score < MIN_REFERENCE_SCORE || !face.embedding) return;
    session.samples.push(face.embedding);
    session.sinceSample = 0;
    if (session.samples.length >= SAMPLES_NEEDED) this.finishEnrollment(session);
  }

  finishEnrollment(session) {
    this.session = null;
    let references = session.samples;
    if (session.add) {
      // The new angle must look like the person already enrolled (median best score).
      const scores = session.samples.map((s) => bestSimilarity(s, this.references)).sort((a, b) => a - b);
      if (scores[Math.floor(scores.length / 2)] < this.settings.threshold) {
        this.say("That face doesn't match your current enrollment. Use re-enroll to replace it.", true);
        return;
      }
      references = [...this.references, ...session.samples];
    }
    try {
      localStorage.setItem(ENROLLMENT_KEY, JSON.stringify(references.map((e) => Array.from(e, (v) => Math.round(v * 1e6) / 1e6))));
    } catch (error) {
      this.say(`Couldn't save your enrollment in this browser (${error.message}).`, true);
      return;
    }
    this.references = references;
    this.tracker.reset();
    this.revision += 1;
    this.say(`Enrolled! ${references.length} samples saved.`);
  }

  say(message, isError = false) {
    this.message = message;
    this.messageIsError = isError;
  }
}

/**
 * WebGPU when the browser offers a GPU adapter, else the CPU. ?backend=cpu in the URL
 * forces the CPU (useful for comparing the two).
 */
async function preferredBackend() {
  if (new URLSearchParams(location.search).get("backend") === "cpu") return "wasm";
  try {
    return (await navigator.gpu?.requestAdapter()) ? "webgpu" : "wasm";
  } catch {
    return "wasm";
  }
}

function loadReferences() {
  try {
    const saved = JSON.parse(localStorage.getItem(ENROLLMENT_KEY) ?? "[]");
    const valid = Array.isArray(saved) && saved.every((e) => Array.isArray(e) && e.length === 128 && e.every(Number.isFinite));
    return valid ? saved.map((e) => Float32Array.from(e)) : [];
  } catch {
    return [];
  }
}

/** Highest cosine similarity to any enrolled sample (all unit length, so a dot product). */
function bestSimilarity(embedding, references) {
  let best = -1;
  for (const reference of references) {
    let dot = 0;
    for (let i = 0; i < 128; i++) dot += embedding[i] * reference[i];
    if (dot > best) best = dot;
  }
  return best;
}

/**
 * Recognition (SFace) costs more than detection, so a face is not re-recognized every
 * frame. Each face inherits the embedding of the face it was in the last frame (matched
 * by position, each old face used once), and facesToEmbed picks who gets a fresh one.
 */
function carryForward(faces, known) {
  const pairs = [];
  faces.forEach((face, i) => {
    known.forEach((old, j) => {
      if (!old.embedding) return;
      const distance = centreDistance(face.box, old.box);
      if (distance <= Math.max(old.box[2], old.box[3])) pairs.push({ i, j, distance });
    });
  });
  pairs.sort((a, b) => a.distance - b.distance);
  const carried = faces.map(() => null);
  const used = new Set();
  for (const { i, j } of pairs) {
    if (carried[i] || used.has(j)) continue;
    carried[i] = known[j];
    used.add(j);
  }
  return carried;
}

/**
 * New faces are recognized at once (someone stepping in must be classified before their
 * first anonymized frame). Of the rest, only the stalest is refreshed, once it is
 * REFRESH_FRAMES old, so cost stays near one embedding per frame however many faces.
 * While enrolling, everything is fresh: samples must come from the current frame.
 */
function facesToEmbed(carried, enrolling) {
  const indices = [];
  let stalest = -1;
  carried.forEach((previous, i) => {
    if (enrolling || !previous) indices.push(i);
    else if (previous.age + 1 >= REFRESH_FRAMES && (stalest < 0 || previous.age > carried[stalest].age)) stalest = i;
  });
  if (stalest >= 0) indices.push(stalest);
  return indices;
}

function centreDistance([ax, ay, aw, ah], [bx, by, bw, bh]) {
  return Math.hypot(ax + aw / 2 - (bx + bw / 2), ay + ah / 2 - (by + bh / 2));
}

/** The face nearest the previous box, if it moved less than one face size. */
function closestFace(faces, [px, py, pw, ph]) {
  const cx = px + pw / 2;
  const cy = py + ph / 2;
  let nearest = null;
  let nearestDistance = Infinity;
  for (const face of faces) {
    const [x, y, w, h] = face.box;
    const distance = Math.hypot(x + w / 2 - cx, y + h / 2 - cy);
    if (distance < nearestDistance) { nearest = face; nearestDistance = distance; }
  }
  return nearestDistance <= Math.max(pw, ph) ? nearest : null;
}
