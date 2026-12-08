// The face effects, drawn on a canvas (port of facecore/blur.py, ascii_art.py, effects.py).
//
// Privacy rule, measured in the Python version with SFace and an attacker holding a
// different photo of the person: every effect except the eye bar is no more recognizable
// than ASCII at 14 cells. The ports keep the same grids and the same maths.
//
// Two ideas keep effects from flickering on webcam noise:
// - The grid is anchored to the frame, not to the face box, so a 1 px box wobble
//   doesn't reshuffle every cell (snapToGrid).
// - Effects that pick a discrete thing per cell (a character, a dot size, black or
//   white) smooth each cell's brightness over time, and ASCII adds hysteresis.

import { INFERNO } from "./inferno.js";

export const EFFECT_CELLS = { dither: 30, halftone: 24, thermal: 16, glitch: 9 };
const RAMP = " .:-=+*#%@";
const BONE = [232, 226, 208];
const GROUND = [15, 14, 12];
const BLOCK_SIZE_TOLERANCE = 0.15;
const SMOOTHING = 0.4;               // dither / halftone / thermal: weight of the new frame
const ASCII_SMOOTHING = 0.5;
const ASCII_HYSTERESIS = 0.35;
const ASCII_RANGE_SMOOTHING = 0.1;
const LANDMARK_SMOOTHING = 0.45;
// Eye-line tilts under 7° are drawn level: webcams sit above the eyes and landmarks
// jitter, and following that makes the bar look permanently crooked.
const LEVEL_DEADZONE = (7 * Math.PI) / 180;
const DOT_SIZES = 16;
const BAYER = [[0, 8, 2, 10], [12, 4, 14, 6], [3, 11, 1, 9], [15, 7, 13, 5]].map((r) => r.map((v) => v / 16 + 1 / 32));

// ------------------------------------------------------------------ geometry

/** Grow a box by `padding` × its size on each side, clipped to the frame. */
export function padBox([x, y, w, h], padding, frameW, frameH) {
  const px = Math.trunc(w * padding);
  const py = Math.trunc(h * padding);
  const left = Math.max(x - px, 0);
  const top = Math.max(y - py, 0);
  const right = Math.min(x + w + px, frameW);
  const bottom = Math.min(y + h + py, frameH);
  if (right <= left || bottom <= top) return null;
  return [left, top, right - left, bottom - top];
}

/** Expand a box outward so its edges sit on multiples of `cell` in the frame. */
function snapToGrid([x, y, w, h], cell, frameW, frameH) {
  const left = Math.floor(x / cell) * cell;
  const top = Math.floor(y / cell) * cell;
  const right = Math.min(Math.ceil((x + w) / cell) * cell, frameW);
  const bottom = Math.min(Math.ceil((y + h) / cell) * cell, frameH);
  return [left, top, right - left, bottom - top];
}

/** Area-average a region into a cols × rows grid: Float32Array of RGB triples. */
function averageCells(pixels, w, h, cols, rows) {
  const sums = new Float32Array(cols * rows * 3);
  const counts = new Float32Array(cols * rows);
  for (let y = 0; y < h; y++) {
    const row = Math.min(Math.floor((y * rows) / h), rows - 1);
    for (let x = 0; x < w; x++) {
      const cellIndex = row * cols + Math.min(Math.floor((x * cols) / w), cols - 1);
      const p = (y * w + x) * 4;
      sums[cellIndex * 3] += pixels[p];
      sums[cellIndex * 3 + 1] += pixels[p + 1];
      sums[cellIndex * 3 + 2] += pixels[p + 2];
      counts[cellIndex] += 1;
    }
  }
  for (let i = 0; i < counts.length; i++) {
    const n = counts[i] || 1;
    sums[i * 3] /= n; sums[i * 3 + 1] /= n; sums[i * 3 + 2] /= n;
  }
  return sums;
}

function luminance(rgb) {
  const out = new Float32Array(rgb.length / 3);
  for (let i = 0; i < out.length; i++) out[i] = 0.299 * rgb[i * 3] + 0.587 * rgb[i * 3 + 1] + 0.114 * rgb[i * 3 + 2];
  return out;
}

function percentiles(values, low, high) {
  const sorted = Float32Array.from(values).sort();
  const at = (p) => {
    const pos = (p / 100) * (sorted.length - 1);
    const i = Math.floor(pos);
    return sorted[i] + (sorted[Math.min(i + 1, sorted.length - 1)] - sorted[i]) * (pos - i);
  };
  return [at(low), at(high)];
}

/** 0..1 brightness using the face's own range, so every lighting uses the full scale. */
function stretch(values) {
  const [low, high] = percentiles(values, 3, 97);
  const range = Math.max(high - low, 1);
  return values.map((v) => Math.min(Math.max((v - low) / range, 0), 1));
}

const rgb = ([r, g, b]) => `rgb(${r | 0},${g | 0},${b | 0})`;

function mulberry32(seed) {
  return () => {
    seed = (seed + 0x6d2b79f5) | 0;
    let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

// ------------------------------------------------------------------ cached drawings

const dotStampCache = new Map();

/** 16 cell×cell stamps: bone paper with a ground dot, area ∝ darkness. */
function dotStamps(cell) {
  if (!dotStampCache.has(cell)) {
    const stamps = [];
    for (let i = 0; i < DOT_SIZES; i++) {
      const canvas = new OffscreenCanvas(cell, cell);
      const ctx = canvas.getContext("2d");
      ctx.fillStyle = rgb(BONE);
      ctx.fillRect(0, 0, cell, cell);
      const radius = cell * 0.68 * Math.sqrt(i / (DOT_SIZES - 1));
      if (radius > 0) {
        ctx.fillStyle = rgb(GROUND);
        ctx.beginPath();
        ctx.arc(cell / 2, cell / 2, radius, 0, Math.PI * 2);
        ctx.fill();
      }
      stamps.push(canvas);
    }
    dotStampCache.set(cell, stamps);
  }
  return dotStampCache.get(cell);
}

// ------------------------------------------------------------------ the renderer

export class EffectRenderer {
  constructor() {
    this.scratch = new OffscreenCanvas(32, 32);
    this.scratchContext = this.scratch.getContext("2d", { willReadFrequently: true });
    this.reset();
  }

  reset() {
    this.blockSize = null;
    this.blockSizeFor = null;
    this.ascii = null;              // per-cell memory for the ASCII grid
    this.cells = new Map();         // per-effect smoothed grids
    this.relativeLandmarks = null;  // eye bar pose, as fractions of the face box
    this.frame = 0;
  }

  /**
   * Draw `method` over the tracked face on `ctx` (an unmirrored video frame).
   * box: the tracker's smoothed box; face: this frame's detection, or null when coasting.
   */
  render(ctx, method, box, face, settings) {
    this.frame += 1;
    this.rememberLandmarks(face);
    const { width, height } = ctx.canvas;
    const padded = padBox(box, settings.padding, width, height);
    if (!padded) return;
    switch (method) {
      case "gaussian": return this.gaussian(ctx, padded);
      case "pixelate": return this.pixelate(ctx, this.snapped(padded, box, settings, width, height));
      case "ascii": return this.asciiArt(ctx, this.snapped(padded, box, settings, width, height));
      case "dither": return this.dither(ctx, padded);
      case "halftone": return this.halftone(ctx, padded);
      case "thermal": return this.thermal(ctx, padded);
      case "glitch": return this.glitch(ctx, padded);
      case "eyebar": return this.eyebar(ctx, box);
      default: throw new Error(`unknown effect ${method}`);
    }
  }

  /** Cell size for ascii/pixel, held steady unless the ideal size drifts > 15%. */
  stableBlockSize(faceWidth, blocks) {
    const ideal = Math.max(Math.floor(faceWidth / Math.max(blocks, 1)), 2);
    if (this.blockSize === null || this.blockSizeFor !== blocks
        || Math.abs(ideal - this.blockSize) > BLOCK_SIZE_TOLERANCE * this.blockSize) {
      this.blockSize = ideal;
      this.blockSizeFor = blocks;
    }
    return this.blockSize;
  }

  snapped(padded, box, settings, width, height) {
    const cell = this.stableBlockSize(box[2], settings.pixelBlocks);
    return { cell, area: snapToGrid(padded, cell, width, height) };
  }

  /** Snap to a frame-anchored grid and average each cell. */
  grid(ctx, padded, blocks) {
    const cell = Math.max(Math.floor(padded[2] / blocks), 2);
    const area = snapToGrid(padded, cell, ctx.canvas.width, ctx.canvas.height);
    return { cell, area, ...this.sample(ctx, area, cell) };
  }

  sample(ctx, [x, y, w, h], cell) {
    const cols = Math.ceil(w / cell);
    const rows = Math.ceil(h / cell);
    const pixels = ctx.getImageData(x, y, w, h).data;
    return { cols, rows, colors: averageCells(pixels, w, h, cols, rows) };
  }

  /** Smooth per-cell values over time; memory lasts while the grid stays put. */
  steady(key, [x, y], cell, values) {
    const signature = `${Math.floor(x / cell)},${Math.floor(y / cell)},${cell},${values.length}`;
    const previous = this.cells.get(key);
    if (previous && previous.signature === signature) {
      values = values.map((v, i) => previous.values[i] * (1 - SMOOTHING) + v * SMOOTHING);
    }
    this.cells.set(key, { signature, values });
    return values;
  }

  // ---- blur & pixel -----------------------------------------------------------------

  gaussian(ctx, [x, y, w, h]) {
    // Blur a ≤32 px wide thumbnail and scale it back up: looks the same as a huge
    // kernel at a fraction of the cost.
    const sw = Math.min(32, w);
    const sh = Math.max(Math.round((sw * h) / w), 1);
    const small = averageCells(ctx.getImageData(x, y, w, h).data, w, h, sw, sh);
    const kernel = Math.max(Math.trunc(sw * 0.5) | 1, 3);
    const blurred = gaussianBlur(small, sw, sh, kernel);
    const image = new ImageData(sw, sh);
    for (let i = 0; i < sw * sh; i++) {
      image.data.set([blurred[i * 3], blurred[i * 3 + 1], blurred[i * 3 + 2], 255], i * 4);
    }
    this.scratch.width = sw;
    this.scratch.height = sh;
    this.scratchContext.putImageData(image, 0, 0);
    ctx.save();
    ctx.imageSmoothingEnabled = true;
    ctx.imageSmoothingQuality = "high";
    ctx.drawImage(this.scratch, x, y, w, h);
    ctx.restore();
  }

  pixelate(ctx, { cell, area }) {
    const { cols, rows, colors } = this.sample(ctx, area, cell);
    this.fillCells(ctx, area, cell, cols, rows, (i) => [colors[i * 3], colors[i * 3 + 1], colors[i * 3 + 2]]);
  }

  fillCells(ctx, [x, y, w, h], cell, cols, rows, colorAt) {
    for (let r = 0; r < rows; r++) {
      for (let c = 0; c < cols; c++) {
        ctx.fillStyle = rgb(colorAt(r * cols + c));
        ctx.fillRect(x + c * cell, y + r * cell, Math.min(cell, w - c * cell), Math.min(cell, h - r * cell));
      }
    }
  }

  // ---- ascii --------------------------------------------------------------------------

  asciiArt(ctx, { cell, area }) {
    const [x, y, w, h] = area;
    const { cols, rows, colors } = this.sample(ctx, area, cell);
    const lum = luminance(colors);
    const gridCols = Math.ceil(ctx.canvas.width / cell);
    const gridRows = Math.ceil(ctx.canvas.height / cell);
    let memory = this.ascii;
    if (!memory || memory.cell !== cell || memory.cols !== gridCols || memory.rows !== gridRows) {
      const [low, high] = percentiles(lum, 3, 97);
      const size = gridCols * gridRows;
      memory = this.ascii = {
        cell, cols: gridCols, rows: gridRows, low, high,
        brightness: new Float32Array(size), color: new Float32Array(size * 3),
        level: new Int8Array(size), seen: new Uint8Array(size),
      };
    }
    // The contrast stretch follows the lighting slowly, not one noisy frame at a time.
    const [low, high] = percentiles(lum, 3, 97);
    memory.low = memory.low * (1 - ASCII_RANGE_SMOOTHING) + low * ASCII_RANGE_SMOOTHING;
    memory.high = memory.high * (1 - ASCII_RANGE_SMOOTHING) + high * ASCII_RANGE_SMOOTHING;
    const range = Math.max(memory.high - memory.low, 1);
    const steps = RAMP.length;
    const seenNow = new Uint8Array(memory.seen.length);
    const gx = Math.floor(x / cell);
    const gy = Math.floor(y / cell);

    ctx.save();
    ctx.font = `${Math.round(cell * 1.05)}px ui-monospace, "SF Mono", Menlo, Consolas, monospace`;
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    for (let r = 0; r < rows; r++) {
      for (let c = 0; c < cols; c++) {
        const i = r * cols + c;
        const m = (gy + r) * memory.cols + gx + c;
        const target = Math.min(Math.max((lum[i] - memory.low) / range, 0), 1) * (steps - 1e-3);
        const seen = memory.seen[m] === 1;
        const a = ASCII_SMOOTHING;
        const brightness = seen ? memory.brightness[m] * (1 - a) + target * a : target;
        const color = [0, 1, 2].map((k) => (seen ? memory.color[m * 3 + k] * (1 - a) + colors[i * 3 + k] * a : colors[i * 3 + k]));
        // Hysteresis: keep the old character while brightness stays near its band.
        const previous = memory.level[m];
        const holds = seen && brightness > previous - ASCII_HYSTERESIS && brightness < previous + 1 + ASCII_HYSTERESIS;
        const level = Math.min(Math.max(holds ? previous : Math.floor(brightness), 0), steps - 1);
        memory.brightness[m] = brightness;
        memory.color.set(color, m * 3);
        memory.level[m] = level;
        seenNow[m] = 1;

        // "Ink on pixels": dark glyphs printed over the cell's own (slightly lifted) colour.
        const cx = x + c * cell;
        const cy = y + r * cell;
        ctx.fillStyle = rgb(color.map((v) => Math.min(v * 1.05 + 10, 255)));
        ctx.fillRect(cx, cy, Math.min(cell, w - c * cell), Math.min(cell, h - r * cell));
        if (level > 0) {
          ctx.fillStyle = rgb(color.map((v) => v * 0.22));
          ctx.fillText(RAMP[level], cx + cell / 2, cy + cell / 2);
        }
      }
    }
    ctx.restore();
    memory.seen = seenNow;
  }

  // ---- dither / halftone / thermal ----------------------------------------------------

  levels(ctx, padded, key) {
    const g = this.grid(ctx, padded, EFFECT_CELLS[key]);
    return { ...g, level: this.steady(key, g.area, g.cell, stretch(luminance(g.colors))) };
  }

  dither(ctx, padded) {
    const { cell, area, cols, rows, level } = this.levels(ctx, padded, "dither");
    // The threshold pattern is anchored to the frame grid, like the cells.
    const gx = Math.floor(area[0] / cell);
    const gy = Math.floor(area[1] / cell);
    this.fillCells(ctx, area, cell, cols, rows, (i) => {
      const r = Math.floor(i / cols);
      const c = i % cols;
      return level[i] > BAYER[(r + gy) % 4][(c + gx) % 4] ? BONE : GROUND;
    });
  }

  halftone(ctx, padded) {
    const { cell, area, cols, rows, level } = this.levels(ctx, padded, "halftone");
    const stamps = dotStamps(cell);
    const [x, y, w, h] = area;
    ctx.save();
    ctx.beginPath();
    ctx.rect(x, y, w, h);
    ctx.clip();
    for (let r = 0; r < rows; r++) {
      for (let c = 0; c < cols; c++) {
        const index = Math.round((1 - level[r * cols + c]) * (DOT_SIZES - 1));
        ctx.drawImage(stamps[index], x + c * cell, y + r * cell);
      }
    }
    ctx.restore();
  }

  thermal(ctx, padded) {
    const { cell, area, cols, rows, level } = this.levels(ctx, padded, "thermal");
    this.fillCells(ctx, area, cell, cols, rows, (i) => INFERNO[Math.trunc(level[i] * 255)]);
  }

  // ---- glitch -------------------------------------------------------------------------

  glitch(ctx, padded) {
    const { cell, area, cols, rows, colors } = this.grid(ctx, padded, EFFECT_CELLS.glitch);
    const [x, y, w, h] = area;
    const base = new Uint8ClampedArray(w * h * 4);
    for (let py = 0; py < h; py++) {
      const r = Math.min(Math.floor(py / cell), rows - 1);
      for (let px = 0; px < w; px++) {
        const i = r * cols + Math.min(Math.floor(px / cell), cols - 1);
        base.set([colors[i * 3], colors[i * 3 + 1], colors[i * 3 + 2], 255], (py * w + px) * 4);
      }
    }
    // A new glitch pattern every 4 frames: lively, but not a strobe.
    const random = mulberry32(Math.floor(this.frame / 4) + 1);
    const out = new Uint8ClampedArray(base);
    const between = (lo, hi) => lo + Math.floor(random() * (hi - lo));
    for (let row = 0; row < h;) {
      const band = between(Math.max(Math.floor(h / 25), 2), Math.max(Math.floor(h / 7), 3));
      if (random() < 0.45) {
        const offset = between(-Math.floor(w / 6), Math.floor(w / 6) + 1);
        for (let py = row; py < Math.min(row + band, h); py++) {
          for (let px = 0; px < w; px++) {
            const from = (py * w + (((px - offset) % w) + w) % w) * 4;
            out.set(base.subarray(from, from + 4), (py * w + px) * 4);
          }
        }
      }
      row += band;
    }
    // Colour channels drift apart (red right, blue left), then scanlines.
    const split = Math.max(Math.floor(w / 40), 2);
    const shifted = new Uint8ClampedArray(out);
    for (let py = 0; py < h; py++) {
      const dark = Math.floor(py / 2) % 2 === 1 ? 0.7 : 1;
      for (let px = 0; px < w; px++) {
        const p = (py * w + px) * 4;
        shifted[p] = out[(py * w + (((px - split) % w) + w) % w) * 4] * dark;
        shifted[p + 1] = out[p + 1] * dark;
        shifted[p + 2] = out[(py * w + ((px + split) % w)) * 4 + 2] * dark;
      }
    }
    ctx.putImageData(new ImageData(shifted, w, h), x, y);
  }

  // ---- eye bar ------------------------------------------------------------------------

  rememberLandmarks(face) {
    if (!face) return;  // coasting: keep the last pose
    const [x, y, w, h] = face.box;
    const relative = face.landmarks.map(([lx, ly]) => [(lx - x) / Math.max(w, 1), (ly - y) / Math.max(h, 1)]);
    this.relativeLandmarks = this.relativeLandmarks
      ? this.relativeLandmarks.map((p, i) => p.map((v, k) => v * (1 - LANDMARK_SMOOTHING) + relative[i][k] * LANDMARK_SMOOTHING))
      : relative;
  }

  /** The TV "witness protection" bar. Not private on its own: a recognizer matched through it. */
  eyebar(ctx, [x, y, w, h]) {
    const relative = this.relativeLandmarks ?? [[0.32, 0.4], [0.68, 0.4]];
    const eyes = relative.slice(0, 2).map(([rx, ry]) => [x + rx * w, y + ry * h]).sort((a, b) => a[0] - b[0]);
    const [[lx, ly], [rx, ry]] = eyes;
    const eyeDistance = Math.max(Math.hypot(rx - lx, ry - ly), 1);
    const rawRoll = Math.atan2(ry - ly, rx - lx);
    const roll = Math.sign(rawRoll) * Math.max(Math.abs(rawRoll) - LEVEL_DEADZONE, 0);
    ctx.save();
    ctx.translate((lx + rx) / 2, (ly + ry) / 2);
    ctx.rotate(roll);
    ctx.fillStyle = rgb(GROUND);
    ctx.fillRect(-eyeDistance * 1.3, -eyeDistance * 0.32, eyeDistance * 2.6, eyeDistance * 0.64);
    ctx.restore();
  }
}

/** Separable Gaussian blur on an RGB float grid, OpenCV's default sigma and border. */
function gaussianBlur(src, w, h, ksize) {
  const sigma = 0.3 * ((ksize - 1) * 0.5 - 1) + 0.8;
  const half = ksize >> 1;
  const weights = Array.from({ length: ksize }, (_, i) => Math.exp(-((i - half) ** 2) / (2 * sigma * sigma)));
  const total = weights.reduce((a, b) => a + b);
  const k = weights.map((v) => v / total);
  // BORDER_REFLECT_101: ... 2 1 | 0 1 2 ... n-1 | n-2 n-3 ...
  const reflect = (i, n) => {
    if (n === 1) return 0;
    while (i < 0 || i >= n) i = i < 0 ? -i : 2 * n - 2 - i;
    return i;
  };
  const pass = (input, horizontal) => {
    const output = new Float32Array(input.length);
    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        for (let ch = 0; ch < 3; ch++) {
          let sum = 0;
          for (let t = 0; t < ksize; t++) {
            const sx = horizontal ? reflect(x + t - half, w) : x;
            const sy = horizontal ? y : reflect(y + t - half, h);
            sum += input[(sy * w + sx) * 3 + ch] * k[t];
          }
          output[(y * w + x) * 3 + ch] = sum;
        }
      }
    }
    return output;
  };
  return pass(pass(src, true), false);
}
