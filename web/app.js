// Blindspot client.
//
// Everything runs in this browser: the camera frame goes to a Web Worker that runs the
// face models (js/vision-worker.js), the engine matches faces against your enrollment,
// tracks you and draws the effect (js/engine.js), and this file draws the result plus
// the UI. Only processed frames are ever shown, one at a time, so your face never
// appears un-hidden while the models catch up.

import { Engine } from "./js/engine.js";

const $ = (id) => document.getElementById(id);
const reducedMotion = matchMedia("(prefers-reduced-motion: reduce)").matches;

const SETTINGS_KEY = "blindspot.settings";
const CAMERA_KEY = "blindspot.camera";
const MAX_PRIVATE_CELLS = 14;
const MIN_CELLS = 6;
const MAX_CELLS = 30;

// The effect gallery. Every effect is tested to stop the face recognizer from matching you.
// Icons are 5×3 character drawings, in keeping with the rest of the page.
const EFFECTS = [
  { method: "ascii", name: "ascii", icon: [".:+#@", "=*#%:", "+@#=."] },
  { method: "pixelate", name: "pixel", icon: ["▓▒░▒▓", "▒▓▓▒░", "░▒▓▓▒"] },
  { method: "gaussian", name: "blur", icon: ["░░▒░░", "░▒▓▒░", "░░▒░░"] },
  { method: "dither", name: "dither", icon: ["▀▄▀▄▀", "▄▀▄▀▄", "▀▄▀▄▀"] },
  { method: "halftone", name: "halftone", icon: ["●•·•●", "•●•·•", "·•●•·"] },
  { method: "thermal", name: "thermal", icon: ["░▒▓█▓", "▒▓██▒", "░▒▓▒░"] },
  { method: "glitch", name: "glitch", icon: ["▓▒▒▓ ", "  ▓▒▒", " ▓▒▒▓"] },
  { method: "eyebar", name: "eye bar", icon: ["░▒▒▒░", "█████", "░▒▒▒░"] },
];
const CELL_METHODS = new Set(["ascii", "pixelate"]);

const COLORS = {
  ground: "#0F0E0C",
  ink: "#E8E2D0",
  you: "#FF5A36",
  others: "#7FD1C7",
};

const state = {
  settings: loadSettings(),
  showLabels: true,
  stream: null,
  running: false,
  status: null,         // last status from the engine
  meta: null,           // last frame metadata
  guideOpen: false,
  guideAdds: false,     // true when the guide is adding an angle to an existing enrollment
  lastFrameAt: 0,
  fps: 0,
};

// ---------------------------------------------------------------- pixel lettering

// 5×7 bitmap letters. Each lit pixel is drawn as two "█" (so pixels come out square in a
// monospace font) with a "░" drop shadow one cell down and to the right.
const GLYPHS = {
  B: ["11110", "10001", "10001", "11110", "10001", "10001", "11110"],
  L: ["10000", "10000", "10000", "10000", "10000", "10000", "11111"],
  I: ["11111", "00100", "00100", "00100", "00100", "00100", "11111"],
  N: ["10001", "11001", "10101", "10011", "10001", "10001", "10001"],
  D: ["11110", "10001", "10001", "10001", "10001", "10001", "11110"],
  S: ["01111", "10000", "10000", "01110", "00001", "00001", "11110"],
  P: ["11110", "10001", "10001", "11110", "10000", "10000", "10000"],
  O: ["01110", "10001", "10001", "10001", "10001", "10001", "01110"],
  T: ["11111", "00100", "00100", "00100", "00100", "00100", "00100"],
};

/** Returns rows of cells: "█" lit, "░" shadow, " " empty, "*" the coral dot of the i. */
function letterGrid(word) {
  const pixelRows = GLYPHS.B.length;
  const lit = Array.from({ length: pixelRows }, () => []);
  [...word].forEach((char, index) => {
    GLYPHS[char].forEach((row, r) => {
      if (index > 0) lit[r].push(false);
      for (const bit of row) lit[r].push(bit === "1");
    });
  });
  const width = lit[0].length * 2 + 1;
  const rows = Array.from({ length: pixelRows + 1 }, () => Array(width).fill(" "));
  for (let r = 0; r < pixelRows; r++) {
    for (let p = 0; p < lit[r].length; p++) {
      if (!lit[r][p]) continue;
      for (const dx of [0, 1]) {
        rows[r][p * 2 + dx] = "█";
        if (rows[r + 1][p * 2 + dx + 1] === " ") rows[r + 1][p * 2 + dx + 1] = "░";
      }
    }
  }
  // Re-mark shadows that a later lit pixel landed on.
  for (let r = 0; r < pixelRows; r++) {
    for (let p = 0; p < lit[r].length; p++) {
      if (lit[r][p]) { rows[r][p * 2] = "█"; rows[r][p * 2 + 1] = "█"; }
    }
  }
  // The I's top bar is "you": coral.
  const iStart = [...word].indexOf("I") * 6 * 2;
  for (let c = iStart; c < iStart + 10; c++) if (rows[0][c] === "█") rows[0][c] = "*";
  return rows;
}

const SCRAMBLE = "!<>-_\\/[]{}=+*^?#@%&$";

function renderLetterGrid(rows, settled, el) {
  const escape = { "<": "&lt;", ">": "&gt;", "&": "&amp;" };
  el.innerHTML = rows.map((row, r) => row.map((cell, c) => {
    if (cell === " ") return " ";
    if (!settled(r, c)) {
      const g = SCRAMBLE[(Math.random() * SCRAMBLE.length) | 0];
      return `<span class="sh">${escape[g] ?? g}</span>`;
    }
    if (cell === "░") return `<span class="sh">░</span>`;
    if (cell === "*") return `<span class="hot">█</span>`;
    return "█";
  }).join("")).join("\n");
}

/** Signature motion: the lettering decodes out of random glyphs, left to right. Resolves when settled. */
function decodeLetters(el, word, durationMs = 1800) {
  const rows = letterGrid(word);
  const width = rows[0].length;
  const delay = rows.map((row) => row.map((_, c) => (c / width) * 0.7 + Math.random() * 0.3));
  if (reducedMotion) { renderLetterGrid(rows, () => true, el); return Promise.resolve(); }
  return new Promise((resolve) => {
    const start = performance.now();
    const tick = (now) => {
      const t = Math.min((now - start) / durationMs, 1);
      const eased = 1 - Math.pow(1 - t, 3);
      renderLetterGrid(rows, (r, c) => delay[r][c] <= eased, el);
      if (t < 1) requestAnimationFrame(tick);
      else resolve();
    };
    requestAnimationFrame(tick);
  });
}

/** Same motion for a line of text: used when enrollment completes. */
function decodeText(el, text, durationMs = 700) {
  if (reducedMotion) { el.textContent = text; return; }
  const start = performance.now();
  const tick = (now) => {
    const t = Math.min((now - start) / durationMs, 1);
    const settledCount = Math.floor(text.length * (1 - Math.pow(1 - t, 3)));
    el.textContent = text.slice(0, settledCount) + [...text.slice(settledCount)]
      .map((ch) => (ch === " " ? " " : SCRAMBLE[(Math.random() * SCRAMBLE.length) | 0])).join("");
    if (t < 1) requestAnimationFrame(tick);
  };
  requestAnimationFrame(tick);
}

// ---------------------------------------------------------------- settings

function loadSettings() {
  const defaults = { method: "ascii", pixelBlocks: 14, threshold: 0.36, padding: 0.05 };
  try {
    const saved = JSON.parse(localStorage.getItem(SETTINGS_KEY) ?? "{}");
    return { ...defaults, ...saved };
  } catch {
    return defaults;
  }
}

function saveSettings() {
  localStorage.setItem(SETTINGS_KEY, JSON.stringify(state.settings));
}

const engine = new Engine();

function pushSettings() {
  saveSettings();
  engine.settings = { ...state.settings };
  renderControls();
}

function renderControls() {
  const { method, pixelBlocks, threshold, padding } = state.settings;
  document.querySelectorAll("[data-method]").forEach((button) => {
    const selected = button.dataset.method === method;
    button.setAttribute("aria-checked", String(selected));
    button.tabIndex = selected ? 0 : -1;
  });
  $("effect-note").textContent = EFFECTS.find((e) => e.method === method)?.name ?? method;
  const usesCells = CELL_METHODS.has(method);
  $("size-ctl").style.opacity = usesCells ? "1" : "0.4";
  $("size-down").disabled = !usesCells || pixelBlocks <= MIN_CELLS;
  $("size-up").disabled = !usesCells || pixelBlocks >= MAX_CELLS;
  $("size-value").textContent = String(pixelBlocks);
  $("size-warn").hidden = !usesCells || pixelBlocks <= MAX_PRIVATE_CELLS;
  $("threshold").value = String(threshold);
  $("threshold-value").textContent = Number(threshold).toFixed(2);
  $("padding").value = String(padding);
  $("padding-value").textContent = `${Math.round(padding * 100)}%`;
}

function selectEffect(method) {
  state.settings.method = method;
  pushSettings();
}

function buildGallery() {
  const gallery = $("gallery");
  gallery.replaceChildren(...EFFECTS.map((effect, index) => {
    const button = document.createElement("button");
    button.type = "button";
    button.className = "tile";
    button.setAttribute("role", "radio");
    button.dataset.method = effect.method;
    button.setAttribute("aria-label", `${effect.name} (key ${index + 1})`);
    const icon = document.createElement("span");
    icon.className = "tile-icon";
    icon.setAttribute("aria-hidden", "true");
    icon.textContent = effect.icon.join("\n");
    const name = document.createElement("span");
    name.className = "tile-name";
    name.innerHTML = `<span class="tile-key">${index + 1}</span>${effect.name}`;
    button.append(icon, name);
    button.addEventListener("click", () => selectEffect(effect.method));
    return button;
  }));

  // Arrow keys move within the group (radio-group convention); number keys pick directly.
  gallery.addEventListener("keydown", (event) => {
    const step = { ArrowRight: 1, ArrowDown: 1, ArrowLeft: -1, ArrowUp: -1 }[event.key];
    if (!step) return;
    event.preventDefault();
    const index = EFFECTS.findIndex((e) => e.method === state.settings.method);
    const next = EFFECTS[(index + step + EFFECTS.length) % EFFECTS.length];
    selectEffect(next.method);
    gallery.querySelector(`[data-method="${next.method}"]`).focus();
  });
  document.addEventListener("keydown", (event) => {
    if (event.metaKey || event.ctrlKey || event.altKey) return;
    if (event.target instanceof Element && event.target.closest("input, select, textarea")) return;
    if (event.key === "Escape" && state.guideOpen && !$("guide-close").hidden) { closeGuide(); return; }
    const effect = EFFECTS[Number(event.key) - 1];
    if (effect && !$("app").hidden) selectEffect(effect.method);
  });
}

function bindControls() {
  $("size-down").addEventListener("click", () => {
    state.settings.pixelBlocks = Math.max(MIN_CELLS, state.settings.pixelBlocks - 2);
    pushSettings();
  });
  $("size-up").addEventListener("click", () => {
    state.settings.pixelBlocks = Math.min(MAX_CELLS, state.settings.pixelBlocks + 2);
    pushSettings();
  });
  $("threshold").addEventListener("input", (event) => {
    state.settings.threshold = Number(event.target.value);
    pushSettings();
  });
  $("padding").addEventListener("input", (event) => {
    state.settings.padding = Number(event.target.value);
    pushSettings();
  });
  $("xray-toggle").addEventListener("click", () => setXray(!state.xray));
  $("boxes").addEventListener("change", (event) => { state.showLabels = event.target.checked; });
  $("camera").addEventListener("change", (event) => {
    localStorage.setItem(CAMERA_KEY, event.target.value);
    startCamera(event.target.value).catch(showCameraError);
  });

  $("add-angle").addEventListener("click", () => openGuide(true));
  $("reenroll").addEventListener("click", () => openGuide(false));
  $("guide-close").addEventListener("click", closeGuide);
  $("enroll").addEventListener("click", () => {
    $("g-msg").textContent = "";
    engine.startEnrollment(state.guideAdds);
    updateStatus(engine.status());
  });

  // Forget needs a second click within 3 s: cheaper than a modal, still hard to hit by accident.
  let armTimer = 0;
  $("forget").addEventListener("click", (event) => {
    const button = event.currentTarget;
    if (!button.classList.contains("is-armed")) {
      button.classList.add("is-armed");
      button.textContent = "[ sure? click again ]";
      armTimer = setTimeout(() => disarm(button), 3000);
      return;
    }
    clearTimeout(armTimer);
    disarm(button);
    engine.forget();
    updateStatus(engine.status());
  });
  const disarm = (button) => {
    button.classList.remove("is-armed");
    button.textContent = "[ forget me ]";
  };
}

// ---------------------------------------------------------------- camera

const video = document.createElement("video");
video.muted = true;
video.playsInline = true;

async function startCamera(deviceId) {
  state.stream?.getTracks().forEach((track) => track.stop());
  const constraints = {
    audio: false,
    video: {
      width: { ideal: 1280 },
      height: { ideal: 720 },
      frameRate: { ideal: 30 },
      ...(deviceId ? { deviceId: { exact: deviceId } } : {}),
    },
  };
  try {
    state.stream = await navigator.mediaDevices.getUserMedia(constraints);
  } catch (error) {
    // A remembered camera that was unplugged: fall back to the default one.
    if (deviceId && (error.name === "OverconstrainedError" || error.name === "NotFoundError")) {
      localStorage.removeItem(CAMERA_KEY);
      return startCamera(null);
    }
    throw error;
  }
  video.srcObject = state.stream;
  await video.play();
  await listCameras();
  const { width, height } = state.stream.getVideoTracks()[0].getSettings();
  $("tag-cam").textContent = `cam · ${width}×${height}`;
  $("s-res").textContent = `${width}×${height}`;
}

async function listCameras() {
  const devices = (await navigator.mediaDevices.enumerateDevices()).filter((d) => d.kind === "videoinput");
  const activeId = state.stream?.getVideoTracks()[0]?.getSettings().deviceId;
  const select = $("camera");
  select.replaceChildren(...devices.map((device, index) => {
    const option = document.createElement("option");
    option.value = device.deviceId;
    option.textContent = device.label || `camera ${index + 1}`;
    option.selected = device.deviceId === activeId;
    return option;
  }));
  select.disabled = devices.length < 2;
}

function cameraErrorMessage(error) {
  switch (error?.name) {
    case "NotAllowedError":
      return "Camera access is blocked. Click the camera icon in the address bar, allow it, then press the button again.";
    case "NotFoundError":
      return "No camera found. Plug one in, then press the button again.";
    case "NotReadableError":
      return "The camera is busy in another app (Zoom, FaceTime, Photo Booth…). Close it, then press the button again.";
    default:
      return `Couldn't start the camera (${error?.message ?? error}). Reload the page and try again.`;
  }
}

function showCameraError(error) {
  const message = cameraErrorMessage(error);
  if (!$("app").hidden) {
    showGuideMessage(message, "error");
    return;
  }
  $("intro-error").textContent = message;
  $("intro-error").hidden = false;
}

const view = $("view");
const viewContext = view.getContext("2d");

const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));

async function frameLoop() {
  state.running = true;
  while (state.running) {
    if (video.readyState < 2 || video.videoWidth === 0) { await sleep(100); continue; }
    let meta;
    try {
      meta = await engine.process(video);
    } catch (error) {
      showFrameError(`face models stopped working (${error.message}). reload the page to try again`);
      state.running = false;
      return;
    }
    drawFrame(engine.canvas, meta);
    updateStatus(engine.status());
  }
}

function showFrameError(text) {
  $("frame-wait-text").textContent = text;
  $("frame-wait").classList.add("is-error");
  $("frame-wait").hidden = false;
}

/** Draw the processed (unmirrored) frame as a mirror, like looking into one. */
function drawFrame(source, meta) {
  if (view.width !== source.width || view.height !== source.height) {
    view.width = source.width;
    view.height = source.height;
    $("frame").style.setProperty("--ar", `${source.width} / ${source.height}`);
  }
  viewContext.setTransform(-1, 0, 0, 1, view.width, 0);
  viewContext.drawImage(source, 0, 0);
  viewContext.setTransform(1, 0, 0, 1, 0, 0);
  $("frame-wait").hidden = true;
  state.meta = meta;
  if (meta && state.showLabels) drawOverlays(meta);
  if (meta) updateReadouts(meta);
  if (meta) recordHistory(meta);
  if (meta && state.xray) renderXray(meta);
}

// ---------------------------------------------------------------- x-ray: match meters + timeline
//
// Shows what the recognizer decides, in its own number: each face's similarity to your
// enrollment (1 = identical) against the match line, plus your score over the last 10 s,
// so you can watch it dip when you turn away and the tracker hold the effect in place.

const XRAY_KEY = "blindspot.xray";
const METER_CELLS = 16;
const MAX_METERS = 4;
const HISTORY_MS = 10_000;
const timelineCanvas = $("xray-timeline");
const timelineContext = timelineCanvas.getContext("2d");
const history = [];  // {t, you: score | null, others: best stranger score | null, holding}

function setXray(open) {
  state.xray = open;
  localStorage.setItem(XRAY_KEY, open ? "1" : "0");
  $("xray").hidden = !open;
  $("xray-toggle").setAttribute("aria-pressed", String(open));
}

function recordHistory(meta) {
  const now = performance.now();
  const me = meta.faces.find((face) => face.isMe && face.similarity != null);
  const others = meta.faces.filter((face) => !face.isMe && face.similarity != null);
  history.push({
    t: now,
    you: me ? me.similarity : null,
    others: others.length ? Math.max(...others.map((face) => face.similarity)) : null,
    holding: meta.track?.state === "coasting",
  });
  while (history.length && now - history[0].t > HISTORY_MS) history.shift();
}

/** `[####|####----]` with the match line as `|`; scores below 0 show as empty. */
function meterHtml(score, threshold, tone) {
  const filled = Math.round(Math.min(Math.max(score ?? 0, 0), 1) * METER_CELLS);
  const tick = Math.min(Math.round(threshold * METER_CELLS), METER_CELLS - 1);
  let cells = "";
  for (let i = 0; i < METER_CELLS; i++) {
    if (i === tick) cells += `<span class="tick">|</span>`;
    else cells += i < filled ? `<span class="${tone}">#</span>` : `<span class="rest">-</span>`;
  }
  return `<span class="rest">[</span>${cells}<span class="rest">]</span>`;
}

function renderMeters(meta) {
  const enrolled = (state.status?.enrolledSamples ?? 0) > 0;
  const threshold = state.settings.threshold;
  const rows = [];
  if (!enrolled) {
    meta.faces.slice(0, MAX_METERS).forEach((_, i) => rows.push(
      `<span class="meter-name">face ${i + 1}</span><span class="meter-note">found · enroll to score</span>`));
  } else {
    const faces = [...meta.faces].sort((a, b) => (b.isMe - a.isMe) || ((b.similarity ?? -1) - (a.similarity ?? -1)));
    for (const face of faces.slice(0, MAX_METERS)) {
      const tone = face.isMe ? "you" : "others";
      rows.push(`<span class="meter-name ${tone}">${face.isMe ? "you" : "not you"}</span>`
        + `<span class="meter-bar">${meterHtml(face.similarity, threshold, tone)}</span>`
        + `<span class="meter-value">${fmt(face.similarity)}</span>`);
    }
    if (meta.track?.state === "coasting" && !meta.faces.some((face) => face.isMe)) {
      rows.unshift(`<span class="meter-name you">you</span><span class="meter-note">no match this frame · holding</span>`);
    }
  }
  if (!rows.length) rows.push(`<span class="meter-note">no faces in view</span>`);
  $("xray-meters").innerHTML = rows.map((row) => `<p class="meter" role="listitem">${row}</p>`).join("");
}

function drawTimeline() {
  const px = devicePixelRatio;
  const width = Math.round(timelineCanvas.clientWidth * px);
  const height = Math.round(timelineCanvas.clientHeight * px);
  if (!width || !height) return;
  if (timelineCanvas.width !== width || timelineCanvas.height !== height) {
    timelineCanvas.width = width;
    timelineCanvas.height = height;
  }
  const ctx = timelineContext;
  ctx.clearRect(0, 0, width, height);
  const now = performance.now();
  const pad = 2 * px;
  const xAt = (t) => ((t - (now - HISTORY_MS)) / HISTORY_MS) * width;
  const yAt = (score) => pad + (1 - Math.min(Math.max(score, 0), 1)) * (height - pad * 2);

  // Holding stretches: the recognizer lost you, the tracker keeps the effect in place.
  ctx.fillStyle = "rgba(255, 90, 54, 0.14)";
  for (let i = 0; i < history.length; i++) {
    if (!history[i].holding) continue;
    const next = history[i + 1]?.t ?? now;
    ctx.fillRect(xAt(history[i].t), 0, Math.max(xAt(next) - xAt(history[i].t), px), height);
  }

  // Quarter gridlines as dots, like the page's character-cell field.
  ctx.fillStyle = "rgba(232, 226, 208, 0.18)";
  for (const level of [0, 0.5, 1]) {
    for (let x = 0; x < width; x += 6 * px) ctx.fillRect(x, yAt(level) - px / 2, px, px);
  }

  // The match line.
  const threshold = state.settings.threshold;
  ctx.strokeStyle = COLORS.you;
  ctx.lineWidth = px;
  ctx.setLineDash([4 * px, 3 * px]);
  ctx.beginPath();
  ctx.moveTo(0, yAt(threshold));
  ctx.lineTo(width, yAt(threshold));
  ctx.stroke();
  ctx.setLineDash([]);

  const plot = (key, color, alpha) => {
    ctx.strokeStyle = color;
    ctx.globalAlpha = alpha;
    ctx.lineWidth = 1.5 * px;
    ctx.beginPath();
    let drawing = false;
    for (const point of history) {
      if (point[key] == null) { drawing = false; continue; }
      const x = xAt(point.t);
      const y = yAt(point[key]);
      if (drawing) ctx.lineTo(x, y); else ctx.moveTo(x, y);
      drawing = true;
    }
    ctx.stroke();
    ctx.globalAlpha = 1;
  };
  plot("others", COLORS.others, 0.8);
  plot("you", COLORS.you, 1);

  ctx.font = `${10 * px}px ui-monospace, "SF Mono", Menlo, monospace`;
  ctx.fillStyle = COLORS.you;
  ctx.textBaseline = "bottom";
  ctx.fillText(`match ${threshold.toFixed(2)}`, 3 * px, yAt(threshold) - 2 * px);
}

function renderXray(meta) {
  renderMeters(meta);
  drawTimeline();
}

// ---------------------------------------------------------------- overlays

function drawOverlays(meta) {
  const ctx = viewContext;
  const W = view.width;
  const H = view.height;
  const scale = W / Math.max(view.clientWidth, 1); // canvas px per CSS px
  const enrolled = (state.status?.enrolledSamples ?? 0) > 0;

  for (const face of meta.faces) {
    if (meta.enrollBox) continue; // during enrollment only the enrollment box is drawn
    const color = face.isMe ? COLORS.you : COLORS.others;
    const label = !enrolled ? "face"
      : face.isMe ? `you · hidden · ${fmt(face.similarity)}`
      : `not you · ${fmt(face.similarity)}`;
    drawBrackets(ctx, toPixels(face.box, W, H), color, scale);
    drawLabel(ctx, toPixels(face.box, W, H), label, color, scale);
  }

  // Coasting: no detection this frame, so the blur holds your last known position.
  if (meta.track?.state === "coasting" && meta.track.box) {
    const box = toPixels(meta.track.box, W, H);
    ctx.save();
    ctx.setLineDash([6 * scale, 6 * scale]);
    ctx.globalAlpha = 0.6;
    ctx.strokeStyle = COLORS.you;
    ctx.lineWidth = 1.5 * scale;
    ctx.strokeRect(box.x, box.y, box.w, box.h);
    ctx.restore();
    drawLabel(ctx, box, "you · holding last position", COLORS.you, scale);
  }

  if (meta.enrollBox) {
    const box = toPixels(meta.enrollBox, W, H);
    const progress = state.status?.progress ?? 0;
    drawBrackets(ctx, box, COLORS.you, scale);
    drawLabel(ctx, box, `scanning ${bar(progress, 10)}`, COLORS.you, scale);
  }
}

const fmt = (value) => (value == null ? "--" : value.toFixed(2));
const toPixels = ([x, y, w, h], W, H) => ({ x: x * W, y: y * H, w: w * W, h: h * H });
const bar = (fraction, cells) => {
  const filled = Math.round(Math.min(Math.max(fraction, 0), 1) * cells);
  return `[${"#".repeat(filled)}${"-".repeat(cells - filled)}]`;
};

function drawBrackets(ctx, { x, y, w, h }, color, scale) {
  const arm = Math.min(w, h) * 0.22;
  ctx.save();
  ctx.strokeStyle = color;
  ctx.lineWidth = 2 * scale;
  ctx.beginPath();
  for (const [cx, cy, dx, dy] of [[x, y, 1, 1], [x + w, y, -1, 1], [x, y + h, 1, -1], [x + w, y + h, -1, -1]]) {
    ctx.moveTo(cx + dx * arm, cy);
    ctx.lineTo(cx, cy);
    ctx.lineTo(cx, cy + dy * arm);
  }
  ctx.stroke();
  ctx.restore();
}

function drawLabel(ctx, { x, y }, text, color, scale) {
  const size = Math.round(13 * scale);
  ctx.save();
  ctx.font = `600 ${size}px ui-monospace, "SF Mono", Menlo, monospace`;
  const padX = 6 * scale;
  const height = size + 8 * scale;
  const width = ctx.measureText(text).width + padX * 2;
  const top = Math.max(y - height - 4 * scale, 0);
  const left = Math.max(Math.min(x, ctx.canvas.width - width), 0); // keep the chip on screen
  ctx.fillStyle = COLORS.ground;
  ctx.fillRect(left, top, width, height);
  ctx.fillStyle = color;
  ctx.textBaseline = "middle";
  ctx.fillText(text, left + padX, top + height / 2 + scale);
  ctx.restore();
}

// ---------------------------------------------------------------- readouts & status

function updateReadouts(meta) {
  const now = performance.now();
  if (state.lastFrameAt) {
    const instant = 1000 / (now - state.lastFrameAt);
    state.fps = state.fps ? state.fps * 0.9 + instant * 0.1 : instant;
  }
  state.lastFrameAt = now;
  $("s-fps").textContent = `${state.fps.toFixed(0)} fps`;
  $("s-ms").textContent = `${meta.processingMs.toFixed(0)} ms`;
  const count = meta.faces.length;
  $("s-faces").textContent = `${count} ${count === 1 ? "face" : "faces"}`;

  const enrolled = (state.status?.enrolledSamples ?? 0) > 0;
  const you = $("s-you");
  const trackState = meta.track?.state;
  you.textContent = !enrolled ? "you: not enrolled"
    : trackState === "tracking" ? "you: hidden"
    : trackState === "coasting" ? "you: hidden (holding)"
    : "you: not in view";
  you.className = enrolled && trackState !== "lost" ? "s-hidden" : "";

  if (state.guideOpen) {
    const faces = $("g-faces");
    faces.textContent = count === 1 ? "1  ok" : `${count}  need exactly 1`;
    faces.className = count === 1 ? "ok" : "bad";
    $("enroll").disabled = count !== 1 || state.status?.enrolling;
  }
}

let lastRevision = null;
let lastMessage = "";

function updateStatus(status) {
  const previous = state.status;
  state.status = status;
  const enrolled = status.enrolledSamples > 0;

  // First contact: no enrollment yet → open the guide straight away.
  if (!previous && !enrolled) openGuide(false);

  $("add-angle").disabled = !enrolled;
  $("forget").disabled = !enrolled;
  $("reenroll").textContent = enrolled ? "[ re-enroll ]" : "[ enroll ]";

  if (state.guideOpen) {
    $("g-progress-line").hidden = !status.enrolling;
    $("g-progress").textContent = `${bar(status.progress, 10)} ${Math.round(status.progress * 10)}/10`;
    $("g-hint").textContent = status.enrolling
      ? "hold still, then turn your head slowly left and right"
      : "sit alone in frame, then press enroll";
    $("enroll").setAttribute("aria-busy", String(status.enrolling));
  }

  const isNewMessage = status.message && status.message !== lastMessage;
  lastMessage = status.message;
  const revisionChanged = lastRevision !== null && status.revision !== lastRevision;
  lastRevision = status.revision;

  if (revisionChanged && enrolled) {
    showGuideMessage("enrolled. your face is hidden now.", "good", true);
    setTimeout(closeGuide, 2600);
  } else if (revisionChanged && !enrolled) {
    openGuide(false);
    showGuideMessage("forgotten. your enrollment was deleted from this browser.", "good");
  } else if (isNewMessage && status.messageIsError) {
    showGuideMessage(status.message, "error");
  }
}

function showGuideMessage(text, tone, decode = false) {
  if (!state.guideOpen) openGuide(state.guideAdds);
  const el = $("g-msg");
  el.className = `guide-line guide-msg ${tone === "error" ? "is-error" : tone === "good" ? "is-good" : ""}`;
  if (decode) decodeText(el, text); else el.textContent = text;
}

function openGuide(adds) {
  state.guideOpen = true;
  state.guideAdds = adds;
  $("guide").hidden = false;
  $("g-msg").textContent = "";
  $("enroll").textContent = adds ? "[ add this angle ]" : "[ that's me: enroll ]";
  $("guide-close").hidden = (state.status?.enrolledSamples ?? 0) === 0;
}

function closeGuide() {
  state.guideOpen = false;
  $("guide").hidden = true;
}

// ---------------------------------------------------------------- boot

// The boot log: while the camera starts and the face models download, the button gives way
// to typed lines (camera, each file, starting up) and a bar of character cells whose
// leading edge scrambles like the wordmark. The bar eases toward the real progress, so
// a cached revisit sweeps through in a moment instead of jumping.

const FILE_LABELS = { wasmBinary: "runtime", detectorModel: "face detector", recognizerModel: "face recognizer" };
const DOWNLOAD_SHARE = 0.85;  // of the bar; starting the models up fills the rest
const boot = {
  lines: new Map(),           // key → { line, value } elements
  camera: "waiting",          // "waiting" | "ok" | "blocked"
  progress: null,             // last engine progress event
  ready: false,               // models loaded
  failed: false,
  shown: 0,                   // what the bar shows (0–1), easing toward target()
  cells: 40,
  animating: false,
  lastTick: 0,
  edgeAt: 0,
  edge: "▒",
};

const megabytes = (bytes) => (bytes / 1e6).toFixed(1);

function bootLine(key, label) {
  const line = document.createElement("p");
  line.className = "guide-line";
  const prompt = Object.assign(document.createElement("span"), { className: "prompt", textContent: ">" });
  const name = Object.assign(document.createElement("span"), { textContent: label });
  const dots = Object.assign(document.createElement("span"), { className: "dots" });
  const value = Object.assign(document.createElement("span"), { className: "val" });
  line.append(prompt, name, dots, value);
  $("boot-lines").append(line);
  boot.lines.set(key, { line, name, value });
}

function setLine(key, text, tone = "") {
  const entry = boot.lines.get(key);
  if (!entry) return;
  entry.value.textContent = text;
  entry.value.className = `val${tone ? ` ${tone}` : ""}`;
  entry.line.classList.toggle("is-pending", tone === "pending");
}

function showBoot() {
  if (!boot.lines.size) {
    bootLine("camera", "camera");
    for (const [key, label] of Object.entries(FILE_LABELS)) bootLine(key, label);
    bootLine("start", "starting up");
  }
  $("boot").hidden = false;
  boot.cells = bootCellCount();
  renderBoot();
  if (!boot.animating) {
    boot.animating = true;
    boot.lastTick = performance.now();
    requestAnimationFrame(tickBoot);
  }
}

/** As many cells as fit beside the percentage on this screen. */
function bootCellCount() {
  const probe = Object.assign(document.createElement("span"), { textContent: "█".repeat(20) });
  probe.style.cssText = "position:absolute;visibility:hidden;white-space:pre";
  $("boot-bar").append(probe);
  const cellWidth = probe.getBoundingClientRect().width / 20;
  probe.remove();
  const room = $("boot").getBoundingClientRect().width - cellWidth * 6;  // "100%" + gap
  return Math.max(12, Math.min(48, Math.floor(room / cellWidth)));
}

function target() {
  if (boot.ready) return 1;
  const event = boot.progress;
  if (!event) return 0;
  if (event.phase === "starting") return DOWNLOAD_SHARE + 0.05;
  const loaded = event.files.reduce((sum, f) => sum + f.loaded, 0);
  const total = event.files.reduce((sum, f) => sum + f.total, 0);
  return total ? Math.min(loaded / total, 1) * DOWNLOAD_SHARE : 0;
}

function renderBoot() {
  const event = boot.progress;
  const where = event ? (event.backend === "webgpu" ? "your gpu" : "your cpu") : null;
  const runsOn = document.createElement("span");
  runsOn.className = "runs-on";  // kept on one line when the title wraps
  if (where) runsOn.append("runs on ", Object.assign(document.createElement("span"), { className: "where", textContent: where }));
  $("boot-title").replaceChildren("loading face models", ...(where ? [" · ", runsOn] : []));

  const camera = { waiting: ["waiting for permission", "pending"], ok: ["ok", "ok"], blocked: ["blocked", "bad"] };
  setLine("camera", ...camera[boot.camera]);

  for (const key of Object.keys(FILE_LABELS)) {
    const file = event?.files.find((f) => f.key === key);
    if (!file) setLine(key, "--", "pending");
    else if (event.phase === "starting" || (file.total && file.loaded >= file.total)) setLine(key, `${megabytes(file.total)} MB ok`, "ok");
    else setLine(key, `${megabytes(file.loaded)}/${megabytes(file.total)} MB`);
  }

  if (boot.failed) setLine("start", "failed", "bad");
  else if (boot.ready) setLine("start", "ok", "ok");
  else if (event?.phase === "starting") setLine("start", event.backend === "webgpu" ? "compiling gpu shaders" : "loading");
  else setLine("start", "--", "pending");
}

function drawBootBar() {
  const filled = Math.min(boot.cells, Math.floor(boot.shown * boot.cells + 1e-6));
  const done = filled >= boot.cells;
  const bar = $("boot-bar");
  bar.querySelector(".boot-fill").textContent = "█".repeat(filled);
  bar.querySelector(".boot-edge").textContent = done ? "" : boot.edge;
  bar.querySelector(".boot-rest").textContent = "░".repeat(Math.max(0, boot.cells - filled - 1));
  const percent = Math.round(boot.shown * 100);
  bar.querySelector(".boot-pct").textContent = `${percent}%`;
  bar.setAttribute("aria-valuenow", String(percent));
  $("boot").classList.toggle("is-done", done && boot.ready);
}

function tickBoot(now) {
  const dt = now - boot.lastTick;
  boot.lastTick = now;
  const goal = target();
  // Exponential ease toward the real progress: smooth, never ahead of it.
  boot.shown = reducedMotion ? goal : boot.shown + (goal - boot.shown) * (1 - Math.exp(-dt / 140));
  if (goal - boot.shown < 0.002) boot.shown = goal;
  if (!reducedMotion && now - boot.edgeAt > 70) {
    boot.edge = SCRAMBLE[(Math.random() * SCRAMBLE.length) | 0];
    boot.edgeAt = now;
  }
  drawBootBar();
  if ($("boot").hidden) { boot.animating = false; return; }
  requestAnimationFrame(tickBoot);
}

/** Resolves once the bar has visibly reached 100%. */
async function bootFilled() {
  const started = performance.now();
  while (boot.shown < 1 && performance.now() - started < 1500) await sleep(30);
}

function setStartButton(label) {
  const button = $("start");
  button.hidden = false;
  button.disabled = false;
  button.removeAttribute("aria-busy");
  button.textContent = label;
}

async function begin() {
  $("start").hidden = true;
  $("intro-error").hidden = true;
  boot.camera = "waiting";
  showBoot();
  loadModels().catch(() => {});  // download while the camera prompt is open
  try {
    await startCamera(localStorage.getItem(CAMERA_KEY));
  } catch (error) {
    boot.camera = "blocked";
    renderBoot();
    showCameraError(error);
    setStartButton("[ try again ]");  // the download keeps going meanwhile
    return;
  }
  boot.camera = "ok";
  renderBoot();
  try {
    await models;
  } catch (error) {
    $("intro-error").textContent = `Couldn't load the face models (${error.message}). Check your connection, then reload the page.`;
    $("intro-error").hidden = false;
    setStartButton("[ reload ]");
    $("start").removeEventListener("click", begin);
    $("start").addEventListener("click", () => location.reload());
    return;
  }
  await bootFilled();
  await sleep(reducedMotion ? 0 : 380);  // let "100%" land before the page changes

  const intro = $("intro");
  intro.classList.add("is-leaving");
  await sleep(reducedMotion ? 0 : 450);
  intro.hidden = true;
  $("app").hidden = false;
  renderLetterGrid(letterGrid("BLINDSPOT"), () => true, $("mark"));
  engine.settings = { ...state.settings };
  $("frame-wait-text").textContent = "waiting for first frame";
  $("s-backend").textContent = engine.backend === "webgpu" ? "gpu" : "cpu";
  updateStatus(engine.status());
  frameLoop();
}

let models = null;

/** Download the runtime + models once; progress drives the boot log. */
function loadModels() {
  if (!models) {
    models = engine.load((event) => {
      boot.progress = event;
      renderBoot();
    });
    // The models finish on their own schedule, whatever the camera is doing.
    models.then(
      () => { boot.ready = true; renderBoot(); },
      () => { boot.failed = true; renderBoot(); },
    );
  }
  return models;
}

// The camera button waits for the wordmark to finish decoding, then fades up.
const WORDMARK_DECODE_MS = 3000;
decodeLetters($("wordmark"), "BLINDSPOT", WORDMARK_DECODE_MS).then(() => {
  const start = $("start");
  start.classList.remove("is-waiting");
  start.classList.add("is-revealed");
});
if (!EFFECTS.some((e) => e.method === state.settings.method)) state.settings.method = "ascii";
buildGallery();
renderControls();
bindControls();
setXray(localStorage.getItem(XRAY_KEY) === "1");
$("start").addEventListener("click", begin);
