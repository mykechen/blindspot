// Blindspot client.
//
// The browser owns the camera (so we get the real 1280×720, not a downscaled stream),
// sends each frame to the local Python server as a JPEG over a WebSocket, and draws the
// anonymized frame that comes back. One frame is in flight at a time: we send the next
// only after the previous reply arrives, so latency never builds up.

const $ = (id) => document.getElementById(id);
const reducedMotion = matchMedia("(prefers-reduced-motion: reduce)").matches;

const SETTINGS_KEY = "blindspot.settings";
const CAMERA_KEY = "blindspot.camera";
const MAX_PRIVATE_CELLS = 14;
const MIN_CELLS = 6;
const MAX_CELLS = 30;
const JPEG_QUALITY = 0.85;
const RECONNECT_MS = 2000;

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
  socket: null,
  running: false,
  pendingMeta: null,
  frameWaiter: null,
  status: null,         // last status from the server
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

/** Signature motion: the lettering decodes out of random glyphs, left to right. */
function decodeLetters(el, word, durationMs = 1100) {
  const rows = letterGrid(word);
  const width = rows[0].length;
  const delay = rows.map((row) => row.map((_, c) => (c / width) * 0.7 + Math.random() * 0.3));
  if (reducedMotion) { renderLetterGrid(rows, () => true, el); return; }
  const start = performance.now();
  const tick = (now) => {
    const t = Math.min((now - start) / durationMs, 1);
    const eased = 1 - Math.pow(1 - t, 3);
    renderLetterGrid(rows, (r, c) => delay[r][c] <= eased, el);
    if (t < 1) requestAnimationFrame(tick);
  };
  requestAnimationFrame(tick);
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

function sendControl(message) {
  if (state.socket?.readyState === WebSocket.OPEN) state.socket.send(JSON.stringify(message));
}

function pushSettings() {
  saveSettings();
  sendControl({ type: "settings", ...state.settings });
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
    sendControl({ type: "enroll", add: state.guideAdds });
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
    sendControl({ type: "forget" });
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
const captureCanvas = document.createElement("canvas");
const captureContext = captureCanvas.getContext("2d");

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

// ---------------------------------------------------------------- server connection

function connect() {
  const socket = new WebSocket(`ws://${location.host}/ws`);
  socket.binaryType = "blob";
  state.socket = socket;

  socket.addEventListener("open", () => {
    setConnection(true);
    sendControl({ type: "settings", ...state.settings });
  });
  socket.addEventListener("message", (event) => {
    if (typeof event.data !== "string") {
      state.frameWaiter?.({ meta: state.pendingMeta, blob: event.data });
      state.frameWaiter = null;
      return;
    }
    const message = JSON.parse(event.data);
    if (message.type === "frame") {
      state.pendingMeta = message;
      updateStatus(message.status);
    } else if (message.type === "status") {
      updateStatus(message);
    } else if (message.type === "error") {
      console.warn("server:", message.message);
      // A refused frame still ends that round trip.
      state.frameWaiter?.(null);
      state.frameWaiter = null;
    }
  });
  socket.addEventListener("close", () => {
    setConnection(false);
    state.frameWaiter?.(null);
    state.frameWaiter = null;
    setTimeout(connect, RECONNECT_MS);
  });
}

function setConnection(online) {
  const el = $("s-conn");
  el.textContent = online ? "● live" : "○ offline";
  el.className = online ? "s-live" : "s-off";
  // Offline, the last frame would sit there frozen and look live: cover it and say why.
  const wait = $("frame-wait");
  if (!online) {
    $("frame-wait-text").textContent = "server offline · start it with: python server.py · retrying";
    wait.classList.add("is-error");
    wait.hidden = false;
  } else if (wait.classList.contains("is-error")) {
    $("frame-wait-text").textContent = "reconnected, waiting for a frame";
    wait.classList.remove("is-error");
  }
}

// ---------------------------------------------------------------- frame loop

const view = $("view");
const viewContext = view.getContext("2d");

function encodeFrame() {
  const width = video.videoWidth;
  const height = video.videoHeight;
  if (captureCanvas.width !== width || captureCanvas.height !== height) {
    captureCanvas.width = width;
    captureCanvas.height = height;
  }
  captureContext.drawImage(video, 0, 0, width, height);
  return new Promise((resolve) => captureCanvas.toBlob(resolve, "image/jpeg", JPEG_QUALITY));
}

function roundTrip(blob) {
  return new Promise((resolve) => {
    state.frameWaiter = resolve;
    state.socket.send(blob);
  });
}

const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));

async function frameLoop() {
  state.running = true;
  while (state.running) {
    const ready = state.socket?.readyState === WebSocket.OPEN && video.readyState >= 2 && video.videoWidth > 0;
    if (!ready) { await sleep(100); continue; }
    const jpeg = await encodeFrame();
    if (!jpeg) continue;
    const reply = await roundTrip(jpeg);
    if (!reply) { await sleep(50); continue; }
    const bitmap = await createImageBitmap(reply.blob);
    drawFrame(bitmap, reply.meta);
    bitmap.close();
  }
}

function drawFrame(bitmap, meta) {
  if (view.width !== bitmap.width || view.height !== bitmap.height) {
    view.width = bitmap.width;
    view.height = bitmap.height;
    $("frame").style.setProperty("--ar", `${bitmap.width} / ${bitmap.height}`);
  }
  viewContext.drawImage(bitmap, 0, 0);
  $("frame-wait").hidden = true;
  state.meta = meta;
  if (meta && state.showLabels) drawOverlays(meta);
  if (meta) updateReadouts(meta);
  if (meta && state.xray) drawFaceSpace(meta.space);
}

// ---------------------------------------------------------------- x-ray: face space map
//
// The server places every face on a radar centred on you. Distance from the centre is
// exactly 1 − match score, so the threshold is a ring; the angle is only a projection
// that spreads dots apart (see facecore/face_space.py).

const XRAY_KEY = "blindspot.xray";
const MAP_MAX_RADIUS = 1.2;   // must match face_space.MAX_RADIUS
const TRAIL_MS = 1500;
const mapCanvas = $("xray-map");
const mapContext = mapCanvas.getContext("2d");
const trail = [];             // {x, y, isMe, t}

function setXray(open) {
  state.xray = open;
  localStorage.setItem(XRAY_KEY, open ? "1" : "0");
  $("xray").hidden = !open;
  $("xray-toggle").setAttribute("aria-pressed", String(open));
  trail.length = 0;
}

function drawFaceSpace(space) {
  const size = Math.round(mapCanvas.clientWidth * devicePixelRatio);
  if (!size) return;
  if (mapCanvas.width !== size) { mapCanvas.width = size; mapCanvas.height = size; }
  $("xray-empty").hidden = Boolean(space);
  const ctx = mapContext;
  ctx.clearRect(0, 0, size, size);
  if (!space) return;

  const px = devicePixelRatio;
  const center = size / 2;
  const scale = (size / 2 - 10 * px) / MAP_MAX_RADIUS;
  const at = ([x, y]) => [center + x * scale, center + y * scale];

  // Distance rings drawn as dotted circles, like the page's character-cell field.
  ctx.fillStyle = "rgba(232, 226, 208, 0.22)";
  for (const r of [0.25, 0.5, 0.75, 1.0]) {
    const steps = Math.round(28 * r) + 8;
    for (let i = 0; i < steps; i++) {
      const a = (i / steps) * Math.PI * 2;
      ctx.fillRect(center + Math.cos(a) * r * scale - px / 2, center + Math.sin(a) * r * scale - px / 2, px, px);
    }
  }

  // The match line: inside this ring the app decides "that's you".
  const matchRadius = (1 - space.threshold) * scale;
  ctx.strokeStyle = COLORS.you;
  ctx.lineWidth = 1.5 * px;
  ctx.beginPath();
  ctx.arc(center, center, matchRadius, 0, Math.PI * 2);
  ctx.stroke();
  ctx.font = `${10 * px}px ui-monospace, "SF Mono", Menlo, monospace`;
  ctx.fillStyle = COLORS.you;
  ctx.fillText(`match line ${space.threshold.toFixed(2)}`, center + 4 * px, center - matchRadius - 4 * px);

  // Your enrollment samples.
  ctx.fillStyle = COLORS.ink;
  for (const ref of space.refs) {
    const [x, y] = at(ref);
    ctx.fillRect(x - 1.5 * px, y - 1.5 * px, 3 * px, 3 * px);
  }

  // Live faces, with a short fading trail so movement reads as motion.
  const now = performance.now();
  for (const face of space.faces) trail.push({ xy: face.xy, isMe: face.isMe, t: now });
  while (trail.length && now - trail[0].t > TRAIL_MS) trail.shift();
  for (const point of trail) {
    const age = (now - point.t) / TRAIL_MS;
    const [x, y] = at(point.xy);
    ctx.globalAlpha = 0.35 * (1 - age);
    ctx.fillStyle = point.isMe ? COLORS.you : COLORS.others;
    ctx.fillRect(x - 2 * px, y - 2 * px, 4 * px, 4 * px);
  }
  ctx.globalAlpha = 1;
  for (const face of space.faces) {
    const [x, y] = at(face.xy);
    const color = face.isMe ? COLORS.you : COLORS.others;
    ctx.fillStyle = color;
    ctx.fillRect(x - 4 * px, y - 4 * px, 8 * px, 8 * px);
    const label = `${face.isMe ? "you" : "not you"} ${face.similarity.toFixed(2)}`;
    // Right of the dot normally; left of it near the right edge so it isn't cut off.
    const width = ctx.measureText(label).width;
    const labelX = x + 7 * px + width > size ? x - 7 * px - width : x + 7 * px;
    ctx.fillText(label, labelX, y + 4 * px);
  }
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
    showGuideMessage("forgotten. your enrollment was deleted from this computer.", "good");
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

async function begin() {
  const button = $("start");
  button.disabled = true;
  button.setAttribute("aria-busy", "true");
  button.textContent = "[ waiting for camera permission… ]";
  $("intro-error").hidden = true;
  try {
    await startCamera(localStorage.getItem(CAMERA_KEY));
  } catch (error) {
    showCameraError(error);
    button.disabled = false;
    button.removeAttribute("aria-busy");
    button.textContent = "[ try again ]";
    return;
  }
  const intro = $("intro");
  intro.classList.add("is-leaving");
  await sleep(reducedMotion ? 0 : 450);
  intro.hidden = true;
  $("app").hidden = false;
  renderLetterGrid(letterGrid("BLINDSPOT"), () => true, $("mark"));
  connect();
  frameLoop();
}

decodeLetters($("wordmark"), "BLINDSPOT");
if (!EFFECTS.some((e) => e.method === state.settings.method)) state.settings.method = "ascii";
buildGallery();
renderControls();
bindControls();
setXray(localStorage.getItem(XRAY_KEY) === "1");
$("start").addEventListener("click", begin);
