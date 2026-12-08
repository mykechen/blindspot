// Keep the effect locked onto YOUR face from frame to frame (port of facecore/tracker.py).
//
// Recognition is noisy: your score wobbles, drops when you turn, and the detector misses
// the odd frame. So once a face is confirmed as you we follow it by position, coast on
// your last spot for a short while if the detector loses you, and smooth the box with an
// alpha that rises with speed (steady when still, no lag when moving).

const STILL_SPEED = 0.02;         // face-widths per frame: at or below → strongest smoothing
const MOVING_SPEED = 0.12;        // at or above → no position smoothing
const MIN_POSITION_ALPHA = 0.15;
const SIZE_ALPHA = 0.2;
const MAX_JUMP = 1.5;             // a detection within 1.5 face-widths is "the same face"
const MAX_MISSED_FRAMES = 25;
const COAST_GROWTH_PER_FRAME = 0.01;
const MAX_COAST_GROWTH = 0.2;

export class FaceTracker {
  constructor() { this.reset(); }

  reset() {
    this.center = null;  // [cx, cy]
    this.size = null;    // [w, h]
    this.missed = 0;
  }

  /** candidates: [{face, similarity, isMe}] → {box, state, tracked} */
  update(candidates) {
    if (!this.center) return this.acquire(candidates);

    const nearest = this.nearest(candidates);
    const confirmedElsewhere = candidates.filter((c) => c.isMe && c !== nearest);
    // You're confirmed somewhere else and the face we follow isn't: you moved fast, or
    // the face we were following was never you.
    if (confirmedElsewhere.length && (!nearest || !nearest.isMe)) return this.acquire(confirmedElsewhere);

    if (!nearest) {
      this.missed += 1;
      if (this.missed > MAX_MISSED_FRAMES) {
        this.reset();
        return { box: null, state: "lost", tracked: null };
      }
      const grow = Math.min(COAST_GROWTH_PER_FRAME * this.missed, MAX_COAST_GROWTH);
      return { box: this.currentBox(grow), state: "coasting", tracked: null };
    }

    this.missed = 0;
    this.smoothTowards(nearest.face.box);
    return { box: this.currentBox(), state: "tracking", tracked: nearest.face };
  }

  acquire(candidates) {
    const matches = candidates.filter((c) => c.isMe);
    if (!matches.length) {
      this.reset();
      return { box: null, state: "lost", tracked: null };
    }
    const best = matches.reduce((a, b) => ((b.similarity ?? 0) > (a.similarity ?? 0) ? b : a));
    const [x, y, w, h] = best.face.box;
    this.center = [x + w / 2, y + h / 2];
    this.size = [w, h];
    this.missed = 0;
    return { box: this.currentBox(), state: "tracking", tracked: best.face };
  }

  nearest(candidates) {
    if (!candidates.length) return null;
    const distance = (c) => {
      const [x, y, w, h] = c.face.box;
      return Math.hypot(x + w / 2 - this.center[0], y + h / 2 - this.center[1]);
    };
    const nearest = candidates.reduce((a, b) => (distance(b) < distance(a) ? b : a));
    return distance(nearest) <= MAX_JUMP * this.size[0] ? nearest : null;
  }

  smoothTowards([x, y, w, h]) {
    const center = [x + w / 2, y + h / 2];
    const speed = Math.hypot(center[0] - this.center[0], center[1] - this.center[1]) / this.size[0];
    const progress = Math.min(Math.max((speed - STILL_SPEED) / (MOVING_SPEED - STILL_SPEED), 0), 1);
    const alpha = MIN_POSITION_ALPHA + (1 - MIN_POSITION_ALPHA) * progress;
    this.center = this.center.map((v, i) => alpha * center[i] + (1 - alpha) * v);
    // Never let the box shrink faster than the face: under-covering leaks, over-covering doesn't.
    const grew = w > this.size[0] * 1.25 || h > this.size[1] * 1.25;
    const sizeAlpha = grew ? 1 : SIZE_ALPHA;
    this.size = [sizeAlpha * w + (1 - sizeAlpha) * this.size[0], sizeAlpha * h + (1 - sizeAlpha) * this.size[1]];
  }

  currentBox(grow = 0) {
    const w = this.size[0] * (1 + grow);
    const h = this.size[1] * (1 + grow);
    return [Math.round(this.center[0] - w / 2), Math.round(this.center[1] - h / 2), Math.round(w), Math.round(h)];
  }
}
