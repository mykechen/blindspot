"""Keep the blur locked onto YOUR face from frame to frame.

Key concept — tracking by detection
-----------------------------------
We already run the detector on every frame, so "tracking" here just means deciding
which of this frame's detections is the same face as last frame's. We pick the
detection nearest to where your face was (association). No separate tracker model.

Why do we need that if recognition runs every frame? Recognition is noisy:
  * Your score wobbles frame to frame and drops below threshold when you turn, tilt
    your head down or the light changes. Without tracking the blur would flicker.
  * The detector sometimes misses a frame entirely (motion blur, a hand over your
    face, a sharp turn). Without tracking your face would flash unblurred.

The tricks:
  1. Identity persistence: once a face is confirmed as you, we keep following it by
     position however low its score goes (side profiles score near 0). We only switch
     if a *different* face is confirmed as you, i.e. the evidence says you're elsewhere.
  2. Coasting: if the detector loses you, keep blurring your last spot (growing
     slightly, since you may be moving unseen) for a short while.
  3. Re-acquire immediately: if you're confirmed somewhere that isn't next to the
     tracked spot (a fast move), jump there right away instead of coasting on a stale spot.
  4. Adaptive smoothing (a simplified "One Euro filter"). An exponential moving average
         smoothed = alpha * new + (1 - alpha) * previous
     trades jitter for lag: small alpha = steady but laggy, large = responsive but
     jittery. So we pick alpha from how fast the face is moving: nearly still → small
     alpha (kills the 1-3 px detector wobble), moving → alpha near 1 (no lag).
     Size is smoothed separately and more heavily: real faces rarely change size
     quickly, but detector box sizes wobble a lot.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

import numpy as np

from facecore.detector import Face

Box = tuple[int, int, int, int]
TrackState = Literal["tracking", "coasting", "lost"]


@dataclass(frozen=True)
class Candidate:
    """A face in this frame plus its recognition result."""

    face: Face
    similarity: float | None
    is_me: bool
    embedding: np.ndarray | None = field(default=None, compare=False, repr=False)  # for the face-space map


@dataclass(frozen=True)
class TrackResult:
    box: Box | None          # where to blur this frame (None = nothing to blur)
    state: TrackState
    tracked: Face | None     # the detection we associated with you, if any


class MyFaceTracker:
    def __init__(
        self,
        still_speed: float = 0.02,
        moving_speed: float = 0.12,
        min_position_alpha: float = 0.15,
        size_alpha: float = 0.2,
        max_jump: float = 1.5,
        max_missed_frames: int = 25,
        coast_growth_per_frame: float = 0.01,
        max_coast_growth: float = 0.2,
    ) -> None:
        """
        Speeds are in face-widths per frame, so behaviour is the same near or far.
        still_speed: at or below this, treat movement as detector noise → strongest smoothing.
        moving_speed: at or above this, the face is really moving → no position smoothing.
        min_position_alpha: EMA weight of the new position when still (lower = steadier).
        size_alpha: EMA weight of the new box size (size changes are mostly noise).
        max_jump: a detection counts as "the same face" if its center moved less than
            this many face-widths since last frame.
        max_missed_frames: how long to coast after the detector loses you (~0.8 s at 30 fps).
        coast_growth_per_frame: while coasting, grow the box by this fraction per frame...
        max_coast_growth: ...up to at most this fraction bigger.
        """
        if not 0 < min_position_alpha <= 1 or not 0 < size_alpha <= 1:
            raise ValueError("alphas must be in (0, 1].")
        if not 0 <= still_speed < moving_speed:
            raise ValueError("still_speed must be below moving_speed.")
        self.still_speed = still_speed
        self.moving_speed = moving_speed
        self.min_position_alpha = min_position_alpha
        self.size_alpha = size_alpha
        self.max_jump = max_jump
        self.max_missed_frames = max_missed_frames
        self.coast_growth_per_frame = coast_growth_per_frame
        self.max_coast_growth = max_coast_growth
        self.reset()

    def reset(self) -> None:
        self._center: np.ndarray | None = None  # float cx, cy
        self._size: np.ndarray | None = None    # float w, h
        self._missed = 0

    def update(self, candidates: list[Candidate]) -> TrackResult:
        if self._center is None:
            return self._acquire(candidates)

        nearest = self._nearest(candidates)
        confirmed_elsewhere = [c for c in candidates if c.is_me and c is not nearest]

        # You're confirmed somewhere else and the face we're following isn't confirmed:
        # the evidence says you moved (fast move) or the tracked face was never you.
        if confirmed_elsewhere and (nearest is None or not nearest.is_me):
            return self._acquire(confirmed_elsewhere)

        if nearest is None:
            self._missed += 1
            if self._missed > self.max_missed_frames:
                self.reset()
                return TrackResult(None, "lost", None)
            return TrackResult(self._coasting_box(), "coasting", None)

        self._missed = 0
        self._smooth_towards(nearest.face.box)
        return TrackResult(self._current_box(), "tracking", nearest.face)

    def _acquire(self, candidates: list[Candidate]) -> TrackResult:
        matches = [c for c in candidates if c.is_me]
        if not matches:
            self.reset()
            return TrackResult(None, "lost", None)
        best = max(matches, key=lambda c: c.similarity or 0.0)
        x, y, w, h = best.face.box
        self._center = np.array([x + w / 2, y + h / 2], dtype=np.float64)  # no smoothing on first sight
        self._size = np.array([w, h], dtype=np.float64)
        self._missed = 0
        return TrackResult(self._current_box(), "tracking", best.face)

    def _nearest(self, candidates: list[Candidate]) -> Candidate | None:
        """Closest detection to the tracked face, if within max_jump face-widths."""
        if not candidates:
            return None

        def distance(c: Candidate) -> float:
            x, y, w, h = c.face.box
            return float(np.hypot(x + w / 2 - self._center[0], y + h / 2 - self._center[1]))

        nearest = min(candidates, key=distance)
        return nearest if distance(nearest) <= self.max_jump * self._size[0] else None

    def _smooth_towards(self, box: Box) -> None:
        x, y, w, h = box
        new_center = np.array([x + w / 2, y + h / 2], dtype=np.float64)
        new_size = np.array([w, h], dtype=np.float64)

        speed = float(np.linalg.norm(new_center - self._center)) / self._size[0]
        # Map speed linearly from [still_speed, moving_speed] to [min_alpha, 1].
        progress = np.clip((speed - self.still_speed) / (self.moving_speed - self.still_speed), 0.0, 1.0)
        position_alpha = self.min_position_alpha + (1 - self.min_position_alpha) * progress

        self._center = position_alpha * new_center + (1 - position_alpha) * self._center
        # Never let the box shrink faster than the face: under-covering leaks, over-covering doesn't.
        size_alpha = 1.0 if np.any(new_size > self._size * 1.25) else self.size_alpha
        self._size = size_alpha * new_size + (1 - size_alpha) * self._size

    def _current_box(self, grow: float = 0.0) -> Box:
        w, h = self._size * (1 + grow)
        x, y = self._center[0] - w / 2, self._center[1] - h / 2
        return int(round(x)), int(round(y)), int(round(w)), int(round(h))

    def _coasting_box(self) -> Box:
        return self._current_box(grow=min(self.coast_growth_per_frame * self._missed, self.max_coast_growth))
