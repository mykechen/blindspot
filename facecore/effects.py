"""Face effects beyond plain blur/pixelate/ASCII.

Privacy rule: every effect except the eye bar must be no more recognizable than ASCII at
14 cells: you can see it's a face, but a face recognizer can't match it to you (numbers
at EFFECT_CELLS). The eye bar is the classic TV "witness protection" look and is NOT
private on its own: a face recognizer still matched a test face through it.

Pose from 5 landmarks (eye bar only): YuNet gives eyes, nose tip and mouth corners; the
eye bar follows the line through the eyes, so it tilts when you tilt your head.
Landmarks jitter by a pixel or two between frames, so they are smoothed like the box,
and small tilts are ignored (see _LEVEL_DEADZONE).
When the tracker coasts (no detection this frame), the last pose is reused.
"""

from __future__ import annotations

import math

import cv2
import numpy as np

from facecore.ascii_art import BONE, GROUND
from facecore.blur import pad_box, snap_to_grid
from facecore.detector import Face

EFFECT_METHODS = ("dither", "halftone", "thermal", "glitch", "eyebar")
NOT_PRIVATE = ("eyebar",)
Box = tuple[int, int, int, int]

_LANDMARK_SMOOTHING = 0.45   # weight of the new frame's landmarks
# Eye-line angles under this are treated as level. Webcams sit above the eyes, heads rest a
# few degrees off, and eye landmarks jitter by a pixel or two: following all of that makes
# the bar look permanently crooked. Past the dead zone the bar tilts, without a jump.
_LEVEL_DEADZONE = math.radians(7)
_SMOOTHING = 0.4             # weight of the new frame for per-cell brightness memory
_PRIVATE_BLOCKS = 9          # cells across the face for the glitch base
# Cells across the face per effect: the finest grid that is no more recognizable than
# ASCII at 14 cells. Measured with SFace, the attacker holding a *different* photo of the
# person and aligning on the true face position. Worst similarity (match line 0.363):
#   ascii@14 0.33   pixel@14 0.34   dither@30 0.28   halftone@24 0.27   thermal@16 0.26
# Going finer fails: halftone@30 0.39, thermal@22 0.50.
EFFECT_CELLS = {"dither": 30, "halftone": 24, "thermal": 16}


_DOT_SIZES = 16
_dot_cache: dict[int, np.ndarray] = {}


def _dot_stamps(cell: int) -> np.ndarray:
    """(16, cell, cell) anti-aliased dot masks, smallest to largest, cached per cell size.
    Drawing hundreds of circles per frame costs ~12 ms; stamping pre-drawn ones ~0.5 ms."""
    if cell not in _dot_cache:
        scale = 4  # draw larger, then shrink: smooth dot edges
        big = cell * scale
        stamps = []
        for i in range(_DOT_SIZES):
            canvas = np.zeros((big, big), np.uint8)
            radius = int(big * 0.68 * math.sqrt(i / (_DOT_SIZES - 1)))
            if radius > 0:
                cv2.circle(canvas, (big // 2, big // 2), radius, 255, -1, cv2.LINE_AA)
            stamps.append(cv2.resize(canvas, (cell, cell), interpolation=cv2.INTER_AREA))
        _dot_cache[cell] = np.stack(stamps).astype(np.float32) / 255.0
    return _dot_cache[cell]


class FaceEffects:
    def __init__(self) -> None:
        self._relative_landmarks: np.ndarray | None = None  # (5, 2), as fractions of the box
        self._frame = 0
        self._cells: dict[str, tuple[tuple[int, int, int], np.ndarray]] = {}  # per-effect smoothed grids

    def reset(self) -> None:
        self.__init__()

    def render(self, frame: np.ndarray, method: str, box: Box, face: Face | None, padding: float) -> Box | None:
        """Apply `method` over the face IN PLACE. Returns the area covered."""
        if method not in EFFECT_METHODS:
            raise ValueError(f"Unknown effect {method!r}; expected one of {EFFECT_METHODS}.")
        self._frame += 1
        self._remember_landmarks(face)
        padded = pad_box(box, padding, frame.shape)
        if padded is None:
            return None
        draw = {
            "dither": self._dither, "halftone": self._halftone, "thermal": self._thermal,
            "glitch": self._glitch, "eyebar": self._eyebar,
        }
        return draw[method](frame, padded, box)

    # ---- shared helpers -------------------------------------------------------------

    def _grid(self, frame: np.ndarray, padded: Box, blocks: int) -> tuple[Box, int, np.ndarray]:
        """Snap to a frame-anchored grid and return (box, cell size, per-cell BGR float)."""
        cell = max(padded[2] // blocks, 2)
        x, y, w, h = snap_to_grid(padded, cell, frame.shape)
        cols, rows = -(-w // cell), -(-h // cell)
        small = cv2.resize(frame[y:y + h, x:x + w], (cols, rows), interpolation=cv2.INTER_AREA)
        return (x, y, w, h), cell, small.astype(np.float32)

    def _steady(self, key: str, box: Box, cell: int, values: np.ndarray) -> np.ndarray:
        """Smooth per-cell values over time so threshold-based effects don't flicker.
        Memory is kept only while the grid (origin + cell size + shape) stays the same."""
        signature = (box[0] // cell, box[1] // cell, cell)
        previous = self._cells.get(key)
        if previous is not None and previous[0] == signature and previous[1].shape == values.shape:
            values = previous[1] * (1 - _SMOOTHING) + values * _SMOOTHING
        self._cells[key] = (signature, values)
        return values

    @staticmethod
    def _stretch(luminance: np.ndarray) -> np.ndarray:
        """0..1 brightness using the face's own range, so every lighting uses the full scale."""
        low, high = np.percentile(luminance, (3, 97))
        return np.clip((luminance - low) / max(high - low, 1.0), 0, 1)

    @staticmethod
    def _tile(per_cell: np.ndarray, cell: int, w: int, h: int) -> np.ndarray:
        rows, cols = per_cell.shape[:2]
        return cv2.resize(per_cell, (cols * cell, rows * cell), interpolation=cv2.INTER_NEAREST)[:h, :w]

    # ---- effects --------------------------------------------------------------------

    def _thermal(self, frame: np.ndarray, padded: Box, _: Box) -> Box:
        """A heat-camera look: cells coloured by brightness on a hot palette."""
        (x, y, w, h), cell, small = self._grid(frame, padded, EFFECT_CELLS["thermal"])
        level = self._steady("thermal", (x, y, w, h), cell, self._stretch(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)))
        colored = cv2.applyColorMap((level * 255).astype(np.uint8), cv2.COLORMAP_INFERNO)
        frame[y:y + h, x:x + w] = self._tile(colored, cell, w, h)
        return x, y, w, h

    def _halftone(self, frame: np.ndarray, padded: Box, _: Box) -> Box:
        """Newspaper print: one ink dot per cell, bigger where the face is darker."""
        (x, y, w, h), cell, small = self._grid(frame, padded, EFFECT_CELLS["halftone"])
        level = self._steady("halftone", (x, y, w, h), cell, self._stretch(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)))
        rows, cols = level.shape
        stamps = _dot_stamps(cell)
        # Dot area tracks darkness (radius ∝ √darkness), quantized to the pre-drawn sizes.
        index = np.rint((1 - level) * (len(stamps) - 1)).astype(np.int32)
        coverage = stamps[index].transpose(0, 2, 1, 3).reshape(rows * cell, cols * cell)[:h, :w, None]
        frame[y:y + h, x:x + w] = (BONE * (1 - coverage) + GROUND * coverage).astype(np.uint8)
        return x, y, w, h

    _BAYER = np.array([[0, 8, 2, 10], [12, 4, 14, 6], [3, 11, 1, 9], [15, 7, 13, 5]], np.float32) / 16 + 1 / 32

    def _dither(self, frame: np.ndarray, padded: Box, _: Box) -> Box:
        """1-bit ordered dithering in the app's two colours, like an old Mac screen."""
        (x, y, w, h), cell, small = self._grid(frame, padded, EFFECT_CELLS["dither"])
        level = self._steady("dither", (x, y, w, h), cell, self._stretch(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)))
        rows, cols = level.shape
        # The threshold pattern is anchored to the frame grid, like the cells themselves.
        gy, gx = y // cell, x // cell
        thresholds = self._BAYER[(np.arange(rows)[:, None] + gy) % 4, (np.arange(cols)[None, :] + gx) % 4]
        lit = (level > thresholds).astype(np.float32)[..., None]
        bits = (GROUND * (1 - lit) + BONE * lit).astype(np.uint8)
        frame[y:y + h, x:x + w] = self._tile(bits, cell, w, h)
        return x, y, w, h

    def _glitch(self, frame: np.ndarray, padded: Box, _: Box) -> Box:
        (x, y, w, h), cell, small = self._grid(frame, padded, _PRIVATE_BLOCKS)
        region = self._tile(small.astype(np.uint8), cell, w, h)
        # A new glitch pattern every 4 frames: lively, but not a strobe.
        rng = np.random.default_rng(self._frame // 4)
        out = region.copy()
        row = 0
        while row < h:
            band = int(rng.integers(max(h // 25, 2), max(h // 7, 3)))
            if rng.random() < 0.45:
                offset = int(rng.integers(-w // 6, w // 6 + 1))
                out[row:row + band] = np.roll(region[row:row + band], offset, axis=1)
            row += band
        # Colour channels drift apart, like a bad VHS tape.
        split = max(w // 40, 2)
        out[..., 2] = np.roll(out[..., 2], split, axis=1)
        out[..., 0] = np.roll(out[..., 0], -split, axis=1)
        # Scanlines: darken every other pair of rows.
        dark = (np.arange(h) // 2) % 2 == 1
        out[dark] = (out[dark] * 0.7).astype(np.uint8)
        frame[y:y + h, x:x + w] = out
        return x, y, w, h

    def _eyebar(self, frame: np.ndarray, padded: Box, box: Box) -> Box:
        """The TV "witness protection" bar on its own. NOT private (see module docstring)."""
        landmarks = self._landmarks_in(box)
        eyes = landmarks[:2][np.argsort(landmarks[:2, 0])]
        (left, right), middle = eyes, eyes.mean(axis=0)
        dx, dy = right - left
        eye_distance = max(math.hypot(dx, dy), 1.0)
        raw_roll = math.atan2(dy, dx)
        roll = math.copysign(max(abs(raw_roll) - _LEVEL_DEADZONE, 0.0), raw_roll)
        half_length, half_height = eye_distance * 1.3, eye_distance * 0.32
        cos, sin = math.cos(roll), math.sin(roll)
        corners = [middle + np.array([u * cos - v * sin, u * sin + v * cos])
                   for u, v in ((-half_length, -half_height), (half_length, -half_height),
                                (half_length, half_height), (-half_length, half_height))]
        cv2.fillPoly(frame, [np.array(corners, np.int32)], tuple(int(v) for v in GROUND), cv2.LINE_AA)
        return padded

    # ---- pose -----------------------------------------------------------------------

    def _remember_landmarks(self, face: Face | None) -> None:
        if face is None:
            return  # coasting: keep the last pose
        x, y, w, h = face.box
        relative = (face.landmarks - (x, y)) / (max(w, 1), max(h, 1))
        if self._relative_landmarks is None:
            self._relative_landmarks = relative
        else:
            a = _LANDMARK_SMOOTHING
            self._relative_landmarks = self._relative_landmarks * (1 - a) + relative * a

    def _landmarks_in(self, box: Box) -> np.ndarray:
        """Landmarks placed on the (smoothed) tracking box, so they move with it."""
        x, y, w, h = box
        relative = self._relative_landmarks
        if relative is None:  # never saw a detection: assume a frontal face
            relative = np.array([[0.32, 0.4], [0.68, 0.4], [0.5, 0.58], [0.36, 0.78], [0.64, 0.78]])
        return relative * (w, h) + (x, y)
