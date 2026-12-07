"""Redraw a face region as ASCII characters, without flicker.

Each grid cell becomes one character chosen by the cell's brightness, from a ramp of
increasingly "inky" glyphs. It carries no more detail than pixelate at the same grid
(one colour + ~10 brightness levels per cell), so it is just as private.

Why it needs memory (unlike pixelate): a character is a *discrete* choice. A cell whose
brightness sits near the boundary between "+" and "*" flips back and forth on webcam
noise alone, and a swapped character is far more visible than a colour changing by 1%.
So the renderer remembers every cell across frames:

1. Brightness is smoothed over a few frames (exponential moving average).
2. Hysteresis: a cell keeps its character until its brightness moves clearly into
   another band, like a thermostat that doesn't click on and off at the setpoint.
3. The contrast stretch (so the whole ramp gets used whatever the lighting) follows the
   face's brightness range slowly, instead of jumping with one noisy pixel each frame.

Cells are stored by their position on the frame-anchored grid (see blur.snap_to_grid),
so when the face box moves by a cell, each cell keeps its own history.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

RAMP = " .:-=+*#%@"
STYLES = ("terminal", "tinted", "ink", "bone")

# Prefer the same monospace face the web UI uses so the effect matches the page.
_FONT_CANDIDATES = (
    Path("/System/Library/Fonts/SFNSMono.ttf"),
    Path("/System/Library/Fonts/Menlo.ttc"),
    Path("/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf"),
    Path("C:/Windows/Fonts/consola.ttf"),
)
_SUPERSAMPLE = 4
_atlas_cache: dict[int, np.ndarray] = {}

BONE = np.array([208, 226, 232], np.float32)    # #E8E2D0 in BGR
GROUND = np.array([12, 14, 15], np.float32)     # #0F0E0C in BGR


def _render_with_truetype(cell: int) -> list[np.ndarray] | None:
    try:
        from PIL import Image, ImageDraw, ImageFont
    except ImportError:
        return None
    font_path = next((p for p in _FONT_CANDIDATES if p.exists()), None)
    if font_path is None:
        return None
    big = cell * _SUPERSAMPLE
    font = ImageFont.truetype(str(font_path), size=int(big * 1.05))
    masks = []
    for char in RAMP:
        canvas = Image.new("L", (big, big), 0)
        ImageDraw.Draw(canvas).text((big / 2, big / 2), char, fill=255, font=font, anchor="mm")
        masks.append(cv2.resize(np.asarray(canvas), (cell, cell), interpolation=cv2.INTER_AREA))
    return masks


def _render_with_hershey(cell: int) -> list[np.ndarray]:
    big = cell * _SUPERSAMPLE
    font, thickness = cv2.FONT_HERSHEY_SIMPLEX, max(big // 10, 1)
    (ref_w, ref_h), _ = cv2.getTextSize("@", font, 1.0, thickness)
    scale = 0.85 * big / max(ref_w, ref_h)
    masks = []
    for char in RAMP:
        canvas = np.zeros((big, big), np.uint8)
        (w, h), _ = cv2.getTextSize(char, font, scale, thickness)
        cv2.putText(canvas, char, ((big - w) // 2, (big + h) // 2), font, scale, 255, thickness, cv2.LINE_AA)
        masks.append(cv2.resize(canvas, (cell, cell), interpolation=cv2.INTER_AREA))
    return masks


def glyph_atlas(cell: int) -> np.ndarray:
    """(len(RAMP), cell, cell) coverage masks in 0..1, cached per cell size.

    Drawn 4× larger then shrunk with area averaging, which anti-aliases them.
    """
    if cell not in _atlas_cache:
        masks = _render_with_truetype(cell) or _render_with_hershey(cell)
        _atlas_cache[cell] = np.stack(masks).astype(np.float32) / 255.0
    return _atlas_cache[cell]


@dataclass
class _GridMemory:
    block_size: int
    shape: tuple[int, int]          # grid rows, cols for the whole frame
    brightness: np.ndarray          # smoothed, in ramp units (0..len(RAMP))
    color: np.ndarray               # smoothed BGR per cell
    level: np.ndarray               # character index currently shown
    seen: np.ndarray                # cell was drawn last frame (so its memory is valid)
    low: float
    high: float


class AsciiRenderer:
    def __init__(
        self,
        style: str = "ink",
        smoothing: float = 0.5,
        hysteresis: float = 0.35,
        range_smoothing: float = 0.1,
    ) -> None:
        """smoothing: weight of the NEW frame per cell (lower = steadier, laggier).
        hysteresis: how far (in ramp steps) past a band's edge a cell must move to switch
            character. 0 = no memory; 0.5 = needs to be halfway into the next band.
        range_smoothing: how fast the contrast stretch follows lighting changes."""
        if style not in STYLES:
            raise ValueError(f"Unknown ASCII style {style!r}; expected one of {STYLES}.")
        self.style = style
        self.smoothing = smoothing
        self.hysteresis = hysteresis
        self.range_smoothing = range_smoothing
        self._memory: _GridMemory | None = None

    def reset(self) -> None:
        self._memory = None

    def render(self, frame_bgr: np.ndarray, box: tuple[int, int, int, int], block_size: int) -> None:
        """Draw characters over `box` IN PLACE. `box` must already be snapped to the grid."""
        x, y, w, h = box
        cols, rows = -(-w // block_size), -(-h // block_size)
        small = cv2.resize(frame_bgr[y:y + h, x:x + w], (cols, rows), interpolation=cv2.INTER_AREA)
        memory = self._memory_for(frame_bgr.shape, block_size, small)

        gy, gx = y // block_size, x // block_size
        cells = (slice(gy, gy + rows), slice(gx, gx + cols))
        seen = memory.seen[cells]

        luminance = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).astype(np.float32)
        self._follow_range(memory, luminance)
        steps = len(RAMP)
        target = np.clip((luminance - memory.low) / max(memory.high - memory.low, 1.0), 0, 1) * (steps - 1e-3)

        a = self.smoothing
        brightness = np.where(seen, memory.brightness[cells] * (1 - a) + target * a, target)
        color = np.where(seen[..., None], memory.color[cells] * (1 - a) + small * a, small.astype(np.float32))

        candidate = np.floor(brightness).astype(np.int32)
        previous = memory.level[cells]
        # Keep the old character while brightness stays within its band ± hysteresis.
        holds = seen & (brightness > previous - self.hysteresis) & (brightness < previous + 1 + self.hysteresis)
        level = np.clip(np.where(holds, previous, candidate), 0, steps - 1)

        memory.brightness[cells], memory.color[cells], memory.level[cells] = brightness, color, level
        memory.seen[:] = False
        memory.seen[cells] = True

        frame_bgr[y:y + h, x:x + w] = self._compose(level, color, block_size, w, h)

    def _memory_for(self, frame_shape, block_size: int, small: np.ndarray) -> _GridMemory:
        shape = (-(-frame_shape[0] // block_size), -(-frame_shape[1] // block_size))
        memory = self._memory
        if memory is None or memory.block_size != block_size or memory.shape != shape:
            luminance = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
            low, high = np.percentile(luminance, (3, 97))
            memory = _GridMemory(
                block_size=block_size,
                shape=shape,
                brightness=np.zeros(shape, np.float32),
                color=np.zeros((*shape, 3), np.float32),
                level=np.zeros(shape, np.int32),
                seen=np.zeros(shape, bool),
                low=float(low),
                high=float(high),
            )
            self._memory = memory
        return memory

    def _follow_range(self, memory: _GridMemory, luminance: np.ndarray) -> None:
        # Percentiles rather than min/max so one noisy cell can't stretch everything.
        low, high = np.percentile(luminance, (3, 97))
        r = self.range_smoothing
        memory.low = memory.low * (1 - r) + float(low) * r
        memory.high = memory.high * (1 - r) + float(high) * r

    def _compose(self, level: np.ndarray, color: np.ndarray, cell: int, w: int, h: int) -> np.ndarray:
        rows, cols = level.shape
        coverage = glyph_atlas(cell)[level].transpose(0, 2, 1, 3).reshape(rows * cell, cols * cell)
        coverage = coverage[:h, :w, None]
        tile = lambda per_cell: cv2.resize(  # noqa: E731 - one-line helper, used per style
            per_cell, (cols * cell, rows * cell), interpolation=cv2.INTER_NEAREST)[:h, :w]

        if self.style == "terminal":      # cell-coloured glyphs on near-black
            ink, paper = np.minimum(tile(color) * 1.35 + 40, 255), GROUND
        elif self.style == "tinted":      # glyphs on a darkened version of the cell's own colour
            ink, paper = np.minimum(tile(color) * 1.25 + 35, 255), tile(color) * 0.3
        elif self.style == "ink":         # dark glyphs printed over the pixelated colours
            ink, paper = tile(color) * 0.22, np.minimum(tile(color) * 1.05 + 10, 255)
        else:                             # "bone": the app's own two colours, no skin tones at all
            ink, paper = BONE, GROUND
        return (paper * (1 - coverage) + ink * coverage).astype(np.uint8)
