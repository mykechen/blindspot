"""Anonymize a face region with Gaussian blur or pixelation.

Both methods scale with the face's size, so a face far from the camera is hidden as
thoroughly as one close up. A fixed 31px kernel would barely touch a big face and
erase a small one completely.

Privacy note: a *light* blur or a fine pixel grid can sometimes be partly reversed or
still recognized. The defaults here are deliberately heavy.
"""

from __future__ import annotations

from typing import Literal

import cv2
import numpy as np

from facecore.ascii_art import AsciiRenderer

Box = tuple[int, int, int, int]  # x, y, w, h
BlurMethod = Literal["gaussian", "pixelate", "ascii"]
BLUR_METHODS: tuple[BlurMethod, ...] = ("gaussian", "pixelate", "ascii")


def pad_box(box: Box, padding: float, frame_shape: tuple[int, ...]) -> Box | None:
    """Grow a box by `padding` × its size on every side, clipped to the frame.

    Padding matters because YuNet's box is tight around the face: ears, hairline and
    jaw stick out, and the box lags a little when you move fast. Returns None if the
    box lies entirely outside the frame.
    """
    x, y, w, h = box
    frame_h, frame_w = frame_shape[:2]
    pad_x, pad_y = int(w * padding), int(h * padding)
    left, top = max(x - pad_x, 0), max(y - pad_y, 0)
    right, bottom = min(x + w + pad_x, frame_w), min(y + h + pad_y, frame_h)
    if right <= left or bottom <= top:
        return None
    return left, top, right - left, bottom - top


# Gaussian blur cost grows with kernel size², and a heavy blur on a big 1080p face needs a
# ~300px kernel (~230 ms/frame). Blurring a 32px-wide thumbnail and scaling it back up
# looks the same and takes ~1 ms.
_GAUSSIAN_WORK_WIDTH = 32


def _gaussian(region: np.ndarray, strength: float) -> np.ndarray:
    h, w = region.shape[:2]
    small_w = min(_GAUSSIAN_WORK_WIDTH, w)
    small_h = max(round(small_w * h / w), 1)
    small = cv2.resize(region, (small_w, small_h), interpolation=cv2.INTER_AREA)
    kernel = max(int(small_w * 0.5 * strength) | 1, 3)  # must be odd
    small = cv2.GaussianBlur(small, (kernel, kernel), 0)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)


def snap_to_grid(box: Box, block_size: int, frame_shape: tuple[int, ...]) -> Box:
    """Expand a box outward so its edges sit on multiples of block_size in the FRAME.

    Why: pixelation shimmers if the grid is anchored to the face box. When the box
    shifts by 1px, every block averages a slightly different patch, so the whole face
    "boils". With the grid pinned to the frame (like graph paper under the video),
    a block only changes when the face actually moves under it.
    """
    x, y, w, h = box
    frame_h, frame_w = frame_shape[:2]
    left, top = (x // block_size) * block_size, (y // block_size) * block_size
    right = min(-(-(x + w) // block_size) * block_size, frame_w)   # -(-a // b) = ceil(a / b)
    bottom = min(-(-(y + h) // block_size) * block_size, frame_h)
    return left, top, right - left, bottom - top


def _pixelate(region: np.ndarray, block_size: int) -> np.ndarray:
    """Replace each block_size × block_size square with its average color."""
    h, w = region.shape[:2]
    grid_w, grid_h = -(-w // block_size), -(-h // block_size)  # partial blocks only at frame edges
    small = cv2.resize(region, (grid_w, grid_h), interpolation=cv2.INTER_AREA)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_NEAREST)


def default_block_size(face_width: int, blocks_across: int) -> int:
    return max(face_width // max(blocks_across, 1), 2)


def anonymize_region(
    frame_bgr: np.ndarray,
    box: Box,
    method: BlurMethod = "pixelate",
    padding: float = 0.05,
    strength: float = 1.0,
    block_size: int | None = None,
    blocks_across: int = 14,
    ascii_renderer: AsciiRenderer | None = None,
) -> Box | None:
    """Blur/pixelate the padded box IN PLACE. Returns the box actually covered.

    strength: Gaussian only. 1.0 = heavy; higher = stronger.
    block_size: pixelate only. Pixel size in px; pass a stable value across video frames
        (see FaceBlurPipeline) to avoid shimmer. Defaults to face width / blocks_across.
    ascii_renderer: ascii only. Reuse one across video frames so characters don't flicker
        (it remembers each cell); a still photo can leave it None.
    """
    if method not in BLUR_METHODS:
        raise ValueError(f"Unknown blur method {method!r}; expected one of {BLUR_METHODS}.")
    padded = pad_box(box, padding, frame_bgr.shape)
    if padded is None:
        return None

    if method == "gaussian":
        x, y, w, h = padded
        frame_bgr[y:y + h, x:x + w] = _gaussian(frame_bgr[y:y + h, x:x + w], strength)
        return padded

    block_size = block_size or default_block_size(box[2], blocks_across)
    x, y, w, h = snap_to_grid(padded, block_size, frame_bgr.shape)
    if method == "ascii":
        (ascii_renderer or AsciiRenderer()).render(frame_bgr, (x, y, w, h), block_size)
    else:
        frame_bgr[y:y + h, x:x + w] = _pixelate(frame_bgr[y:y + h, x:x + w], block_size)
    return x, y, w, h
