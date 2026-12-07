"""Drawing helpers shared by the recognition (Stage 2) and blur (Stage 3) views."""

from __future__ import annotations

import cv2
import numpy as np

Box = tuple[int, int, int, int]  # x, y, w, h

ME_COLOR = (0, 0, 255)       # red (OpenCV colors are BGR)
OTHER_COLOR = (0, 200, 0)    # green


def mirror_box(box: Box, frame_width: int) -> Box:
    """Where a box lands after the frame is flipped horizontally."""
    x, y, w, h = box
    return (frame_width - x - w, y, w, h)


def draw_labeled_box(frame_bgr: np.ndarray, box: Box, label: str, color: tuple[int, int, int]) -> None:
    x, y, w, h = box
    cv2.rectangle(frame_bgr, (x, y), (x + w, y + h), color, 2)
    (text_w, text_h), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
    label_top = max(y - text_h - baseline - 4, 0)
    # Filled background so the label stays readable on busy images.
    cv2.rectangle(frame_bgr, (x, label_top), (x + text_w + 6, label_top + text_h + baseline + 4), color, -1)
    cv2.putText(
        frame_bgr, label, (x + 3, label_top + text_h + 2),
        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA,
    )


def draw_status(frame_bgr: np.ndarray, text: str) -> None:
    cv2.putText(frame_bgr, text, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(frame_bgr, text, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
