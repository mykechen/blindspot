"""Face detection with OpenCV's YuNet (cv2.FaceDetectorYN).

Key concept — what YuNet returns
--------------------------------
For each face, YuNet outputs one row of 15 floats:

    [x, y, w, h,                      bounding box (top-left corner + size)
     rx, ry,  lx, ly,                 right eye, left eye   (the *person's* right/left)
     nx, ny,                          nose tip
     rmx, rmy, lmx, lmy,              right and left mouth corners
     score]                           confidence, 0..1

The 5 landmarks matter later: in Stage 2, SFace uses them to rotate and crop the
face into a standard pose before computing an embedding ("alignment"). So we keep
the raw row around instead of throwing it away.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

DEFAULT_MODEL_PATH = Path(__file__).parent.parent / "models" / "face_detection_yunet_2023mar.onnx"

# YuNet only accepts its input size at creation time; we immediately override it
# with the real frame size in detect(), so this value is just a placeholder.
_PLACEHOLDER_INPUT_SIZE = (320, 320)


@dataclass(frozen=True)
class Face:
    """One detected face in a single frame."""

    box: tuple[int, int, int, int]  # x, y, w, h in pixels
    landmarks: np.ndarray           # shape (5, 2): eyes, nose, mouth corners
    score: float                    # detector confidence, 0..1
    raw: np.ndarray                 # original 15-float YuNet row (needed by SFace)

    @classmethod
    def from_yunet_row(cls, row: np.ndarray) -> Face:
        x, y, w, h = (int(round(v)) for v in row[:4])
        return cls(
            box=(x, y, w, h),
            landmarks=row[4:14].reshape(5, 2),
            score=float(row[14]),
            raw=row.astype(np.float32),
        )


class FaceDetector:
    """Thin wrapper around cv2.FaceDetectorYN that handles changing frame sizes."""

    def __init__(
        self,
        model_path: str | Path = DEFAULT_MODEL_PATH,
        score_threshold: float = 0.8,
        nms_threshold: float = 0.3,
        top_k: int = 5000,
    ) -> None:
        """
        score_threshold: drop detections less confident than this. Lower it (e.g. 0.6)
            to catch small/blurry/angled faces at the cost of more false positives.
        nms_threshold: Non-Maximum Suppression — when two boxes overlap more than this
            (IoU), keep only the higher-scoring one. Prevents duplicate boxes per face.
        top_k: max candidate boxes considered before NMS. The default is plenty.
        """
        model_path = Path(model_path)
        if not model_path.is_file():
            raise FileNotFoundError(
                f"YuNet model not found at {model_path}. Run `python download_models.py` first."
            )

        self._detector = cv2.FaceDetectorYN.create(
            str(model_path), "", _PLACEHOLDER_INPUT_SIZE, score_threshold, nms_threshold, top_k
        )
        self._input_size: tuple[int, int] | None = None

    def detect(self, frame_bgr: np.ndarray) -> list[Face]:
        """Return every face in a BGR frame (OpenCV's default color order)."""
        if frame_bgr is None or frame_bgr.size == 0:
            return []

        height, width = frame_bgr.shape[:2]
        # YuNet must be told the exact input size; only update it when it changes.
        if self._input_size != (width, height):
            self._detector.setInputSize((width, height))
            self._input_size = (width, height)

        _, rows = self._detector.detect(frame_bgr)
        if rows is None:  # YuNet returns None (not an empty array) when no faces are found
            return []
        return [Face.from_yunet_row(row) for row in rows]


def draw_faces(
    frame_bgr: np.ndarray,
    faces: list[Face],
    color: tuple[int, int, int] = (0, 255, 0),
    show_landmarks: bool = True,
) -> np.ndarray:
    """Draw boxes, confidence scores and landmarks onto the frame (in place) and return it."""
    for face in faces:
        x, y, w, h = face.box
        cv2.rectangle(frame_bgr, (x, y), (x + w, y + h), color, 2)
        cv2.putText(
            frame_bgr, f"{face.score:.2f}", (x, max(y - 8, 12)),
            cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA,
        )
        if show_landmarks:
            for px, py in face.landmarks.astype(int):
                cv2.circle(frame_bgr, (int(px), int(py)), 2, (0, 0, 255), -1)
    return frame_bgr
