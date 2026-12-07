"""Face recognition with OpenCV's SFace (cv2.FaceRecognizerSF).

Key concept — embeddings
------------------------
SFace turns a face into an *embedding*: a list of 128 numbers. The network was trained
so that photos of the same person land close together in this 128-dimensional space
and different people land far apart. We never compare pixels, only these vectors.
Before embedding, SFace uses YuNet's 5 landmarks to rotate and crop the face into a
standard 112x112 pose ("alignment"), so head tilt matters much less.

Key concept — cosine similarity
-------------------------------
To compare two embeddings we measure the angle between them:
    cosine_similarity = (a · b) / (|a| * |b|)          range -1..1, higher = more alike
If we scale every embedding to length 1 first ("L2-normalize"), that's just a dot
product. That's what OpenCV's recognizer.match(..., FR_COSINE) does internally too.

Key concept — the match threshold
---------------------------------
A similarity score is only useful with a cut-off: "at or above T means it's me".
OpenCV's suggested cosine threshold for SFace is 0.363 (tuned on a public benchmark).
  * Raise it  → fewer strangers wrongly blurred (false matches), but you'll sometimes
                fail to blur yourself (missed matches) in bad light or odd angles.
  * Lower it  → you're blurred more reliably, but lookalikes may get blurred too.
For a privacy app, missing YOUR face is the costly error, so we lean a little low.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from facecore.detector import Face

DEFAULT_MODEL_PATH = Path(__file__).parent.parent / "models" / "face_recognition_sface_2021dec.onnx"
DEFAULT_MATCH_THRESHOLD = 0.363
EMBEDDING_SIZE = 128


class FaceRecognizer:
    """Wraps cv2.FaceRecognizerSF and returns L2-normalized embeddings."""

    def __init__(self, model_path: str | Path = DEFAULT_MODEL_PATH) -> None:
        model_path = Path(model_path)
        if not model_path.is_file():
            raise FileNotFoundError(
                f"SFace model not found at {model_path}. Run `python download_models.py` first."
            )
        self._model = cv2.FaceRecognizerSF.create(str(model_path), "")

    def embed(self, image_bgr: np.ndarray, face: Face) -> np.ndarray:
        """Return a unit-length 128-d embedding for one face detected in image_bgr.

        `face` must come from running the detector on this same image, because
        alignment uses its landmark coordinates.
        """
        aligned = self._model.alignCrop(image_bgr, face.raw)
        feature = self._model.feature(aligned).flatten().astype(np.float32)
        return l2_normalize(feature)


def l2_normalize(vector: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(vector))
    if norm == 0.0:
        raise ValueError("Cannot normalize an all-zero embedding.")
    return vector / norm


def best_similarity(embedding: np.ndarray, references: np.ndarray) -> float:
    """Highest cosine similarity between one embedding and any enrolled reference.

    We take the MAX over references instead of comparing against their average:
    if you enrolled a front photo and a three-quarter photo, a live three-quarter
    view only needs to resemble *one* of them. Averaging would blur those apart.
    Both inputs must already be L2-normalized, so the dot product IS the cosine.
    """
    return float(np.max(references @ embedding))
