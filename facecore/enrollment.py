"""Enrollment: turn your reference photos into stored embeddings, and load them back.

Inputs are already-decoded images (name + BGR array) rather than file paths, so the
CLI (Stage 2) and the Streamlit upload widget (Stage 4) can share this code.

Privacy note: embeddings are biometric data. They are saved only to a local .npz file
(data/ is git-ignored) and can be erased with delete_enrollment().
"""

from __future__ import annotations

from dataclasses import dataclass, field
from itertools import combinations
from pathlib import Path

import numpy as np

from facecore.detector import Face, FaceDetector
from facecore.recognizer import DEFAULT_MATCH_THRESHOLD, EMBEDDING_SIZE, FaceRecognizer

DEFAULT_ENROLLMENT_PATH = Path(__file__).parent.parent / "data" / "my_face.npz"

# Reference photos should be clear; a weak detection usually means blur, a tiny face or
# a sharp angle, which produces a poor embedding.
MIN_REFERENCE_SCORE = 0.85


@dataclass
class EnrollmentReport:
    embeddings: np.ndarray                                   # shape (N, 128), unit length
    used: list[str] = field(default_factory=list)            # photo names that contributed
    skipped: list[tuple[str, str]] = field(default_factory=list)  # (name, reason)
    warnings: list[str] = field(default_factory=list)


def _face_area(face: Face) -> int:
    _, _, w, h = face.box
    return w * h


def enroll(
    images: list[tuple[str, np.ndarray]],
    detector: FaceDetector,
    recognizer: FaceRecognizer,
    match_threshold: float = DEFAULT_MATCH_THRESHOLD,
) -> EnrollmentReport:
    """Embed the largest face in each reference photo.

    Raises ValueError if no photo produced a usable face.
    """
    embeddings: list[np.ndarray] = []
    report = EnrollmentReport(embeddings=np.empty((0, EMBEDDING_SIZE), np.float32))

    for name, image in images:
        faces = detector.detect(image)
        if not faces:
            report.skipped.append((name, "no face detected"))
            continue

        # If someone else is in the photo, assume you're the biggest (closest) face.
        face = max(faces, key=_face_area)
        if len(faces) > 1:
            report.warnings.append(
                f"{name}: {len(faces)} faces found, using the largest. "
                "Prefer photos with only you in them."
            )
        if face.score < MIN_REFERENCE_SCORE:
            report.warnings.append(
                f"{name}: low detection confidence ({face.score:.2f}); the photo may be "
                "blurry, dark or at a sharp angle."
            )

        embeddings.append(recognizer.embed(image, face))
        report.used.append(name)

    if not embeddings:
        raise ValueError("None of the photos contained a detectable face, so nothing was enrolled.")

    report.embeddings = np.stack(embeddings)
    report.warnings.extend(_find_inconsistent_photos(report, match_threshold))
    return report


def _find_inconsistent_photos(report: EnrollmentReport, match_threshold: float) -> list[str]:
    """Flag pairs of reference photos that don't look like the same person.

    If you accidentally enroll a photo of someone else, that person would get blurred
    too. Comparing the references against each other catches that early.
    """
    warnings = []
    for i, j in combinations(range(len(report.used)), 2):
        similarity = float(report.embeddings[i] @ report.embeddings[j])
        if similarity < match_threshold:
            warnings.append(
                f"{report.used[i]} and {report.used[j]} only score {similarity:.2f} against each "
                f"other (threshold {match_threshold:.3f}). Check they're both you."
            )
    return warnings


class LiveEnrollmentSession:
    """Enroll a face chosen on screen by sampling it across several live frames.

    Why several frames? One frame captures one pose and one lighting moment. Collecting
    ~10 samples while you turn your head slightly gives max-over-references matching
    (see recognizer.best_similarity) a spread of angles to match against.

    Tracking here is deliberately simple: each frame, follow the detected face whose
    center is closest to where the chosen face was last frame. If no face is close
    enough for a while, we assume we lost it rather than risk sampling someone else.
    """

    def __init__(
        self,
        target_box: tuple[int, int, int, int],
        samples_needed: int = 10,
        frames_between_samples: int = 3,
        max_lost_frames: int = 15,
    ) -> None:
        self.box = target_box
        self.samples_needed = samples_needed
        self.failure: str | None = None
        self._frames_between_samples = frames_between_samples
        self._frames_since_sample = frames_between_samples  # take the first sample right away
        self._max_lost_frames = max_lost_frames
        self._lost_frames = 0
        self._samples: list[np.ndarray] = []

    @property
    def sample_count(self) -> int:
        return len(self._samples)

    @property
    def done(self) -> bool:
        return self.sample_count >= self.samples_needed

    @property
    def active(self) -> bool:
        return not self.done and self.failure is None

    def update(self, image_bgr: np.ndarray, faces: list[Face], recognizer: FaceRecognizer) -> None:
        """Feed one frame (and the faces detected in it). Call every frame until not active."""
        if not self.active:
            return

        face = _closest_face(faces, self.box)
        if face is None:
            self._lost_frames += 1
            if self._lost_frames > self._max_lost_frames:
                self.failure = "Lost track of the face. Stay in frame and try again."
            return

        self._lost_frames = 0
        self.box = face.box
        self._frames_since_sample += 1
        # Spacing samples out means they differ a little in pose; skipping weak detections
        # keeps blurry, mid-motion frames out of your reference set.
        if self._frames_since_sample < self._frames_between_samples or face.score < MIN_REFERENCE_SCORE:
            return
        self._samples.append(recognizer.embed(image_bgr, face))
        self._frames_since_sample = 0

    def embeddings(self) -> np.ndarray:
        if not self.done:
            raise RuntimeError("Enrollment session has not collected enough samples yet.")
        return np.stack(self._samples)


def _box_center(box: tuple[int, int, int, int]) -> tuple[float, float]:
    x, y, w, h = box
    return x + w / 2, y + h / 2


def _closest_face(faces: list[Face], previous_box: tuple[int, int, int, int]) -> Face | None:
    """The face nearest the previous box, if it moved less than one face-width."""
    if not faces:
        return None
    prev_cx, prev_cy = _box_center(previous_box)
    max_jump = max(previous_box[2], previous_box[3])

    def distance(face: Face) -> float:
        cx, cy = _box_center(face.box)
        return float(np.hypot(cx - prev_cx, cy - prev_cy))

    nearest = min(faces, key=distance)
    return nearest if distance(nearest) <= max_jump else None


def face_at_point(faces: list[Face], x: int, y: int) -> Face | None:
    """The face whose box contains (x, y); the smallest one if boxes overlap."""
    hits = [f for f in faces if f.box[0] <= x <= f.box[0] + f.box[2] and f.box[1] <= y <= f.box[1] + f.box[3]]
    return min(hits, key=_face_area) if hits else None


def matches_existing(new_embeddings: np.ndarray, references: np.ndarray, match_threshold: float) -> bool:
    """True if the new samples look like the already-enrolled person (median best score)."""
    if len(references) == 0:
        return True
    scores = (new_embeddings @ references.T).max(axis=1)
    return float(np.median(scores)) >= match_threshold


def save_enrollment(embeddings: np.ndarray, path: Path = DEFAULT_ENROLLMENT_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, embeddings=embeddings.astype(np.float32))


def load_enrollment(path: Path = DEFAULT_ENROLLMENT_PATH) -> np.ndarray:
    """Load enrolled embeddings, shape (N, 128). Raises FileNotFoundError / ValueError."""
    if not path.is_file():
        raise FileNotFoundError(
            f"No enrollment found at {path}. Run `python stage2_enroll.py <your photos>` first."
        )
    with np.load(path) as data:
        if "embeddings" not in data:
            raise ValueError(f"{path} is not an enrollment file (missing 'embeddings').")
        embeddings = data["embeddings"]
    if embeddings.ndim != 2 or embeddings.shape[1] != EMBEDDING_SIZE or len(embeddings) == 0:
        raise ValueError(f"{path} has embeddings of shape {embeddings.shape}, expected (N, {EMBEDDING_SIZE}).")
    return embeddings


def delete_enrollment(path: Path = DEFAULT_ENROLLMENT_PATH) -> bool:
    """Erase stored embeddings. Returns True if a file was deleted."""
    if path.is_file():
        path.unlink()
        return True
    return False
