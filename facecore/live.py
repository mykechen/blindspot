"""Live-video brain for the web app: blur + an "Enroll me" flow, independent of WebRTC.

The web app's WebRTC callback runs in a background thread and simply calls
LiveBlurProcessor.process(frame). The Streamlit UI thread talks to it through
small thread-safe methods (update_settings, start_enrollment, status, forget).
Keeping this free of streamlit/av imports means it can be tested with plain frames.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from facecore.detector import FaceDetector
from facecore.face_space import FaceSpace
from facecore.enrollment import (
    DEFAULT_ENROLLMENT_PATH,
    LiveEnrollmentSession,
    delete_enrollment,
    matches_existing,
    save_enrollment,
)
from facecore.pipeline import FaceBlurPipeline, PipelineSettings
from facecore.recognizer import EMBEDDING_SIZE, FaceRecognizer
from facecore.visualize import draw_labeled_box, mirror_box

ENROLLING_COLOR = (0, 215, 255)  # yellow (BGR)
NO_REFERENCES = np.empty((0, EMBEDDING_SIZE), np.float32)


@dataclass(frozen=True)
class LiveStatus:
    enrolled_samples: int
    enrolling: bool
    progress: float          # 0..1 while enrolling
    message: str             # last enrollment outcome, for the UI to show
    message_is_error: bool
    track_state: str         # tracking / coasting / lost
    revision: int            # bumps whenever the enrollment on disk changes
    frame_size: tuple[int, int] | None  # (width, height) the browser is actually sending


class LiveBlurProcessor:
    def __init__(
        self,
        references: np.ndarray,
        settings: PipelineSettings,
        enrollment_path: Path = DEFAULT_ENROLLMENT_PATH,
        mirror: bool = True,
        draw_enrollment_box: bool = True,
    ) -> None:
        """draw_enrollment_box=False leaves overlays to the caller (the web UI draws its own
        from process_with_info's metadata)."""
        # Each processor gets its own models: OpenCV DNN objects aren't safe to share
        # across threads, and the photo/video tabs may run at the same time.
        detector = FaceDetector(score_threshold=0.6)
        self._recognizer = FaceRecognizer()
        self._pipeline = FaceBlurPipeline(detector, self._recognizer, references, replace(settings))
        self._enrollment_path = enrollment_path
        self._mirror = mirror
        self._draw_enrollment_box = draw_enrollment_box
        self._lock = threading.Lock()
        self._session: LiveEnrollmentSession | None = None
        self._session_adds = False
        self._pending_enrollment: bool | None = None  # None = no request; else add_to_existing
        self._message, self._message_is_error = "", False
        self._track_state = "lost"
        self._revision = 0
        self._frame_size: tuple[int, int] | None = None
        self._space: FaceSpace | None = None
        self._space_for: np.ndarray | None = None  # the references array the map was built from

    # ---- called from the UI thread -------------------------------------------------

    def update_settings(self, settings: PipelineSettings) -> None:
        with self._lock:
            self._pipeline.settings = replace(settings)

    def start_enrollment(self, add_to_existing: bool) -> None:
        with self._lock:
            self._pending_enrollment = add_to_existing
            self._message, self._message_is_error = "Hold still, then turn your head slightly...", False

    def forget(self) -> None:
        with self._lock:
            delete_enrollment(self._enrollment_path)
            self._pipeline.references = NO_REFERENCES
            self._pipeline.tracker.reset()
            self._session = None
            self._revision += 1
            self._message, self._message_is_error = "Enrollment deleted.", False

    def set_references(self, references: np.ndarray) -> None:
        """Use an enrollment made elsewhere (e.g. from uploaded photos)."""
        with self._lock:
            self._pipeline.references = references
            self._pipeline.tracker.reset()

    def status(self) -> LiveStatus:
        with self._lock:
            session = self._session
            return LiveStatus(
                enrolled_samples=len(self._pipeline.references),
                enrolling=session is not None or self._pending_enrollment is not None,
                progress=(session.sample_count / session.samples_needed) if session else 0.0,
                message=self._message,
                message_is_error=self._message_is_error,
                track_state=self._track_state,
                revision=self._revision,
                frame_size=self._frame_size,
            )

    # ---- called from the video thread ----------------------------------------------

    def process(self, frame_bgr: np.ndarray) -> np.ndarray:
        return self.process_with_info(frame_bgr)[0]

    def process_with_info(self, frame_bgr: np.ndarray) -> tuple[np.ndarray, dict]:
        """Process a frame; also return what was found, in display coordinates (0..1)."""
        with self._lock:
            height, width = frame_bgr.shape[:2]
            self._frame_size = (width, height)
            result = self._pipeline.process(frame_bgr, mirror=self._mirror)
            self._track_state = result.track.state
            faces = [c.face for c in result.candidates]
            self._advance_enrollment(frame_bgr, faces)

            def display_box(box):
                x, y, w, h = mirror_box(box, width) if self._mirror else box
                return [round(x / width, 4), round(y / height, 4), round(w / width, 4), round(h / height, 4)]

            session_box = self._session.box if self._session is not None else None
            if session_box is not None and self._draw_enrollment_box:
                label = f"enrolling {self._session.sample_count}/{self._session.samples_needed}"
                box = mirror_box(session_box, width) if self._mirror else session_box
                draw_labeled_box(result.image, box, label, ENROLLING_COLOR)

            tracked = result.track.tracked
            info = {
                "faces": [
                    {
                        "box": display_box(c.face.box),
                        "similarity": None if c.similarity is None else round(c.similarity, 3),
                        "isMe": c.face is tracked,
                    }
                    for c in result.candidates
                ],
                "track": {
                    "state": result.track.state,
                    "box": display_box(result.track.box) if result.track.box else None,
                },
                "enrollBox": display_box(session_box) if session_box else None,
                "space": self._face_space_info(result.candidates, tracked),
            }
            return result.image, info

    def _face_space_info(self, candidates, tracked) -> dict | None:
        """Radar positions for the face-space map; None until you're enrolled."""
        references = self._pipeline.references
        if len(references) == 0:
            return None
        if self._space_for is not references:  # enrollment changed: rebuild the map's axes
            self._space, self._space_for = FaceSpace(references), references
        space = self._space

        def point(xy):
            return [round(float(v), 4) for v in xy]

        faces = []
        for c in candidates:
            if c.embedding is None:
                continue
            x, y, similarity = space.place(c.embedding)
            faces.append({"xy": point((x, y)), "similarity": round(similarity, 3), "isMe": c.face is tracked})
        return {
            "refs": [point(p) for p in space.reference_points],
            "faces": faces,
            "threshold": round(self._pipeline.settings.match_threshold, 3),
        }

    def _advance_enrollment(self, frame_bgr: np.ndarray, faces) -> None:
        if self._pending_enrollment is not None:
            add = self._pending_enrollment
            self._pending_enrollment = None
            # There's no clicking on a WebRTC stream, so "which face is you?" is answered
            # by requiring you to be alone in frame. Guessing (e.g. largest face) could
            # silently enroll someone else.
            if len(faces) != 1:
                found = "No face" if not faces else f"{len(faces)} faces"
                self._fail(f"{found} in frame. Make sure only you are visible, then try again.")
                return
            self._session = LiveEnrollmentSession(faces[0].box)
            self._session_adds = add and len(self._pipeline.references) > 0

        if self._session is None:
            return
        self._session.update(frame_bgr, faces, self._recognizer)
        if self._session.failure:
            self._fail(self._session.failure)
            self._session = None
        elif self._session.done:
            self._finish_enrollment(self._session.embeddings())
            self._session = None

    def _finish_enrollment(self, new_samples: np.ndarray) -> None:
        references = self._pipeline.references
        threshold = self._pipeline.settings.match_threshold
        if self._session_adds:
            if not matches_existing(new_samples, references, threshold):
                self._fail("That face doesn't match your current enrollment. Use 'Enroll me' to replace it.")
                return
            references = np.concatenate([references, new_samples])
        else:
            references = new_samples
        try:
            save_enrollment(references, self._enrollment_path)
        except OSError as exc:
            self._fail(f"Couldn't save enrollment: {exc}")
            return
        self._pipeline.references = references
        self._pipeline.tracker.reset()
        self._revision += 1
        self._message, self._message_is_error = f"Enrolled! {len(references)} samples saved.", False

    def _fail(self, message: str) -> None:
        self._message, self._message_is_error = message, True
