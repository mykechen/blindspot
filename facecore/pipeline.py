"""The full per-frame pipeline: detect → recognize → track → blur → draw.

The webcam script (Stage 3) and the web app (Stage 4) both just call
FaceBlurPipeline.process(frame) and show the result.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from facecore.ascii_art import AsciiRenderer
from facecore.blur import BlurMethod, anonymize_region
from facecore.detector import FaceDetector
from facecore.effects import EFFECT_METHODS, FaceEffects
from facecore.recognizer import DEFAULT_MATCH_THRESHOLD, FaceRecognizer, best_similarity
from facecore.tracker import Candidate, MyFaceTracker, TrackResult
from facecore.visualize import ME_COLOR, OTHER_COLOR, draw_labeled_box, mirror_box


@dataclass
class PipelineSettings:
    match_threshold: float = DEFAULT_MATCH_THRESHOLD
    blur_method: str = "pixelate"  # one of blur.BLUR_METHODS or effects.EFFECT_METHODS
    padding: float = 0.05        # fraction of face size added on each side
    blur_strength: float = 1.0   # Gaussian only
    # Pixelate only: roughly how many blocks across your face. Measured: at 16+ blocks SFace
    # could still recognize the pixelated face (similarity up to 0.56); at <=14 it never did.
    pixel_blocks: int = 14
    draw_boxes: bool = True


# Only change the pixel size when the ideal size drifts this far from the current one.
# Recomputing it every frame (face width 241px → 15px blocks, 239px → 14px) would
# reshuffle the whole grid on tiny size wobbles: the same shimmer as an unanchored grid.
_BLOCK_SIZE_TOLERANCE = 0.15

# Above this many blocks across, a face recognizer may still identify the pixelated face.
MAX_PRIVATE_PIXEL_BLOCKS = 14


@dataclass
class FrameResult:
    image: np.ndarray                      # the frame to show/save
    candidates: list[Candidate]
    track: TrackResult
    blurred_box: tuple[int, int, int, int] | None = None  # padded area actually hidden
    notes: list[str] = field(default_factory=list)


class FaceBlurPipeline:
    def __init__(
        self,
        detector: FaceDetector,
        recognizer: FaceRecognizer,
        references: np.ndarray,
        settings: PipelineSettings | None = None,
        tracker: MyFaceTracker | None = None,
    ) -> None:
        self.detector = detector
        self.recognizer = recognizer
        self.references = references
        self.settings = settings or PipelineSettings()
        self.tracker = tracker or MyFaceTracker()
        self._block_size: int | None = None
        self._block_size_for: int | None = None  # pixel_blocks setting the size was computed for
        self.ascii = AsciiRenderer()  # remembers each cell across frames, so characters don't flicker
        self.effects = FaceEffects()  # remembers your pose and colours across frames

    def _stable_block_size(self, face_width: int) -> int:
        ideal = max(face_width // max(self.settings.pixel_blocks, 1), 2)
        setting_changed = self._block_size_for != self.settings.pixel_blocks
        if (
            self._block_size is None
            or setting_changed
            or abs(ideal - self._block_size) > _BLOCK_SIZE_TOLERANCE * self._block_size
        ):
            self._block_size = ideal
            self._block_size_for = self.settings.pixel_blocks
        return self._block_size

    def process(self, frame_bgr: np.ndarray, mirror: bool = False) -> FrameResult:
        """Process one frame. The input is not modified.

        All detection/recognition happens on the original orientation (see Stage 2 for
        why); mirror=True only flips the output for a natural selfie view.
        """
        candidates = self._recognize(frame_bgr)
        track = self.tracker.update(candidates)

        output = frame_bgr.copy()
        blurred_box = None
        if track.box is None:
            self._block_size = None
            self.ascii.reset()
            self.effects.reset()
        elif self.settings.blur_method in EFFECT_METHODS:
            s = self.settings
            blurred_box = self.effects.render(output, s.blur_method, track.box, track.tracked, s.padding)
        else:
            s = self.settings
            blurred_box = anonymize_region(
                output, track.box, s.blur_method, s.padding, s.blur_strength,
                block_size=self._stable_block_size(track.box[2]),
                ascii_renderer=self.ascii,
            )
        if mirror:
            output = cv2.flip(output, 1)
        if self.settings.draw_boxes:
            self._draw(output, candidates, track, mirror, frame_bgr.shape[1])
        return FrameResult(output, candidates, track, blurred_box)

    def _recognize(self, frame_bgr: np.ndarray) -> list[Candidate]:
        faces = self.detector.detect(frame_bgr)
        if len(self.references) == 0:
            return [Candidate(face, None, False) for face in faces]
        threshold = self.settings.match_threshold
        candidates = []
        for face in faces:
            embedding = self.recognizer.embed(frame_bgr, face)
            similarity = best_similarity(embedding, self.references)
            candidates.append(Candidate(face, similarity, similarity >= threshold, embedding))
        return candidates

    def _draw(self, image, candidates, track: TrackResult, mirror: bool, width: int) -> None:
        def place(box):
            return mirror_box(box, width) if mirror else box

        for candidate in candidates:
            if candidate.face is track.tracked:
                continue  # drawn below as YOU
            label = "?" if candidate.similarity is None else f"{candidate.similarity:.2f}"
            draw_labeled_box(image, place(candidate.face.box), label, OTHER_COLOR)

        if track.box is not None:
            similarity = next((c.similarity for c in candidates if c.face is track.tracked), None)
            label = "YOU (coasting)" if track.state == "coasting" else f"YOU {similarity or 0:.2f}"
            draw_labeled_box(image, place(track.box), label, ME_COLOR)
