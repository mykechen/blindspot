"""Map faces into a 2D "face space" radar, centred on you.

SFace turns a face into 128 numbers (an embedding). Two photos of the same person point
in nearly the same direction in that 128-D space; strangers point elsewhere. We can't
draw 128 dimensions, so the radar keeps the one thing that matters exactly and uses a
projection for the rest:

- Distance from the centre is EXACT: 1 − (best cosine similarity to your enrollment),
  the very number the app compares to the threshold. So the threshold is a circle
  (radius 1 − threshold): inside it the app treats a face as you, outside it doesn't.
- The angle is a projection onto the two directions your own enrollment samples vary
  along most (PCA of the samples, after removing their shared average direction). It
  spreads dots apart so different faces are distinguishable, but it is only a view.

Enrollment samples are placed with the same distance rule, comparing each sample against
the OTHER samples (leave-one-out), so their spread shows how consistent your enrollment is.
"""

from __future__ import annotations

import numpy as np

from facecore.recognizer import l2_normalize

MAX_RADIUS = 1.2  # strangers can score below 0; clamp so they stay on the plot


class FaceSpace:
    def __init__(self, references: np.ndarray) -> None:
        if len(references) == 0:
            raise ValueError("FaceSpace needs at least one enrolled embedding.")
        self.references = references
        self.centroid = l2_normalize(references.mean(axis=0))
        self._axes = self._projection_axes(references, self.centroid)
        self.reference_points = [self._point(e, self._leave_one_out(i)) for i, e in enumerate(references)]

    def place(self, embedding: np.ndarray) -> tuple[float, float, float]:
        """(x, y, best similarity) for a live face."""
        similarity = float(np.max(self.references @ embedding))
        x, y = self._point(embedding, similarity)
        return x, y, similarity

    def _leave_one_out(self, index: int) -> float:
        others = np.delete(self.references, index, axis=0)
        if len(others) == 0:
            return 1.0
        return float(np.max(others @ self.references[index]))

    def _point(self, embedding: np.ndarray, similarity: float) -> tuple[float, float]:
        radius = float(np.clip(1.0 - similarity, 0.0, MAX_RADIUS))
        residual = embedding - (embedding @ self.centroid) * self.centroid
        angle = float(np.arctan2(residual @ self._axes[1], residual @ self._axes[0]))
        return radius * np.cos(angle), radius * np.sin(angle)

    @staticmethod
    def _projection_axes(references: np.ndarray, centroid: np.ndarray) -> np.ndarray:
        """Two orthonormal directions, both perpendicular to the centroid."""
        residuals = references - np.outer(references @ centroid, centroid)
        axes = []
        if len(references) >= 3:
            # Rows of vt are the principal directions of the residuals, strongest first.
            _, _, vt = np.linalg.svd(residuals - residuals.mean(axis=0), full_matrices=False)
            axes = list(vt[:2])
        # Too few samples for PCA: fall back to fixed pseudo-random directions, so the
        # map is still stable from frame to frame.
        rng = np.random.default_rng(128)
        basis: list[np.ndarray] = []
        while len(basis) < 2:
            axis = axes.pop(0) if axes else rng.standard_normal(len(centroid))
            axis = axis - (axis @ centroid) * centroid
            for previous in basis:
                axis = axis - (axis @ previous) * previous
            if np.linalg.norm(axis) > 1e-6:  # skip degenerate directions
                basis.append(l2_normalize(axis))
        return np.stack(basis)
