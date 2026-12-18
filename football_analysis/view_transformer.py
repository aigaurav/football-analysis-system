"""Perspective transform from image pixels to pitch metres.

Four reference points on the pitch (image trapezoid) are mapped to a rectangle
of known real-world size. Any point inside the trapezoid can then be converted
to metres, which makes distances and speeds physically meaningful.
"""
from __future__ import annotations

import cv2
import numpy as np

from .config import PitchConfig


class ViewTransformer:
    def __init__(self, cfg: PitchConfig | None = None, frame_size: tuple[int, int] | None = None):
        cfg = cfg or PitchConfig()
        vertices = np.array(cfg.pixel_vertices, dtype=np.float32)
        if vertices.shape != (4, 2):
            raise ValueError("pitch.pixel_vertices must be four [x, y] points")
        if frame_size is not None:
            ref_w, ref_h = cfg.reference_size
            vertices = vertices * np.array([frame_size[0] / ref_w, frame_size[1] / ref_h], dtype=np.float32)
        self.pixel_vertices = vertices
        # Order: bottom-left, top-left, top-right, bottom-right.
        self.target_vertices = np.array(
            [[0, cfg.width_m], [0, 0], [cfg.length_m, 0], [cfg.length_m, cfg.width_m]], dtype=np.float32
        )
        self.matrix = cv2.getPerspectiveTransform(self.pixel_vertices, self.target_vertices)

    def contains(self, point: tuple[float, float]) -> bool:
        return cv2.pointPolygonTest(self.pixel_vertices, (float(point[0]), float(point[1])), False) >= 0

    def transform_point(self, point: tuple[float, float]) -> tuple[float, float] | None:
        """Pixel -> metres, or None when the point is outside the calibrated area."""
        if not self.contains(point):
            return None
        src = np.array([[point]], dtype=np.float32)
        x, y = cv2.perspectiveTransform(src, self.matrix)[0, 0]
        return float(x), float(y)
