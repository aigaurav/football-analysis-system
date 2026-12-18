"""Camera-motion compensation with optical flow and homographies.

Broadcast cameras follow the play, so a player's pixel displacement mixes
their own movement with the camera's. A broadcast camera sits on a tripod: it
pans, tilts and zooms but does not move, and for such a camera any two frames
are related by a *homography* that holds for the entire scene.

For every frame we estimate the homography that maps its pixels back into the
first frame's coordinates:

1. Background corners (everything outside the player boxes) are picked on a
   grid so they cover the whole image.
2. They are followed frame to frame with Lucas-Kanade optical flow.
3. RANSAC fits a homography between their current positions and their
   positions in the last keyframe; points on moving things (players,
   animated ad boards) are rejected as outliers.
4. When too many points are lost, the current frame becomes the new keyframe
   and the transforms are chained.
"""
from __future__ import annotations

import cv2
import numpy as np

from .config import CameraConfig


class CameraMotionEstimator:
    def __init__(self, cfg: CameraConfig | None = None):
        self.cfg = cfg or CameraConfig()
        self._prev_gray: np.ndarray | None = None
        self._key_pts: np.ndarray | None = None      # positions in the keyframe
        self._cur_pts: np.ndarray | None = None      # same points, tracked into the previous frame
        self._initial_count = 0
        self._key_to_first = np.eye(3)               # keyframe -> first frame
        self._last = np.eye(3)                       # previous frame -> first frame
        self._lk = dict(
            winSize=(21, 21),
            maxLevel=3,
            criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 20, 0.03),
        )

    def _detect(self, gray: np.ndarray, exclude_boxes) -> np.ndarray:
        """Corners spread over a grid, avoiding the (moving) people."""
        h, w = gray.shape
        mask = np.full((h, w), 255, dtype=np.uint8)
        for x1, y1, x2, y2 in exclude_boxes:
            pad = 10
            mask[max(int(y1) - pad, 0) : min(int(y2) + pad, h), max(int(x1) - pad, 0) : min(int(x2) + pad, w)] = 0
        rows, cols = self.cfg.grid
        per_cell = max(self.cfg.max_features // (rows * cols), 4)
        points = []
        for r in range(rows):
            for c in range(cols):
                y1, y2 = r * h // rows, (r + 1) * h // rows
                x1, x2 = c * w // cols, (c + 1) * w // cols
                found = cv2.goodFeaturesToTrack(
                    gray[y1:y2, x1:x2], maxCorners=per_cell, qualityLevel=0.05, minDistance=14,
                    blockSize=7, mask=mask[y1:y2, x1:x2],
                )
                if found is not None:
                    points.append(found.reshape(-1, 2) + np.array([x1, y1], dtype=np.float32))
        if not points:
            return np.empty((0, 2), dtype=np.float32)
        return np.concatenate(points).astype(np.float32)

    def _new_keyframe(self, gray: np.ndarray, exclude_boxes, key_to_first: np.ndarray) -> None:
        pts = self._detect(gray, exclude_boxes)
        self._key_pts, self._cur_pts = pts.copy(), pts.copy()
        self._initial_count = len(pts)
        self._key_to_first = key_to_first
        self._prev_gray = gray

    def update(self, frame: np.ndarray, exclude_boxes=()) -> np.ndarray:
        """Return the 3x3 homography mapping this frame's pixels to the first frame's."""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        if self._prev_gray is None:
            self._new_keyframe(gray, exclude_boxes, np.eye(3))
            return self._last.copy()
        if len(self._cur_pts) < self.cfg.min_points:
            self._new_keyframe(gray, exclude_boxes, self._last)
            return self._last.copy()

        new_pts, status, _ = cv2.calcOpticalFlowPyrLK(
            self._prev_gray, gray, self._cur_pts.reshape(-1, 1, 2), None, **self._lk
        )
        new_pts = new_pts.reshape(-1, 2)
        h, w = gray.shape
        good = (
            (status.reshape(-1) == 1)
            & (new_pts[:, 0] >= 0) & (new_pts[:, 0] < w) & (new_pts[:, 1] >= 0) & (new_pts[:, 1] < h)
        )
        self._key_pts, self._cur_pts = self._key_pts[good], new_pts[good]
        self._prev_gray = gray

        if len(self._cur_pts) < self.cfg.min_points:
            # Lost the background (cut, heavy blur): hold the last transform and restart.
            self._new_keyframe(gray, exclude_boxes, self._last)
            return self._last.copy()

        cur_to_key, inliers = cv2.findHomography(self._cur_pts, self._key_pts, cv2.RANSAC, self.cfg.ransac_px)
        if cur_to_key is None:
            self._new_keyframe(gray, exclude_boxes, self._last)
            return self._last.copy()
        inliers = inliers.reshape(-1).astype(bool)
        # Drop outliers for good: they sit on something that moves.
        self._key_pts, self._cur_pts = self._key_pts[inliers], self._cur_pts[inliers]

        total = self._key_to_first @ cur_to_key
        total /= total[2, 2]
        self._last = total
        if len(self._cur_pts) < self.cfg.rekey_ratio * self._initial_count:
            self._new_keyframe(gray, exclude_boxes, total)
        return total.copy()


def adjust_position(position: tuple[float, float], to_first: np.ndarray) -> tuple[float, float]:
    """Map a pixel position into the first frame's coordinates."""
    x, y = position
    px = to_first[0, 0] * x + to_first[0, 1] * y + to_first[0, 2]
    py = to_first[1, 0] * x + to_first[1, 1] * y + to_first[1, 2]
    pw = to_first[2, 0] * x + to_first[2, 1] * y + to_first[2, 2]
    return float(px / pw), float(py / pw)


def camera_shift(to_first: np.ndarray, frame_size: tuple[int, int]) -> tuple[float, float]:
    """How far the scene at the image centre has moved since the first frame (px)."""
    cx, cy = frame_size[0] / 2.0, frame_size[1] / 2.0
    x0, y0 = adjust_position((cx, cy), to_first)
    return cx - x0, cy - y0
