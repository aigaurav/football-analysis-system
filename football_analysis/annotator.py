"""Draws the analysis on top of each frame."""
from __future__ import annotations

import cv2
import numpy as np

from .geometry import bbox_center, bbox_width

FONT = cv2.FONT_HERSHEY_SIMPLEX
REFEREE_COLOR = (0, 255, 255)
BALL_COLOR = (0, 255, 0)
HOLDER_COLOR = (0, 0, 255)


def _text_color(bgr) -> tuple[int, int, int]:
    b, g, r = bgr
    return (0, 0, 0) if 0.114 * b + 0.587 * g + 0.299 * r > 140 else (255, 255, 255)


class Annotator:
    def __init__(self, frame_size: tuple[int, int], team_colors: dict[int, tuple[int, int, int]]):
        self.w, self.h = frame_size
        self.s = self.h / 1080.0            # all sizes are designed at 1080p
        self.team_colors = team_colors

    def _px(self, value: float) -> int:
        return max(1, int(round(value * self.s)))

    # ------------------------------------------------------------- primitives
    def ellipse(self, frame, bbox, color, label: str | None = None) -> None:
        x_center, _ = bbox_center(bbox)
        y2 = int(bbox[3])
        width = min(max(bbox_width(bbox), self._px(24)), self._px(70))
        cv2.ellipse(
            frame, (int(x_center), y2), (int(width), int(0.35 * width)),
            0.0, -45, 235, color, self._px(2), cv2.LINE_4,
        )
        if label is None:
            return
        scale = 0.5 * self.s
        (tw, th), _ = cv2.getTextSize(label, FONT, scale, self._px(2))
        rw, rh = tw + self._px(12), th + self._px(10)
        x1, y1 = int(x_center - rw / 2), y2 + self._px(6)
        cv2.rectangle(frame, (x1, y1), (x1 + rw, y1 + rh), color, cv2.FILLED)
        cv2.putText(
            frame, label, (x1 + self._px(6), y1 + rh - self._px(5)),
            FONT, scale, _text_color(color), self._px(2), cv2.LINE_AA,
        )

    def triangle(self, frame, bbox, color) -> None:
        x, _ = bbox_center(bbox)
        y = int(bbox[1]) - self._px(4)
        half, height = self._px(10), self._px(20)
        pts = np.array([[x, y], [x - half, y - height], [x + half, y - height]], dtype=np.int32)
        cv2.drawContours(frame, [pts], 0, color, cv2.FILLED)
        cv2.drawContours(frame, [pts], 0, (0, 0, 0), self._px(2))

    def _panel(self, frame, x1, y1, x2, y2, alpha=0.55) -> None:
        roi = frame[y1:y2, x1:x2]
        overlay = np.full_like(roi, 20)
        cv2.addWeighted(overlay, alpha, roi, 1 - alpha, 0, roi)

    def _put(self, frame, text, x, y, scale=0.7, color=(255, 255, 255), thickness=2) -> None:
        cv2.putText(frame, text, (x, y), FONT, scale * self.s, color, self._px(thickness), cv2.LINE_AA)

    # ------------------------------------------------------------------ frame
    def draw(
        self,
        frame: np.ndarray,
        players: dict[int, dict],
        referees: dict[int, dict],
        ball: dict | None,
        holder: int | None,
        team_by_track: dict[int, int],
        speeds: dict[int, float],
        distances: dict[int, float],
        control_share: dict[int, float],
        pass_counts: dict[int, int],
        camera_offset: tuple[float, float],
    ) -> np.ndarray:
        out = frame.copy()

        for obj in referees.values():
            self.ellipse(out, obj["bbox"], REFEREE_COLOR)

        for tid, obj in players.items():
            color = self.team_colors.get(team_by_track.get(tid, 0), (200, 200, 200))
            label = f"GK {tid}" if obj.get("is_goalkeeper") else str(tid)
            self.ellipse(out, obj["bbox"], color, label)
            if tid == holder:
                self.triangle(out, obj["bbox"], HOLDER_COLOR)
            if tid in speeds:
                x, _ = bbox_center(obj["bbox"])
                y = int(obj["bbox"][3]) + self._px(46)
                for line in (f"{speeds[tid]:.1f} km/h", f"{distances.get(tid, 0.0):.1f} m"):
                    (tw, _), _ = cv2.getTextSize(line, FONT, 0.45 * self.s, self._px(1))
                    cv2.putText(out, line, (int(x - tw / 2), y), FONT, 0.45 * self.s, (0, 0, 0), self._px(3), cv2.LINE_AA)
                    cv2.putText(out, line, (int(x - tw / 2), y), FONT, 0.45 * self.s, (255, 255, 255), self._px(1), cv2.LINE_AA)
                    y += self._px(18)

        if ball is not None:
            self.triangle(out, ball["bbox"], BALL_COLOR)

        self._draw_possession(out, control_share, pass_counts)
        self._draw_camera(out, camera_offset)
        return out

    def _draw_possession(self, frame, share, pass_counts) -> None:
        w, h = self._px(470), self._px(150)
        x2, y2 = self.w - self._px(30), self.h - self._px(30)
        x1, y1 = x2 - w, y2 - h
        self._panel(frame, x1, y1, x2, y2)
        pad = self._px(18)
        self._put(frame, "BALL POSSESSION", x1 + pad, y1 + self._px(32), 0.6, (220, 220, 220))

        # Split bar in the two team colours.
        bx1, bx2 = x1 + pad, x2 - pad
        by1, by2 = y1 + self._px(48), y1 + self._px(76)
        total = share.get(1, 0.0) + share.get(2, 0.0)
        split = bx1 + int((bx2 - bx1) * (share.get(1, 0.0) / total if total else 0.5))
        cv2.rectangle(frame, (bx1, by1), (split, by2), self.team_colors[1], cv2.FILLED)
        cv2.rectangle(frame, (split, by1), (bx2, by2), self.team_colors[2], cv2.FILLED)
        cv2.rectangle(frame, (bx1, by1), (bx2, by2), (20, 20, 20), self._px(1))

        left = f"Team 1  {share.get(1, 0.0) * 100:.0f}%"
        right = f"Team 2  {share.get(2, 0.0) * 100:.0f}%"
        (rw, _), _ = cv2.getTextSize(right, FONT, 0.6 * self.s, self._px(2))
        self._put(frame, left, bx1, y1 + self._px(106), 0.6)
        self._put(frame, right, bx2 - rw, y1 + self._px(106), 0.6)
        p_left = f"Passes {pass_counts.get(1, 0)}"
        p_right = f"Passes {pass_counts.get(2, 0)}"
        (pw, _), _ = cv2.getTextSize(p_right, FONT, 0.5 * self.s, self._px(1))
        self._put(frame, p_left, bx1, y1 + self._px(134), 0.5, (200, 200, 200), 1)
        self._put(frame, p_right, bx2 - pw, y1 + self._px(134), 0.5, (200, 200, 200), 1)

    def _draw_camera(self, frame, offset) -> None:
        x1, y1 = self._px(30), self._px(30)
        x2, y2 = x1 + self._px(330), y1 + self._px(86)
        self._panel(frame, x1, y1, x2, y2)
        self._put(frame, f"Camera X: {offset[0]:+7.1f} px", x1 + self._px(16), y1 + self._px(34), 0.6)
        self._put(frame, f"Camera Y: {offset[1]:+7.1f} px", x1 + self._px(16), y1 + self._px(68), 0.6)
