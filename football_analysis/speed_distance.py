"""Per-player speed (km/h) and cumulative distance (m) from pitch positions."""
from __future__ import annotations

from collections import defaultdict

import numpy as np
import pandas as pd

from .config import SpeedConfig

Position = tuple[float, float]


def compute_speed_and_distance(
    positions: list[dict[int, Position | None]], fps: float, cfg: SpeedConfig | None = None
) -> tuple[list[dict[int, float]], list[dict[int, float]]]:
    """``positions[frame][track_id]`` is a pitch position in metres or None.

    Returns ``(speeds, distances)``, both ``[frame][track_id]``. Speed is
    measured over fixed windows of ``window_frames``; windows where the player
    is not inside the calibrated area at both ends are skipped.
    """
    cfg = cfg or SpeedConfig()
    n = len(positions)
    speeds: list[dict[int, float]] = [{} for _ in range(n)]
    distances: list[dict[int, float]] = [{} for _ in range(n)]

    frames_of: dict[int, list[int]] = defaultdict(list)
    for i, frame in enumerate(positions):
        for tid in frame:
            frames_of[tid].append(i)

    for tid, frames in frames_of.items():
        xy = np.full((n, 2), np.nan)
        for i in frames:
            if positions[i][tid] is not None:
                xy[i] = positions[i][tid]
        if cfg.smooth_frames > 1:
            xy = (
                pd.DataFrame(xy)
                .rolling(cfg.smooth_frames, center=True, min_periods=1)
                .mean()
                .where(~np.isnan(xy))     # never invent positions for missing frames
                .to_numpy()
            )

        # Displacement over fixed windows.
        windows: list[tuple[int, int, float]] = []          # (start, end, km/h)
        for start in range(frames[0], frames[-1], cfg.window_frames):
            end = min(start + cfg.window_frames, frames[-1])
            if end == start or np.isnan(xy[start]).any() or np.isnan(xy[end]).any():
                continue
            metres = float(np.hypot(*(xy[end] - xy[start])))
            kmh = metres / ((end - start) / fps) * 3.6
            if kmh > cfg.max_speed_kmh:
                continue   # tracking glitch (id switch, box jump)
            windows.append((start, end, kmh))
        if not windows:
            continue

        # A box that jumps while two players cross shows up as a one-window
        # spike (12 -> 32 -> 12 km/h). Nobody accelerates like that, so a
        # running median removes it while keeping real sprints.
        kmh = pd.Series([w[2] for w in windows])
        if cfg.median_windows > 1:
            kmh = kmh.rolling(cfg.median_windows, center=True, min_periods=1).median()

        present = set(frames)
        total = 0.0
        for (start, end, _), speed in zip(windows, kmh):
            total += speed / 3.6 * ((end - start) / fps)
            last = end + 1 if end == frames[-1] else end
            for i in range(start, last):
                if i in present:
                    speeds[i][tid] = float(speed)
                    distances[i][tid] = total
    return speeds, distances
