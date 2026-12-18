"""Split players into two teams by jersey colour with K-Means.

Two levels of clustering:

1. *Per crop*: K-Means (k=2) on the pixels of a player's upper body separates
   jersey from background (grass). The cluster that owns the crop corners is
   background; the other one is the jersey colour.
2. *Per match*: K-Means (k=2) over every player's median jersey colour splits
   the players into the two teams.

Goalkeepers wear a third colour, so they are assigned to the team whose
outfield players they stand closest to.
"""
from __future__ import annotations

from collections import Counter, defaultdict

import cv2
import numpy as np
from sklearn.cluster import KMeans

from .config import TeamConfig
from .geometry import foot_position


def jersey_color(frame: np.ndarray, bbox) -> np.ndarray | None:
    """Dominant jersey colour (BGR) of the player inside ``bbox``."""
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = (int(round(v)) for v in bbox)
    x1, y1, x2, y2 = max(x1, 0), max(y1, 0), min(x2, w), min(y2, h)
    if x2 - x1 < 6 or y2 - y1 < 12:
        return None
    top_half = frame[y1 : y1 + (y2 - y1) // 2, x1:x2]
    small = cv2.resize(top_half, (24, 24), interpolation=cv2.INTER_AREA)
    pixels = small.reshape(-1, 3).astype(np.float32)

    kmeans = KMeans(n_clusters=2, init="k-means++", n_init=1, random_state=0).fit(pixels)
    labels = kmeans.labels_.reshape(24, 24)
    corners = [labels[0, 0], labels[0, -1], labels[-1, 0], labels[-1, -1]]
    background = max(set(corners), key=corners.count)
    return kmeans.cluster_centers_[1 - background]


def _to_lab(colors_bgr: np.ndarray) -> np.ndarray:
    arr = np.clip(colors_bgr, 0, 255).astype(np.uint8).reshape(-1, 1, 3)
    return cv2.cvtColor(arr, cv2.COLOR_BGR2LAB).reshape(-1, 3).astype(np.float32)


class TeamAssigner:
    def __init__(self, cfg: TeamConfig | None = None):
        self.cfg = cfg or TeamConfig()
        self.samples: dict[int, list[np.ndarray]] = defaultdict(list)
        self._last_sample: dict[int, int] = {}
        self.team_colors: dict[int, tuple[int, int, int]] = {}
        self.team_by_track: dict[int, int] = {}
        self.inferred_goalkeepers: set[int] = set()

    # ---------------------------------------------------------------- collect
    def collect(self, frame_idx: int, frame: np.ndarray, people: dict[int, dict]) -> None:
        """Sample jersey colours while the video streams past (first pass)."""
        for tid, obj in people.items():
            if len(self.samples[tid]) >= self.cfg.samples_per_track:
                continue
            last = self._last_sample.get(tid)
            if last is not None and frame_idx - last < self.cfg.sample_every:
                continue
            color = jersey_color(frame, obj["bbox"])
            if color is not None:
                self.samples[tid].append(color)
                self._last_sample[tid] = frame_idx

    # -------------------------------------------------------------------- fit
    def _two_teams(self, lab: np.ndarray, weights: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """K-Means (k=2) that is not fooled by a few odd-coloured tracks.

        A misdetected referee or a steward in a dark coat can make plain
        K-Means answer "the odd one" versus "everybody else". Teams are about
        the same size, so when one cluster is tiny it is set aside as outliers
        and the rest is clustered again. Long tracks weigh more than short ones.

        Returns ``(labels, distance_to_own_centre)`` for every row of ``lab``.
        """
        active = np.ones(len(lab), dtype=bool)
        kmeans = None
        for _ in range(4):
            kmeans = KMeans(n_clusters=2, init="k-means++", n_init=10, random_state=0)
            kmeans.fit(lab[active], sample_weight=weights[active])
            share = np.array([weights[active][kmeans.labels_ == k].sum() for k in (0, 1)]) / weights[active].sum()
            small = int(np.argmin(share))
            if share[small] >= self.cfg.min_cluster_share or active.sum() <= 4:
                break
            idx = np.flatnonzero(active)
            active[idx[kmeans.labels_ == small]] = False
        distances = kmeans.transform(lab)
        labels = distances.argmin(axis=1)
        return labels, distances.min(axis=1)

    def fit(self, players: list[dict[int, dict]]) -> dict[int, int]:
        """Assign every player track to team 1 or 2. Returns ``{track_id: team}``.

        A "player" whose colour matches neither kit is almost always a
        goalkeeper the detector labelled as an outfield player. Such tracks are
        listed in ``inferred_goalkeepers`` and, like detected goalkeepers, get
        the team they stand closest to.
        """
        goalkeepers, outfield = set(), set()
        frames_seen: Counter = Counter()
        for frame in players:
            for tid, obj in frame.items():
                (goalkeepers if obj.get("is_goalkeeper") else outfield).add(tid)
                frames_seen[tid] += 1

        colored = sorted(t for t in outfield if self.samples.get(t))
        team_by_track: dict[int, int] = {}
        if len(colored) >= 2:
            median_bgr = np.array([np.median(np.array(self.samples[t]), axis=0) for t in colored])
            weights = np.array([frames_seen[t] for t in colored], dtype=np.float64)
            lab = _to_lab(median_bgr)
            labels, dist = self._two_teams(lab, weights)
            # Stable numbering: team 1 is the lighter kit.
            lightness = [float(np.average(lab[labels == k][:, 0], weights=weights[labels == k])) for k in (0, 1)]
            order = np.argsort(lightness)[::-1]
            team_of_label = {int(order[0]): 1, int(order[1]): 2}
            self.inferred_goalkeepers = set()
            for tid, label, d in zip(colored, labels, dist):
                if d <= self.cfg.max_color_distance:
                    team_by_track[tid] = team_of_label[int(label)]
                else:
                    self.inferred_goalkeepers.add(tid)
            for label, team in team_of_label.items():
                # Display colour: the kit as seen on the longest, cleanest tracks.
                members = (labels == label) & (dist <= self.cfg.max_color_distance)
                solid = members & (weights >= np.median(weights[members]))
                self.team_colors[team] = tuple(int(c) for c in np.median(median_bgr[solid], axis=0))
        else:
            for tid in colored:
                team_by_track[tid] = 1
        self.team_colors.setdefault(1, (235, 235, 235))
        self.team_colors.setdefault(2, (60, 60, 200))

        # Goalkeepers (detected or inferred) and colourless tracks: vote by proximity to each team.
        undecided = (goalkeepers | outfield) - set(team_by_track)
        votes: dict[int, Counter] = defaultdict(Counter)
        for frame in players:
            present = [t for t in undecided if t in frame]
            if not present:
                continue
            feet = {1: [], 2: []}
            for tid, obj in frame.items():
                team = team_by_track.get(tid)
                if team in feet:
                    feet[team].append(foot_position(obj["bbox"]))
            if not feet[1] or not feet[2]:
                continue
            centroids = {t: np.mean(np.array(feet[t]), axis=0) for t in (1, 2)}
            for tid in present:
                pos = np.array(foot_position(frame[tid]["bbox"]))
                nearest = min((1, 2), key=lambda t: float(np.linalg.norm(pos - centroids[t])))
                votes[tid][nearest] += 1
        for tid in undecided:
            team_by_track[tid] = votes[tid].most_common(1)[0][0] if votes[tid] else 1

        self.team_by_track = team_by_track
        return team_by_track
