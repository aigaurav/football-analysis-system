"""Object detection (YOLOv8) + multi-object tracking (ByteTrack).

Output format, one entry per frame:

    people[frame] = {track_id: {"bbox": [x1, y1, x2, y2], "cls": "player", "conf": 0.91}}
    ball[frame]   = {"bbox": [x1, y1, x2, y2], "conf": 0.6} or None
"""
from __future__ import annotations

from collections import Counter, defaultdict
from types import SimpleNamespace
from typing import Iterable

import numpy as np
import pandas as pd
import torch
from ultralytics import YOLO
from ultralytics.engine.results import Boxes
from ultralytics.trackers.byte_tracker import BYTETracker

from .config import BallConfig, DetectionConfig, TrackingConfig
from .camera_motion import adjust_position
from .geometry import bbox_center, foot_position

# Model class name -> role used by the pipeline. The COCO names let a stock
# ``yolov8*.pt`` checkpoint work as a (weaker) drop-in for the fine-tuned model.
ROLE_OF_CLASS = {
    "ball": "ball", "sports ball": "ball", "football": "ball",
    "player": "player", "person": "player",
    "goalkeeper": "goalkeeper",
    "referee": "referee",
}
PERSON_ROLES = ["player", "goalkeeper", "referee"]


def pick_device(requested: str | None = None) -> str:
    if requested:
        return requested
    if torch.cuda.is_available():
        return "0"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def class_agnostic_nms(boxes: np.ndarray, scores: np.ndarray, iou_thresh: float) -> np.ndarray:
    """Indices kept after NMS that ignores class labels.

    A person is sometimes detected twice, e.g. as both "player" and
    "goalkeeper"; this keeps only the more confident box.
    """
    if len(boxes) == 0:
        return np.empty(0, dtype=int)
    order = np.argsort(-scores)
    areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    keep: list[int] = []
    while order.size:
        i = order[0]
        keep.append(int(i))
        rest = order[1:]
        xx1 = np.maximum(boxes[i, 0], boxes[rest, 0])
        yy1 = np.maximum(boxes[i, 1], boxes[rest, 1])
        xx2 = np.minimum(boxes[i, 2], boxes[rest, 2])
        yy2 = np.minimum(boxes[i, 3], boxes[rest, 3])
        inter = np.clip(xx2 - xx1, 0, None) * np.clip(yy2 - yy1, 0, None)
        iou = inter / (areas[i] + areas[rest] - inter + 1e-9)
        order = rest[iou <= iou_thresh]
    return np.array(keep, dtype=int)


class ObjectTracker:
    def __init__(self, det_cfg: DetectionConfig, track_cfg: TrackingConfig, fps: float = 25.0):
        self.cfg = det_cfg
        self.device = pick_device(det_cfg.device)
        self.model = YOLO(det_cfg.weights)
        self.roles = {i: ROLE_OF_CLASS.get(str(n).lower()) for i, n in self.model.names.items()}
        if "ball" not in self.roles.values() or "player" not in self.roles.values():
            raise ValueError(
                f"Model classes {list(self.model.names.values())} contain no player/ball class"
            )
        self.track_low_thresh = track_cfg.track_low_thresh
        self.byte = BYTETracker(
            SimpleNamespace(
                tracker_type="bytetrack",
                track_high_thresh=track_cfg.track_high_thresh,
                track_low_thresh=track_cfg.track_low_thresh,
                new_track_thresh=track_cfg.new_track_thresh,
                track_buffer=max(1, int(round(track_cfg.track_buffer_s * fps))),
                match_thresh=track_cfg.match_thresh,
                fuse_score=track_cfg.fuse_score,
            )
        )

    # ------------------------------------------------------------------ detect
    def detect(self, frames: list[np.ndarray]) -> list[tuple[np.ndarray, np.ndarray, list[str]]]:
        """Run the detector on a batch. Returns (boxes_xyxy, conf, roles) per frame."""
        min_conf = min(self.cfg.ball_conf, self.track_low_thresh)
        results = self.model.predict(
            frames, conf=min_conf, imgsz=self.cfg.imgsz, device=self.device, verbose=False
        )
        out = []
        for r in results:
            boxes = r.boxes.xyxy.cpu().numpy().astype(np.float32)
            conf = r.boxes.conf.cpu().numpy().astype(np.float32)
            roles = [self.roles.get(int(c)) for c in r.boxes.cls.cpu().numpy()]
            out.append((boxes, conf, roles))
        return out

    # ------------------------------------------------------------------- track
    def update(self, frame: np.ndarray, detection: tuple[np.ndarray, np.ndarray, list[str]]):
        """Feed one frame's detections to ByteTrack.

        Returns ``(people, ball)`` in the format described in the module docstring.
        """
        boxes, conf, roles = detection
        roles_arr = np.array(roles, dtype=object)

        # Ball: no tracker needed, there is only one. Keep the most confident hit.
        ball = None
        ball_idx = np.flatnonzero((roles_arr == "ball") & (conf >= self.cfg.ball_conf))
        if ball_idx.size:
            best = ball_idx[np.argmax(conf[ball_idx])]
            ball = {"bbox": boxes[best].tolist(), "conf": float(conf[best])}

        # People: every role goes through one tracker so that a player briefly
        # misclassified as a referee keeps the same track id.
        person_idx = np.flatnonzero(np.isin(roles_arr, PERSON_ROLES))
        keep = class_agnostic_nms(boxes[person_idx], conf[person_idx], self.cfg.nms_iou)
        person_idx = person_idx[keep]
        role_ids = np.array([PERSON_ROLES.index(roles[i]) for i in person_idx], dtype=np.float32)
        data = np.concatenate(
            [boxes[person_idx], conf[person_idx, None], role_ids[:, None]], axis=1
        ).reshape(-1, 6)
        tracked = self.byte.update(Boxes(data, frame.shape[:2]), frame)

        people: dict[int, dict] = {}
        for row in tracked:
            x1, y1, x2, y2, track_id, score, cls_id = row[:7]
            people[int(track_id)] = {
                "bbox": [float(x1), float(y1), float(x2), float(y2)],
                "cls": PERSON_ROLES[int(cls_id)],
                "conf": float(score),
            }
        return people, ball


# ---------------------------------------------------------------- post-process
def stitch_tracks(people: list[dict[int, dict]], camera: list | None = None, max_gap: int = 30,
                  base_px: float = 25.0, px_per_frame: float = 6.0, scale: float = 1.0):
    """Join track fragments that are obviously the same person.

    When the tracker loses someone for a moment (occlusion, a missed
    detection) they come back under a new id. A track that starts within
    ``max_gap`` frames of another one ending, at nearly the same spot on the
    pitch, continues it. Positions are compared in first-frame coordinates
    (``camera`` holds the per-frame homographies), so a panning camera does
    not matter. Returns ``(people, merged_into)``.
    """
    def ground(i: int, bbox) -> np.ndarray:
        pos = foot_position(bbox)
        return np.array(adjust_position(pos, camera[i]) if camera is not None else pos)

    first: dict[int, tuple[int, np.ndarray]] = {}
    last: dict[int, tuple[int, np.ndarray]] = {}
    for i, frame in enumerate(people):
        for tid, obj in frame.items():
            pos = ground(i, obj["bbox"])
            first.setdefault(tid, (i, pos))
            last[tid] = (i, pos)

    merged_into: dict[int, int] = {}
    open_ends = {}                                   # root id -> (last frame, last position)
    for tid in sorted(first, key=lambda t: first[t][0]):
        start, pos = first[tid]
        best, best_dist = None, None
        for root, (end, end_pos) in open_ends.items():
            gap = start - end
            if not 0 < gap <= max_gap:
                continue
            dist = float(np.linalg.norm(pos - end_pos))
            if dist <= (base_px + px_per_frame * gap) * scale and (best is None or dist < best_dist):
                best, best_dist = root, dist
        root = best if best is not None else tid
        if best is not None:
            merged_into[tid] = best
        open_ends[root] = last[tid]

    if not merged_into:
        return people, merged_into
    stitched = [{merged_into.get(tid, tid): obj for tid, obj in frame.items()} for frame in people]
    return stitched, merged_into


def resolve_roles(people: list[dict[int, dict]], min_track_frames: int = 1):
    """Give each track a single role by majority vote and drop very short tracks.

    Per-frame classification flickers (player <-> goalkeeper <-> referee). A
    track is the same person throughout, so the most frequent label wins.

    Returns ``(players, referees, new_id)``; ``players`` holds outfield players
    and goalkeepers, with ``is_goalkeeper`` set on the latter, and ``new_id``
    maps the tracker's raw ids to the compact ids used from here on.
    """
    votes: dict[int, Counter] = defaultdict(Counter)
    for frame in people:
        for tid, obj in frame.items():
            votes[tid][obj["cls"]] += 1
    # Renumber the surviving tracks 1..N in order of appearance: the tracker's
    # own counter also counts every short-lived false track, so raw ids climb fast.
    new_id: dict[int, int] = {}
    role_by_track: dict[int, str] = {}
    for frame in people:
        for tid in frame:
            if tid not in new_id and sum(votes[tid].values()) >= min_track_frames:
                new_id[tid] = len(new_id) + 1
                role_by_track[new_id[tid]] = votes[tid].most_common(1)[0][0]

    players: list[dict[int, dict]] = []
    referees: list[dict[int, dict]] = []
    for frame in people:
        p, r = {}, {}
        for raw_id, obj in frame.items():
            tid = new_id.get(raw_id)
            if tid is None:
                continue
            role = role_by_track[tid]
            entry = {"bbox": obj["bbox"]}
            if role == "referee":
                r[tid] = entry
            else:
                entry["is_goalkeeper"] = role == "goalkeeper"
                p[tid] = entry
        players.append(p)
        referees.append(r)
    return players, referees, new_id


def clean_ball_track(ball: list[dict | None], cfg: BallConfig, scale: float = 1.0) -> list[dict | None]:
    """Remove teleporting false positives, then interpolate short gaps.

    ``scale`` is frame_height / 1080 so pixel thresholds follow the resolution.
    Interpolated entries carry ``"interpolated": True``.
    """
    n = len(ball)
    max_speed = cfg.max_speed_px * scale

    # 1) Outlier rejection: a detection must be reachable from the last accepted
    #    one. Long gaps relax the limit, so the chain re-anchors after a real
    #    long pass instead of rejecting the ball forever.
    accepted: list[dict | None] = [None] * n
    last_pos, last_frame = None, None
    for i, det in enumerate(ball):
        if det is None:
            continue
        pos = bbox_center(det["bbox"])
        if last_pos is not None:
            gap = i - last_frame
            dist = float(np.hypot(pos[0] - last_pos[0], pos[1] - last_pos[1]))
            if dist > max_speed * gap and gap <= cfg.max_gap_frames and det["conf"] < 0.5:
                continue
        accepted[i] = det
        last_pos, last_frame = pos, i

    # 2) Linear interpolation over gaps no longer than max_gap_frames.
    rows = [d["bbox"] if d else [np.nan] * 4 for d in accepted]
    df = pd.DataFrame(rows, columns=["x1", "y1", "x2", "y2"], dtype=float)
    filled = df.interpolate(limit=cfg.max_gap_frames, limit_area="inside")
    # ``limit`` fills the first N frames of a longer gap; blank those again so a
    # long absence (ball out of frame) is not half-invented.
    is_nan = df["x1"].isna().to_numpy()
    run_start = 0
    for i in range(1, n + 1):
        if i == n or is_nan[i] != is_nan[run_start]:
            if is_nan[run_start] and (i - run_start) > cfg.max_gap_frames:
                filled.iloc[run_start:i] = np.nan
            run_start = i

    out: list[dict | None] = []
    for i in range(n):
        row = filled.iloc[i]
        if np.isnan(row["x1"]):
            out.append(None)
        elif accepted[i] is not None:
            out.append({"bbox": accepted[i]["bbox"], "conf": accepted[i]["conf"], "interpolated": False})
        else:
            out.append({"bbox": row.tolist(), "conf": 0.0, "interpolated": True})
    return out


def batched(iterable: Iterable, size: int):
    batch = []
    for item in iterable:
        batch.append(item)
        if len(batch) == size:
            yield batch
            batch = []
    if batch:
        yield batch
