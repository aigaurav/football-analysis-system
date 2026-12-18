"""Configuration: defaults live here, a YAML file can override any of them."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any

import yaml


@dataclass
class DetectionConfig:
    weights: str = "models/best.pt"
    imgsz: int = 1280
    batch: int = 4
    device: str | None = None       # None = auto (cuda > mps > cpu)
    ball_conf: float = 0.15         # the ball is small and blurry: accept weaker hits
    nms_iou: float = 0.5


@dataclass
class TrackingConfig:
    track_high_thresh: float = 0.30  # confident person detections, matched first
    track_low_thresh: float = 0.10   # weaker ones can only extend an existing track
    new_track_thresh: float = 0.40   # confidence needed to start a new track
    track_buffer_s: float = 1.8      # seconds a lost track is kept alive
    match_thresh: float = 0.80
    fuse_score: bool = False         # match on box overlap only: steadier ids for small players
    min_track_frames: int = 8       # shorter tracks are discarded as noise
    stitch_gap_s: float = 1.2       # rejoin a track that reappears at the same spot within this time


@dataclass
class BallConfig:
    max_gap_frames: int = 25        # interpolate across gaps up to this long
    max_speed_px: float = 90.0      # per frame at 1080p; faster jumps are false positives
    possession_distance_px: float = 70.0   # at 1080p, scaled with frame height
    min_possession_frames: int = 6  # shorter touches do not count as a possession


@dataclass
class TeamConfig:
    samples_per_track: int = 12     # jersey colour samples collected per player
    min_cluster_share: float = 0.2  # a "team" smaller than this is an outlier group, not a team
    max_color_distance: float = 60.0  # CIELAB distance beyond which a track matches neither kit
    sample_every: int = 4           # frames between samples of the same player


@dataclass
class CameraConfig:
    max_features: int = 480         # background corners per keyframe
    grid: list[int] = field(default_factory=lambda: [3, 4])   # rows, cols the corners are spread over
    min_points: int = 20            # fewer tracked corners than this: start over
    rekey_ratio: float = 0.5        # new keyframe when this share of corners is lost
    ransac_px: float = 2.0          # RANSAC reprojection tolerance


@dataclass
class PitchConfig:
    """Four image points (in the first frame) and the pitch rectangle they map to.

    The defaults are calibrated for the sample clip ``08fd33_4.mp4``: the
    trapezoid covers a strip of the pitch 68 m wide (touchline to touchline)
    and 23.32 m long. Re-calibrate ``pixel_vertices`` for other camera setups.
    """
    pixel_vertices: list[list[float]] = field(
        default_factory=lambda: [[110, 1035], [265, 275], [910, 260], [1640, 915]]
    )
    width_m: float = 68.0
    length_m: float = 23.32
    reference_size: list[int] = field(default_factory=lambda: [1920, 1080])


@dataclass
class SpeedConfig:
    window_frames: int = 5          # speed is measured over this many frames
    smooth_frames: int = 5          # moving-average on positions before measuring
    max_speed_kmh: float = 40.0     # above this is a tracking glitch, not a sprint
    median_windows: int = 5         # running median over this many windows removes spikes


@dataclass
class Config:
    detection: DetectionConfig = field(default_factory=DetectionConfig)
    tracking: TrackingConfig = field(default_factory=TrackingConfig)
    ball: BallConfig = field(default_factory=BallConfig)
    team: TeamConfig = field(default_factory=TeamConfig)
    camera: CameraConfig = field(default_factory=CameraConfig)
    pitch: PitchConfig = field(default_factory=PitchConfig)
    speed: SpeedConfig = field(default_factory=SpeedConfig)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _merge(obj: Any, overrides: dict[str, Any], where: str) -> None:
    known = {f.name for f in fields(obj)}
    for key, value in overrides.items():
        if key not in known:
            raise KeyError(f"Unknown config key '{where}{key}'")
        current = getattr(obj, key)
        if is_dataclass(current):
            _merge(current, value or {}, f"{where}{key}.")
        else:
            setattr(obj, key, value)


def load_config(path: str | Path | None = None) -> Config:
    cfg = Config()
    if path is not None:
        data = yaml.safe_load(Path(path).read_text()) or {}
        _merge(cfg, data, "")
    return cfg
