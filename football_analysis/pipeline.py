"""End-to-end pipeline.

Pass 1 (``collect``): stream the video once and gather everything that needs
pixels: detections, tracks, camera motion and jersey colour samples. The
result is cached in ``stubs/`` so re-runs skip the slow neural-network part.

Pass 2 (``render``): all remaining analysis is cheap bookkeeping on the cached
tracks; the video is streamed a second time only to draw on it.
"""
from __future__ import annotations

import hashlib
import json
import pickle
import time
from dataclasses import dataclass
from pathlib import Path

from .annotator import Annotator
from .camera_motion import CameraMotionEstimator, adjust_position, camera_shift
from .config import Config
from .geometry import foot_position
from .possession import Possession, compute_possession
from .speed_distance import compute_speed_and_distance
from .stats import player_table, save_dashboard, save_stats, team_summary
from .team_assigner import TeamAssigner
from .tracker import ObjectTracker, batched, clean_ball_track, resolve_roles, stitch_tracks
from .video_io import VideoInfo, VideoWriter, iter_frames, video_info
from .view_transformer import ViewTransformer


@dataclass
class RawTracks:
    """Everything pass 1 extracts from the pixels."""
    info: VideoInfo
    people: list[dict[int, dict]]
    ball: list[dict | None]
    camera: list                      # per frame: 3x3 homography to the first frame
    color_samples: dict[int, list]


@dataclass
class Analysis:
    info: VideoInfo
    players: list[dict[int, dict]]
    referees: list[dict[int, dict]]
    ball: list[dict | None]
    camera: list[tuple[float, float]]  # per frame: scene shift at the image centre (px)
    team_by_track: dict[int, int]
    team_colors: dict[int, tuple[int, int, int]]
    speeds: list[dict[int, float]]
    distances: list[dict[int, float]]
    possession: Possession


def _log(message: str) -> None:
    print(message, flush=True)


def _cache_key(video: Path, cfg: Config, max_frames: int | None) -> str:
    stat = video.stat()
    weights = Path(cfg.detection.weights)
    payload = {
        "video": [video.name, stat.st_size, int(stat.st_mtime)],
        "weights": [weights.name, weights.stat().st_size if weights.exists() else 0],
        "detection": [cfg.detection.imgsz, cfg.detection.ball_conf, cfg.detection.nms_iou],
        "tracking": cfg.to_dict()["tracking"],
        "team": cfg.to_dict()["team"],
        "camera": cfg.to_dict()["camera"],
        "max_frames": max_frames,
    }
    return hashlib.sha1(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:10]


def collect(video: Path, cfg: Config, max_frames: int | None = None,
            stub_dir: Path | None = None, use_stubs: bool = True) -> RawTracks:
    """Pass 1: detection, tracking, camera motion, jersey colour sampling."""
    stub = None
    if stub_dir is not None:
        stub = stub_dir / f"{video.stem}_{_cache_key(video, cfg, max_frames)}.pkl"
        if use_stubs and stub.exists():
            _log(f"[1/3] Loading cached tracks from {stub}")
            with open(stub, "rb") as f:
                return pickle.load(f)

    info = video_info(video)
    total = min(info.frame_count, max_frames) if max_frames else info.frame_count
    tracker = ObjectTracker(cfg.detection, cfg.tracking, fps=info.fps)
    camera = CameraMotionEstimator(cfg.camera)
    teams = TeamAssigner(cfg.team)
    _log(f"[1/3] Detecting and tracking {total} frames "
         f"({info.width}x{info.height} @ {info.fps:.0f} fps) on '{tracker.device}'")

    people: list[dict[int, dict]] = []
    ball: list[dict | None] = []
    offsets: list = []
    started = time.time()
    for frames in batched(iter_frames(video, max_frames), cfg.detection.batch):
        for frame, detection in zip(frames, tracker.detect(frames)):
            frame_people, frame_ball = tracker.update(frame, detection)
            idx = len(people)
            offsets.append(camera.update(frame, [p["bbox"] for p in frame_people.values()]))
            teams.collect(idx, frame, {t: p for t, p in frame_people.items() if p["cls"] != "referee"})
            people.append(frame_people)
            ball.append(frame_ball)
        done = len(people)
        if done % (cfg.detection.batch * 10) == 0 or done == total:
            rate = done / max(time.time() - started, 1e-6)
            _log(f"      {done}/{total} frames  ({rate:.1f} fps, ~{(total - done) / max(rate, 1e-6):.0f}s left)")

    raw = RawTracks(info=info, people=people, ball=ball, camera=offsets, color_samples=dict(teams.samples))
    if stub is not None:
        stub.parent.mkdir(parents=True, exist_ok=True)
        with open(stub, "wb") as f:
            pickle.dump(raw, f)
        _log(f"      cached to {stub}")
    return raw


def analyse(raw: RawTracks, cfg: Config) -> Analysis:
    """Turn raw tracks into teams, possession, speeds and distances."""
    _log("[2/3] Analysing teams, possession, speed and distance")
    info = raw.info
    scale = info.height / 1080.0

    people, merged_into = stitch_tracks(
        raw.people, raw.camera, max_gap=int(round(cfg.tracking.stitch_gap_s * info.fps)), scale=scale
    )
    players, referees, new_id = resolve_roles(people, cfg.tracking.min_track_frames)
    ball = clean_ball_track(raw.ball, cfg.ball, scale)

    teams = TeamAssigner(cfg.team)
    for raw_id, samples in raw.color_samples.items():
        tid = new_id.get(merged_into.get(raw_id, raw_id))
        if tid is not None:
            teams.samples[tid].extend(samples)
    team_by_track = teams.fit(players)
    for frame in players:
        for tid in teams.inferred_goalkeepers.intersection(frame):
            frame[tid]["is_goalkeeper"] = True

    # Pixel -> camera-compensated pixel -> pitch metres.
    transformer = ViewTransformer(cfg.pitch, (info.width, info.height))
    positions = [
        {tid: transformer.transform_point(adjust_position(foot_position(obj["bbox"]), raw.camera[i]))
         for tid, obj in frame.items()}
        for i, frame in enumerate(players)
    ]
    speeds, distances = compute_speed_and_distance(positions, info.fps, cfg.speed)

    possession = compute_possession(
        players, ball, team_by_track,
        max_distance=cfg.ball.possession_distance_px * scale,
        min_frames=cfg.ball.min_possession_frames,
    )
    return Analysis(
        info=info, players=players, referees=referees, ball=ball,
        camera=[camera_shift(h, (info.width, info.height)) for h in raw.camera],
        team_by_track=team_by_track, team_colors=teams.team_colors,
        speeds=speeds, distances=distances, possession=possession,
    )


def render(video: Path, analysis: Analysis, output: Path) -> Path:
    """Pass 2: draw the annotations and write the output video."""
    info = analysis.info
    n = len(analysis.players)
    _log(f"[3/3] Rendering {n} frames to {output}")
    annotator = Annotator((info.width, info.height), analysis.team_colors)
    passes_at = [(e["frame"], e["from_team"]) for e in analysis.possession.events if e["type"] == "pass"]

    control_counts = {1: 0, 2: 0}
    pass_counts = {1: 0, 2: 0}
    with VideoWriter(output, info.fps, info.width, info.height) as writer:
        for i, frame in enumerate(iter_frames(video, n)):
            team = analysis.possession.team_control[i]
            if team:
                control_counts[team] += 1
            for frame_no, from_team in passes_at:
                if frame_no == i:
                    pass_counts[from_team] += 1
            total = control_counts[1] + control_counts[2]
            share = {t: (control_counts[t] / total if total else 0.0) for t in (1, 2)}
            holder = analysis.possession.holder[i]
            writer.write(annotator.draw(
                frame, analysis.players[i], analysis.referees[i], analysis.ball[i],
                holder if holder in analysis.players[i] else None,
                analysis.team_by_track, analysis.speeds[i], analysis.distances[i],
                share, pass_counts, analysis.camera[i],
            ))
    return output


def run(video: str | Path, output: str | Path, cfg: Config, max_frames: int | None = None,
        stub_dir: str | Path | None = "stubs", use_stubs: bool = True) -> dict:
    """Run the whole pipeline. Returns the summary dict plus output paths."""
    video, output = Path(video), Path(output)
    raw = collect(video, cfg, max_frames, Path(stub_dir) if stub_dir else None, use_stubs)
    analysis = analyse(raw, cfg)
    render(video, analysis, output)

    info = analysis.info
    table = player_table(analysis.players, analysis.team_by_track, analysis.speeds,
                         analysis.distances, analysis.possession, info.fps)
    summary = team_summary(table, analysis.possession, info.fps, len(analysis.players))
    paths = save_stats(table, summary, output.parent, output.stem)
    paths["dashboard_png"] = save_dashboard(
        table, summary, analysis.possession, analysis.team_colors, info.fps,
        output.parent / f"{output.stem}_dashboard.png",
    )
    paths["video"] = output
    return {"summary": summary, "paths": paths, "players": table}
