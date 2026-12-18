"""Unit tests for the analysis logic (no model or video needed)."""
import numpy as np
import pytest

from football_analysis.camera_motion import CameraMotionEstimator, adjust_position, camera_shift
from football_analysis.config import BallConfig, Config, PitchConfig, SpeedConfig, load_config
from football_analysis.geometry import bbox_center, distance, foot_position
from football_analysis.possession import closest_player, compute_possession
from football_analysis.speed_distance import compute_speed_and_distance
from football_analysis.team_assigner import TeamAssigner, jersey_color
from football_analysis.tracker import class_agnostic_nms, clean_ball_track, resolve_roles, stitch_tracks
from football_analysis.view_transformer import ViewTransformer


# ------------------------------------------------------------------ geometry
def test_geometry_helpers():
    bbox = [10, 20, 30, 60]
    assert bbox_center(bbox) == (20, 40)
    assert foot_position(bbox) == (20, 60)
    assert distance((0, 0), (3, 4)) == 5


# -------------------------------------------------------------------- config
def test_config_override_and_unknown_key(tmp_path):
    path = tmp_path / "c.yaml"
    path.write_text("detection:\n  imgsz: 640\nspeed:\n  window_frames: 10\n")
    cfg = load_config(path)
    assert cfg.detection.imgsz == 640 and cfg.speed.window_frames == 10
    assert cfg.ball.max_gap_frames == Config().ball.max_gap_frames

    path.write_text("detection:\n  not_a_key: 1\n")
    with pytest.raises(KeyError):
        load_config(path)


# ------------------------------------------------------------------- tracker
def test_class_agnostic_nms_keeps_most_confident_duplicate():
    boxes = np.array([[0, 0, 10, 10], [1, 1, 11, 11], [50, 50, 60, 60]], dtype=np.float32)
    scores = np.array([0.6, 0.9, 0.5], dtype=np.float32)
    assert sorted(class_agnostic_nms(boxes, scores, 0.5).tolist()) == [1, 2]


def test_resolve_roles_majority_vote_and_short_track_removal():
    box = [0, 0, 10, 20]
    people = [
        {1: {"bbox": box, "cls": "player"}, 2: {"bbox": box, "cls": "referee"}, 3: {"bbox": box, "cls": "goalkeeper"}},
        {1: {"bbox": box, "cls": "referee"}, 2: {"bbox": box, "cls": "referee"}, 3: {"bbox": box, "cls": "goalkeeper"}},
        {1: {"bbox": box, "cls": "player"}, 2: {"bbox": box, "cls": "referee"}, 9: {"bbox": box, "cls": "player"}},
    ]
    players, referees, new_id = resolve_roles(people, min_track_frames=2)
    assert new_id == {1: 1, 2: 2, 3: 3}       # compact ids in order of appearance; track 9 dropped
    assert set(players[1]) == {1, 3}          # track 1 stays a player despite one referee frame
    assert players[0][3]["is_goalkeeper"] and not players[0][1]["is_goalkeeper"]
    assert set(referees[2]) == {2}
    assert all(len(f) == 1 for f in players[2:])   # one-frame track 9 is gone


def test_resolve_roles_renumbers_sparse_ids():
    box = [0, 0, 10, 20]
    people = [{40: {"bbox": box, "cls": "player"}}, {40: {"bbox": box, "cls": "player"}, 7: {"bbox": box, "cls": "player"}}]
    players, _, new_id = resolve_roles(people, min_track_frames=1)
    assert new_id == {40: 1, 7: 2} and set(players[1]) == {1, 2}


def test_stitch_tracks_rejoins_fragment_but_not_distant_track():
    def box(x):
        return {"bbox": [x, 100, x + 20, 160], "cls": "player"}

    people = [{1: box(100 + 2 * i)} for i in range(10)]            # track 1, then lost
    people += [{} for _ in range(5)]
    people += [{2: box(132 + 2 * i), 3: box(900)} for i in range(10)]   # 2 continues 1; 3 is far away
    stitched, merged = stitch_tracks(people, max_gap=30)
    assert merged == {2: 1}
    assert set(stitched[-1]) == {1, 3}
    # Tracks that overlap in time are different people, however close.
    together = [{1: box(100), 2: box(104)} for _ in range(5)]
    assert stitch_tracks(together)[1] == {}


def _ball(x, y, conf=0.4):
    return {"bbox": [x - 5, y - 5, x + 5, y + 5], "conf": conf}


def test_ball_interpolation_fills_short_gaps_only():
    ball = [_ball(0, 0), None, None, _ball(30, 30)] + [None] * 10 + [_ball(40, 40)]
    out = clean_ball_track(ball, BallConfig(max_gap_frames=5, max_speed_px=1000))
    assert bbox_center(out[1]["bbox"]) == pytest.approx((10, 10))
    assert out[1]["interpolated"] and not out[0]["interpolated"]
    assert all(o is None for o in out[4:14])  # 10-frame gap is longer than the limit
    assert out[14] is not None


def test_ball_outlier_is_rejected():
    ball = [_ball(100, 100), _ball(104, 100), _ball(900, 700, conf=0.2), _ball(112, 100)]
    out = clean_ball_track(ball, BallConfig(max_speed_px=50))
    assert bbox_center(out[2]["bbox"]) == pytest.approx((108, 100))
    assert out[2]["interpolated"]


# ----------------------------------------------------------- view transformer
def test_view_transformer_maps_corners_and_rejects_outside():
    cfg = PitchConfig(pixel_vertices=[[0, 100], [0, 0], [200, 0], [200, 100]], width_m=68, length_m=20,
                      reference_size=[200, 100])
    vt = ViewTransformer(cfg, (200, 100))
    assert vt.transform_point((0, 0)) == pytest.approx((0, 0), abs=1e-3)
    assert vt.transform_point((200, 100)) == pytest.approx((20, 68), abs=1e-3)
    assert vt.transform_point((100, 50)) == pytest.approx((10, 34), abs=1e-3)
    assert vt.transform_point((300, 50)) is None


def test_view_transformer_scales_with_resolution():
    cfg = PitchConfig(pixel_vertices=[[0, 100], [0, 0], [200, 0], [200, 100]], width_m=68, length_m=20,
                      reference_size=[200, 100])
    vt = ViewTransformer(cfg, (400, 200))
    assert vt.transform_point((400, 200)) == pytest.approx((20, 68), abs=1e-3)


# ------------------------------------------------------------ speed/distance
def test_speed_and_distance_constant_run():
    fps = 25.0
    # 0.2 m per frame along x = 5 m/s = 18 km/h
    positions = [{7: (0.2 * i, 10.0)} for i in range(26)]
    speeds, distances = compute_speed_and_distance(positions, fps, SpeedConfig(window_frames=5, smooth_frames=1))
    assert speeds[0][7] == pytest.approx(18.0)
    assert speeds[25][7] == pytest.approx(18.0)
    assert distances[25][7] == pytest.approx(5.0)


def test_speed_skips_glitches_and_uncalibrated_frames():
    positions = [{1: (0.0, 0.0)}] * 5 + [{1: (50.0, 0.0)}] * 5 + [{1: None}] * 5
    speeds, distances = compute_speed_and_distance(positions, 25.0, SpeedConfig(window_frames=5, smooth_frames=1))
    assert 1 not in speeds[0]                 # 50 m in 0.2 s is a glitch
    assert 1 not in speeds[12]                # outside the calibrated area
    assert max((d.get(1, 0.0) for d in distances), default=0.0) == 0.0


def test_speed_spike_is_filtered_but_sprint_is_kept():
    fps, cfg = 25.0, SpeedConfig(window_frames=5, smooth_frames=1, median_windows=5)
    # Jog at 9 km/h (0.1 m/frame) with one window where the box jumps 1.5 m extra.
    x, xs = 0.0, []
    for i in range(101):
        xs.append(x)
        x += 0.1 + (0.3 if 50 <= i < 55 else 0.0)
    speeds, _ = compute_speed_and_distance([{1: (v, 0.0)} for v in xs], fps, cfg)
    assert max(f[1] for f in speeds if 1 in f) == pytest.approx(9.0, abs=0.1)

    # A real 2-second sprint at 27 km/h (0.3 m/frame) must survive.
    x, xs = 0.0, []
    for i in range(151):
        xs.append(x)
        x += 0.3 if 50 <= i < 100 else 0.1
    speeds, distances = compute_speed_and_distance([{1: (v, 0.0)} for v in xs], fps, cfg)
    assert max(f[1] for f in speeds if 1 in f) == pytest.approx(27.0, abs=0.1)
    assert distances[150][1] == pytest.approx(xs[150], rel=0.03)


# ---------------------------------------------------------------- possession
def test_closest_player_uses_feet_and_threshold():
    players = {1: {"bbox": [0, 0, 20, 100]}, 2: {"bbox": [200, 0, 220, 100]}}
    assert closest_player(players, [25, 95, 35, 105], 70) == 1
    assert closest_player(players, [100, 400, 110, 410], 70) is None


def test_possession_passes_turnovers_and_share():
    def frame(ball_x):
        return {"bbox": [ball_x - 5, 95, ball_x + 5, 105], "conf": 0.9}

    players = [{1: {"bbox": [0, 0, 20, 100]}, 2: {"bbox": [300, 0, 320, 100]}, 3: {"bbox": [600, 0, 620, 100]}}] * 20
    # 1 has it (5 frames) -> travels -> 2 (5 frames, same team: pass) -> 3 (5 frames, other team: turnover)
    ball = [frame(10)] * 5 + [None] * 2 + [frame(310)] * 5 + [frame(450)] * 3 + [frame(610)] * 5
    result = compute_possession(players, ball, {1: 1, 2: 1, 3: 2}, max_distance=70, min_frames=4)
    assert [s[0] for s in result.segments] == [1, 2, 3]
    assert [e["type"] for e in result.events] == ["pass", "turnover"]
    assert result.events[0]["from_player"] == 1 and result.events[1]["to_team"] == 2
    assert result.team_control[:15] == [1] * 15 and result.team_control[15:] == [2] * 5
    assert result.control_share() == {1: 0.75, 2: 0.25}


def test_short_touch_is_not_a_possession():
    players = [{1: {"bbox": [0, 0, 20, 100]}}] * 6
    ball = [{"bbox": [5, 95, 15, 105], "conf": 0.9}] * 2 + [None] * 4
    result = compute_possession(players, ball, {1: 1}, max_distance=70, min_frames=4)
    assert result.segments == [] and set(result.team_control) == {0}


# ---------------------------------------------------------------------- teams
def _player_crop(frame, x, color):
    frame[100:200, x : x + 40] = color      # body
    return [x - 10, 90, x + 50, 210]        # bbox with grass margin


def test_jersey_color_ignores_grass_background():
    frame = np.full((300, 300, 3), (40, 140, 40), dtype=np.uint8)
    bbox = _player_crop(frame, 100, (0, 0, 220))
    color = jersey_color(frame, bbox)
    assert color == pytest.approx((0, 0, 220), abs=25)


def test_team_assigner_splits_by_colour_and_places_goalkeeper():
    frame = np.full((300, 1200, 3), (40, 140, 40), dtype=np.uint8)
    reds = {i: _player_crop(frame, 60 + 100 * i, (0, 0, 220)) for i in range(4)}            # left side
    whites = {10 + i: _player_crop(frame, 700 + 100 * i, (240, 240, 240)) for i in range(4)}  # right side
    keeper = _player_crop(frame, 1120, (0, 220, 220))                                        # far right, yellow
    people = {t: {"bbox": b} for t, b in {**reds, **whites, 99: keeper}.items()}

    assigner = TeamAssigner()
    assigner.collect(0, frame, people)
    players = [{t: {"bbox": p["bbox"], "is_goalkeeper": t == 99} for t, p in people.items()}]
    teams = assigner.fit(players)

    assert len({teams[t] for t in reds}) == 1 and len({teams[t] for t in whites}) == 1
    assert teams[0] != teams[10]
    assert teams[10] == 1                      # lighter kit is team 1
    assert teams[99] == teams[10]              # keeper joins the nearby (white) team
    assert assigner.team_colors[teams[0]] == pytest.approx((0, 0, 220), abs=30)


def test_team_assigner_survives_colour_outlier():
    frame = np.full((300, 1400, 3), (40, 140, 40), dtype=np.uint8)
    people = {}
    for i in range(5):
        people[i] = {"bbox": _player_crop(frame, 40 + 90 * i, (240, 240, 240))}          # white
        people[10 + i] = {"bbox": _player_crop(frame, 560 + 90 * i, (60, 230, 150))}     # light green
    people[50] = {"bbox": _player_crop(frame, 1250, (10, 10, 10))}                       # keeper in black, right side

    assigner = TeamAssigner()
    assigner.collect(0, frame, people)
    teams = assigner.fit([{t: {"bbox": p["bbox"], "is_goalkeeper": False} for t, p in people.items()}])
    assert len({teams[i] for i in range(5)}) == 1 and len({teams[10 + i] for i in range(5)}) == 1
    assert teams[0] != teams[10] and 0 not in (teams[0], teams[10])
    assert assigner.inferred_goalkeepers == {50}   # matches neither kit: treated as a goalkeeper
    assert teams[50] == teams[10]                  # ... of the team standing next to him
    assert assigner.team_colors[teams[0]] == pytest.approx((240, 240, 240), abs=25)


# --------------------------------------------------------------------- camera
def _textured_scene():
    import cv2
    rng = np.random.default_rng(0)
    base = (rng.random((500, 900)) * 255).astype(np.uint8)
    return cv2.GaussianBlur(np.dstack([base] * 3), (7, 7), 0)


def test_camera_motion_recovers_pan():
    import cv2
    base = _textured_scene()
    est = CameraMotionEstimator()
    transforms = []
    for step in range(8):
        m = np.float32([[1, 0, 6 * step], [0, 1, -2 * step]])     # scene drifts right and up
        transforms.append(est.update(cv2.warpAffine(base, m, (900, 500), borderMode=cv2.BORDER_REFLECT)))
    assert np.allclose(transforms[0], np.eye(3))
    # A point seen at (342, 186) in the last frame was at (300, 200) in the first.
    assert adjust_position((342.0, 186.0), transforms[-1]) == pytest.approx((300.0, 200.0), abs=1.0)
    assert camera_shift(transforms[-1], (900, 500)) == pytest.approx((42.0, -14.0), abs=1.0)


def test_camera_motion_recovers_zoom():
    import cv2
    base = _textured_scene()
    est = CameraMotionEstimator()
    last = None
    for step in range(8):
        zoom = 1 + 0.02 * step
        m = cv2.getRotationMatrix2D((450, 250), 0, zoom)
        last = est.update(cv2.warpAffine(base, m, (900, 500), borderMode=cv2.BORDER_REFLECT))
    # zoom 1.14 about the centre: first-frame point (350, 200) is seen at (336, 193)
    assert adjust_position((336.0, 193.0), last) == pytest.approx((350.0, 200.0), abs=1.5)
