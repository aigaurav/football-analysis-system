"""Ball possession: who has the ball, team control share, passes and turnovers."""
from __future__ import annotations

from dataclasses import dataclass, field

from .geometry import bbox_center, distance


def closest_player(players: dict[int, dict], ball_bbox, max_distance: float) -> int | None:
    """Track id of the player whose feet are closest to the ball, if close enough."""
    ball = bbox_center(ball_bbox)
    best_id, best_dist = None, max_distance
    for tid, obj in players.items():
        x1, _, x2, y2 = obj["bbox"]
        d = min(distance((x1, y2), ball), distance((x2, y2), ball), distance(((x1 + x2) / 2, y2), ball))
        if d < best_dist:
            best_id, best_dist = tid, d
    return best_id


@dataclass
class Possession:
    holder: list[int | None]                  # raw closest player per frame
    team_control: list[int]                   # 0 until someone first controls the ball
    segments: list[tuple[int, int, int]]      # (track_id, first_frame, last_frame), confirmed
    events: list[dict] = field(default_factory=list)   # passes and turnovers

    def control_share(self, upto: int | None = None) -> dict[int, float]:
        frames = self.team_control if upto is None else self.team_control[: upto + 1]
        t1, t2 = frames.count(1), frames.count(2)
        if t1 + t2 == 0:
            return {1: 0.0, 2: 0.0}
        return {1: t1 / (t1 + t2), 2: t2 / (t1 + t2)}


def compute_possession(
    players: list[dict[int, dict]],
    ball: list[dict | None],
    team_by_track: dict[int, int],
    max_distance: float,
    min_frames: int = 4,
) -> Possession:
    n = len(players)
    holder: list[int | None] = [
        closest_player(players[i], ball[i]["bbox"], max_distance) if ball[i] else None for i in range(n)
    ]

    # Confirmed possessions: the same player is closest for >= min_frames frames
    # in a row. This filters out the ball merely flying past a player.
    runs: list[tuple[int, int, int]] = []
    i = 0
    while i < n:
        if holder[i] is None:
            i += 1
            continue
        j = i
        while j + 1 < n and holder[j + 1] == holder[i]:
            j += 1
        if j - i + 1 >= min_frames:
            runs.append((holder[i], i, j))
        i = j + 1

    # Merge consecutive runs of the same player (dribbling: ball leaves the feet briefly).
    segments: list[tuple[int, int, int]] = []
    for tid, start, end in runs:
        if segments and segments[-1][0] == tid:
            segments[-1] = (tid, segments[-1][1], end)
        else:
            segments.append((tid, start, end))

    team_control = [0] * n
    for k, (tid, start, _) in enumerate(segments):
        stop = segments[k + 1][1] if k + 1 < len(segments) else n
        team = team_by_track.get(tid, 0)
        for f in range(start, stop):
            team_control[f] = team

    events: list[dict] = []
    for (a, _, a_end), (b, b_start, _) in zip(segments, segments[1:]):
        team_a, team_b = team_by_track.get(a, 0), team_by_track.get(b, 0)
        if not team_a or not team_b:
            continue
        kind = "pass" if team_a == team_b else "turnover"
        events.append(
            {"type": kind, "frame": b_start, "from_player": a, "to_player": b,
             "from_team": team_a, "to_team": team_b, "released_frame": a_end}
        )
    return Possession(holder=holder, team_control=team_control, segments=segments, events=events)
