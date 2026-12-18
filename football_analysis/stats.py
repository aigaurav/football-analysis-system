"""Match statistics: per-player table, team summary and a dashboard image."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .possession import Possession


def player_table(
    players: list[dict[int, dict]],
    team_by_track: dict[int, int],
    speeds: list[dict[int, float]],
    distances: list[dict[int, float]],
    possession: Possession,
    fps: float,
) -> pd.DataFrame:
    rows: dict[int, dict] = {}
    for i, frame in enumerate(players):
        for tid, obj in frame.items():
            row = rows.setdefault(
                tid,
                {"track_id": tid, "team": team_by_track.get(tid, 0), "goalkeeper": bool(obj.get("is_goalkeeper")),
                 "frames_tracked": 0, "_speeds": [], "distance_m": 0.0, "possession_frames": 0,
                 "passes": 0, "turnovers_won": 0},
            )
            row["frames_tracked"] += 1
            if tid in speeds[i]:
                row["_speeds"].append(speeds[i][tid])
            row["distance_m"] = max(row["distance_m"], distances[i].get(tid, 0.0))

    for tid, start, end in possession.segments:
        if tid in rows:
            rows[tid]["possession_frames"] += end - start + 1
    for ev in possession.events:
        if ev["type"] == "pass" and ev["from_player"] in rows:
            rows[ev["from_player"]]["passes"] += 1
        elif ev["type"] == "turnover" and ev["to_player"] in rows:
            rows[ev["to_player"]]["turnovers_won"] += 1

    table = []
    for row in rows.values():
        sp = row.pop("_speeds")
        row["seconds_tracked"] = round(row["frames_tracked"] / fps, 2)
        row["distance_m"] = round(row["distance_m"], 1)
        row["top_speed_kmh"] = round(max(sp), 1) if sp else 0.0
        row["avg_speed_kmh"] = round(float(np.mean(sp)), 1) if sp else 0.0
        row["possession_s"] = round(row.pop("possession_frames") / fps, 2)
        table.append(row)
    columns = ["track_id", "team", "goalkeeper", "frames_tracked", "seconds_tracked", "distance_m",
               "top_speed_kmh", "avg_speed_kmh", "possession_s", "passes", "turnovers_won"]
    df = pd.DataFrame(table, columns=columns)
    return df.sort_values(["team", "distance_m"], ascending=[True, False]).reset_index(drop=True)


def team_summary(df: pd.DataFrame, possession: Possession, fps: float, frame_count: int) -> dict:
    share = possession.control_share()
    summary = {"duration_s": round(frame_count / fps, 2), "frames": frame_count, "fps": round(fps, 2), "teams": {}}
    for team in (1, 2):
        t = df[df["team"] == team]
        summary["teams"][str(team)] = {
            "possession_pct": round(share[team] * 100, 1),
            "passes": int(sum(e["type"] == "pass" and e["from_team"] == team for e in possession.events)),
            "turnovers_won": int(sum(e["type"] == "turnover" and e["to_team"] == team for e in possession.events)),
            "total_distance_m": round(float(t["distance_m"].sum()), 1),
            "top_speed_kmh": round(float(t["top_speed_kmh"].max()), 1) if len(t) else 0.0,
            "tracks": int(len(t)),
        }
    summary["events"] = possession.events
    return summary


def save_stats(df: pd.DataFrame, summary: dict, out_dir: Path, stem: str) -> dict[str, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / f"{stem}_players.csv"
    json_path = out_dir / f"{stem}_summary.json"
    df.to_csv(csv_path, index=False)
    json_path.write_text(json.dumps(summary, indent=2))
    return {"players_csv": csv_path, "summary_json": json_path}


def save_dashboard(
    df: pd.DataFrame, summary: dict, possession: Possession, team_colors: dict[int, tuple[int, int, int]],
    fps: float, path: Path,
) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rgb = {t: tuple(c / 255 for c in reversed(team_colors[t])) for t in (1, 2)}
    edge = "#333333"
    fig, axes = plt.subplots(2, 2, figsize=(14, 9))
    fig.suptitle("Football Analysis: match summary", fontsize=16, fontweight="bold")

    # Possession share
    ax = axes[0, 0]
    shares = [summary["teams"]["1"]["possession_pct"], summary["teams"]["2"]["possession_pct"]]
    if sum(shares) > 0:
        ax.pie(shares, labels=["Team 1", "Team 2"], colors=[rgb[1], rgb[2]], autopct="%1.0f%%",
               startangle=90, wedgeprops={"edgecolor": edge, "linewidth": 1.2})
    ax.set_title("Ball possession")

    # Possession over time
    ax = axes[0, 1]
    control = np.array(possession.team_control)
    t = np.arange(len(control)) / fps
    c1, c2 = np.cumsum(control == 1), np.cumsum(control == 2)
    started = (c1 + c2) > 0                     # nothing to show before the first possession
    share1 = 100 * c1 / np.maximum(c1 + c2, 1)
    ax.fill_between(t, 0, share1, where=started, color=rgb[1], edgecolor=edge, label="Team 1")
    ax.fill_between(t, share1, 100, where=started, color=rgb[2], edgecolor=edge, label="Team 2")
    ax.set(xlabel="time (s)", ylabel="cumulative possession (%)", ylim=(0, 100), title="Possession over time")
    ax.legend(loc="lower right")

    # Top speeds and distances
    measured = df[df["distance_m"] > 0]
    for ax, column, title, unit in (
        (axes[1, 0], "top_speed_kmh", "Top speed (fastest 10 players)", "km/h"),
        (axes[1, 1], "distance_m", "Distance covered (top 10 players)", "m"),
    ):
        top = measured.nlargest(10, column).iloc[::-1]
        labels = [f"#{r.track_id} (T{r.team})" for r in top.itertuples()]
        ax.barh(labels, top[column], color=[rgb.get(tm, (0.6, 0.6, 0.6)) for tm in top["team"]], edgecolor=edge)
        ax.set(xlabel=unit, title=title)
        for y, v in enumerate(top[column]):
            ax.text(v, y, f" {v:.1f}", va="center", fontsize=9)

    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path
