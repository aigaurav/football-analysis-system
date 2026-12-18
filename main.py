"""Football Analysis System: command-line entry point.

    python main.py                                   # sample clip, default settings
    python main.py -i my_match.mp4 -o out/my_match.mp4
    python main.py --max-frames 100 --no-stubs       # quick smoke test
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from football_analysis.config import load_config
from football_analysis.pipeline import run

ROOT = Path(__file__).resolve().parent


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("-i", "--input", default=str(ROOT / "input_videos" / "08fd33_4.mp4"), help="input video")
    parser.add_argument("-o", "--output", default=None, help="output video (default: output_videos/<name>_analysed.mp4)")
    parser.add_argument("-c", "--config", default=str(ROOT / "configs" / "default.yaml"), help="YAML config file")
    parser.add_argument("-m", "--model", default=None, help="YOLO weights (overrides the config)")
    parser.add_argument("--imgsz", type=int, default=None, help="inference resolution (overrides the config)")
    parser.add_argument("--device", default=None, help="cpu, mps, 0 ... (default: auto)")
    parser.add_argument("--max-frames", type=int, default=None, help="only process the first N frames")
    parser.add_argument("--no-stubs", action="store_true", help="ignore cached tracks and re-run detection")
    args = parser.parse_args()

    video = Path(args.input)
    if not video.exists():
        print(f"Input video not found: {video}\nRun: python scripts/download_assets.py --video", file=sys.stderr)
        return 1

    cfg = load_config(args.config if Path(args.config).exists() else None)
    if args.model:
        cfg.detection.weights = args.model
    if args.imgsz:
        cfg.detection.imgsz = args.imgsz
    if args.device:
        cfg.detection.device = args.device
    weights = Path(cfg.detection.weights)
    if not weights.is_absolute() and (ROOT / weights).exists():
        cfg.detection.weights = str(ROOT / weights)
    if not Path(cfg.detection.weights).exists():
        print(f"Model weights not found: {cfg.detection.weights}\n"
              "Train them with: python training/train.py", file=sys.stderr)
        return 1

    output = Path(args.output) if args.output else ROOT / "output_videos" / f"{video.stem}_analysed.mp4"
    result = run(video, output, cfg, max_frames=args.max_frames,
                 stub_dir=ROOT / "stubs", use_stubs=not args.no_stubs)

    summary = result["summary"]
    print("\n================ MATCH SUMMARY ================")
    print(f"Clip: {summary['duration_s']} s, {summary['frames']} frames")
    for team, s in summary["teams"].items():
        print(f"Team {team}: possession {s['possession_pct']:5.1f}%  passes {s['passes']:2d}  "
              f"turnovers won {s['turnovers_won']:2d}  distance {s['total_distance_m']:7.1f} m  "
              f"top speed {s['top_speed_kmh']:.1f} km/h")
    print("\nOutputs:")
    for name, path in result["paths"].items():
        print(f"  {name:14s} {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
