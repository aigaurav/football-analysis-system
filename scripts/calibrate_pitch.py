"""Calibrate the pitch trapezoid used for speed and distance.

Speeds are only as good as the four reference points in ``pitch.pixel_vertices``.
For a new camera angle:

    # 1. Check where the current trapezoid falls on the first frame (headless):
    python scripts/calibrate_pitch.py -i input_videos/my_match.mp4 --preview

    # 2. Click four new points in this order: bottom-left, top-left, top-right,
    #    bottom-right of a pitch area whose real size you know, then press Enter:
    python scripts/calibrate_pitch.py -i input_videos/my_match.mp4

Paste the printed YAML into your config and set ``width_m`` / ``length_m`` to
the real size of the area you outlined.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from football_analysis.config import load_config  # noqa: E402
from football_analysis.video_io import iter_frames  # noqa: E402

LABELS = ["bottom-left", "top-left", "top-right", "bottom-right"]


def draw_trapezoid(frame: np.ndarray, points: list[list[float]]) -> np.ndarray:
    out = frame.copy()
    pts = np.array(points, dtype=np.int32)
    if len(pts) >= 3:
        overlay = out.copy()
        cv2.fillPoly(overlay, [pts], (0, 200, 255))
        cv2.addWeighted(overlay, 0.25, out, 0.75, 0, out)
    if len(pts) >= 2:
        cv2.polylines(out, [pts], len(pts) == 4, (0, 200, 255), 3)
    for (x, y), label in zip(pts, LABELS):
        cv2.circle(out, (int(x), int(y)), 9, (0, 0, 255), cv2.FILLED)
        cv2.putText(out, label, (int(x) + 12, int(y) - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("-i", "--input", default=str(ROOT / "input_videos" / "08fd33_4.mp4"))
    parser.add_argument("-c", "--config", default=str(ROOT / "configs" / "default.yaml"))
    parser.add_argument("--preview", action="store_true", help="save an image of the configured trapezoid and exit")
    parser.add_argument("-o", "--output", default=str(ROOT / "output_videos" / "calibration_preview.jpg"))
    args = parser.parse_args()

    frame = next(iter_frames(args.input, 1), None)
    if frame is None:
        print(f"Cannot read {args.input}", file=sys.stderr)
        return 1
    h, w = frame.shape[:2]

    if args.preview:
        cfg = load_config(args.config if Path(args.config).exists() else None).pitch
        sx, sy = w / cfg.reference_size[0], h / cfg.reference_size[1]
        points = [[x * sx, y * sy] for x, y in cfg.pixel_vertices]
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(args.output, draw_trapezoid(frame, points))
        print(f"Saved {args.output}")
        return 0

    points: list[list[float]] = []
    window = "Click: bottom-left, top-left, top-right, bottom-right | Enter = done, r = reset, q = quit"

    def on_mouse(event, x, y, *_):
        if event == cv2.EVENT_LBUTTONDOWN and len(points) < 4:
            points.append([x, y])

    cv2.namedWindow(window, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(window, on_mouse)
    while True:
        cv2.imshow(window, draw_trapezoid(frame, points))
        key = cv2.waitKey(30) & 0xFF
        if key == ord("r"):
            points.clear()
        elif key == ord("q"):
            cv2.destroyAllWindows()
            return 1
        elif key in (13, 10) and len(points) == 4:
            break
    cv2.destroyAllWindows()

    print("\npitch:")
    print(f"  pixel_vertices: {[[int(x), int(y)] for x, y in points]}")
    print(f"  reference_size: [{w}, {h}]")
    print("  width_m: 68.0     # real size of the outlined area: edit these two")
    print("  length_m: 23.32")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
