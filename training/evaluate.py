"""Evaluate detection weights on the validation or test split.

    python training/evaluate.py                       # models/best.pt, val split, imgsz 640 and 1280
    python training/evaluate.py --split test --imgsz 960
"""
from __future__ import annotations

import argparse
from pathlib import Path

from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA = ROOT / "datasets" / "football-players-detection" / "data" / "data.yaml"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--weights", default=str(ROOT / "models" / "best.pt"))
    parser.add_argument("--data", default=str(DEFAULT_DATA))
    parser.add_argument("--split", default="val", choices=["val", "test"])
    parser.add_argument("--imgsz", type=int, nargs="+", default=[640, 1280])
    parser.add_argument("--device", default="cpu", help="cpu is the reliable choice for validation on Apple Silicon")
    args = parser.parse_args()

    model = YOLO(args.weights)
    rows = []
    for size in args.imgsz:
        m = model.val(data=args.data, split=args.split, imgsz=size, device=args.device, batch=4,
                      plots=False, verbose=False, project=str(ROOT / "runs" / "val"), name=f"{args.split}_{size}",
                      exist_ok=True)
        per_class = {model.names[c]: m.box.ap50[i] for i, c in enumerate(m.box.ap_class_index)}
        rows.append((size, m.box.map50, m.box.map, per_class))

    names = list(model.names.values())
    print(f"\n{args.split} split, weights: {args.weights}")
    print(f"{'imgsz':>6} {'mAP50':>7} {'mAP50-95':>9} " + " ".join(f"{n + ' AP50':>16}" for n in names))
    for size, map50, map5095, per_class in rows:
        print(f"{size:>6} {map50:7.3f} {map5095:9.3f} " + " ".join(f"{per_class.get(n, float('nan')):16.3f}" for n in names))


if __name__ == "__main__":
    main()
