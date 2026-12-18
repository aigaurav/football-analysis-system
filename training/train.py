"""Fine-tune YOLOv8 on the Roboflow football-players-detection dataset.

    python scripts/download_assets.py --dataset
    python training/train.py --epochs 40 --imgsz 640 --batch 8

The best checkpoint is copied to ``models/best.pt``, which is what ``main.py``
loads by default.

Low-memory Macs
---------------
On Apple Silicon the MPS backend's memory use grows during a long run. On an
8 GB machine that ends in heavy swapping and epochs that take ten times
longer. ``--chunk-epochs N`` (default 4 on MPS) trains in a child process
that is restarted from ``last.pt`` every N epochs, which releases the memory.
Use ``--chunk-epochs 0`` to train in one go (CUDA, or plenty of RAM).
``--no-val --save-period 4`` skips the per-epoch validation, which is the
slowest part on MPS, and keeps checkpoints to evaluate afterwards.
An interrupted run continues with ``--resume``.
"""
from __future__ import annotations

import argparse
import csv
import shutil
import subprocess
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA = ROOT / "datasets" / "football-players-detection" / "data" / "data.yaml"


def pick_device() -> str:
    if torch.cuda.is_available():
        return "0"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def epochs_done(results_csv: Path) -> int:
    """Number of finished epochs according to results.csv (0 if none)."""
    if not results_csv.exists():
        return 0
    with open(results_csv) as f:
        rows = [r for r in csv.reader(f) if r and r[0].strip().isdigit()]
    return int(rows[-1][0]) if rows else 0


def train_once(args: argparse.Namespace, run_dir: Path) -> None:
    """Train (or resume) in this process until the run is complete."""
    from ultralytics import YOLO

    last = run_dir / "weights" / "last.pt"
    if args.resume and last.exists():
        # Only these few settings may change when a run is resumed.
        YOLO(str(last)).train(resume=True, batch=args.batch, workers=args.workers,
                              val=not args.no_val, save_period=args.save_period)
        return
    YOLO(args.model).train(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        workers=args.workers,
        project=str(run_dir.parent),
        name=run_dir.name,
        exist_ok=True,
        patience=15,
        # Broadcast footage: keep colours close to real, never flip vertically.
        hsv_h=0.01, hsv_s=0.4, hsv_v=0.3,
        degrees=0.0, flipud=0.0, fliplr=0.5,
        mosaic=0.5, close_mosaic=5,
        val=not args.no_val, save_period=args.save_period,
        plots=True,
    )


def train_chunked(args: argparse.Namespace, run_dir: Path) -> None:
    """Run ``train_once`` in child processes, restarting every few epochs."""
    results = run_dir / "results.csv"
    last = run_dir / "weights" / "last.pt"
    resume = args.resume
    while True:
        done = epochs_done(results) if resume else 0
        if resume and done >= args.epochs:
            break
        target = min(done + args.chunk_epochs, args.epochs)
        cmd = [sys.executable, __file__, "--worker", "--data", args.data, "--model", args.model,
               "--epochs", str(args.epochs), "--imgsz", str(args.imgsz), "--batch", str(args.batch),
               "--device", args.device, "--name", args.name, "--workers", str(args.workers)]
        cmd += ["--save-period", str(args.save_period)]
        if args.no_val:
            cmd.append("--no-val")
        if resume and last.exists():
            cmd.append("--resume")
        print(f"\n=== chunk: epochs {done + 1}-{target} of {args.epochs} ===", flush=True)
        proc = subprocess.Popen(cmd)
        stopped_by_us = False
        while proc.poll() is None:
            time.sleep(5)
            if target < args.epochs and epochs_done(results) >= target:
                # results.csv is written just before last.pt: wait for the checkpoint.
                deadline = time.time() + 120
                while time.time() < deadline and last.stat().st_mtime < results.stat().st_mtime:
                    time.sleep(1)
                time.sleep(3)
                proc.terminate()
                proc.wait()
                stopped_by_us = True
        if not stopped_by_us:
            if proc.returncode != 0:
                raise SystemExit(f"training process failed with exit code {proc.returncode}")
            break   # finished all epochs, or early stopping kicked in
        resume = True


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", default=str(DEFAULT_DATA))
    parser.add_argument("--model", default="yolov8s.pt", help="pretrained checkpoint to start from")
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--device", default=pick_device())
    parser.add_argument("--name", default="football_yolov8s")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--resume", action="store_true", help="continue an interrupted run")
    parser.add_argument("--chunk-epochs", type=int, default=None,
                        help="restart the training process every N epochs (default: 4 on mps, 0 elsewhere)")
    parser.add_argument("--no-val", action="store_true",
                        help="validate only after the last epoch (validation is slow on mps); "
                             "score the saved checkpoints afterwards with training/evaluate.py")
    parser.add_argument("--save-period", type=int, default=-1, help="also keep a checkpoint every N epochs")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()

    run_dir = ROOT / "runs" / "detect" / args.name
    if args.worker:
        train_once(args, run_dir)
        return

    chunk = args.chunk_epochs if args.chunk_epochs is not None else (4 if args.device == "mps" else 0)
    if chunk > 0:
        args.chunk_epochs = chunk
        train_chunked(args, run_dir)
    else:
        train_once(args, run_dir)

    best = run_dir / "weights" / "best.pt"
    target = ROOT / "models" / "best.pt"
    target.parent.mkdir(exist_ok=True)
    shutil.copy2(best, target)
    print(f"\nBest weights copied to {target}")


if __name__ == "__main__":
    main()
