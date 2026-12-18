"""Download the sample match clip and the football detection dataset.

    python scripts/download_assets.py            # video + dataset
    python scripts/download_assets.py --video    # only the sample clip
    python scripts/download_assets.py --dataset  # only the training dataset

Sources
-------
* Sample clip ``08fd33_4.mp4``: a 30 s Bundesliga broadcast clip (DFL Bundesliga
  Data Shootout), shared by the reference tutorial.
* Dataset: Roboflow Universe "football-players-detection" (CC BY 4.0), fetched
  from its Hugging Face mirror so no API key is needed. Classes: ball,
  goalkeeper, player, referee.
"""
from __future__ import annotations

import argparse
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
VIDEO_ID = "1t6agoqggZKx6thamUuPAIdN_1zR9v9S_"
VIDEO_PATH = ROOT / "input_videos" / "08fd33_4.mp4"
DATASET_REPO = "martinjolif/football-player-detection"
DATASET_DIR = ROOT / "datasets" / "football-players-detection"


def download_video() -> Path:
    if VIDEO_PATH.exists() and VIDEO_PATH.stat().st_size > 1_000_000:
        print(f"video already present: {VIDEO_PATH}")
        return VIDEO_PATH
    import gdown

    VIDEO_PATH.parent.mkdir(parents=True, exist_ok=True)
    gdown.download(id=VIDEO_ID, output=str(VIDEO_PATH), quiet=False)
    return VIDEO_PATH


def download_dataset() -> Path:
    from huggingface_hub import snapshot_download

    snapshot_download(
        repo_id=DATASET_REPO,
        repo_type="dataset",
        local_dir=str(DATASET_DIR),
        allow_patterns=["data/*"],
    )
    data_dir = DATASET_DIR / "data"
    # Rewrite data.yaml with an absolute root so training works from any cwd.
    yaml_path = data_dir / "data.yaml"
    yaml_path.write_text(
        f"path: {data_dir}\n"
        "train: train/images\n"
        "val: valid/images\n"
        "test: test/images\n"
        "nc: 4\n"
        "names: ['ball', 'goalkeeper', 'player', 'referee']\n"
    )
    print(f"dataset ready: {yaml_path}")
    return yaml_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--video", action="store_true", help="download only the sample clip")
    parser.add_argument("--dataset", action="store_true", help="download only the dataset")
    args = parser.parse_args()
    both = not (args.video or args.dataset)
    if args.video or both:
        download_video()
    if args.dataset or both:
        download_dataset()


if __name__ == "__main__":
    main()
