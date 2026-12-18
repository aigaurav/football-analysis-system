# Football Analysis System

Turn broadcast footage into an annotated match video and player statistics. The pipeline tracks players and the ball, compensates for camera motion, and uses pitch calibration to estimate speed and distance in metres.

[Quick start](#quick-start) · [Results on the sample clip](#results-on-the-sample-clip) · [Using your own video](#using-your-own-video)

![Annotated frame](docs/sample_frame.jpg)

## What it does

| Stage | Technique | Module |
|---|---|---|
| Detect players, goalkeepers, referees and the ball | **YOLOv8** (Ultralytics), fine-tuned on the Roboflow football dataset | [tracker.py](football_analysis/tracker.py), [training/train.py](training/train.py) |
| Keep a stable id per player | **ByteTrack** multi-object tracking, with majority-vote role smoothing | [tracker.py](football_analysis/tracker.py) |
| Fill frames where the ball is missed | Outlier rejection + linear interpolation | [tracker.py](football_analysis/tracker.py) |
| Split players into two teams | **K-Means clustering** on jersey colour (pixel level, then player level) | [team_assigner.py](football_analysis/team_assigner.py) |
| Separate player motion from camera motion | **Lucas-Kanade optical flow** on background features | [camera_motion.py](football_analysis/camera_motion.py) |
| Convert pixels to metres | **Perspective (homography) transform** of a calibrated pitch area | [view_transformer.py](football_analysis/view_transformer.py) |
| Speed (km/h) and distance (m) per player | Windowed displacement on smoothed pitch positions | [speed_distance.py](football_analysis/speed_distance.py) |
| Ball possession, passes, turnovers | Nearest-foot assignment with debouncing | [possession.py](football_analysis/possession.py) |
| Annotated video, CSV / JSON stats, dashboard | OpenCV drawing, pandas, matplotlib | [annotator.py](football_analysis/annotator.py), [stats.py](football_analysis/stats.py) |

## Quick start

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

python scripts/download_assets.py --video   # sample clip -> input_videos/08fd33_4.mp4
python main.py                              # runs the whole pipeline
```

The fine-tuned weights are already in `models/best.pt`. Outputs land in `output_videos/`:

| File | Content |
|---|---|
| `08fd33_4_analysed.mp4` | annotated video (H.264) |
| `08fd33_4_analysed_players.csv` | per-player distance, top / average speed, possession time, passes |
| `08fd33_4_analysed_summary.json` | team possession %, passes, turnovers, and the list of pass / turnover events |
| `08fd33_4_analysed_dashboard.png` | summary charts |

Useful options:

```bash
python main.py -i input_videos/my_match.mp4 -o output_videos/my_match.mp4
python main.py --max-frames 100          # quick test on the first 100 frames
python main.py --imgsz 960               # faster, slightly worse ball detection
python main.py --no-stubs                # ignore the cache and re-run detection
python main.py -c configs/default.yaml   # all thresholds live in this file
```

Detection is the slow step, so its result is cached in `stubs/`. Re-runs that only change analysis settings (possession distance, speed window, pitch calibration) take seconds.

## Reading the output video

- **Coloured ellipse + number** under each player: team colour and track id (`GK` marks goalkeepers).
- **Yellow ellipse**: referee.
- **Green triangle**: the ball. **Red triangle**: the player currently in possession.
- **Text under a player**: current speed and distance covered so far (shown while the player is inside the calibrated pitch area).
- **Bottom-right panel**: running ball-possession share and completed passes per team.
- **Top-left panel**: accumulated camera movement in pixels.

## How it works

```
video ──► YOLOv8 ──► ByteTrack ──► role vote ──┬─► K-Means team assignment
  │                      │                     ├─► ball clean-up + interpolation ─► possession, passes
  │                      │                     └─► foot position
  └─► optical flow ──► camera homography ───────────► undo camera ─► pitch homography ─► metres ─► speed, distance
```

1. **Detection.** YOLOv8 runs on every frame at high resolution, because the ball is only a few pixels wide.
2. **Tracking.** ByteTrack links detections across frames. All people go through one tracker, and each track takes the role (player / goalkeeper / referee) it was given most often, which removes per-frame label flicker. Fragments of a track that was lost briefly and reappears at the same pitch position are stitched back together.
3. **Ball.** The most confident ball detection per frame is kept. Detections that would require an impossible jump are dropped, and gaps up to one second are interpolated.
4. **Teams.** For each player, K-Means with k=2 separates jersey pixels from grass in the upper half of the box. A second K-Means over all players' median jersey colours gives the two teams. Goalkeepers wear a different kit, so they (and any "player" whose colour matches neither kit) join the team whose players they stand closest to.
5. **Camera motion.** Background corners outside the player boxes are tracked with Lucas-Kanade optical flow, and RANSAC fits a frame-to-first-frame homography to them. That models pan, tilt and zoom, and maps every position into the first frame's coordinate system.
6. **Pixels to metres.** Four points of a pitch area with known size define a perspective transform.
7. **Speed and distance.** Positions are smoothed, then displacement is measured over 5-frame windows. Values above 40 km/h are discarded and a running median removes one-off spikes caused by box jitter.
8. **Possession.** The player whose foot is nearest to the ball (within a threshold) has it. A possession only counts after 6 consecutive frames. When possession moves between two players of the same team it is a pass, otherwise a turnover.

The video is streamed frame by frame in both passes, so memory use stays flat regardless of clip length.

## Training the detector

```bash
python scripts/download_assets.py --dataset     # 372 labelled images, 4 classes
python training/train.py --epochs 40 --imgsz 640 --batch 8   # about 1 h on an M2
python training/evaluate.py                     # mAP on the validation split
```

Dataset: [football-players-detection](https://universe.roboflow.com/football-project-pifbc/football-players-detection-3zvbc-yyhdl) from Roboflow Universe (CC BY 4.0), downloaded from its [Hugging Face mirror](https://huggingface.co/datasets/martinjolif/football-player-detection), classes `ball`, `goalkeeper`, `player`, `referee`, split 298 / 49 / 25.

### Training run

YOLOv8s, 40 epochs at 640 px, on an Apple M2 with 8 GB RAM (MPS). Validation split, 49 images:

| Inference size | mAP50 | mAP50-95 | player AP50 | goalkeeper AP50 | referee AP50 | ball AP50 |
|---|---|---|---|---|---|---|
| 640 | 0.758 | 0.485 | 0.979 | 0.879 | 0.880 | 0.292 |
| 960 | 0.833 | 0.576 | 0.984 | 0.928 | 0.952 | 0.469 |
| **1280** (default) | 0.824 | 0.552 | 0.990 | 0.868 | 0.939 | 0.501 |

The ball is only a few pixels wide, so running inference at a higher resolution than training nearly doubles its AP; the pipeline therefore defaults to 1280 px and interpolates the frames where the ball is still missed (it is detected directly in 75% of the sample clip's frames).

mAP50 at 640 px during training: 0.70 (epoch 12), 0.71 (20), 0.75 (28), 0.76 (36), 0.76 (40). Curves and confusion matrices are in `runs/detect/football_yolov8s/`. Per-epoch validation was switched off from epoch 13 to keep the run fast on MPS, so `results.csv` holds validation metrics for epochs 1-12 and 40 only; the values in between come from `training/evaluate.py` on saved checkpoints.

On an 8 GB Mac use `python training/train.py --batch 4 --no-val --save-period 4` (see the notes at the top of [training/train.py](training/train.py)).

## Results on the sample clip

30 s of Bundesliga footage (750 frames, 1080p), processed in under a minute on an M2 (detection at about 17 fps):

| | Team 1 (white) | Team 2 (green) |
|---|---|---|
| Ball possession | 49.7% | 50.3% |
| Passes | 5 | 7 |
| Turnovers won | 2 | 3 |
| Distance covered (measured) | 453 m | 465 m |
| Top speed | 24.4 km/h | 23.9 km/h |

![Dashboard](docs/dashboard.png)

## Using your own video

Detection, tracking, teams and possession work on any similar broadcast angle. Speed and distance need the pitch calibration for that camera:

```bash
python scripts/calibrate_pitch.py -i input_videos/my_match.mp4 --preview   # see the current area
python scripts/calibrate_pitch.py -i input_videos/my_match.mp4             # click 4 new points
```

Paste the printed `pitch:` block into a copy of [configs/default.yaml](configs/default.yaml) and set `width_m` / `length_m` to the real size of the area you outlined.

## Project structure

```
football-analysis-system/
├── main.py                     command-line entry point
├── configs/default.yaml        all tunable settings
├── football_analysis/
│   ├── pipeline.py             orchestrates the two passes
│   ├── tracker.py              YOLOv8 + ByteTrack, ball clean-up
│   ├── team_assigner.py        K-Means jersey clustering
│   ├── camera_motion.py        optical-flow camera compensation
│   ├── view_transformer.py     pixel -> metre homography
│   ├── speed_distance.py       speed and distance
│   ├── possession.py           possession, passes, turnovers
│   ├── annotator.py            drawing
│   ├── stats.py                CSV / JSON / dashboard
│   ├── video_io.py             streaming reader / H.264 writer
│   ├── config.py, geometry.py
├── training/                   train.py, evaluate.py
├── scripts/                    download_assets.py, calibrate_pitch.py
├── tests/                      unit tests (pytest)
├── models/best.pt              fine-tuned YOLOv8 weights
├── input_videos/  output_videos/  stubs/
```

## Tests

```bash
python -m pytest tests -q
```

The tests cover the analysis logic with synthetic data (no model or video needed): ball interpolation and outlier rejection, role voting, homography, track stitching, speed and spike filtering, possession and pass detection, team clustering, and camera-motion recovery.

## Limitations

- Track ids are per appearance: a player who leaves the frame and returns gets a new id, so the per-player table lists tracks, not squad members.
- Speed and distance are only measured inside the calibrated pitch area (which is why goalkeepers show 0 m), and they are estimates: the default calibration is approximate and box jitter is magnified on the far side of the pitch.
- Possession uses 2D image distance, so a ball in the air passing over a player can be briefly attributed to them (the 6-frame rule filters most of these).
- Team assignment assumes two clearly different kit colours.

## Credits

- Dataset: Roboflow Universe *football-players-detection* (CC BY 4.0).
- Sample clip: DFL Bundesliga Data Shootout (Kaggle).
- Approach inspired by Abdullah Tarek's football analysis tutorial ([video](https://youtu.be/neBZ6huolkg), [code](https://github.com/abdullahtarek/football_analysis)); this implementation is written from scratch with a streaming architecture, homography-based camera compensation, role voting, track stitching, ball outlier rejection, pass / turnover detection and statistics exports.
- Built with [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics), OpenCV, scikit-learn, pandas and matplotlib.
