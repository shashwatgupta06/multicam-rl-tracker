# Reinforcement learning for multi-camera 3D tracking

A small learned tracker for warehouse scenes from the **AI City Challenge 2026, Track 1** (people, forklifts and
robots followed in 3D across up to 20 calibrated cameras), trained in two stages: supervised learning from labelled
assignments, then **reinforcement learning on its own decisions**. All comparisons use identical 3D detections from
NVIDIA's frozen Sparse4D detector, so only the tracker changes.

![Before RL (left) and after RL (right) on the same detections; a colour change is an ID switch](docs/media/case_crossing_A.gif)

## Result

Unseen validation scene Warehouse_020 (16 cameras, 5 minutes, 79 people and vehicles), same detections in every row:

| Tracker | Seconds an ID lasts | ID switches per object-minute | IDs per real object |
|---|---|---|---|
| Classic Kalman-filter tracker | 4.0 | 10.9 | 16.6 |
| Stage 1: supervised | 5.9 | 7.2 | 12.7 |
| **Stage 2: RL fine-tuning (per-frame reward)** | **8.0** | **5.3** | **10.8** |

Over the whole scene there are 132 twelve-second windows in which the RL model keeps a person's ID while the stage-1
model breaks it at least twice, and none the other way round.

Official 3D HOTA on all three validation scenes (`results/val_hota.csv`; weighted as the official scorer does):

| Tracker | 020 | 021 (restyled 020) | 022 | Weighted |
|---|---|---|---|---|
| Detector's own IDs | 38.39 | 5.37 | 13.51 | 21.27 |
| Classic Kalman-filter tracker | 40.86 | 6.03 | 13.03 | 22.68 |
| Stage 1: supervised | 40.31 | 6.70 | 14.03 | 22.81 |
| **Stage 2: RL fine-tuning** | **44.99** | **7.01** | 14.29 | **25.14** |
| SparseQID ID decoder (published, replayed on the same detections) | 45.31 | 6.84 | 12.27 | 25.06 |

The RL-fine-tuned tracker is a 2-layer MLP trained on 3 scenes in minutes on a CPU; it reaches the level of the
published ID decoder, which was trained on 35 scenes.

## How it works

Per frame, for every detection, the network scores the options *continue one of the nearby tracks* or *start a new
track*, from geometry only: distance to each track's Kalman-predicted position, frames since the track was last
matched, track age and speed, number of views and detection confidence. Detections are assigned one at a time,
highest confidence first. Details: [docs/method.md](docs/method.md).

- **Stage 1, supervised (imitation).** The network copies the correct assignment derived from ground-truth IDs.
  It is right 99.9 % of the time on its training histories, but only 62–76 % when it runs on its own: it has only seen
  histories without mistakes.
- **Stage 2, RL (REINFORCE).** The same network plays 300-frame clips with its own sampled decisions. Each frame is
  scored (+1 per object reported under its own ID, −1 per wrong ID and per missed object, divided by the number of
  objects); each decision is credited with the discounted sum of the following frames' scores. 300 clips from 3 dev
  scenes, about 14 minutes on a CPU.

## What the RL model learned

Read from the logged option scores of both models on the same frames (`tools/dump_decisions.py`):

1. **Do not let a track go stale.** People often get two overlapping detections. Before RL, the extra one fed a
   second track and the person's own track stopped being updated; 8 frames later the model scored that track 0 % and
   the person changed ID. After RL, the person's own track kept being updated and scored 100 %.
2. **Do not revive lost tracks.** Before RL, a track lost 2.6 s earlier scored 56 % and was handed to a nearby person.
   After RL, the same kind of track scored 38 % and was declined.

## What mattered (one run per variant)

| Variant | Weighted HOTA | Seconds an ID lasts (020) |
|---|---|---|
| RL from random weights | 16.08 | 0.2 (166 switches per minute) |
| RL rewarded for matching the correct choice | 23.65 | 7.5 (but 20.2 IDs per object) |
| RL with one reward per clip | 22.68 | 5.5 |
| RL with extra start / end / hide-track actions | 23.26 | 5.8 |
| DAgger (supervised, retrained on its own states) | 23.56 | 2.0 (flickering duplicates) |
| **RL from stage 1, per-frame score** | **25.14** | **8.0** |

- Start RL from the supervised model; from scratch it collapses.
- Reward the outcome densely; a single reward per clip learned nothing in this budget.
- A wider action space did not help.
- For DAgger, "correct" must be defined for the states the model actually reaches: labelling a track by the first
  object it followed teaches it to fragment tracks (first run 16.3, fixed 23.6).

![Second example](docs/media/case_crossing_B.gif)

## Earlier experiments

Before using the frozen Sparse4D detector, the full pipeline was built from generic weights (COCO-pretrained
RT-DETR v2, homography lifting, a learned per-view lifter, cross-camera merging). An error budget that swaps one
stage at a time for ground truth showed that lifting to 3D and box fitting cost 22–30 and 34–52 HOTA points, far more
than association; see [docs/experiments/](docs/experiments/README.md) (experiments 00–03). Experiment 04 reproduces
the published frozen-detector baselines; experiment 05 is the RL study.

## Reproduce

1. **Data:** `nvidia/PhysicalAI-SmartSpaces` on Hugging Face, folder `MTMC_Tracking_2026` (CC-BY 4.0), without
   `depth_maps/`, into `data/PhysicalAI-SmartSpaces/`.
2. **Scorer:** NVIDIA's `evaluate_aicity_mtmc.py` from
   [video-search-and-summarization](https://github.com/NVIDIA-AI-Blueprints/video-search-and-summarization)
   (`libs/analytics/spatialai-data-utils`, sparse clone into `third_party/vss`), with its pinned requirements, PyTorch
   and pytorch3d. pytorch3d at the pinned commit needs `-std=c++20` instead of `-std=c++17` in its `setup.py` to build
   against current PyTorch. Wrapper: `tools/score.sh` (`EVAL_PYTHON` selects the environment).
3. **Detections:** [SparseQID](https://github.com/playbox-dev/SparseQID)'s PyTorch port of the NGC Sparse4D detector
   (clone into `third_party/SparseQID`, checkpoint `checkpoints/paper/ngc-frozen_v128_pe30_it6k.pth` from its Hugging
   Face repo; NVIDIA Open Model License, not redistributed here). Frames: `tools/extract540.py`; detections:
   `tools/sqid_dump.py <scene>`; tracker input: `tools/sqid_frames.py`.
4. **RL study:** `tools/gt_to_txt.py` for ground-truth files, then `tools/rl_study_all.sh`.
5. **Figures:** `tools/intuitive_metrics.py`, `tools/find_rl_cases.py`, `tools/find_crossing_cases.py`,
   `tools/dump_decisions.py`, `tools/render_crossings.py`.

## Layout

- `mc3d/` – data loading, camera geometry, lifting and merging, trackers (`trackers.py`), RL study (`rl_study.py`).
- `tools/` – scripts for every experiment step.
- `docs/` – method and experiment write-ups; `results/` – final tables.

## Licence

MIT (code). Dataset: CC-BY 4.0 (NVIDIA). Detector weights: NVIDIA Open Model License, not included.
