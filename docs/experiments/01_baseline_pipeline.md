# 01 — Baseline pipeline: detector, lifting, merging, tracking

**Goal.** Build the first complete pipeline from video to scored 3D tracks, using only generic pretrained weights
(ImageNet/COCO), and measure each stage. It is the baseline the RL tracker will be compared against.


## Decisions
- Pretrained weights: generic only. Detector: RT-DETR v2 (ResNet-50), COCO weights `PekingU/rtdetr_v2_r50vd`
  (Apache-2.0), retrained for the 7 classes.
- Dev split, kept apart from training (`runs/stats/split.json`). Warehouse_006 and 007 are a simulated/restyled
  pair with people, forklifts and pallet trucks, like val 020/021. Warehouse_012 has AMRs and humanoids, like val
  022. All tuning happens on dev; val is scored only at milestones.
- The training split also comes in pairs that share calibration and labels (000/001, 002/003, 004/005,
  006/007). 008/009 and 017/018 share calibration only. A pair is never split across train and dev.
- Class size priors are mean box sizes over the training scenes, one label row in 30
  (`runs/stats/class_sizes_train.json`).

## Pipeline (mc3d/pipeline.py, tools/run_pipeline.py)
1. **Lift:** bottom-centre pixel of each 2D box → floor point through the inverse floor homography.
2. **Merge:** greedy clustering per class within a radius (person 1 m, forklift 2.5 m, …), at most one point per
   camera per cluster. The position is a mean weighted by 1/distance².
3. **Track:** per-class constant-velocity Kalman filter, Hungarian matching on floor distance with a per-class
   gate. A track is confirmed after 3 hits and deleted after 30 misses (2 if not yet confirmed).
4. **Box:** class mean size, z = height / 2, yaw = direction of motion when moving.

## Lifting error (dataset 2D boxes, before any detector)
`tools/lift_error.py`, every 90th frame, distance from the lifted point to the true object centre.

Warehouse_020, people, by 2D box height (median / p90, metres):

| Box height | <10 px | 10–20 | 20–40 | 40–80 | 80–160 | ≥160 |
|---|---|---|---|---|---|---|
| Person | 37.8 / 104 | 28.8 / 85 | 11.5 / 31 | 0.35 / 9.0 | 0.20 / 1.8 | 0.19 / 0.47 |

The dataset's "visible" 2D boxes include slivers of objects that are almost fully hidden; one is 8×1 px. Lifting
those gives errors of tens of metres. People whose visible box is under half the size of their full projected box
have a median error of 9.4 m. Clean, fully visible people: 0.12 m.

**Height-consistency check** (Warehouse_006, boxes ≥ 40 px). Ratio = box height ÷ the pixel height a
typical-height object would have at the lifted floor point:

| Person ratio | <0.5 | 0.5–0.7 | 0.7–0.85 | 0.85–1.15 |
|---|---|---|---|---|
| Median error (m) | 3.19 | 4.90 | 3.28 | 0.20 |

The two humanoid classes behave the same way. It does not apply to flat objects: AMRs are 0.23 m tall, so their
boxes are mostly the top surface. It is therefore used only for people and humanoids.

## Pipeline scores with the dataset's 2D boxes (no detector yet)

| Version | Scene, frames | HOTA | DetA | AssA | LocA | Person HOTA |
|---|---|---|---|---|---|---|
| v0: no filters | val 020, all 9000 | 11.04 | 11.23 | 15.66 | 45.40 | 7.21 |
| v1: boxes ≥ 40 px | dev 006, 0–3000 | 23.09 | 18.77 | 36.86 | 40.48 | 13.72 |
| v2: + height check (0.85–1.2) | dev 006, 0–3000 | 23.31 | 19.52 | 36.78 | 40.48 | 14.38 |
| v3: v2 + report missed tracks for 10 frames | dev 006, 0–3000 | 22.66 | 18.43 | 36.78 | 40.46 | 14.02 |
| v4: v2 + pallet-truck push 0.5 | dev 006, 0–3000 | 25.40 | 21.23 | 37.04 | 41.32 | 14.38 |
| v5: v4 + confirm after 10 hits | dev 006, 0–3000 | 25.51 | 21.57 | 36.79 | 41.32 | 14.24 |
| **v6: v5 + keep lost tracks 90 frames** (hand-built baseline) | dev 006, 0–3000 | **25.95** | 21.60 | 37.64 | 41.32 | 14.64 |

Pallet-truck HOTA by version: 28.76 (v2) → 35.03 (v4). Reporting predicted positions while a track is missed
(v3) did not help, so it is off.

(v0 was a diagnostic run on val before the dev split existed. It is not used for tuning.)

Per-frame check of lift + merge before tracking (`tools/diag_merge.py`, Warehouse_006, frames 0–3000, v2
filters):

| Class | Recall @ 1 m | Precision @ 1 m | Merged objects per true object | Median error |
|---|---|---|---|---|
| Person | 0.59 | 0.70 | 0.84 | 0.16 m |
| Forklift | 0.90 | 0.50 | 1.78 | 0.36 m |
| PalletTruck | 0.99 | 0.70 | 1.41 | 0.50 m |

Every labelled object has a 2D box in at least one camera; 82 % of people have a box ≥ 40 px tall.

Reading:
- **People:** the per-frame merged positions that do match are accurate (0.16 m), but 41 % of people are missed
  in a given frame. That is because their only views are occluded or under 40 px.
- **Forklifts and pallet trucks** are found but duplicated (1.4–1.8 clusters per object). The bottom-centre of a big
  box is not the object's centre, so views from different cameras land metres apart.
- **The tracker fragments badly:** 2,095 track IDs on Warehouse_006, which has 68 objects. In frames 0–3000, 43
  real people produce 762 output person IDs, 769 of all 1,169 output IDs last under 30 frames, and person AssA
  stays near 10 whatever the confirmation and deletion settings.

**Push for big objects** (`--push`): the bottom-centre of a big object's box is its near side, so the point is
moved away from the camera by a fraction of the mean footprint. Per-frame median error at push 0.5: pallet trucks
0.50 → 0.155 m (recall @ 0.5 m 0.58 → 0.84), forklifts 0.36 → 0.54 m (worse). At push 1.0 both get worse. So it
is used for pallet trucks only.

## Detector timing (2026-12-02, while frame extraction was loading the CPU)
- Training, RT-DETR v2 R50, 960×544, batch 8, bf16: 9.3 images/s, 9.7 GB GPU memory.
- Detection, batch 32: 35 images/s.
- Plan: one pass over the training scenes' frames (every 30th frame, about 65k images). Detection on every 2nd
  frame, with the tracker bridging the skipped frames.

## Detector (2026-12-02)
`runs/detector/rtdetrv2_r50_e1`: RT-DETR v2 R50 from COCO weights, one pass over 63,600 frames of the 17 training
scenes (every 30th frame of every camera, 960×540), batch 8, lr 1e-4 (backbone 1e-5), cosine schedule, horizontal
flip only. Took 68 min at 15.5 images/s with 9.7 GB of GPU memory. Mean loss per 1,000 steps: 17.3 → 12.0 → 10.9
→ 11.5 → 11.3 → 10.1 → 10.3 → 10.1.

Dev check (`tools/eval_detector.py`, every 3rd extracted dev frame, score ≥ 0.5, IoU ≥ 0.5, labelled boxes ≥ 20 px
tall in the 960-wide frame, i.e. ≥ 40 px at full size). Recall / precision:

| Scene | Person | Forklift | PalletTruck | NovaCarter | Transporter | FourierGR1T2 | AgilityDigit |
|---|---|---|---|---|---|---|---|
| 006 (simulated) | 0.767 / 0.851 | 0.613 / 0.729 | 0.225 / 0.867 | | | | |
| 007 (006 restyled) | 0.646 / 0.797 | 0.471 / 0.761 | 0.166 / 0.719 | | | | |
| 012 | 0.971 / 0.909 | | | 0.969 / 0.981 | 0.976 / 0.975 | 0.968 / 0.968 | 0.981 / 0.966 |

- Appearance alone (006 → 007, same objects and cameras) costs 12–14 points of recall on people and forklifts.
- Pallet-truck recall is very low even on plain simulation (0.23). Not investigated yet.

Detection over the dev and val videos runs on every 2nd frame at 44 images/s (`tools/detect_all.sh`). The trackers
predict positions on the frames in between.

## Trackers on cached frames (mc3d/trackers.py, tools/build_frames.py, run_tracker.py, train_tracker.py)
All trackers read the same cached per-frame 3D objects and share the same track life cycle. They differ only in
the association step: hand-built (Hungarian on distance), or a learned policy that scores every (track, object)
pair plus a "new track" option. The policy is trained by imitation (copy the correct assignment, from true ids) or
by RL (REINFORCE on its own sampled decisions, rewarded +1 for a correct continuation or birth, −1 for an identity
switch or a needless new track, −0.5 for pulling a false detection into a track).

Dry run with the dataset's 2D boxes, Warehouse_012: imitation trained on frames 0–6000 (5 epochs, 238k decisions,
train accuracy 0.999), evaluated on frames 6000–9000:

| Tracker | HOTA | DetA | AssA | LocA |
|---|---|---|---|---|
| Hand-built | 28.40 | 30.48 | 26.78 | 51.04 |
| Imitation | 28.11 | 30.39 | 26.38 | 51.04 |

On its own decisions the imitation policy agrees with the correct choice only 76 % of the time (99.9 % on the clean
histories it was trained on). That is the train/test mismatch RL is meant to address.

## Log and file guide
- `logs/download_train.log`, `logs/build_det_dataset.log` — data download and frame extraction.
- `logs/gpu_runs.log` — start and end of every GPU run.
- `runs/stats/` — `split.json`, `class_sizes_train.json`, `train_scenes.json` (per-scene counts and hashes),
  `lift_error_<scene>.json`.
- `runs/pipeline/<scene>_<dets>_<version>.txt` — predictions; `runs/scorer_check/<name>/` — scores.
- `runs/detector/<run>/` — `config.json`, `train_log.jsonl`, `model/`, `eval_score0.5.json`; `runs/dets/<run>/<scene>.npz` — detections; `logs/detect_<run>.log`.
- `runs/frames/<dets>/<scene>.pkl` — cached per-frame 3D objects; `runs/tracks/*.txt` — tracker outputs; `runs/tracker/<run>/` — `net.pt`, `log.json`.
- `data/det/<scene>/` — extracted frames and `labels.json`.
