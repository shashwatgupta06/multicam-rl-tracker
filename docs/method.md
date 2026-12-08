# Method

## Task and evaluation
AI City Challenge 2026, Track 1: for every frame of a multi-camera warehouse scene, output one 3D box per object with an
ID that stays the same over time and across cameras (7 classes: person, forklift, pallet truck, two AMRs, two
humanoids). Scored with NVIDIA's official 3D HOTA evaluator (3D-IoU matching; per class within a scene, scenes weighted
by label rows). Training uses the dev scenes Warehouse_006, 007 and 012; validation scenes 020, 021 and 022 are scored
once per variant. 021 is 020 re-rendered with a different appearance (same labels and cameras).

## Detections
NVIDIA's NGC Sparse4D (ResNet-101) multi-view detector, frozen, run through SparseQID's PyTorch port at 540×960. Every
detection with confidence ≥ 0.2 is cached with its 3D box, class, native instance ID and query feature
(`tools/sqid_dump.py`); trackers use confidence ≥ 0.4 (`tools/sqid_frames.py`). Each cached detection is labelled with
the true object within 1 m (Hungarian, per class) for training only.

## Tracker
- **State:** a constant-velocity Kalman filter per track on the floor plane. A track is confirmed after 10 matches and
  deleted after 90 missed frames (2 if unconfirmed). Reported boxes use the detector's size, height and yaw.
- **Assignment:** detections are processed in order of confidence. For each, the candidates are the same-class tracks
  within 3 m of their predicted position plus "start a new track".
- **Network:** two MLPs (64 units, 2 hidden layers). The pair scorer sees, for a (track, detection) pair: distance to
  the prediction (absolute and relative to a class gate), distance to the last matched position, frames since last
  matched, log hits, confirmed flag, speed, number of views, detection confidence, log age and class. The new-track
  scorer sees the nearest candidate distance, number of views, confidence and class. A softmax over the options gives
  the decision (argmax at test time).
- **Hand-built baseline:** the same life cycle with Hungarian matching on distance to the prediction and a per-class gate.

## Training
- **Stage 1, supervised (imitation):** the tracker is run with the correct decisions (continue the track whose most
  recent true ID equals the detection's, otherwise start a new track); every decision is a training example;
  cross-entropy over the options with class-balanced weights; 5 epochs.
- **Stage 2, RL:** REINFORCE on 300-frame clips sampled from the dev scenes, actions sampled from the policy.
  Per-frame score s_f = (correct − wrong − missed) / number of true objects, where a reported track is correct when its
  current detection carries the true ID it started with. A decision at frame f gets G_f = Σ_k 0.9^k s_{f+k};
  advantages are normalised per clip. Adam, learning rate 1e-4, gradient clip 1.0, 300 clips.
- **Variants:** RL from random weights; RL with a per-choice reward (+1/−1 for matching the correct choice); RL with
  one reward per clip; RL with extra actions (ignore a detection, hold back a report, end a missed track; these need
  class-balanced supervised weights, otherwise the policy learns to ignore every unmatched detection); DAgger
  (2 rounds of supervised retraining on states reached by the model, labelled by the track's most recent true ID).

## Easy-to-picture metrics
`tools/intuitive_metrics.py` matches output boxes to true objects each frame (same class, centre within 1 m) and
follows each object: mean length of an unbroken stretch under one ID, ID changes per object-minute, and distinct IDs
per object.
