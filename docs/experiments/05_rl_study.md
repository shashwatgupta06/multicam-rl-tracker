# 05 — RL study: how to train the tracker's decisions

Same small network, same frozen NGC Sparse4D detections (conf ≥ 0.4), trained on dev 006/007/012 (all frames), scored once
on val 020/021/022 with the official scorer. One run per arm (seed 0), so differences under about 1 HOTA
cannot be told apart from run-to-run noise. Code: `mc3d/rl_study.py`, `tools/rl_study.py`, `tools/rl_study_all.sh`;
outputs `runs/rlstudy/main/<arm>/`, scores `runs/scorer_check/rl_<arm>_<scene>.summary`, logs `logs/rlstudy_<arm>.log`.
Total run time 1 h 20 min on CPU (2026-12-07 18:40–20:00).

| Arm | How it is trained | 020 HOTA (AssA) | 021 HOTA (AssA) | 022 HOTA (AssA) | Weighted val |
|---|---|---|---|---|---|
| Detector native ids | — | 38.39 (33.82) | 5.37 (3.35) | 13.51 (6.70) | 21.3 |
| A hand-built | rules (Kalman + Hungarian) | 40.86 (36.68) | 6.03 (4.11) | 13.03 (6.45) | 22.7 |
| B imitation | copy correct decisions | 40.31 (35.34) | 6.70 (4.85) | 14.03 (7.40) | 22.8 |
| C DAgger (label fixed) | imitation + 2 rounds on its own states | 43.08 (40.42) | 5.62 (3.81) | 13.64 (7.26) | 23.6 |
| C DAgger, first run (label bug) | | 29.99 (20.78) | 3.53 (1.81) | 9.91 (4.60) | 16.3 |
| R1 RL, choice reward, from B (label fixed) | +1/−1 for matching the correct choice | 42.66 (39.84) | 6.22 (4.27) | 13.72 (7.09) | 23.7 |
| R1, first run (label bug) | | 42.96 (40.22) | 6.29 (4.34) | 13.83 (7.19) | 23.8 |
| R2 RL, score reward, from scratch | per-frame identity score | 26.70 (27.25) | 6.16 (4.72) | 11.72 (6.37) | 15.9 |
| **R3 RL, score reward, from B** | per-frame identity score, discounted | **44.99 (43.43)** | **7.01 (5.28)** | 14.29 (7.64) | **25.1** |
| R4 = R3 + ignore/report/end | wider action space | 41.93 (38.96) | 5.97 (4.02) | **14.57 (7.84)** | 23.2 |
| R5 RL, sparse clip reward, from B | one number per clip | 40.18 (35.17) | 6.59 (4.73) | 13.80 (7.16) | 22.6 |
| SparseQID (paper's tracker, our replay) | 35 scenes, 8×A100 | 45.31 (44.03) | 6.84 (5.00) | 12.27 (5.57) | 25.1 |
| Paper's published target | | 45.90 | 7.15 | 14.38 | |

Weighted val = scene HOTA weighted by label rows (46 % / 46 % / 7 %), as the official scorer does.

Reading (one run each):
- **RL from imitation with a dense score reward (R3) is the best of our arms:** +4.7 HOTA / +8.1 AssA over imitation on
  020, small gains on 021 and 022. It reaches the paper's tracker level (25.1 weighted) with a 2-layer network trained in
  minutes on 3 scenes, on CPU.
- **Starting point matters:** the same RL from scratch (R2) collapses on 020 (26.7).
- **Reward design matters:** rewarding "copy the correct choice" (R1) gives +2.7 on 020; the score reward (R3) +4.7; a
  single reward per clip (R5) learns nothing in 300 iterations (≈ imitation).
- **A wider action space (R4) is mixed:** best on 022, worse than R3 on 020/021. Extra decisions add noise to learn.
- **DAgger, first run, 16.3: label bug (found 2026-12-08).** The expert label judged a track by the first true object it
  followed, so after any switch it said "start a new track" (6,721 ids on 020 vs 933 for imitation; DAgger nll 0.40 vs 0.04).
  Fixed to the object the track follows now (`last_gt`). Fixed DAgger: 23.6, above imitation (22.8), below R3 (25.1).
  R1 uses the same label as its reward; fixed R1: 23.7 (first run 23.8). Old outputs: runs/rlstudy/main_v1.
- **Easy-to-picture numbers, val 020** (`tools/intuitive_metrics.py`; seconds an ID lasts / switches per object-minute / IDs
  per object): native 2.4 / 18.3 / 55.4; hand 4.0 / 10.9 / 16.6; imitation 5.9 / 7.2 / 12.7; **R3 8.0 / 5.3 / 10.8**;
  R1 7.5 / 5.5 / 20.2; DAgger 2.0 / 20.8 / 20.8; R5 5.5 / 7.8 / 13.4; R4 5.8 / 7.1 / 19.7; R2 0.2 / 166.5 / 29.4.
  DAgger and R1 raise HOTA but split objects into many duplicate IDs that flicker; R3 is best on every measure.
- Imitation alone does not beat the hand-built tracker on 020: copying correct decisions does not transfer across scenes
  by itself; RL fine-tuning is what lifts it.
