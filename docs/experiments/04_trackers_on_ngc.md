# 04 — Trackers on the frozen NGC Sparse4D detections

Baseline pivot (2026-12-06): the detector is NVIDIA's frozen Sparse4D, run through SparseQID's PyTorch port
(`tools/sqid_dump.py`), with one dump per scene in `runs/sqid/dump/`. Every tracker reads the same dump.

## Val reproduction (full scenes, official scorer)
| Scene | Native ids | Paper native | SparseQID replay | Paper SparseQID |
|---|---|---|---|---|
| 020 | 38.39 | 41.06 (paper's raw-NGC rerun 38.20) | 45.31 | 45.90 |
| 021 | 5.37 | 5.98 | 6.84 | 7.15 |
| 022 | 13.51 | 13.43 | 12.27 | 14.38 |

## Dev 012, train on frames 0–6000, score frames 6000–9000 (detections conf ≥ 0.4)
| Tracker | HOTA | DetA | AssA | LocA |
|---|---|---|---|---|
| Detector native ids | 51.92 | 75.41 | 37.65 | 83.55 |
| Hand-built (Kalman + Hungarian, untuned) | 58.62 | 74.62 | 46.69 | 83.32 |
| Imitation policy (5 epochs, 0–6000 of the same scene) | 66.73 | 74.41 | 60.24 | 83.33 |
| SparseQID ID decoder (trained by its authors on 35 scenes) | 66.96 | 75.49 | 60.73 | 83.55 |

Caveat: imitation was trained and tested on the same scene (other frames, same people and cameras). The fair test
trains on the dev scenes and scores val. Native and SparseQID tracks run from frame 0; hand and imitation start empty
at frame 6000.
