# 02 — Error budget: which stage costs the most?

**Method.** Replace pipeline stages with ground truth one at a time, cumulatively, and score each arm with the
official scorer on full dev scenes (9,000 frames). The jump between two arms is the most that fixing that stage can
gain. Hand-built tracker throughout (`mc3d/trackers.py`, confirm after 10 hits, keep lost tracks 90 frames).
Tools: `tools/oracle.py`, `tools/run_tracker.py`; inputs in `runs/frames/{rtdetrv2_r50_e1,gt2d,oracle_pos}/`.

| Arm | What is ground truth | 006 HOTA | 012 HOTA |
|---|---|---|---|
| A0 real | nothing (detector on even frames) | 9.81 | 17.98 |
| A1 perfect 2D | 2D boxes | 18.82 | 26.18 |
| A2 perfect positions | + 3D object centres, one per object per frame | 49.25 | 47.90 |
| A3 perfect ids | + identities (box: class-mean size, z = h/2, yaw 0) | 55.68 | 57.62 |
| A4 perfect yaw | + yaw (only size and z still ours) | 67.96 | 77.97 |
| GT | everything | 100 | 100 |

Cost of each stage (difference between arms, HOTA points):

| Stage | 006 | 012 |
|---|---|---|
| 2D detection (A1 − A0) | 9.0 | 8.2 |
| Lifting + merging cameras (A2 − A1) | **30.4** | **21.7** |
| Tracking / association (A3 − A2) | 6.4 | 9.7 |
| Yaw (A4 − A3) | 12.3 | 20.4 |
| Box size and height (100 − A4) | **32.0** | **22.0** |

Full DetA / AssA / LocA per arm: `runs/scorer_check/budget_<arm>_<scene>.summary`.

Reading:
- **Lifting/merging and box fit dominate.** Together (positions + yaw + size) they cost 65–75 points. With perfect
  inputs up to positions, our class-mean boxes and zero yaw already lose 44 (006) and 42 (012) points.
- **Association is a modest share:** 6–10 points when positions are perfect. With noisy positions it costs more, but
  RL's room is bounded by this stage. Note that the hand tracker fragments even on perfect positions (271 ids for 68
  objects on 006).
- **2D detection costs 8–9 points** on these simulated scenes. Restyled scenes (007, 021) will cost more.
- Fix order by budget: (1) lifting + merging, (2) box size/height and yaw, (3) detection, (4) association.
