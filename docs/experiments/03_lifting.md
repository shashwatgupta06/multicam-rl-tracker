# 03 — Lifting fixes (stage cost 22–30 HOTA in exp 02)

All on dev with the dataset's 2D boxes, hand-built tracker, full scenes. Started 2026-12-06.

## What the people loss is made of (Warehouse_006, every 30th frame)
- 28 % of people have no view that passes the 40 px + height checks (feet hidden in every camera).
- Of people with a good view, 99.5 % survive merging within 0.5 m. **Merging is not the problem.**
- 21 % of person views that pass the checks are still wrong (> 0.5 m): the source of false objects
  (per-frame person precision @ 0.5 m = 0.65).

## Things tried
| Idea | Measurement | Verdict |
|---|---|---|
| Box centre or top + class height instead of the bottom edge | 006: worse for every class (cameras 2–3 m high). 012: centre better for AMRs (NovaCarter 0.31 → 0.15 m, Transporter 0.62 → 0.37 m) | superseded by the learned lifter |
| Crossing bearings (box column) of occluded views from ≥ 2 cameras | bearings are accurate (249/253 within 0.3 m), but only 36 of ~330 sampled people have occluded views in ≥ 2 cameras; recall 0.547 → 0.551 | dropped (code kept, off) |
| Box-height cut 40 → 30 → 20 px | person recall 0.547 → 0.560 → 0.562, precision 0.648 → 0.623 → 0.620 | keep 40 |
| **Learned lifter** (`mc3d/lifter.py`, `tools/train_lifter.py`, runs/lifter/v1): gradient-boosted trees on box + camera geometry predict distance along the bearing, sideways offset and the view's own expected error; trained on 662k labelled views from the 17 training scenes | per-view median error on dev: Transporter 0.61 → 0.14, NovaCarter 0.29 → 0.09, humanoids about the same, people 0.23 → 0.34, forklifts 1.1 → 1.8, pallet trucks 0.54 → 0.88. Recovering hidden-feet person views: 012 94 % kept at 0.20 m; 006 17 % kept at 0.41 m | **hybrid**: learned for AMRs + humanoids; for people only on views the height check rejects (if its predicted error < 0.5 m); bottom edge for the rest |

## Hybrid lifter, full-scene HOTA (dataset 2D boxes, hand tracker)
| Scene | Before | Hybrid | Change |
|---|---|---|---|
| 006 | 18.82 | 18.86 | +0.0 |
| 012 | 26.18 | **32.66** | +6.5 (NovaCarter 28.7 → 39.8, Transporter 17.0 → 24.7, FourierGR1T2 36.1 → 43.6) |

People stay the weakest class (HOTA 11 on 006, 20 on 012, AssA 6–13). The learned lifter does not generalise to the
crowded, low-camera layout of 006. Forklifts and pallet trucks lose mostly on box fit (LocA 35–36).
