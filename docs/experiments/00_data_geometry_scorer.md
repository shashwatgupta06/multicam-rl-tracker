# 00 — Data, geometry and scorer

**Question.** Before building anything: do we read the dataset correctly (calibration, box format, coordinate
frames), and do we have a scorer that reproduces the official 3D HOTA and that we understand?


## Data on disk
- Source: Hugging Face `nvidia/PhysicalAI-SmartSpaces`, folder `MTMC_Tracking_2026` (public, CC-BY 4.0, not gated).
- Downloaded: the validation split without depth maps, 5.1 GB, into `data/PhysicalAI-SmartSpaces/MTMC_Tracking_2026/val/`.
  Each scene folder holds `calibration.json`, `ground_truth.json`, `map.png` and `videos/Camera_XXXX.mp4`.
- Sizes on the hub (2026-12-01): train 37.7 GB of video and labels (20 scenes, 3–20 cameras each) plus 2.1 TB of
  depth; val 5.1 GB plus 322 GB of depth; test 6.6 GB (videos, calibration, map; no labels). The real test scenes
  Warehouse_026 and 027 have no `map.png` but carry a `vggt_reprojection_error.txt`, which suggests their
  calibration was estimated with VGGT.

| Val scene | Cameras | Frames (video) | Frames with labels | Label rows | Classes present |
|---|---|---|---|---|---|
| Warehouse_020 | 16 | 9000 | 9000 | 610,776 | Person, Forklift, PalletTruck |
| Warehouse_021 | 16 | 9000 | 9000 | 610,776 | Person, Forklift, PalletTruck |
| Warehouse_022 | 4 | 9270 | 9270 | 99,130 | Person, Forklift, NovaCarter, Transporter |

Camera IDs are not contiguous (Warehouse_020 has Camera_0000–0005, 0009–0013 and 0015–0019).

## Finding: Warehouse_021 is Warehouse_020 restyled
The two scenes have byte-identical `calibration.json` and `map.png`, and their label rows are identical apart from
the scene id (same md5 over all other columns). Only the videos differ. Side-by-side frames show 021 is a
restyled rendering of 020: blue and snowy lighting, recoloured clothing, and in places objects changed outright
(a forklift close to Camera_0010 at frame 4500 is rendered as a large cardboard box while its label still says
Forklift). See `runs/sim_vs_restyled/`.

What it means for the project:
- 020 vs 021 is a controlled pair: same geometry, same objects, same motion, different appearance. Any score gap
  between them is caused by appearance alone. This is the cleanest Sim2Real measurement available.
- The published val targets (HOTA 45.90 on 020, 7.15 on 021) imply that a model which works on plain simulation
  loses almost everything on the restyled copy.
- Some restyled labels may be impossible to detect from the pixels (an object that no longer looks like its
  class). The share of such cases is unknown.

## Calibration (Warehouse_020, all 16 cameras)
- Each camera stores `intrinsicMatrix` K (fx = fy, principal point at the image centre), `extrinsicMatrix` [R | t]
  (world → camera, R orthonormal to 1e-16), `cameraMatrix` P, and `homography` H.
- `H` equals columns 0, 1 and 3 of `P` exactly: it is the floor-plane homography (z = 0).
- `P` matches K[R | t] after scaling to P[2,3] = 1 only to within 4 % (largest relative entry difference).
  Open question: which one the data was generated with. Our overlays use K, R, t.
- Camera heights 2.0–5.8 m. World frame: z up, metres; camera centres match the stored `coordinates` x, y.

## Box format
Each label has `3d location`, `3d bounding box scale` (3 numbers), `3d bounding box rotation` ([0, 0, yaw],
radians), and `2d bounding box visible` per camera.

Convention test (`tools/check_geometry.py`): every 3D box in 40 sampled frames was projected into every camera
that sees it, under four candidate conventions, and the enclosing rectangle was compared with the stored 2D box.

| Convention | Median IoU with stored 2D box (n = 7,615) |
|---|---|
| scale[0] along the box's x axis, location = box centre | **0.512** |
| scale[1] along x, location = centre | 0.433 |
| scale[0] along x, location = bottom | 0.240 |
| scale[1] along x, location = bottom | 0.212 |

The IoUs are modest for every convention because the stored 2D boxes cover only the visible part, while a
projected 3D box covers the whole volume. The ranking is clear, and the overlays confirm it (boxes sit on the
people, forklifts and pallet trucks; `runs/geometry_check/Warehouse_020/`). The official scorer builds its boxes
the same way: width = scale[0] along the local x axis, length = scale[1] along y, height = scale[2], centred,
then rotated by yaw (`spatialai_data_utils/eval/common/utils.py`, `_boxes_to_corners`).

Note: the track page describes yaw as "about the y-axis"; in the data, z is up and yaw is a rotation about z.

## Scorer
NVIDIA's `evaluate_aicity_mtmc.py` (from `spatialai-data-utils`), which states it reproduces the official server.
It runs per (scene, class), averages classes within a scene without weights, then weights scenes by their number
of label rows, using frames [0, 9000) by default. 3D IoU needs PyTorch and pytorch3d.

Sanity checks (Warehouse_022, ground truth damaged in one way at a time with `tools/perturb.py`, seed 0):

| Prediction (Warehouse_022) | HOTA | DetA | AssA | LocA | Person HOTA | Forklift HOTA |
|---|---|---|---|---|---|---|
| Ground truth itself | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 |
| x, y noise, std 0.1 m | 65.04 | 65.00 | 65.08 | 77.69 | 51.71 | 80.33 |
| x, y noise, std 0.3 m | 29.50 | 29.46 | 29.53 | 67.56 | 14.81 | 50.68 |
| x, y noise, std 0.5 m | 15.54 | 15.55 | 15.54 | 64.99 | 5.94 | 32.21 |
| 30 % of rows dropped | 69.52 | 69.51 | 69.52 | 100.00 | 70.15 | 68.36 |
| Tracks cut every 300 frames (29 IDs → 472) | 33.72 | 100.00 | 11.64 | 100.00 | 26.33 | 38.59 |

Build note: pytorch3d at the pinned commit (33824be) does not compile against PyTorch 2.15 because its
`setup.py` forces `-std=c++17` and PyTorch now needs C++20. Built from a local clone with that flag changed to
`-std=c++20` (`third_party/pytorch3d`, CPU only).

Full validation, ground truth against itself: 100.00 on all three scenes (HOTA, DetA, AssA; LocA 99.9998).
The scene weights are the label rows inside frames [0, 9000): 020 = 610,776, 021 = 610,776, 022 = 96,827 (its
last 270 frames fall outside the window). So the weighted val score is 46 % Warehouse_020, 46 % its restyled
copy 021, and 7 % Warehouse_022. Scoring all of val takes about 12 minutes on one CPU core.

What the checks show:
- **The scorer works:** ground truth against itself gives 100 on every class.
- **Position error is by far the most expensive mistake.** Random noise of only 10 cm costs 35 HOTA points; 30 cm
  leaves 29.5. Small objects suffer most: a person box (about 0.6 m across) drops to 51.7 at 10 cm and 5.9 at
  50 cm, while forklifts hold up better. For a camera 6 m high (f = 1000 px), a 5-pixel foot-point error at 20 m is
  about 0.37 m, so pixel-level lifting errors alone could cost most of the score.
- **Noise lowers AssA as much as DetA.** With noisy boxes, an object is matched in some frames and missed in
  others, which breaks its association too. Per-frame noise is not "only" a localisation problem.
- **Missing 30 % of rows** lowers all three of HOTA, DetA and AssA to about 70, and leaves LocA at 100.
- **ID switches alone:** perfect boxes with tracks cut into 10-second pieces score DetA 100 but AssA 11.6, so HOTA
  is 33.7 (about the square root of DetA × AssA). Keeping IDs is half the metric.

## Log and file guide
- `logs/download_val.log` — dataset download.
- `logs/eval_env.log`, `logs/pytorch3d_build.log` — scorer environment installs.
- `runs/geometry_check/<scene>/report.json` — calibration consistency per camera and the convention test;
  `f<frame>_<camera>.jpg` — overlays (coloured: projected 3D box; white: stored 2D box).
- `runs/sim_vs_restyled/*.jpg` — the same frame from Warehouse_020 and 021.
- `runs/gt/val_gt.txt` — val labels in the official 11-column text format (`tools/gt_to_txt.py`);
  `runs/gt/*_scene.json` — scene-id maps for the scorer.
- `runs/scorer_check/<name>/` — scorer outputs: `eval.log` and `aicity_mtmc_hota_summary.json`.
