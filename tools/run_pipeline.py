"""Run the geometry-first pipeline on one scene and write a prediction file in the official format.

Detection sources:
  --dets gt2d            the dataset's own 2D boxes (a perfect 2D detector: tests lifting + merging + tracking)
  --dets <file.npz>      saved detector output (arrays: frame, cam_idx, cls, x1, y1, x2, y2, score; plus `cams`)

Usage: python tools/run_pipeline.py Warehouse_022 --dets gt2d --out runs/pipeline/w022_gt2d.txt
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from mc3d.data import CLASS_ID, load_cameras, load_ground_truth  # noqa: E402
from mc3d.pipeline import Det2D, Tracker, lift, merge  # noqa: E402

# Cluster radius and track gate per class (m). First guesses from object sizes; tuned later on the dev split only.
RADIUS = {0: 1.0, 1: 2.5, 2: 1.0, 3: 1.5, 4: 1.0, 5: 1.0, 6: 2.0}
GATE = {0: 1.0, 1: 2.0, 2: 1.0, 3: 1.5, 4: 1.0, 5: 1.0, 6: 1.5}


def dets_from_gt(scene, cams):
    gt = load_ground_truth(scene)
    per = defaultdict(list)
    for f, objs in gt.items():
        for o in objs:
            for cid, b in o.get("2d bounding box visible", {}).items():
                if cid in cams:
                    per[f].append(Det2D(cid, CLASS_ID[o["object type"]], tuple(b)))
    n = max(gt) + 1
    del gt
    return per, n


def dets_from_npz(path, cams):
    z = np.load(path, allow_pickle=True)
    names = list(z["cams"])
    per = defaultdict(list)
    for f, ci, k, x1, y1, x2, y2, s in zip(z["frame"], z["cam_idx"], z["cls"], z["x1"], z["y1"], z["x2"], z["y2"], z["score"]):
        cid = names[int(ci)]
        if cid in cams:
            per[int(f)].append(Det2D(cid, int(k), (float(x1), float(y1), float(x2), float(y2)), float(s)))
    return per, int(z["frame"].max()) + 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("scene")
    ap.add_argument("--dets", required=True)
    ap.add_argument("--sizes", default=str(ROOT / "runs" / "stats" / "class_sizes_train.json"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--min_score", type=float, default=0.0)
    ap.add_argument("--min_h", type=float, default=0.0, help="ignore 2D boxes shorter than this (full-res pixels)")
    ap.add_argument("--ratio", default="", help="lo,hi: height-consistency window for upright classes (person, humanoids)")
    ap.add_argument("--max_frames", type=int, default=10**9)
    ap.add_argument("--coast", type=int, default=0, help="report confirmed tracks for this many missed frames")
    ap.add_argument("--det_every", type=int, default=1, help="use detections only on every Nth frame")
    ap.add_argument("--min_hits", type=int, default=3)
    ap.add_argument("--max_misses", type=int, default=30)
    ap.add_argument("--push", default="", help="cls:fraction,... push big objects away from the camera by fraction*mean(w,l)")
    a = ap.parse_args()
    t0 = time.time()
    cams = load_cameras(a.scene)
    sizes = {int(k): v for k, v in json.loads(Path(a.sizes).read_text()).items()}
    per, n = dets_from_gt(a.scene, cams) if a.dets == "gt2d" else dets_from_npz(a.dets, cams)
    sid = int(a.scene.split("_")[-1])
    tr = Tracker(GATE, coast=a.coast, min_hits=a.min_hits, max_misses=a.max_misses)
    upright = {0, 4, 5}
    class_h = {k: v[2] for k, v in sizes.items()}
    rlo, rhi = (float(x) for x in a.ratio.split(",")) if a.ratio else (0.0, 1e9)

    push = {int(c): float(fr) * (sizes[int(c)][0] + sizes[int(c)][1]) / 2 for c, fr in (x.split(':') for x in a.push.split(',') if x)}

    def lifted(d):
        if d.cls in upright and a.ratio:
            return lift(d, cams[d.cam], class_h, (rlo, rhi))
        return lift(d, cams[d.cam], push=push)
    rows = 0
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w") as fh:
        for f in range(min(n, a.max_frames)):
            pts = [] if f % a.det_every else [p for d in per.get(f, []) if d.score >= a.min_score and d.box[3] - d.box[1] >= a.min_h for p in [lifted(d)] if p is not None]
            for t, o in tr.step(merge(pts, RADIUS)):
                w, l, h = sizes[t.cls]
                fh.write(f"{sid} {t.cls} {t.id} {f} {t.x[0]:.2f} {t.x[1]:.2f} {h / 2:.2f} {w:.2f} {l:.2f} {h:.2f} {t.yaw:.2f}\n")
                rows += 1
    print(f"{a.scene}: {n} frames, {rows} rows, {tr.next_id - 1} track ids, {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
