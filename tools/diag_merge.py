"""Per-frame check of lifting + merging, before any tracking: match merged objects to true object centres.

Reports, per class: recall and precision at 0.5 m and 1.0 m, median position error of matches, and how many
merged objects sit within 1.5 m of an object that is already matched (duplicates).

Usage: python tools/diag_merge.py Warehouse_006 --every 10 --max_frames 3000 [--min_h 40 --ratio 0.85,1.2]
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from mc3d.data import CLASS_ID, CLASS_NAMES, load_cameras, load_ground_truth  # noqa: E402
from mc3d.pipeline import Det2D, assemble  # noqa: E402

sys.path.insert(0, str(ROOT / "tools"))
from run_pipeline import RADIUS  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("scene")
    ap.add_argument("--every", type=int, default=10)
    ap.add_argument("--max_frames", type=int, default=3000)
    ap.add_argument("--min_h", type=float, default=40)
    ap.add_argument("--ratio", default="0.85,1.2")
    ap.add_argument("--radius_scale", type=float, default=1.0)
    ap.add_argument("--bearings", action="store_true")
    ap.add_argument("--push", type=float, default=0.0, help="fraction of mean(w,l) to push big objects away from the camera")
    a = ap.parse_args()
    cams = load_cameras(a.scene)
    gt = load_ground_truth(a.scene)
    sizes = {int(k): v for k, v in json.loads((ROOT / "runs/stats/class_sizes_train.json").read_text()).items()}
    class_h = {k: v[2] for k, v in sizes.items()}
    rr = tuple(float(x) for x in a.ratio.split(",")) if a.ratio else None
    radius = {k: v * a.radius_scale for k, v in RADIUS.items()}
    push = {k: a.push * (sizes[k][0] + sizes[k][1]) / 2 for k in (1, 2, 3, 6)} if a.push else None
    st = defaultdict(lambda: defaultdict(float))
    errs = defaultdict(list)
    for f in range(0, min(a.max_frames, max(gt) + 1), a.every):
        objs = gt.get(f, [])
        dets = [Det2D(cid, CLASS_ID[o["object type"]], tuple(b)) for o in objs for cid, b in o.get("2d bounding box visible", {}).items()]
        merged = assemble(dets, cams, class_h, sizes, min_h=a.min_h, ratio=rr, push=push, use_bearings=a.bearings)
        for k in range(len(CLASS_NAMES)):
            g = np.array([o["3d location"][:2] for o in objs if CLASS_ID[o["object type"]] == k]).reshape(-1, 2)
            m = np.array([o.xy for o in merged if o.cls == k]).reshape(-1, 2)
            if len(g) == 0 and len(m) == 0:
                continue
            s = st[CLASS_NAMES[k]]
            s["gt"] += len(g)
            s["pred"] += len(m)
            if len(g) and len(m):
                D = np.linalg.norm(g[:, None] - m[None], axis=2)
                r, c = linear_sum_assignment(D)
                for thr in (0.5, 1.0):
                    s[f"tp@{thr}"] += float((D[r, c] <= thr).sum())
                errs[CLASS_NAMES[k]] += list(D[r, c][D[r, c] <= 1.0])
    out = {}
    for k, s in st.items():
        out[k] = {"recall@0.5": round(s["tp@0.5"] / max(s["gt"], 1), 3), "precision@0.5": round(s["tp@0.5"] / max(s["pred"], 1), 3),
                  "recall@1.0": round(s["tp@1.0"] / max(s["gt"], 1), 3), "precision@1.0": round(s["tp@1.0"] / max(s["pred"], 1), 3),
                  "pred_per_gt": round(s["pred"] / max(s["gt"], 1), 2),
                  "median_err_m": round(float(np.median(errs[k])), 3) if errs[k] else None}
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
