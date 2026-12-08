"""Lift + merge detections into per-frame 3D objects once, label each with its true object id, and cache them.

Every tracker (hand-built, imitation, RL) then reads the same cached frames, so they are compared on identical input.

Output pickle: {"scene", "n_frames", "frames": [list of (cls, x, y, n_views, score, gt_id)], "sizes"}.
gt_id is the id of the true object within 1 m (Hungarian per class), or -1 for a false detection.

Usage: python tools/build_frames.py Warehouse_006 --dets runs/dets/<run>/Warehouse_006.npz --out runs/frames/<run>/Warehouse_006.pkl
"""
from __future__ import annotations

import argparse
import json
import pickle
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
from mc3d.data import CLASS_ID, load_cameras, load_ground_truth  # noqa: E402
from mc3d.pipeline import assemble  # noqa: E402
from run_pipeline import RADIUS, dets_from_gt, dets_from_npz  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("scene")
    ap.add_argument("--dets", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--min_h", type=float, default=40)
    ap.add_argument("--ratio", default="0.85,1.2")
    ap.add_argument("--push", default="6:0.5")
    ap.add_argument("--min_score", type=float, default=0.5)
    ap.add_argument("--match_m", type=float, default=1.0)
    ap.add_argument("--lifter", default="", help="lifter.pkl; learned for AMRs + humanoids, fallback for people")
    a = ap.parse_args()
    cams = load_cameras(a.scene)
    sizes = {int(k): v for k, v in json.loads((ROOT / "runs/stats/class_sizes_train.json").read_text()).items()}
    class_h = {k: v[2] for k, v in sizes.items()}
    rr = tuple(float(x) for x in a.ratio.split(",")) if a.ratio else None
    push = {int(c): float(fr) * (sizes[int(c)][0] + sizes[int(c)][1]) / 2 for c, fr in (x.split(":") for x in a.push.split(",") if x)}
    lifter = None
    if a.lifter:
        with open(a.lifter, 'rb') as fh:
            lifter = pickle.load(fh)
    per, n = dets_from_gt(a.scene, cams) if a.dets == "gt2d" else dets_from_npz(a.dets, cams)
    gt = load_ground_truth(a.scene)
    frames = []
    stats = {"objs": 0, "labelled": 0}
    for f in range(n):
        objs = assemble(per.get(f, []), cams, class_h, sizes, min_h=a.min_h, ratio=rr, push=push, min_score=a.min_score,
                        lifter=lifter, learned=(2, 3, 4, 5), fallback=(0,))
        gid = [-1] * len(objs)
        g = gt.get(f, [])
        for k in {o.cls for o in objs}:
            oi = [i for i, o in enumerate(objs) if o.cls == k]
            gi = [o for o in g if CLASS_ID[o["object type"]] == k]
            if not gi:
                continue
            D = np.array([[np.hypot(objs[i].xy[0] - q["3d location"][0], objs[i].xy[1] - q["3d location"][1]) for q in gi] for i in oi])
            r, c = linear_sum_assignment(D)
            for r_, c_ in zip(r, c):
                if D[r_, c_] <= a.match_m:
                    gid[oi[r_]] = int(gi[c_]["object id"])
        frames.append([(o.cls, float(o.xy[0]), float(o.xy[1]), o.n_views, float(o.score), gid[i]) for i, o in enumerate(objs)])
        stats["objs"] += len(objs)
        stats["labelled"] += sum(x >= 0 for x in gid)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "wb") as fh:
        pickle.dump({"scene": a.scene, "n_frames": n, "frames": frames, "observed": sorted(per.keys()), "sizes": sizes, "args": vars(a)}, fh)
    print(a.scene, n, "frames;", stats["objs"], "objects,", round(stats["labelled"] / max(stats["objs"], 1), 3), "matched to a true object")


if __name__ == "__main__":
    main()
