"""Convert a Sparse4D detection dump into cached tracker frames (same format as tools/build_frames.py, plus the
detector's full box and native id per object). Objects are labelled with the true id within 1 m (Hungarian, per class)
when ground truth exists.

Rows per object: (cls, x, y, n_views=1, conf, gt_id, box7, native_id)
Usage: python tools/sqid_frames.py runs/sqid/dump/Warehouse_022.npz --out runs/frames/sqid/Warehouse_022.pkl [--thr 0.3]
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
from mc3d.data import CLASS_ID, load_ground_truth  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dump")
    ap.add_argument("--out", required=True)
    ap.add_argument("--thr", type=float, default=0.3)
    ap.add_argument("--n_frames", type=int, default=9000)
    a = ap.parse_args()
    z = np.load(a.dump)
    scene = str(z["scene"])
    keep = z["conf"] >= a.thr
    fr, k, cf, b, nid = z["frame"][keep], z["cls"][keep], z["conf"][keep], z["box"][keep], z["native_id"][keep]
    try:
        gt = load_ground_truth(scene)
    except FileNotFoundError:
        gt = {}
    order = np.argsort(fr, kind="stable")
    bounds = np.searchsorted(fr[order], np.arange(a.n_frames + 1))
    frames, lab, tot = [], 0, 0
    for f in range(a.n_frames):
        s = order[bounds[f]:bounds[f + 1]]
        gid = [-1] * len(s)
        g = gt.get(f, [])
        for c in set(k[s].tolist()):
            oi = [i for i, j in enumerate(s) if k[j] == c]
            gi = [o for o in g if CLASS_ID[o["object type"]] == c]
            if oi and gi:
                D = np.array([[np.hypot(b[s[i], 0] - o["3d location"][0], b[s[i], 1] - o["3d location"][1]) for o in gi] for i in oi])
                r, cc = linear_sum_assignment(D)
                for r_, c_ in zip(r, cc):
                    if D[r_, c_] <= 1.0:
                        gid[oi[r_]] = int(gi[c_]["object id"])
        frames.append([(int(k[j]), float(b[j, 0]), float(b[j, 1]), 1, float(cf[j]), gid[i], b[j].tolist(), int(nid[j])) for i, j in enumerate(s)])
        tot += len(s)
        lab += sum(x >= 0 for x in gid)
    sizes = {int(q): v for q, v in json.loads((ROOT / "runs/stats/class_sizes_train.json").read_text()).items()}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "wb") as fh:
        pickle.dump({"scene": scene, "n_frames": a.n_frames, "frames": frames, "observed": list(range(a.n_frames)), "sizes": sizes,
                     "source": a.dump, "thr": a.thr}, fh)
    print(scene, tot, "objects,", round(lab / max(tot, 1), 3), "matched to a true object")


if __name__ == "__main__":
    main()
