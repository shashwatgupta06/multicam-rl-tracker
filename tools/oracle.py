"""Oracle inputs for the error budget: replace pipeline stages with ground truth.

positions: cached frames (as tools/build_frames.py) whose objects are the true object centres, one per object per
           frame. Feeding them to a tracker measures what tracking + box fit lose when lifting/merging is perfect.
ids:       a prediction file with true centres AND true ids; only the box is ours (class-mean size, z = h/2) and
           yaw is either 0 (--yaw zero) or the true yaw (--yaw gt). Measures what box fit alone loses.

Usage: python tools/oracle.py positions Warehouse_006 --out runs/frames/oracle_pos/Warehouse_006.pkl
       python tools/oracle.py ids Warehouse_006 --yaw zero --out runs/tracks/oracle_ids_yaw0_Warehouse_006.txt
"""
from __future__ import annotations

import argparse
import json
import pickle
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from mc3d.data import CLASS_ID, load_ground_truth  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["positions", "ids"])
    ap.add_argument("scene")
    ap.add_argument("--yaw", choices=["zero", "gt"], default="zero")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    sizes = {int(k): v for k, v in json.loads((ROOT / "runs/stats/class_sizes_train.json").read_text()).items()}
    gt = load_ground_truth(a.scene)
    n = max(gt) + 1
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    if a.mode == "positions":
        frames = [[(CLASS_ID[o["object type"]], float(o["3d location"][0]), float(o["3d location"][1]), 1, 1.0, int(o["object id"]))
                   for o in gt.get(f, [])] for f in range(n)]
        with open(a.out, "wb") as fh:
            pickle.dump({"scene": a.scene, "n_frames": n, "frames": frames, "observed": list(range(n)), "sizes": sizes}, fh)
    else:
        sid = int(a.scene.split("_")[-1])
        with open(a.out, "w") as fh:
            for f in range(n):
                for o in gt.get(f, []):
                    k = CLASS_ID[o["object type"]]
                    w, l, h = sizes[k]
                    yaw = o["3d bounding box rotation"][2] if a.yaw == "gt" else 0.0
                    x, y = o["3d location"][:2]
                    fh.write(f"{sid} {k} {o['object id']} {f} {x:.2f} {y:.2f} {h / 2:.2f} {w:.2f} {l:.2f} {h:.2f} {yaw:.2f}\n")
    print(a.mode, a.scene, n, "frames ->", a.out)


if __name__ == "__main__":
    main()
