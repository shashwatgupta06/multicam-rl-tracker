"""Convert a scene's ground_truth.json into the official 11-column AICity MTMC text format.

Columns: scene_id class_id object_id frame_id x y z width length height yaw
The stored "3d bounding box scale" is written in its stored order (as NVIDIA's loader does),
and yaw is the third entry of "3d bounding box rotation" (radians).

Usage: python tools/gt_to_txt.py Warehouse_020 Warehouse_021 Warehouse_022 --out runs/gt/val_gt.txt
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mc3d.data import CLASS_ID, load_ground_truth  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("scenes", nargs="+")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with out.open("w") as fh:
        for scene in args.scenes:
            sid = int(scene.split("_")[-1])
            gt = load_ground_truth(scene)
            for f in sorted(gt):
                for o in gt[f]:
                    x, y, z = o["3d location"]
                    w, l, h = o["3d bounding box scale"]
                    yaw = o["3d bounding box rotation"][2]
                    fh.write(f"{sid} {CLASS_ID[o['object type']]} {o['object id']} {f} "
                             f"{x:.2f} {y:.2f} {z:.2f} {w:.2f} {l:.2f} {h:.2f} {yaw:.2f}\n")
                    n += 1
            del gt
            print(scene, "done", flush=True)
    print("rows", n)


if __name__ == "__main__":
    main()
