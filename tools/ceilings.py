"""Oracle ceilings on cached detector frames (tools/sqid_frames.py output): how much could perfect decisions gain?

  ids:  every detection matched to a true object (within 1 m) gets that object's id; false detections keep their
        native id (so they still count as false positives)
  gate: drop false detections (unmatched); keep native ids for the rest
  both: drop false detections and give true ids

Usage: python tools/ceilings.py runs/frames/sqid04/Warehouse_012.pkl --mode both --out runs/tracks/ceil_both_012.txt
"""
import argparse
import pickle
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("frames")
ap.add_argument("--mode", choices=["native", "ids", "gate", "both"], required=True)
ap.add_argument("--out", required=True)
a = ap.parse_args()
d = pickle.load(open(a.frames, "rb"))
sid = int(d["scene"].split("_")[-1])
off = 10**7  # keeps oracle ids apart from native ids
Path(a.out).parent.mkdir(parents=True, exist_ok=True)
n = 0
with open(a.out, "w") as fh:
    for f, rows in enumerate(d["frames"]):
        for cls, x, y, nv, sc, gt, box, nid in rows:
            if a.mode in ("gate", "both") and gt < 0:
                continue
            i = (gt + off) if (a.mode in ("ids", "both") and gt >= 0) else nid
            fh.write(f"{sid} {cls} {i} {f} " + " ".join(f"{v:.2f}" for v in box) + "\n")
            n += 1
print(a.mode, d["scene"], n, "rows")
