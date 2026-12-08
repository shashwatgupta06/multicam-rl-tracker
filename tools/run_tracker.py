"""Run a tracker over cached frames (tools/build_frames.py) and write predictions in the official format.

Usage: python tools/run_tracker.py runs/frames/<run>/Warehouse_006.pkl --tracker hand --out runs/tracks/<name>.txt
       python tools/run_tracker.py <pkl> --tracker policy --ckpt runs/tracker/<run>/net.pt --out ...
Options --start/--end restrict the frame window (both trackers start empty at --start).
"""
from __future__ import annotations

import argparse
import pickle
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from mc3d.trackers import HandAssoc, Obj, PolicyAssoc, Tracker, make_net  # noqa: E402


def load_frames(path):
    with open(path, "rb") as fh:
        return pickle.load(fh)


def to_objs(rows):
    return [Obj(r[0], np.array([r[1], r[2]]), r[3], r[4], r[5], r[6] if len(r) > 6 else None, r[7] if len(r) > 7 else -1) for r in rows]


def run(data, assoc, start=0, end=None, min_hits=10, max_misses=90):
    tr = Tracker(assoc, min_hits=min_hits, max_misses=max_misses)
    obs = set(data["observed"])
    end = min(end or data["n_frames"], data["n_frames"])
    out = []
    for f in range(start, end):
        for t in tr.step(to_objs(data["frames"][f]) if f in obs else None):
            out.append((f, t.cls, t.id, float(t.x[0]), float(t.x[1]), t.yaw, t.box))
    return out, tr


def write(rows, data, path):
    sid = int(data["scene"].split("_")[-1])
    sz = data["sizes"]
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as fh:
        for f, k, i, x, y, yaw, box in rows:
            if box is not None:  # detector box: its size, height and yaw; position from the track
                fh.write(f"{sid} {k} {i} {f} {x:.2f} {y:.2f} {box[2]:.2f} {box[3]:.2f} {box[4]:.2f} {box[5]:.2f} {box[6]:.2f}\n")
                continue
            w, l, h = sz[k]
            fh.write(f"{sid} {k} {i} {f} {x:.2f} {y:.2f} {h / 2:.2f} {w:.2f} {l:.2f} {h:.2f} {yaw:.2f}\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("frames")
    ap.add_argument("--tracker", choices=["hand", "policy"], default="hand")
    ap.add_argument("--ckpt")
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--end", type=int, default=None)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    data = load_frames(a.frames)
    if a.tracker == "hand":
        assoc = HandAssoc()
    else:
        import torch

        net = make_net()
        net.load_state_dict(torch.load(a.ckpt, map_location="cpu"))
        net.eval()
        assoc = PolicyAssoc(net, mode="greedy")
    rows, tr = run(data, assoc, a.start, a.end)
    write(rows, data, a.out)
    extra = ""
    if a.tracker == "policy":
        r = np.array([x[3] for x in assoc.records])
        extra = f", decisions {len(r)}, mean reward {r.mean():.3f}, agree with expert {np.mean([x[2] == x[4] for x in assoc.records]):.3f}"
    print(f"{data['scene']} [{a.start},{a.end}): {len(rows)} rows, {tr.next_id - 1} ids{extra}")


if __name__ == "__main__":
    main()
