"""Turn a detection dump (tools/sqid_dump.py) into an official prediction file.

  native: the detector's own instance ids, detections with confidence >= --thr (the paper's frozen-detector baseline)
  sqid:   replay SparseQID's ID-prediction tracker on the same detections (should reproduce their submitted numbers)

Usage: python tools/sqid_tracks.py runs/sqid/dump/Warehouse_022.npz --mode native --out runs/sqid/tracks/native_Warehouse_022.txt
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "third_party" / "SparseQID" / "src"))
CKPT = ROOT / "third_party/sqid_ckpt/checkpoints/paper/ngc-frozen_v128_pe30_it6k.pth"


def write(path, sid, rows):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as fh:
        for f, k, i, b in rows:
            fh.write(f"{sid} {k} {i} {f} " + " ".join(f"{v:.2f}" for v in b) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dump")
    ap.add_argument("--mode", choices=["native", "sqid"], required=True)
    ap.add_argument("--thr", type=float, default=0.4)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    z = np.load(a.dump)
    sid = int("".join(c for c in str(z["scene"]) if c.isdigit()))
    keep = z["conf"] >= a.thr
    fr, k, b, nid = z["frame"][keep], z["cls"][keep], z["box"][keep], z["native_id"][keep]
    rows = []
    if a.mode == "native":
        rows = [(int(f), int(c), int(i), bb) for f, c, i, bb in zip(fr, k, nid, b) if i >= 0]
    else:
        import torch
        from sparseqid.build import load_pipeline
        from sparseqid.tracking import SparseQIDTracker

        dev = torch.device("cuda")
        _, memory, decoder, position, vocabulary, _, _ = load_pipeline(str(CKPT), device=dev)
        tr = SparseQIDTracker(decoder, memory, vocabulary, dev)  # defaults = submitted settings
        feat, xyz = z["feat"][keep], z["xyz_rc"][keep]
        conf = z["conf"][keep]
        idx = np.argsort(fr, kind="stable")
        bounds = np.searchsorted(fr[idx], np.arange(fr.max() + 2))
        for f in range(fr.max() + 1):
            s = idx[bounds[f]:bounds[f + 1]]
            with torch.no_grad():
                q = torch.from_numpy(feat[s].astype(np.float32)).to(dev)
                pf = position(torch.from_numpy(xyz[s]).to(dev)) if len(s) else None
                ids = tr.step(q, position_features=pf, positions=torch.from_numpy(b[s, :2]), scores=torch.from_numpy(conf[s]))
            for j, gid in zip(s, ids.tolist()):
                if gid >= 0:
                    rows.append((int(fr[j]), int(k[j]), int(gid), b[j]))
    write(a.out, sid, rows)
    print(a.mode, str(z["scene"]), len(rows), "rows", len({r[2] for r in rows}), "ids")


if __name__ == "__main__":
    main()
