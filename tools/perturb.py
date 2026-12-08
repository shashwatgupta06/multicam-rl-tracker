"""Make a controlled 'prediction' by damaging the ground truth in one way, to see what the scorer punishes.

Modes (one per run):
  shift  <sigma_m>   add Gaussian noise (std sigma, metres) to x and y of every row
  drop   <fraction>  delete that fraction of rows at random (missed detections)
  frag   <frames>    cut every track into pieces of that many frames, each with a new ID (ID switches)
  yaw    <degrees>   rotate every box by that many degrees
  size   <factor>    scale width, length and height by that factor

Usage: python tools/perturb.py gt.txt out.txt shift 0.3 [--seed 0]
"""
from __future__ import annotations

import argparse

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("gt")
    ap.add_argument("out")
    ap.add_argument("mode", choices=["shift", "drop", "frag", "yaw", "size"])
    ap.add_argument("value", type=float)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    d = np.loadtxt(a.gt)
    if a.mode == "shift":
        d[:, 4:6] += rng.normal(0, a.value, size=(len(d), 2))
    elif a.mode == "drop":
        d = d[rng.random(len(d)) >= a.value]
    elif a.mode == "frag":
        seg = np.floor(d[:, 3] / a.value)
        # new id = unique (scene, class, old id, segment) combination
        key = d[:, 0] * 1e12 + d[:, 1] * 1e10 + d[:, 2] * 1e4 + seg
        _, d[:, 2] = np.unique(key, return_inverse=True)
    elif a.mode == "yaw":
        d[:, 10] += np.radians(a.value)
    elif a.mode == "size":
        d[:, 7:10] *= a.value
    fmt = ["%d", "%d", "%d", "%d"] + ["%.2f"] * 7
    np.savetxt(a.out, d, fmt=fmt)
    print(a.mode, a.value, "rows", len(d))


if __name__ == "__main__":
    main()
