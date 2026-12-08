"""Find moments where the imitation tracker breaks an object's ID but the RL tracker keeps it (same detections), and
export everything a viewer needs to replay them.

Case = (true object, 12 s window): imitation shows >= 2 ID switches on the object, RL shows 0, the object is found in
>= 80 % of frames by both, and preferably another object passes within 2 m (crossings make the difference visible).

Output JSON (runs/viz/cases.json): per case, frames sampled at 15 fps, the boxes of every object near the focus for
imitation, RL and ground truth, the focus object's id sequence per tracker, and the switch frames.
Usage: python tools/find_rl_cases.py --scene Warehouse_020 --imitation runs/rlstudy/main/imitation --rl runs/rlstudy/main/r3
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

ROOT = Path(__file__).resolve().parents[1]
CLS = ["Person", "Forklift", "NovaCarter", "Transporter", "FourierGR1T2", "AgilityDigit", "PalletTruck"]


def load(p):
    d = np.loadtxt(p, ndmin=2)
    by = defaultdict(list)
    for r in d:
        by[int(r[3])].append(r)
    return by


def match(g, p):
    """per frame: true id -> predicted row (same class, centre within 1 m)."""
    out = {}
    for c in {int(r[1]) for r in g}:
        gi = [r for r in g if int(r[1]) == c]
        pi = [r for r in p if int(r[1]) == c]
        if not pi:
            continue
        D = np.array([[np.hypot(a[4] - b[4], a[5] - b[5]) for b in pi] for a in gi])
        rr, cc = linear_sum_assignment(D)
        for i, j in zip(rr, cc):
            if D[i, j] <= 1.0:
                out[int(gi[i][2])] = pi[j]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", default="Warehouse_020")
    ap.add_argument("--imitation", default=str(ROOT / "runs/rlstudy/main/imitation"))
    ap.add_argument("--rl", default=str(ROOT / "runs/rlstudy/main/r3"))
    ap.add_argument("--window", type=int, default=360)
    ap.add_argument("--n", type=int, default=4)
    ap.add_argument("--radius", type=float, default=9.0)
    ap.add_argument("--out", default=str(ROOT / "runs/viz/cases.json"))
    a = ap.parse_args()
    sid = a.scene[-3:]
    gt = load(ROOT / f"runs/gt/w{sid}_gt.txt")
    im = load(Path(a.imitation) / f"{a.scene}.txt")
    rl = load(Path(a.rl) / f"{a.scene}.txt")
    frames = sorted(gt)
    mi = {f: match(gt[f], im.get(f, [])) for f in frames}
    mr = {f: match(gt[f], rl.get(f, [])) for f in frames}
    pos = {f: {int(r[2]): (r[4], r[5], int(r[1])) for r in gt[f]} for f in frames}
    cands = []
    ids = sorted({g for f in frames for g in pos[f]})
    for g in ids:
        fs = [f for f in frames if g in pos[f]]
        for s in range(0, len(fs) - a.window, a.window // 3):
            w = fs[s:s + a.window]
            seq_i = [int(mi[f][g][2]) if g in mi[f] else None for f in w]
            seq_r = [int(mr[f][g][2]) if g in mr[f] else None for f in w]
            fi = [x for x in seq_i if x is not None]
            fr = [x for x in seq_r if x is not None]
            if len(fi) < 0.8 * len(w) or len(fr) < 0.8 * len(w):
                continue
            sw_i = sum(1 for x, y in zip(fi, fi[1:]) if x != y)
            sw_r = sum(1 for x, y in zip(fr, fr[1:]) if x != y)
            if sw_i < 2 or sw_r > 0:
                continue
            near = min((np.hypot(pos[f][g][0] - q[0], pos[f][g][1] - q[1]) for f in w[::5] for o, q in pos[f].items() if o != g), default=99)
            cands.append({"gt": g, "cls": pos[w[0]][g][2], "f0": w[0], "f1": w[-1], "sw_i": sw_i, "near": float(near),
                          "score": sw_i + (3 if near < 2.0 else 0)})
    cands.sort(key=lambda c: -c["score"])
    chosen = []
    for c in cands:
        if all(c["gt"] != d["gt"] and (c["f1"] < d["f0"] or c["f0"] > d["f1"]) for d in chosen):
            chosen.append(c)
        if len(chosen) == a.n:
            break
    print(f"{len(cands)} candidate windows; chosen:", [(c["gt"], CLS[c["cls"]], c["f0"], c["sw_i"], round(c["near"], 1)) for c in chosen])
    cases = []
    for c in chosen:
        g = c["gt"]
        fr = [f for f in frames if c["f0"] <= f <= c["f1"]][::2]
        centre = np.mean([pos[f][g][:2] for f in fr if g in pos[f]], axis=0)
        def boxes(src, f):
            return [[int(r[2]), int(r[1]), *[round(float(v), 2) for v in r[4:11]]] for r in src.get(f, [])
                    if np.hypot(r[4] - centre[0], r[5] - centre[1]) <= a.radius]
        case = {"gt": g, "cls": CLS[c["cls"]], "f0": c["f0"], "f1": c["f1"], "centre": [round(float(v), 2) for v in centre],
                "frames": fr, "imitation": [boxes(im, f) for f in fr], "rl": [boxes(rl, f) for f in fr],
                "truth": [boxes(gt, f) for f in fr],
                "focus_imitation": [int(mi[f][g][2]) if g in mi[f] else -1 for f in fr],
                "focus_rl": [int(mr[f][g][2]) if g in mr[f] else -1 for f in fr]}
        for k in ("imitation", "rl"):
            seq = case[f"focus_{k}"]
            prev, sw = None, []
            for i, x in enumerate(seq):
                if x >= 0:
                    if prev is not None and x != prev:
                        sw.append(i)
                    prev = x
            case[f"switches_{k}"] = sw
        cases.append(case)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps({"scene": a.scene, "fps": 15, "cases": cases}, separators=(",", ":")))
    print("wrote", a.out, round(Path(a.out).stat().st_size / 1e6, 2), "MB")


if __name__ == "__main__":
    main()
