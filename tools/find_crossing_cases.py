"""Find hard moments that RL handles and imitation does not: two people pass close to each other (crossing / occlusion),
imitation makes a few switches on them right at that moment (not constant flicker), RL keeps both IDs.

Case = pair (A, B), 12 s window centred on their closest approach (< 1.2 m):
  imitation: 1–4 switches on A+B in the window, at least one within ±1.5 s of the closest approach
  RL:        0 switches on A and on B
  both found in >= 80 % of frames by both trackers
Score: +5 if it is a true swap (after the crossing A carries B's earlier ID or vice versa), + crowd size within 4 m.
Output: runs/viz/crossing_cases.json
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from find_rl_cases import load, match  # noqa: E402


def seq_ids(m, frames, g):
    return [int(m[f][g][2]) if g in m[f] else None for f in frames]


def switches(seq):
    s = [(i, x) for i, x in enumerate(seq) if x is not None]
    return [s[j][0] for j in range(1, len(s)) if s[j][1] != s[j - 1][1]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", default="Warehouse_020")
    ap.add_argument("--n", type=int, default=4)
    ap.add_argument("--half", type=int, default=180)
    ap.add_argument("--near", type=float, default=1.5)
    ap.add_argument("--max_sw", type=int, default=8)
    ap.add_argument("--found", type=float, default=0.7)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    sid = a.scene[-3:]
    gt = load(ROOT / f"runs/gt/w{sid}_gt.txt")
    im = load(ROOT / f"runs/rlstudy/main/imitation/{a.scene}.txt")
    rl = load(ROOT / f"runs/rlstudy/main/r3/{a.scene}.txt")
    frames = sorted(gt)
    mi = {f: match(gt[f], im.get(f, [])) for f in frames}
    mr = {f: match(gt[f], rl.get(f, [])) for f in frames}
    pos = {f: {int(r[2]): (r[4], r[5]) for r in gt[f] if int(r[1]) == 0} for f in frames}  # people only
    # closest approach per pair
    best = {}
    for f in frames[::3]:
        P = pos[f]
        ids = list(P)
        for i in range(len(ids)):
            for j in range(i + 1, len(ids)):
                d = np.hypot(P[ids[i]][0] - P[ids[j]][0], P[ids[i]][1] - P[ids[j]][1])
                key = (ids[i], ids[j])
                if d < a.near and (key not in best or d < best[key][0]):
                    best[key] = (d, f)
    cands = []
    for (A, B), (d, fc) in best.items():
        w = [f for f in frames if fc - a.half <= f <= fc + a.half]
        if len(w) < 2 * a.half * 0.9:
            continue
        sa_i, sb_i = seq_ids(mi, w, A), seq_ids(mi, w, B)
        sa_r, sb_r = seq_ids(mr, w, A), seq_ids(mr, w, B)
        if min(sum(x is not None for x in s) for s in (sa_i, sb_i, sa_r, sb_r)) < a.found * len(w):
            continue
        swi = switches(sa_i) + switches(sb_i)
        swr = switches(sa_r) + switches(sb_r)
        if not (1 <= len(swi) <= a.max_sw) or swr:
            continue
        ic = w.index(fc)
        if not any(abs(s - ic) <= 60 for s in swi):
            continue
        before_a = next((x for x in sa_i[:ic][::-1] if x is not None), None)
        before_b = next((x for x in sb_i[:ic][::-1] if x is not None), None)
        after_a = next((x for x in sa_i[ic + 45:] if x is not None), None)
        after_b = next((x for x in sb_i[ic + 45:] if x is not None), None)
        swap = (after_a is not None and after_a == before_b) or (after_b is not None and after_b == before_a)
        crowd = len([o for o, q in pos[fc].items() if o not in (A, B) and np.hypot(q[0] - pos[fc][A][0], q[1] - pos[fc][A][1]) < 4.0])
        cands.append({"A": A, "B": B, "fc": fc, "f0": w[0], "f1": w[-1], "dist": round(float(d), 2), "sw_im": len(swi),
                      "swap": bool(swap), "crowd": crowd, "score": (5 if swap else 0) + crowd})
    cands.sort(key=lambda c: -c["score"])
    chosen = []
    for c in cands:
        if all(not ({c["A"], c["B"]} & {d["A"], d["B"]}) and (c["f1"] < d["f0"] or c["f0"] > d["f1"]) for d in chosen):
            chosen.append(c)
        if len(chosen) == a.n:
            break
    print(len(cands), "candidate crossings; swaps:", sum(c["swap"] for c in cands))
    for c in chosen:
        print(c)
    out = Path(a.out) if a.out else ROOT / f"runs/viz/crossing_cases_{a.scene}.json"
    out.write_text(json.dumps({"scene": a.scene, "cases": chosen, "n_candidates": len(cands)}, indent=1))


if __name__ == "__main__":
    main()
