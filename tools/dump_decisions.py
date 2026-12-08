"""Re-run the imitation and RL trackers (greedy, deterministic, same code as the evaluation) and log, for chosen people
and frames, every option the network scored for that person's detection: each candidate track with its distance from the
track's predicted position and how many frames it had been unseen, plus "start a new track", with the softmax probability.

Usage: python tools/dump_decisions.py --scene Warehouse_020 --people 11584,7060,4083,2421,4089,221 --frames 1100-1500,2000-2400,3050-3420,8160-8540
Output: runs/viz/decisions_<scene>.json
"""
from __future__ import annotations

import argparse
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from mc3d.rl_study import CAND_M, PAIR_DIM, Net, Policy, new_features, pair_features, rollout  # noqa: E402


class LoggingPolicy(Policy):
    def __init__(self, net, people, frames, log):
        super().__init__(net, mode="greedy", wide=False)
        self.people, self.frames, self.log = people, frames, log

    def assign(self, tracks, objs):
        taken, pairs, new = set(), [], []
        for j in sorted(range(len(objs)), key=lambda j: -objs[j].score):
            o = objs[j]
            ci = [i for i, t in enumerate(tracks) if i not in taken and t.cls == o.cls and np.hypot(*(t.x[:2] - o.xy)) <= CAND_M]
            pf = np.stack([pair_features(tracks[i], o) for i in ci]) if ci else np.zeros((0, PAIR_DIM), np.float32)
            nearest = min((np.hypot(*(tracks[i].x[:2] - o.xy)) for i in ci), default=CAND_M)
            nf = new_features(o, nearest)
            with torch.no_grad():
                lg = self.net.assign_logits(torch.from_numpy(pf), torch.from_numpy(nf), False).numpy()
            a = int(np.argmax(lg))
            if o.gt in self.people and self.frame in self.frames:
                p = np.exp(lg - lg.max())
                p /= p.sum()
                opts = [{"track": int(tracks[i].id), "dist_m": round(float(np.hypot(*(tracks[i].x[:2] - o.xy))), 2),
                         "unseen_frames": int(tracks[i].misses), "age_frames": int(tracks[i].age), "p": round(float(p[k]), 3)}
                        for k, i in enumerate(ci)]
                opts.append({"track": "new", "p": round(float(p[-1]), 3)})
                self.log.setdefault(str(self.frame), {})[str(o.gt)] = {
                    "options": opts, "chosen": a, "chosen_track": int(tracks[ci[a]].id) if a < len(ci) else "new",
                    "new_track_id": None}
            if a < len(ci):
                pairs.append((ci[a], j))
                taken.add(ci[a])
            else:
                new.append(j)
        return pairs, new


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", default="Warehouse_020")
    ap.add_argument("--people", required=True)
    ap.add_argument("--frames", required=True)
    a = ap.parse_args()
    people = {int(x) for x in a.people.split(",")}
    frames = set()
    for r in a.frames.split(","):
        lo, hi = map(int, r.split("-"))
        frames |= set(range(lo, hi + 1))
    d = pickle.load(open(ROOT / f"runs/frames/sqid/{a.scene}.pkl", "rb"))
    out = {}
    for arm, path in (("imitation", "runs/rlstudy/main/imitation/net.pt"), ("rl", "runs/rlstudy/main/r3/net.pt")):
        net = Net()
        net.load_state_dict(torch.load(ROOT / path))
        net.eval()
        log = {}
        pol = LoggingPolicy(net, people, frames, log)
        rows, _ = rollout(d, pol, 0, max(frames) + 1)
        # the id a new track received = next row's id for that detection; recover from the output rows
        out[arm] = log
        print(arm, "logged frames:", len(log), flush=True)
    (ROOT / f"runs/viz/decisions_{a.scene}.json").write_text(json.dumps(out))


if __name__ == "__main__":
    main()
