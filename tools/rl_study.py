"""Train one arm of the RL study and write its predictions on evaluation frames.

Arms: hand | imitation | dagger | r1 (RL, choice reward, from imitation) | r2 (RL, score reward, from scratch)
      | r3 (RL, score reward, from imitation) | r4 (r3 + ignore/report/end decisions) | r5 (RL, sparse clip reward, from imitation)

Usage: python tools/rl_study.py r3 --train runs/frames/sqid/Warehouse_006.pkl,... --train_end 9000 \
          --eval runs/frames/sqid/Warehouse_020.pkl,... --out runs/rlstudy/<name>
Imitation is trained once per --out root and reused by the arms that start from it (runs/rlstudy/<root>/imitation/net.pt).
"""
from __future__ import annotations

import argparse
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
from mc3d.data import load_ground_truth  # noqa: E402
from mc3d.rl_study import Net, Policy, logp_and_targets, rollout  # noqa: E402
from run_tracker import write  # noqa: E402

ARMS = {"r1": ("choice", True, False), "r2": ("score", False, False), "r3": ("score", True, False),
        "r4": ("score", True, True), "r5": ("sparse", True, False)}  # reward, from imitation, wide


def load(p):
    with open(p, "rb") as fh:
        return pickle.load(fh)


def gt_counts(scene, n):
    g = load_ground_truth(scene)
    return np.array([len(g.get(f, [])) for f in range(n)])


def class_weights(recs):
    """Balance rare decisions: within each family (assign with no nearby track, report, end) every label gets the same
    total weight. Without this, false detections (labelled 'ignore') outnumber new objects and the policy ignores all."""
    from collections import Counter

    def key(r):
        if r[0] == "assign":
            return ("a0", r[4]) if len(r[2][0]) == 0 else ("other", 0)
        return (r[0], r[4])

    keys = [key(r) for r in recs]
    cnt = Counter(keys)
    fam = Counter()
    for (f, _), c in cnt.items():
        fam[f] += c
    ncls = Counter(f for f, _ in cnt)
    w = np.array([1.0 if k[0] == "other" else fam[k[0]] / (ncls[k[0]] * cnt[k]) for k in keys], np.float32)
    return torch.from_numpy(w)


def fit(net, recs, epochs, lr=1e-3, wide=True, log=None):
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    W = class_weights(recs)
    rng = np.random.default_rng(0)
    for ep in range(epochs):
        idx = rng.permutation(len(recs))
        tot = 0.0
        for b in range(0, len(idx), 1024):
            br = [recs[i] for i in idx[b:b + 1024]]
            wb = W[idx[b:b + 1024]]
            loss = -(wb * logp_and_targets(net, br, wide, 4)).sum() / wb.sum()
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += loss.item() * len(br)
        msg = {"epoch": ep, "nll": round(tot / len(recs), 4)}
        print(msg, flush=True)
        if log is not None:
            log.append(msg)
    return net


def imitation(train, end, epochs=5, log=None):
    recs = []
    for d in train:
        p = Policy(None, mode="expert", wide=True)
        rollout(d, p, 0, end)
        recs += p.records
    print("imitation decisions:", len(recs), flush=True)
    return fit(Net(), recs, epochs, log=log)


def dagger(net, train, end, rounds=2, log=None):
    agg = []
    for d in train:
        p = Policy(None, mode="expert", wide=False)
        rollout(d, p, 0, end)
        agg += p.records
    for r in range(rounds):
        for d in train:
            p = Policy(net, mode="greedy", wide=False)
            rollout(d, p, 0, end)
            agg += p.records  # states the policy itself reached, labelled with the expert action
        print(f"dagger round {r}: {len(agg)} decisions", flush=True)
        net = fit(net, agg, 2, lr=5e-4, wide=False, log=log)
    return net


def rl(net, train, counts, end, reward, wide, iters=300, clip=300, lr=1e-4, gamma=0.9, log=None):
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    rng = np.random.default_rng(1)
    t0 = time.time()
    for it in range(iters):
        k = int(rng.integers(len(train)))
        d, c = train[k], counts[k]
        s = int(rng.integers(0, max(1, end - clip)))
        p = Policy(net, mode="sample", wide=wide, rng=rng)
        _, sc = rollout(d, p, s, s + clip, c)
        recs = p.records
        if not recs:
            continue
        if reward == "choice":
            ret = np.array([1.0 if r[3] == r[4] else -1.0 for r in recs], np.float32)
        elif reward == "sparse":
            ret = np.full(len(recs), float(sc.mean()), np.float32)
        else:
            G = np.zeros(len(sc) + 1, np.float32)
            for f in range(len(sc) - 1, -1, -1):
                G[f] = sc[f] + gamma * G[f + 1]
            ret = np.array([G[r[1]] for r in recs], np.float32)
        adv = torch.from_numpy(ret)
        if reward != "sparse":
            adv = (adv - adv.mean()) / (adv.std() + 1e-6)
        else:
            adv = adv - (log[-1]["clip_score"] if log and "clip_score" in log[-1] else 0.0)
        lp = logp_and_targets(net, recs, wide, 3)
        loss = -(adv * lp).mean()
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        if it % 10 == 0 or it == iters - 1:
            msg = {"iter": it, "scene": d["scene"], "clip_score": round(float(sc.mean()), 4),
                   "agree_expert": round(float(np.mean([r[3] == r[4] for r in recs])), 4), "min": round((time.time() - t0) / 60, 1)}
            print(msg, flush=True)
            if log is not None:
                log.append(msg)
    return net


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("arm", choices=["hand", "imitation", "dagger", *ARMS])
    ap.add_argument("--train", default="")
    ap.add_argument("--train_end", type=int, default=9000)
    ap.add_argument("--eval", required=True)
    ap.add_argument("--eval_start", type=int, default=0)
    ap.add_argument("--iters", type=int, default=300)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    torch.manual_seed(0)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    split = json.loads((ROOT / "runs/stats/split.json").read_text())
    allowed = set(split["train"]) | set(split["dev"])
    train = [load(p) for p in a.train.split(",") if p]
    if any(d["scene"] not in allowed for d in train):
        raise SystemExit("refusing to train on scored scenes")
    log, wide = [], False
    if a.arm == "hand":
        from mc3d.trackers import HandAssoc
        from run_tracker import run
        net = None
    else:
        il_path = out.parent / "imitation" / "net.pt"
        if a.arm == "imitation" or not il_path.exists():
            net = imitation(train, a.train_end, log=log)
            il_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(net.state_dict(), il_path)
        if a.arm == "dagger":
            net = Net()
            net.load_state_dict(torch.load(il_path))
            net = dagger(net, train, a.train_end, log=log)
        elif a.arm in ARMS:
            reward, from_il, wide = ARMS[a.arm]
            net = Net()
            if from_il:
                net.load_state_dict(torch.load(il_path))
            counts = [gt_counts(d["scene"], d["n_frames"]) for d in train]
            net = rl(net, train, counts, a.train_end, reward, wide, iters=a.iters, lr=1e-4 if from_il else 1e-3, log=log)
        elif a.arm == "imitation":
            net = Net()
            net.load_state_dict(torch.load(il_path))
        torch.save(net.state_dict(), out / "net.pt")
    for p in a.eval.split(","):
        d = load(p)
        if net is None:
            rows, _ = run(d, HandAssoc(), a.eval_start, None)
        else:
            net.eval()
            rows, _ = rollout(d, Policy(net, mode="greedy", wide=wide), a.eval_start, d["n_frames"])
        write(rows, d, out / f"{d['scene']}.txt")
        print("wrote", out / f"{d['scene']}.txt", len(rows), "rows", flush=True)
    (out / "log.json").write_text(json.dumps({"args": vars(a), "log": log}, indent=1))


if __name__ == "__main__":
    main()
