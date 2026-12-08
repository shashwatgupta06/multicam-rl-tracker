"""Train the learned association policy.

imitation: run the tracker with the correct assignments (from true ids), record every decision, and train the
           network to pick the correct option (cross-entropy over the object's options: each candidate track or
           "new track"). The tracker only ever sees clean histories.
rl:        start from an imitation checkpoint, roll the policy out on random clips with its own sampled decisions,
           and update with REINFORCE using the per-decision rewards (mc3d/trackers.py: reward). The tracker now
           sees the states its own mistakes create.

Usage: python tools/train_tracker.py imitation --frames runs/frames/<run>/W006.pkl,... --end 6000 --out runs/tracker/il
       python tools/train_tracker.py rl --init runs/tracker/il/net.pt --frames ... --end 6000 --out runs/tracker/rl
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
from mc3d.trackers import NEW_DIM, PAIR_DIM, PolicyAssoc, make_net  # noqa: E402
from run_tracker import load_frames, run  # noqa: E402


def pad_batch(recs):
    K = max(len(r[0]) for r in recs) + 1
    pf = torch.zeros(len(recs), K - 1, PAIR_DIM)
    mask = torch.zeros(len(recs), K, dtype=torch.bool)
    nf = torch.stack([torch.from_numpy(r[1]) for r in recs])
    for i, r in enumerate(recs):
        n = len(r[0])
        if n:
            pf[i, :n] = torch.from_numpy(r[0])
        mask[i, :n] = True
        mask[i, K - 1] = True
    return pf, nf, mask, K


def batch_logits(net, pf, nf, mask, K):
    B = pf.shape[0]
    s = net.pair(pf.reshape(-1, PAIR_DIM)).reshape(B, K - 1) if K > 1 else torch.zeros(B, 0)
    lg = torch.cat([s, net.new(nf)], 1)
    return lg.masked_fill(~mask, -1e9)


def target_index(r, K):
    """Records store choices as an index into the object's own options; 'new' is the last option."""
    return K - 1 if r[4] == len(r[0]) else r[4]


def chosen_index(r, K):
    return K - 1 if r[2] == len(r[0]) else r[2]


def imitation(a, data):
    recs = []
    for d in data:
        assoc = PolicyAssoc(mode="expert")
        run(d, assoc, 0, a.end)
        recs += assoc.records
    print("decisions:", len(recs), "new-track share:", round(np.mean([r[4] == len(r[0]) for r in recs]), 3), flush=True)
    net = make_net()
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    rng = np.random.default_rng(0)
    log = []
    for ep in range(a.epochs):
        idx = rng.permutation(len(recs))
        tot, acc, n = 0.0, 0, 0
        for b in range(0, len(idx), 512):
            br = [recs[i] for i in idx[b:b + 512]]
            pf, nf, mask, K = pad_batch(br)
            lg = batch_logits(net, pf, nf, mask, K)
            y = torch.tensor([target_index(r, K) for r in br])
            loss = torch.nn.functional.cross_entropy(lg, y)
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += loss.item() * len(br)
            acc += (lg.argmax(1) == y).sum().item()
            n += len(br)
        log.append({"epoch": ep, "loss": round(tot / n, 4), "train_acc": round(acc / n, 4)})
        print(log[-1], flush=True)
    return net, log


def rl(a, data):
    net = make_net()
    net.load_state_dict(torch.load(a.init, map_location="cpu"))
    opt = torch.optim.Adam(net.parameters(), lr=a.lr)
    rng = np.random.default_rng(1)
    baseline, log, t0 = 0.0, [], time.time()
    for it in range(a.iters):
        d = data[rng.integers(len(data))]
        s = int(rng.integers(0, max(1, a.end - a.clip)))
        assoc = PolicyAssoc(net, mode="sample", rng=rng)
        run(d, assoc, s, s + a.clip)
        recs = [r for r in assoc.records if len(r[0]) > 0 or True]
        if not recs:
            continue
        pf, nf, mask, K = pad_batch(recs)
        lg = batch_logits(net, pf, nf, mask, K)
        logp = torch.log_softmax(lg, 1)
        act = torch.tensor([chosen_index(r, K) for r in recs])
        rew = torch.tensor([r[3] for r in recs], dtype=torch.float32)
        adv = rew - baseline
        p = logp.exp()
        ent = -(p * logp.masked_fill(~mask, 0)).sum(1).mean()
        loss = -(adv * logp.gather(1, act[:, None]).squeeze(1)).mean() - a.ent * ent
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        baseline = 0.9 * baseline + 0.1 * rew.mean().item()
        if it % 10 == 0 or it == a.iters - 1:
            log.append({"iter": it, "scene": d["scene"], "mean_reward": round(rew.mean().item(), 4),
                        "agree_expert": round(float(np.mean([r[2] == r[4] for r in recs])), 4),
                        "entropy": round(ent.item(), 4), "min": round((time.time() - t0) / 60, 1)})
            print(log[-1], flush=True)
    return net, log


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["imitation", "rl"])
    ap.add_argument("--frames", required=True)
    ap.add_argument("--end", type=int, default=6000, help="train on frames [0, end) of each scene")
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--init")
    ap.add_argument("--iters", type=int, default=300)
    ap.add_argument("--clip", type=int, default=300)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--ent", type=float, default=0.01)
    a = ap.parse_args()
    torch.manual_seed(0)
    data = [load_frames(p) for p in a.frames.split(",")]
    # guard: trackers may only learn from train/dev scenes, never from scored (val/test) scenes
    split = json.loads((ROOT / "runs/stats/split.json").read_text())
    allowed = set(split["train"]) | set(split["dev"])
    bad = [d["scene"] for d in data if d["scene"] not in allowed]
    if bad:
        raise SystemExit(f"refusing to train on scored scenes: {bad}")
    net, log = imitation(a, data) if a.mode == "imitation" else rl(a, data)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    torch.save(net.state_dict(), out / "net.pt")
    (out / "log.json").write_text(json.dumps({"args": vars(a), "log": log}, indent=1))
    print("saved", out / "net.pt")


if __name__ == "__main__":
    main()
