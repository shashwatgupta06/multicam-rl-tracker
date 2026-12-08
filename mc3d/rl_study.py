"""RL study: one tracker, one small network, several ways to train it.

Decisions made by the network each frame:
  assign  - for each detection: continue one of the nearby tracks, start a new track, or (wide) ignore it
  report  - (wide) for each matched track: output it this frame or hold it back
  end     - (wide) for each track that missed this frame: end it now or keep waiting
Without `wide`, detections are never ignored, every confirmed matched track is reported, and tracks end by the fixed
rule (90 missed frames), exactly like the hand-built tracker.

Training regimes (arms): imitation, DAgger, and REINFORCE with three reward designs:
  choice - +1 / -1 for matching the correct choice (the reward imitation already uses)
  score  - per-frame identity score: (correct reported tracks - wrong reported tracks - missed true objects) / true objects,
           credited to each decision as a discounted sum of the following frames' scores
  sparse - the clip's mean per-frame score, given equally to every decision of the clip
"""
from __future__ import annotations

import numpy as np
import torch
from torch import nn

from .trackers import (CAND_M, GATE, N_CLASSES, NEW_DIM, PAIR_DIM, Obj, Tracker, TrackState, new_features,
                       pair_features)

TRK_DIM = 7 + N_CLASSES


def track_features(t: TrackState) -> np.ndarray:
    oh = [0.0] * N_CLASSES
    oh[t.cls] = 1.0
    return np.asarray([min(t.misses, 90) / 30.0, np.log1p(t.hits) / 5.0, float(t.confirmed),
                       float(np.hypot(t.x[2], t.x[3])) * 30.0, np.log1p(t.age) / 7.0, getattr(t, "last_score", 0.0),
                       float(np.sqrt(t.P[0, 0] + t.P[1, 1]))] + oh, dtype=np.float32)


class Net(nn.Module):
    def __init__(self, hidden=64):
        super().__init__()
        mlp = lambda i, o: nn.Sequential(nn.Linear(i, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, o))  # noqa: E731
        self.pair, self.new, self.report, self.end = mlp(PAIR_DIM, 1), mlp(NEW_DIM, 2), mlp(TRK_DIM, 1), mlp(TRK_DIM, 1)

    def assign_logits(self, pf, nf, wide):
        s = self.pair(pf).squeeze(-1) if len(pf) else torch.zeros(0)
        n = self.new(nf)
        return torch.cat([s, n[:1] if not wide else n])


class Policy:
    """mode: 'expert' (take the correct action), 'greedy', or 'sample'. Records every decision."""

    def __init__(self, net, mode="greedy", wide=False, rng=None):
        self.net, self.mode, self.wide = net, mode, wide
        self.rng = rng or np.random.default_rng(0)
        self.records = []  # (kind, frame, inputs, action, expert)
        self.frame = 0

    def _pick(self, logits, expert):
        if self.mode == "expert":
            return expert
        if self.mode == "greedy":
            return int(np.argmax(logits))
        p = np.exp(logits - logits.max())
        p /= p.sum()
        return int(self.rng.choice(len(p), p=p))

    def _bin(self, head_name, feat, expert):
        if self.mode == "expert":
            a = expert
        else:
            with torch.no_grad():
                z = float(getattr(self.net, head_name)(torch.from_numpy(feat)).item())
            a = int(z > 0) if self.mode == "greedy" else int(self.rng.random() < 1 / (1 + np.exp(-z)))
        return a

    def assign(self, tracks, objs):
        taken, pairs, new = set(), [], []
        for j in sorted(range(len(objs)), key=lambda j: -objs[j].score):
            o = objs[j]
            ci = [i for i, t in enumerate(tracks) if i not in taken and t.cls == o.cls and np.hypot(*(t.x[:2] - o.xy)) <= CAND_M]
            pf = np.stack([pair_features(tracks[i], o) for i in ci]) if ci else np.zeros((0, PAIR_DIM), np.float32)
            nearest = min((np.hypot(*(tracks[i].x[:2] - o.xy)) for i in ci), default=CAND_M)
            nf = new_features(o, nearest)
            # correct move = continue the track currently following this object (its most recent match), not the track
            # that started on it: after a switch, starting a new track would only fragment further
            exp = next((k for k, i in enumerate(ci) if o.gt >= 0 and getattr(tracks[i], 'last_gt', tracks[i].gt) == o.gt), None)
            if exp is None:
                exp = len(ci) + 1 if (self.wide and o.gt < 0) else len(ci)
            if self.mode == "expert":
                a = exp
            else:
                with torch.no_grad():
                    lg = self.net.assign_logits(torch.from_numpy(pf), torch.from_numpy(nf), self.wide).numpy()
                a = self._pick(lg, exp)
            self.records.append(("assign", self.frame, (pf, nf), a, exp))
            if a < len(ci):
                pairs.append((ci[a], j))
                taken.add(ci[a])
            elif a == len(ci):
                new.append(j)
        return pairs, new

    def report(self, t, obj):
        exp = int(t.gt >= 0 and obj is not None and obj.gt == t.gt)
        f = track_features(t)
        a = self._bin("report", f, exp)
        self.records.append(("report", self.frame, f, a, exp))
        return bool(a)

    def end(self, t):
        exp = int(t.gt < 0)
        f = track_features(t)
        a = self._bin("end", f, exp)
        self.records.append(("end", self.frame, f, a, exp))
        return bool(a)


class StudyTracker(Tracker):
    def __init__(self, policy: Policy, **kw):
        super().__init__(policy.assign, **kw)
        self.policy = policy

    def step_frame(self, objs):
        """Returns reported (track, obj) pairs for this frame."""
        self.predict()
        pairs, new = self.assoc(self.tracks, objs)
        hit = {}
        for ti, oj in pairs:
            t, o = self.tracks[ti], objs[oj]
            S = self.Hm @ t.P @ self.Hm.T + self.R
            K = t.P @ self.Hm.T @ np.linalg.inv(S)
            t.x = t.x + K @ (o.xy - self.Hm @ t.x)
            t.P = (np.eye(4) - K @ self.Hm) @ t.P
            t.last_xy, t.box, t.last_score, t.last_gt = o.xy.copy(), o.box, o.score, o.gt
            t.hits += 1
            t.misses = 0
            if np.hypot(t.x[2], t.x[3]) > 0.01:
                t.yaw = float(np.arctan2(t.x[3], t.x[2]))
            t.confirmed = t.confirmed or t.hits >= self.min_hits
            hit[ti] = o
        ended = set()
        for i, t in enumerate(self.tracks):
            if i not in hit:
                t.misses += 1
                if self.policy.wide and t.confirmed and self.policy.end(t):
                    ended.add(i)
        reported = []
        for i, o in hit.items():
            t = self.tracks[i]
            if self.policy.wide:
                if self.policy.report(t, o):
                    reported.append((t, o))
            elif t.confirmed:
                reported.append((t, o))
        for oj in new:
            o = objs[oj]
            nt = TrackState(self.next_id, o.cls, np.array([o.xy[0], o.xy[1], 0.0, 0.0]), np.diag([0.5, 0.5, 0.1, 0.1]),
                            o.xy.copy(), gt=o.gt, box=o.box)
            nt.last_score, nt.last_gt = o.score, o.gt
            self.tracks.append(nt)
            self.next_id += 1
        self.tracks = [t for i, t in enumerate(self.tracks) if i not in ended and t.misses <= (self.max_misses if t.confirmed else 2)]
        return reported


def to_objs(rows):
    return [Obj(r[0], np.array([r[1], r[2]]), r[3], r[4], r[5], r[6] if len(r) > 6 else None, r[7] if len(r) > 7 else -1) for r in rows]


def rollout(data, policy, start, end, gt_count=None):
    """Run one episode. Returns output rows and per-frame identity scores (if gt_count is given)."""
    tr = StudyTracker(policy, min_hits=10, max_misses=90)
    rows, scores = [], []
    for f in range(start, min(end, data["n_frames"])):
        policy.frame = f - start
        rep = tr.step_frame(to_objs(data["frames"][f]))
        for t, o in rep:
            rows.append((f, t.cls, t.id, float(t.x[0]), float(t.x[1]), t.yaw, t.box))
        if gt_count is not None:
            correct = sum(1 for t, o in rep if t.gt >= 0 and o.gt == t.gt)
            wrong = len(rep) - correct
            n = int(gt_count[f])
            scores.append((correct - wrong - (n - correct)) / max(n, 1))
    return rows, np.asarray(scores, dtype=np.float32)


# ------------------------------------------------------------------ losses


def _assign_batch(net, recs, wide):
    K = max(len(r[2][0]) for r in recs) + (2 if wide else 1)
    B = len(recs)
    pf = torch.zeros(B, max(K - (2 if wide else 1), 0), PAIR_DIM)
    mask = torch.zeros(B, K, dtype=torch.bool)
    for i, r in enumerate(recs):
        n = len(r[2][0])
        if n:
            pf[i, :n] = torch.from_numpy(r[2][0])
        mask[i, :n] = True
        mask[i, K - (2 if wide else 1):] = True
    nf = torch.stack([torch.from_numpy(r[2][1]) for r in recs])
    s = net.pair(pf.reshape(-1, PAIR_DIM)).reshape(B, -1) if pf.shape[1] else torch.zeros(B, 0)
    nl = net.new(nf)
    lg = torch.cat([s, nl if wide else nl[:, :1]], 1).masked_fill(~mask, -1e9)

    def idx(r, which):
        n = len(r[2][0])
        a = r[which]
        return a if a < n else (K - (2 if wide else 1)) + (a - n)

    return lg, idx


def logp_and_targets(net, recs, wide, which):
    """which=3: taken action, which=4: expert action. Returns per-record log-prob of that action, in record order."""
    out = torch.zeros(len(recs))
    a_idx = [i for i, r in enumerate(recs) if r[0] == "assign"]
    if a_idx:
        ar = [recs[i] for i in a_idx]
        lg, idx = _assign_batch(net, ar, wide)
        lp = torch.log_softmax(lg, 1)
        out[a_idx] = lp.gather(1, torch.tensor([idx(r, which) for r in ar])[:, None]).squeeze(1)
    for kind, head in (("report", net.report), ("end", net.end)):
        ii = [i for i, r in enumerate(recs) if r[0] == kind]
        if ii:
            z = head(torch.from_numpy(np.stack([recs[i][2] for i in ii]))).squeeze(-1)
            y = torch.tensor([float(recs[i][which]) for i in ii])
            out[ii] = -nn.functional.binary_cross_entropy_with_logits(z, y, reduction="none")
    return out
