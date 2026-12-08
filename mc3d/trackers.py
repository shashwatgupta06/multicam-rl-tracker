"""Trackers over cached per-frame 3D objects (tools/build_frames.py).

All trackers share the same track life cycle (Kalman prediction, confirmation after `min_hits`, deletion after
`max_misses`) and differ only in the association step:
  - HandAssoc: Hungarian matching on distance to the predicted position, with a per-class gate.
  - PolicyAssoc: a small network scores every (track, object) pair plus a "start a new track" option for each
    object; objects are assigned one at a time. Trained by imitation (copy the correct assignment) or by RL
    (policy gradient on its own decisions).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import linear_sum_assignment

N_CLASSES = 7
GATE = {0: 1.0, 1: 2.0, 2: 1.0, 3: 1.5, 4: 1.0, 5: 1.0, 6: 1.5}
CAND_M = 3.0  # candidate radius for the learned association (wider than any hand gate)


@dataclass
class Obj:
    cls: int
    xy: np.ndarray
    n_views: int
    score: float
    gt: int = -1
    box: list | None = None  # detector box x y z w l h yaw, if available
    native: int = -1


@dataclass
class TrackState:
    id: int
    cls: int
    x: np.ndarray
    P: np.ndarray
    last_xy: np.ndarray
    hits: int = 1
    misses: int = 0
    age: int = 1
    confirmed: bool = False
    yaw: float = 0.0
    gt: int = -1  # identity used for labels/rewards: true id of the first object it was given (training only)
    box: list | None = None  # last matched detector box


class Tracker:
    def __init__(self, assoc, min_hits=10, max_misses=90, q=0.05, r=0.3):
        self.assoc, self.min_hits, self.max_misses = assoc, min_hits, max_misses
        self.F = np.eye(4)
        self.F[0, 2] = self.F[1, 3] = 1.0
        self.Hm = np.eye(2, 4)
        self.Q = np.diag([q**2, q**2, (q / 2) ** 2, (q / 2) ** 2])
        self.R = np.eye(2) * r**2
        self.tracks: list[TrackState] = []
        self.next_id = 1

    def predict(self):
        for t in self.tracks:
            t.x = self.F @ t.x
            t.P = self.F @ t.P @ self.F.T + self.Q
            t.age += 1

    def step(self, objs: list[Obj] | None):
        """objs=None: a frame without detections; tracks are only predicted and confirmed ones reported."""
        self.predict()
        if objs is None:
            return [t for t in self.tracks if t.confirmed and t.misses == 0]
        pairs, new = self.assoc(self.tracks, objs)
        hit = set()
        for ti, oj in pairs:
            t, o = self.tracks[ti], objs[oj]
            S = self.Hm @ t.P @ self.Hm.T + self.R
            K = t.P @ self.Hm.T @ np.linalg.inv(S)
            t.x = t.x + K @ (o.xy - self.Hm @ t.x)
            t.P = (np.eye(4) - K @ self.Hm) @ t.P
            t.last_xy = o.xy.copy()
            t.box = o.box
            t.hits += 1
            t.misses = 0
            if np.hypot(t.x[2], t.x[3]) > 0.01:
                t.yaw = float(np.arctan2(t.x[3], t.x[2]))
            t.confirmed = t.confirmed or t.hits >= self.min_hits
            hit.add(ti)
        for i, t in enumerate(self.tracks):
            if i not in hit:
                t.misses += 1
        for oj in new:
            o = objs[oj]
            self.tracks.append(TrackState(self.next_id, o.cls, np.array([o.xy[0], o.xy[1], 0.0, 0.0]),
                                          np.diag([0.5, 0.5, 0.1, 0.1]), o.xy.copy(), gt=o.gt, box=o.box))
            self.next_id += 1
        self.tracks = [t for t in self.tracks if t.misses <= (self.max_misses if t.confirmed else 2)]
        return [t for t in self.tracks if t.confirmed and t.misses == 0]


class HandAssoc:
    def __call__(self, tracks, objs):
        pairs, used_o = [], set()
        for k in {o.cls for o in objs}:
            ti = [i for i, t in enumerate(tracks) if t.cls == k]
            oi = [j for j, o in enumerate(objs) if o.cls == k]
            if ti and oi:
                C = np.array([[np.hypot(*(tracks[i].x[:2] - objs[j].xy)) for j in oi] for i in ti])
                r, c = linear_sum_assignment(C)
                for r_, c_ in zip(r, c):
                    if C[r_, c_] <= GATE[k]:
                        pairs.append((ti[r_], oi[c_]))
                        used_o.add(oi[c_])
        return pairs, [j for j in range(len(objs)) if j not in used_o]


# ------------------------------------------------------------------ learned association

PAIR_DIM = 10 + N_CLASSES
NEW_DIM = 4 + N_CLASSES


def pair_features(t: TrackState, o: Obj) -> np.ndarray:
    d_pred = float(np.hypot(*(t.x[:2] - o.xy)))
    d_last = float(np.hypot(*(t.last_xy - o.xy)))
    g = GATE[o.cls]
    f = [d_pred, d_pred / g, d_last / g, min(t.misses, 90) / 30.0, np.log1p(t.hits) / 5.0, float(t.confirmed),
         float(np.hypot(t.x[2], t.x[3])) * 30.0, min(o.n_views, 10) / 5.0, o.score, np.log1p(t.age) / 7.0]
    oh = [0.0] * N_CLASSES
    oh[o.cls] = 1.0
    return np.asarray(f + oh, dtype=np.float32)


def new_features(o: Obj, nearest: float) -> np.ndarray:
    oh = [0.0] * N_CLASSES
    oh[o.cls] = 1.0
    return np.asarray([min(nearest, CAND_M) / CAND_M, min(o.n_views, 10) / 5.0, o.score, float(nearest >= CAND_M)] + oh, dtype=np.float32)


def candidates(tracks, objs):
    """Per object: candidate track indices (same class, within CAND_M of the prediction) and features."""
    out = []
    for j, o in enumerate(objs):
        ci = [i for i, t in enumerate(tracks) if t.cls == o.cls and np.hypot(*(t.x[:2] - o.xy)) <= CAND_M]
        nearest = min((np.hypot(*(tracks[i].x[:2] - o.xy)) for i in ci), default=CAND_M)
        out.append((ci, np.stack([pair_features(tracks[i], o) for i in ci]) if ci else np.zeros((0, PAIR_DIM), np.float32),
                    new_features(o, nearest)))
    return out


def expert_choice(tracks, o: Obj, ci: list[int], taken: set[int]) -> int:
    """Correct option for one object: index into ci of the free track carrying the same true id, else len(ci) (new)."""
    if o.gt >= 0:
        for k, i in enumerate(ci):
            if i not in taken and tracks[i].gt == o.gt:
                return k
    return len(ci)


class PolicyAssoc:
    """Sequential assignment with a scoring network. mode: 'greedy' (evaluation), 'sample' (RL rollouts),
    'expert' (follow the correct assignment, recording training examples)."""

    def __init__(self, net=None, mode="greedy", rng=None):
        self.net, self.mode = net, mode
        self.rng = rng or np.random.default_rng(0)
        self.records = []  # (pair_feats [n,PAIR_DIM], new_feat [NEW_DIM], chosen index, reward)

    def scores(self, pf, nf):
        import torch

        with torch.no_grad():
            return self.net.option_logits(torch.from_numpy(pf), torch.from_numpy(nf)).numpy()

    def __call__(self, tracks, objs):
        cands = candidates(tracks, objs)
        order = sorted(range(len(objs)), key=lambda j: -objs[j].score * objs[j].n_views)
        taken, pairs, new = set(), [], []
        for j in order:
            ci, pf, nf = cands[j]
            free = [k for k, i in enumerate(ci) if i not in taken]
            ci_f, pf_f = [ci[k] for k in free], pf[free]
            o = objs[j]
            best = expert_choice(tracks, o, ci_f, taken)
            if self.mode == "expert":
                a = best
            else:
                lg = self.scores(pf_f, nf)
                if self.mode == "greedy":
                    a = int(np.argmax(lg))
                else:
                    p = np.exp(lg - lg.max())
                    p /= p.sum()
                    a = int(self.rng.choice(len(p), p=p))
            r = reward(tracks, o, ci_f, a, best)
            self.records.append((pf_f, nf, a, r, best))
            if a < len(ci_f):
                pairs.append((ci_f[a], j))
                taken.add(ci_f[a])
            else:
                new.append(j)
        return pairs, new


def reward(tracks, o: Obj, ci, a, best) -> float:
    """Immediate reward of one assignment decision, measured against track identities (training only)."""
    if a < len(ci):
        tg = tracks[ci[a]].gt
        if o.gt < 0:
            return -0.5  # a false detection pulled into a real track
        return 1.0 if tg == o.gt else -1.0  # continuation vs identity switch
    if o.gt < 0:
        return 0.0
    return 1.0 if best == len(ci) else -1.0  # correct birth vs needless new track (fragmentation)


def make_net(hidden=64):
    import torch
    from torch import nn

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.pair = nn.Sequential(nn.Linear(PAIR_DIM, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, 1))
            self.new = nn.Sequential(nn.Linear(NEW_DIM, hidden), nn.ReLU(), nn.Linear(hidden, 1))

        def option_logits(self, pf, nf):
            """pf [n, PAIR_DIM], nf [NEW_DIM] -> logits [n + 1] (last = start a new track)."""
            s = self.pair(pf).squeeze(-1) if len(pf) else torch.zeros(0)
            return torch.cat([s, self.new(nf.unsqueeze(0)).squeeze(-1)])

    return Net()
