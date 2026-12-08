"""Geometry-first pipeline: per-camera 2D boxes -> floor points -> one object per frame -> tracks over time.

Every stage is deliberately simple; each later experiment replaces one stage and is measured against this one.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import linear_sum_assignment

from .data import Camera

# ---------------------------------------------------------------- lifting


@dataclass
class Det2D:
    cam: str
    cls: int
    box: tuple  # x1, y1, x2, y2 in pixels
    score: float = 1.0


@dataclass
class FloorPoint:
    cls: int
    xy: np.ndarray  # world floor position (m)
    dist: float  # floor distance from the camera (m), a proxy for how precise the point is
    cam: str
    score: float
    sigma: float | None = None  # expected position error (m); None -> 0.02 * dist


def expected_height_px(cam: Camera, xy: np.ndarray, height_m: float) -> float:
    """Pixel height of a vertical segment of `height_m` standing on floor point xy."""
    from .geometry import project

    uv, _ = project(cam, np.array([[xy[0], xy[1], 0.0], [xy[0], xy[1], height_m]]))
    return float(abs(uv[0, 1] - uv[1, 1]))


def lift(det: Det2D, cam: Camera, class_h: dict | None = None, ratio: tuple = (0.0, 1e9),
         push: dict | None = None) -> FloorPoint | None:
    """Bottom-centre pixel of the 2D box -> floor point through the inverse floor homography.

    With `class_h` (class -> typical height in m), the point is kept only if the box height divided by the height a
    typical object would have at that floor point lies within `ratio`: a box whose bottom edge is not the object's
    contact with the floor (occluded, cut off) usually fails this check."""
    u = 0.5 * (det.box[0] + det.box[2])
    v = det.box[3]
    p = np.linalg.solve(cam.H, np.array([u, v, 1.0]))
    if p[2] == 0:
        return None
    xy = p[:2] / p[2]
    c = cam.centre
    # reject points behind the camera: the floor point must lie in front along the viewing direction
    if (np.array([xy[0], xy[1], 0.0]) - c) @ cam.R[2] <= 0:
        return None
    if class_h is not None:
        r = (det.box[3] - det.box[1]) / max(expected_height_px(cam, xy, class_h[det.cls]), 1e-6)
        if not ratio[0] <= r <= ratio[1]:
            return None
    dist = float(np.hypot(*(xy - c[:2])))
    if push and push.get(det.cls):
        # the box's bottom edge is the object's near side: move the point away from the camera by half its depth
        xy = xy + (xy - c[:2]) / max(dist, 1e-6) * push[det.cls]
    return FloorPoint(det.cls, xy, dist, det.cam, det.score)


# ---------------------------------------------------------------- merging cameras


@dataclass
class Obj3D:
    cls: int
    xy: np.ndarray
    n_views: int
    score: float


def merge(points: list[FloorPoint], radius: dict[int, float]) -> list[Obj3D]:
    """Greedy clustering per class: a point joins the nearest cluster within `radius` that has no point from the
    same camera yet. Cluster position = mean weighted by 1 / distance^2 (near cameras are more precise)."""
    out = []
    for k in sorted({p.cls for p in points}):
        pts = sorted((p for p in points if p.cls == k), key=lambda p: p.dist)
        clusters: list[dict] = []
        for p in pts:
            best, bd = None, radius[k]
            for c in clusters:
                if p.cam in c["cams"]:
                    continue
                d = float(np.hypot(*(c["xy"] - p.xy)))
                if d < bd:
                    best, bd = c, d
            sg = p.sigma if p.sigma is not None else 0.02 * p.dist
            w = 1.0 / max(sg, 0.05) ** 2
            if best is None:
                clusters.append({"cams": {p.cam}, "sw": w, "sxy": w * p.xy, "xy": p.xy.copy(), "score": p.score})
            else:
                best["cams"].add(p.cam)
                best["sw"] += w
                best["sxy"] += w * p.xy
                best["xy"] = best["sxy"] / best["sw"]
                best["score"] = max(best["score"], p.score)
        out += [Obj3D(k, c["xy"], len(c["cams"]), c["score"]) for c in clusters]
    return out


# ---------------------------------------------------------------- tracking


@dataclass
class Track:
    id: int
    cls: int
    x: np.ndarray  # state [x, y, vx, vy] per frame
    P: np.ndarray
    hits: int = 1
    misses: int = 0
    yaw: float = 0.0
    confirmed: bool = False
    history: list = field(default_factory=list)


class Tracker:
    """Per-class constant-velocity Kalman filter + Hungarian matching on floor distance."""

    def __init__(self, gate: dict[int, float], min_hits: int = 3, max_misses: int = 30, q: float = 0.05, r: float = 0.3,
                 coast: int = 0):
        self.gate, self.min_hits, self.max_misses, self.coast = gate, min_hits, max_misses, coast
        self.F = np.eye(4)
        self.F[0, 2] = self.F[1, 3] = 1.0
        self.Hm = np.eye(2, 4)
        self.Q = np.diag([q**2, q**2, (q / 2) ** 2, (q / 2) ** 2])
        self.R = np.eye(2) * r**2
        self.tracks: list[Track] = []
        self.next_id = 1

    def step(self, objs: list[Obj3D]) -> list[tuple[Track, Obj3D]]:
        for t in self.tracks:
            t.x = self.F @ t.x
            t.P = self.F @ t.P @ self.F.T + self.Q
        matched = []
        used_t, used_o = set(), set()
        for k in {o.cls for o in objs} | {t.cls for t in self.tracks}:
            ti = [i for i, t in enumerate(self.tracks) if t.cls == k]
            oi = [j for j, o in enumerate(objs) if o.cls == k]
            if not ti or not oi:
                continue
            C = np.array([[np.hypot(*(self.tracks[i].x[:2] - objs[j].xy)) for j in oi] for i in ti])
            rows, cols = linear_sum_assignment(C)
            for r_, c_ in zip(rows, cols):
                if C[r_, c_] <= self.gate[k]:
                    used_t.add(ti[r_])
                    used_o.add(oi[c_])
                    matched.append((ti[r_], oi[c_]))
        out = []
        for i, j in matched:
            t, o = self.tracks[i], objs[j]
            S = self.Hm @ t.P @ self.Hm.T + self.R
            Kg = t.P @ self.Hm.T @ np.linalg.inv(S)
            t.x = t.x + Kg @ (o.xy - self.Hm @ t.x)
            t.P = (np.eye(4) - Kg @ self.Hm) @ t.P
            t.hits += 1
            t.misses = 0
            if np.hypot(t.x[2], t.x[3]) > 0.01:  # > 0.3 m/s at 30 fps
                t.yaw = float(np.arctan2(t.x[3], t.x[2]))
            if t.hits >= self.min_hits:
                t.confirmed = True
            out.append((t, o))
        for i, t in enumerate(self.tracks):
            if i not in used_t:
                t.misses += 1
        for j, o in enumerate(objs):
            if j not in used_o:
                self.tracks.append(Track(self.next_id, o.cls, np.array([o.xy[0], o.xy[1], 0.0, 0.0]), np.diag([0.5, 0.5, 0.1, 0.1])))
                self.next_id += 1
        self.tracks = [t for t in self.tracks if t.misses <= (self.max_misses if t.confirmed else 2)]
        live = [(t, o) for t, o in out if t.confirmed]
        # confirmed tracks that missed only a few frames are reported at their predicted position
        live += [(t, None) for t in self.tracks if t.confirmed and 0 < t.misses <= self.coast]
        return live


# ---------------------------------------------------------------- bearings (views whose floor point is unreliable)


@dataclass
class Bearing:
    cls: int
    c: np.ndarray  # camera position on the floor
    d: np.ndarray  # unit direction on the floor towards the object
    cam: str
    box_h: float
    score: float


def bearing(det: Det2D, cam: Camera) -> Bearing | None:
    """Floor direction from the camera to the object, from the box's centre column. Valid even when the bottom of the
    box is hidden: occlusion from below moves the box's bottom edge, not its column."""
    u, v = 0.5 * (det.box[0] + det.box[2]), 0.5 * (det.box[1] + det.box[3])
    ray = cam.R.T @ np.linalg.solve(cam.K, np.array([u, v, 1.0]))
    d = ray[:2]
    n = np.hypot(*d)
    if n < 1e-6:
        return None
    return Bearing(det.cls, cam.centre[:2].copy(), d / n, det.cam, det.box[3] - det.box[1], det.score)


def _intersect(a: Bearing, b: Bearing):
    A = np.array([a.d, -b.d]).T
    if abs(np.linalg.det(A)) < np.sin(np.radians(20)):  # rays closer than 20 degrees to parallel: depth is unreliable
        return None
    s, t = np.linalg.solve(A, b.c - a.c)
    if s <= 0.5 or t <= 0.5:
        return None
    return a.c + s * a.d


def _ls_point(bs: list[Bearing]):
    """Least-squares floor point closest to all bearing lines."""
    M, r = np.zeros((2, 2)), np.zeros(2)
    for b in bs:
        P = np.eye(2) - np.outer(b.d, b.d)
        M += P
        r += P @ b.c
    return np.linalg.solve(M, r)


def triangulate(bearings: list[Bearing], objs: list[Obj3D], cams: dict, class_h: dict, attach_m: float = 0.5,
                support_m: float = 0.5) -> list[Obj3D]:
    """New objects from pairs of bearings (different cameras) that cross; bearings passing within attach_m of an
    existing object are explained by it and dropped. A crossing point is kept if a third bearing supports it or if
    both boxes are no taller than an object of typical height would look there (an occluded box is shorter)."""
    out = []
    for k in sorted({b.cls for b in bearings}):
        bs = [b for b in bearings if b.cls == k]
        ex = [o.xy for o in objs if o.cls == k]
        free = []
        for b in bs:
            dmin = min((np.abs(np.cross(b.d, p - b.c)) for p in ex if (p - b.c) @ b.d > 0), default=1e9)
            if dmin > attach_m:
                free.append(b)
        used = set()
        cands = []
        for i in range(len(free)):
            for j in range(i + 1, len(free)):
                if free[i].cam == free[j].cam:
                    continue
                p = _intersect(free[i], free[j])
                if p is None:
                    continue
                sup = [q for q, b in enumerate(free) if np.abs(np.cross(b.d, p - b.c)) <= support_m and (p - b.c) @ b.d > 0]
                cams_s = {free[q].cam for q in sup}
                ok = len(cams_s) >= 3
                if not ok:
                    from .pipeline import expected_height_px  # noqa: F401 (same module; explicit for readers)
                    ok = all(free[q].box_h <= 1.2 * expected_height_px(cams[free[q].cam], p, class_h[k]) for q in (i, j))
                if ok:
                    cands.append((len(cams_s), p, sup))
        for nsup, p, sup in sorted(cands, key=lambda x: -x[0]):
            sup = [q for q in sup if q not in used]
            if len({free[q].cam for q in sup}) < 2:
                continue
            used.update(sup)
            pts = [free[q] for q in sup]
            out.append(Obj3D(k, _ls_point(pts), len({b.cam for b in pts}), max(b.score for b in pts)))
    return out


def assemble(dets: list[Det2D], cams: dict, class_h: dict, sizes: dict, min_h=40.0, ratio=(0.85, 1.2), push=None,
             min_score=0.0, upright=(0, 4, 5), use_bearings=False, lifter=None, learned=(), fallback=(), max_sigma=0.5) -> list[Obj3D]:
    """One frame: detections -> merged 3D objects (the full lifting + merging stage).

    lifter: (m_t, m_s, m_err) models from tools/train_lifter.py. Classes in `learned` always use it; classes in
    `fallback` use it only for views the geometric lift rejects. Learned views predicted to be off by more than
    `max_sigma` metres are dropped."""
    from_floor, bear, to_learn = [], [], []
    for d in dets:
        if d.score < min_score or d.box[3] - d.box[1] < min_h:
            continue
        cam = cams[d.cam]
        if lifter is not None and d.cls in learned:
            to_learn.append(d)
            continue
        if d.cls in upright:
            p = lift(d, cam, class_h, ratio)
            if p is not None:
                from_floor.append(p)
            elif lifter is not None and d.cls in fallback:
                to_learn.append(d)
            elif use_bearings:
                b = bearing(d, cam)
                if b is not None:
                    bear.append(b)
        else:
            p = lift(d, cam, push=push)
            if p is not None:
                from_floor.append(p)
    from .pipeline import merge as _merge  # noqa: F401

    if to_learn:
        from .lifter import features

        fb = [features(d, cams[d.cam], class_h) for d in to_learn]
        keep = [i for i, (x, _) in enumerate(fb) if x is not None]
        if keep:
            X = np.stack([fb[i][0] for i in keep])
            m_t, m_s, m_err = lifter
            t, sd, pe = np.exp(m_t.predict(X)), m_s.predict(X), np.exp(m_err.predict(X))
            for q, i in enumerate(keep):
                if pe[q] > max_sigma:
                    continue
                br = fb[i][1]
                n = np.array([-br.d[1], br.d[0]])
                xy = br.c + t[q] * br.d + sd[q] * n
                d = to_learn[i]
                from_floor.append(FloorPoint(d.cls, xy, float(t[q]), d.cam, d.score, float(pe[q])))
    radius = {0: 1.0, 1: 2.5, 2: 1.0, 3: 1.5, 4: 1.0, 5: 1.0, 6: 2.0}
    objs = merge(from_floor, radius)
    if use_bearings and bear:
        objs += triangulate(bear, objs, cams, class_h)
    return objs
