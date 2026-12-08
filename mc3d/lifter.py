"""Learned lifting: one 2D box + its camera -> the object's floor position, with an uncertainty.

The position is expressed along the camera's bearing to the box: the object centre is c + t * d + s * n, where c is the
camera's floor position, d the unit floor direction through the box's centre column, n its left normal. A model
predicts log t and s from geometric features of the box; a second model predicts the size of its own error, used
to weight or drop the view.
"""
from __future__ import annotations

import numpy as np

from .data import Camera
from .pipeline import Det2D, bearing

N_CLASSES = 7


def _plane_dist(cam: Camera, u: float, v: float, z: float, c2: np.ndarray, d: np.ndarray) -> float:
    """Distance along bearing d at which the pixel ray meets the horizontal plane at height z (-1 if never)."""
    ray = cam.R.T @ np.linalg.solve(cam.K, np.array([u, v, 1.0]))
    if abs(ray[2]) < 1e-9:
        return -1.0
    t = (z - cam.centre[2]) / ray[2]
    if t <= 0:
        return -1.0
    p = cam.centre + t * ray
    return float((p[:2] - c2) @ d)


def features(det: Det2D, cam: Camera, class_h: dict):
    b = bearing(det, cam)
    if b is None:
        return None, None
    x1, y1, x2, y2 = det.box
    u = 0.5 * (x1 + x2)
    H = class_h[det.cls]
    t_bot = _plane_dist(cam, u, y2, 0.0, b.c, b.d)
    t_top = _plane_dist(cam, u, y1, H, b.c, b.d)
    t_mid = _plane_dist(cam, u, 0.5 * (y1 + y2), H / 2, b.c, b.d)
    fy = cam.K[1, 1]
    # distance implied by the box height for an object of typical height (pinhole, rough)
    t_size = fy * H / max(y2 - y1, 1.0)
    oh = [0.0] * N_CLASSES
    oh[det.cls] = 1.0
    f = [np.log1p(max(t_bot, 0)), float(t_bot > 0), np.log1p(max(t_top, 0)), float(t_top > 0), np.log1p(max(t_mid, 0)),
         float(t_mid > 0), np.log(t_size), (y2 - y1) / cam.height, (x2 - x1) / cam.width, u / cam.width - 0.5,
         y2 / cam.height, y1 / cam.height, float(x1 <= 2), float(x2 >= cam.width - 3), float(y1 <= 2), float(y2 >= cam.height - 3),
         cam.centre[2], det.score] + oh
    return np.asarray(f, dtype=np.float32), b


class Lifter:
    def __init__(self, models):
        self.m_t, self.m_s, self.m_err = models

    def predict(self, feats: np.ndarray):
        return np.exp(self.m_t.predict(feats)), self.m_s.predict(feats), np.exp(self.m_err.predict(feats))
