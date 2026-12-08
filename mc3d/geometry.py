"""Projection of world points and 3D boxes into a camera (pinhole model)."""
from __future__ import annotations

import numpy as np

from .data import Camera


def project(cam: Camera, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """World points (N,3) -> pixels (N,2) and camera-frame depth (N,), via K [R|t]."""
    Xc = X @ cam.R.T + cam.t
    uvw = Xc @ cam.K.T
    return uvw[:, :2] / uvw[:, 2:3], Xc[:, 2]


def box_corners(centre, scale, yaw: float, order: str = "wlh") -> np.ndarray:
    """8 corners (bottom 4, then top 4) of a box that rotates about the vertical z axis.

    `order` says how the stored 3-vector `scale` maps to the box's own axes:
    "wlh": scale[0] along the box's y axis, scale[1] along its x axis (heading), scale[2] height.
    "lwh": scale[0] along x (heading), scale[1] along y, scale[2] height.
    """
    a, b, h = scale
    lx, wy = (b, a) if order == "wlh" else (a, b)
    c, s = np.cos(yaw), np.sin(yaw)
    out = []
    for dz in (-h / 2, h / 2):
        for dx, dy in ((lx / 2, wy / 2), (lx / 2, -wy / 2), (-lx / 2, -wy / 2), (-lx / 2, wy / 2)):
            out.append([centre[0] + dx * c - dy * s, centre[1] + dx * s + dy * c, centre[2] + dz])
    return np.asarray(out)


def floor_from_pixel(cam: Camera, uv) -> np.ndarray:
    """Pixel -> world floor point (z = 0) through the inverse of the stored homography."""
    p = np.linalg.solve(cam.H, np.array([uv[0], uv[1], 1.0]))
    return p[:2] / p[2]


EDGES = [(0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4), (0, 4), (1, 5), (2, 6), (3, 7)]
