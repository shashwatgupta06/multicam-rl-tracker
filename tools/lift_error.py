"""How far is the lifted floor point (bottom-centre of the visible 2D box -> floor) from the true object centre?

Broken down by class, by distance from the camera, and by whether the 2D box looks truncated (touching the image
border) or occluded (visible box much smaller than the projected full 3D box).

Usage: python tools/lift_error.py Warehouse_020 --every 90
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from mc3d.data import CLASS_ID, load_cameras, load_ground_truth  # noqa: E402
from mc3d.geometry import box_corners, project  # noqa: E402
from mc3d.pipeline import Det2D, expected_height_px, lift  # noqa: E402


SIZES = {int(k): v for k, v in json.loads((ROOT / 'runs' / 'stats' / 'class_sizes_train.json').read_text()).items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("scene")
    ap.add_argument("--every", type=int, default=90)
    a = ap.parse_args()
    cams = load_cameras(a.scene)
    gt = load_ground_truth(a.scene)
    rows = []
    for f in sorted(gt)[:: a.every]:
        for o in gt[f]:
            c = np.asarray(o["3d location"])
            for cid, b in o.get("2d bounding box visible", {}).items():
                cam = cams[cid]
                p = lift(Det2D(cid, CLASS_ID[o["object type"]], tuple(b)), cam)
                if p is None:
                    continue
                uv, dep = project(cam, box_corners(c, o["3d bounding box scale"], o["3d bounding box rotation"][2], "lwh"))
                full = [uv[:, 0].min(), uv[:, 1].min(), uv[:, 0].max(), uv[:, 1].max()] if (dep > 0.1).all() else None
                vis_frac = ((b[2] - b[0]) * (b[3] - b[1]) / max((full[2] - full[0]) * (full[3] - full[1]), 1)) if full else np.nan
                border = b[0] <= 1 or b[1] <= 1 or b[2] >= cam.width - 2 or b[3] >= cam.height - 2
                ratio = (b[3] - b[1]) / max(expected_height_px(cam, p.xy, SIZES[CLASS_ID[o['object type']]][2]), 1e-6)
                rows.append((o["object type"], float(np.hypot(*(p.xy - c[:2]))), p.dist, vis_frac, border, b[3] - b[1], ratio))
    err = np.array([r[1] for r in rows])
    out = {"n": len(rows), "median_err_m": round(float(np.median(err)), 3), "p90_err_m": round(float(np.percentile(err, 90)), 3)}
    by = defaultdict(list)
    for r in rows:
        by[r[0]].append(r[1])
    out["by_class_median_p90"] = {k: [round(float(np.median(v)), 2), round(float(np.percentile(v, 90)), 2), len(v)] for k, v in by.items()}
    bins = [0, 5, 10, 15, 20, 30, 1e9]
    out["by_distance_median"] = {}
    for lo, hi in zip(bins, bins[1:]):
        v = [r[1] for r in rows if lo <= r[2] < hi and r[0] == "Person"]
        if v:
            out["by_distance_median"][f"person {lo}-{hi if hi < 1e9 else 'inf'} m"] = [round(float(np.median(v)), 2), len(v)]
    for name, sel in [("person, clean (vis>=0.8, not at border)", lambda r: r[0] == "Person" and r[3] >= 0.8 and not r[4]),
                      ("person, occluded (vis<0.5)", lambda r: r[0] == "Person" and r[3] < 0.5),
                      ("person, at image border", lambda r: r[0] == "Person" and r[4])]:
        v = [r[1] for r in rows if sel(r)]
        out[name] = [round(float(np.median(v)), 2), len(v)] if v else None
    hb = [0, 10, 20, 40, 80, 160, 1e9]
    for cls in ("Person", "Forklift", "PalletTruck"):
        for lo, hi in zip(hb, hb[1:]):
            v = [r[1] for r in rows if r[0] == cls and lo <= r[5] < hi]
            if v:
                out.setdefault(f"{cls} by 2D box height (px): median, p90, n", {})[f"{lo}-{hi if hi < 1e9 else 'inf'}"] = [
                    round(float(np.median(v)), 2), round(float(np.percentile(v, 90)), 2), len(v)]
    rb = [0, 0.5, 0.7, 0.85, 1.15, 1.4, 2.0, 1e9]
    for cls in ("Person", "Forklift", "PalletTruck", "Transporter", "NovaCarter", "FourierGR1T2", "AgilityDigit"):
        for lo, hi in zip(rb, rb[1:]):
            v = [r[1] for r in rows if r[0] == cls and lo <= r[6] < hi and r[5] >= 40]
            if v:
                out.setdefault(f"{cls} (h>=40px) by height ratio: median, p90, n", {})[f"{lo}-{hi if hi < 1e9 else 'inf'}"] = [
                    round(float(np.median(v)), 2), round(float(np.percentile(v, 90)), 2), len(v)]
    Path(ROOT / "runs" / "stats").mkdir(parents=True, exist_ok=True)
    (ROOT / "runs" / "stats" / f"lift_error_{a.scene}.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
