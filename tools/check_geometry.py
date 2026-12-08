"""Stage 0 check: do we understand the calibration and the 3D box format?

1. Calibration consistency per camera: P vs K[R|t] (up to scale), H vs P's floor columns, camera height.
2. Box convention test: project every 3D box under each candidate convention, take the enclosing 2D
   rectangle, and compare with the dataset's own 2D box for that camera (IoU). The right convention
   should give clearly higher IoU.
3. Overlays: draw the projected 3D boxes (best convention) and the dataset 2D boxes on real frames.

Usage: python tools/check_geometry.py Warehouse_022 [--frames 0,300,600] [--sample 40]
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mc3d.data import CLASS_NAMES, load_cameras, load_ground_truth, scene_dir  # noqa: E402
from mc3d.geometry import EDGES, box_corners, project  # noqa: E402


def iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def corners_for(obj, order, zmode):
    c = np.asarray(obj["3d location"], float).copy()
    s = obj["3d bounding box scale"]
    if zmode == "bottom":
        c[2] += s[2] / 2
    return box_corners(c, s, obj["3d bounding box rotation"][2], order)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("scene")
    ap.add_argument("--frames", default="0,300,600")
    ap.add_argument("--sample", type=int, default=40, help="number of frames sampled for the IoU test")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    out = Path(args.out or Path(__file__).resolve().parents[1] / "runs" / "geometry_check" / args.scene)
    out.mkdir(parents=True, exist_ok=True)
    cams = load_cameras(args.scene)
    report = {"scene": args.scene, "cameras": {}}

    # 1. calibration consistency
    for cid, cam in cams.items():
        KRt = cam.K @ np.hstack([cam.R, cam.t[:, None]])
        KRt_n = KRt / KRt[2, 3]
        report["cameras"][cid] = {
            "P_vs_KRt_max_rel_err": float(np.abs(KRt_n - cam.P).max() / np.abs(cam.P).max()),
            "H_equals_P_cols_013": bool(np.allclose(cam.H, cam.P[:, [0, 1, 3]])),
            "R_orthonormal_err": float(np.abs(cam.R @ cam.R.T - np.eye(3)).max()),
            "centre": [round(float(v), 3) for v in cam.centre],
            "fx": float(cam.K[0, 0]),
        }

    # 2. convention test
    gt = load_ground_truth(args.scene)
    frames_all = sorted(gt)
    report["n_frames_in_gt"] = len(frames_all)
    report["frame_range"] = [frames_all[0], frames_all[-1]]
    ids = {o["object id"] for f in frames_all[:: max(1, len(frames_all) // 200)] for o in gt[f]}
    report["n_object_ids_sampled"] = len(ids)
    pick = frames_all[:: max(1, len(frames_all) // args.sample)]
    convs = [(o, z) for o in ("wlh", "lwh") for z in ("centre", "bottom")]
    ious = {cv: defaultdict(list) for cv in convs}
    for f in pick:
        for obj in gt[f]:
            for cid, b2 in obj.get("2d bounding box visible", {}).items():
                if cid not in cams:
                    continue
                cam = cams[cid]
                for cv in convs:
                    uv, depth = project(cam, corners_for(obj, *cv))
                    if (depth <= 0.1).any():
                        continue
                    r = [uv[:, 0].min(), uv[:, 1].min(), uv[:, 0].max(), uv[:, 1].max()]
                    r = [max(r[0], 0), max(r[1], 0), min(r[2], cam.width - 1), min(r[3], cam.height - 1)]
                    ious[cv][obj["object type"]].append(iou(r, b2))
    report["convention_test"] = {}
    for cv in convs:
        allv = [v for vs in ious[cv].values() for v in vs]
        report["convention_test"][f"{cv[0]}/{cv[1]}"] = {
            "median_iou_all": round(float(np.median(allv)), 3) if allv else None,
            "n": len(allv),
            "median_iou_by_class": {k: round(float(np.median(v)), 3) for k, v in sorted(ious[cv].items())},
        }
    best = max(convs, key=lambda cv: np.median([v for vs in ious[cv].values() for v in vs] or [0]))
    report["best_convention"] = f"{best[0]}/{best[1]}"

    # 3. overlays
    import cv2

    colours = [(60, 180, 75), (48, 130, 245), (230, 50, 240), (245, 130, 48), (0, 200, 200), (128, 0, 0), (255, 225, 25)]
    vids = scene_dir(args.scene) / "videos"
    for f in [int(x) for x in args.frames.split(",") if x != ""]:
        if f not in gt:
            continue
        for cid, cam in cams.items():
            cap = cv2.VideoCapture(str(vids / f"{cid}.mp4"))
            cap.set(cv2.CAP_PROP_POS_FRAMES, f)
            ok, img = cap.read()
            cap.release()
            if not ok:
                continue
            n = 0
            for obj in gt[f]:
                b2 = obj.get("2d bounding box visible", {}).get(cid)
                if b2 is None:
                    continue
                n += 1
                col = colours[CLASS_NAMES.index(obj["object type"]) % len(colours)]
                cv2.rectangle(img, (int(b2[0]), int(b2[1])), (int(b2[2]), int(b2[3])), (255, 255, 255), 1)
                uv, depth = project(cam, corners_for(obj, *best))
                if (depth <= 0.1).any():
                    continue
                for i, j in EDGES:
                    cv2.line(img, tuple(int(v) for v in uv[i]), tuple(int(v) for v in uv[j]), col, 2, cv2.LINE_AA)
                cv2.putText(img, f'{obj["object type"]} {obj["object id"]}', (int(uv[:, 0].min()), int(uv[:, 1].min()) - 4),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 1, cv2.LINE_AA)
            if n:
                cv2.imwrite(str(out / f"f{f:05d}_{cid}.jpg"), cv2.resize(img, (960, 540)), [cv2.IMWRITE_JPEG_QUALITY, 85])

    (out / "report.json").write_text(json.dumps(report, indent=1))
    print(json.dumps({k: v for k, v in report.items() if k != "cameras"}, indent=1))
    worst = max(report["cameras"].values(), key=lambda d: d["P_vs_KRt_max_rel_err"])
    print("worst P vs K[R|t] rel err:", worst["P_vs_KRt_max_rel_err"],
          "| all H == P[:,[0,1,3]]:", all(d["H_equals_P_cols_013"] for d in report["cameras"].values()),
          "| camera heights:", sorted(round(d["centre"][2], 1) for d in report["cameras"].values()))


if __name__ == "__main__":
    main()
