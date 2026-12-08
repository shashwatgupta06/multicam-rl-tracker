"""Quick 2D detector check on extracted frames: per-class recall and precision at IoU 0.5 for one score threshold,
counting only labelled boxes at least `--min_h` pixels tall (in the 960-wide frames), the same filter the
pipeline applies.

Usage: python tools/eval_detector.py --model runs/detector/<run>/model --scenes Warehouse_006,Warehouse_007,Warehouse_012
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from scipy.optimize import linear_sum_assignment

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from mc3d.data import CLASS_NAMES  # noqa: E402

PAD_H = 544


def iou_matrix(a, b):
    x1 = np.maximum(a[:, None, 0], b[None, :, 0]); y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2]); y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area = lambda z: (z[:, 2] - z[:, 0]) * (z[:, 3] - z[:, 1])  # noqa: E731
    return inter / (area(a)[:, None] + area(b)[None, :] - inter + 1e-9)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--scenes", required=True)
    ap.add_argument("--data", default=str(ROOT / "data" / "det"))
    ap.add_argument("--score", type=float, default=0.5)
    ap.add_argument("--min_h", type=float, default=20)
    ap.add_argument("--every", type=int, default=3, help="use every Nth extracted frame")
    ap.add_argument("--batch", type=int, default=32)
    a = ap.parse_args()
    from transformers import AutoModelForObjectDetection

    model = AutoModelForObjectDetection.from_pretrained(a.model).cuda().eval()
    report = {}
    for scene in a.scenes.split(","):
        lab = json.loads((Path(a.data) / scene / "labels.json").read_text())["images"]
        names = sorted(lab)[:: a.every]
        st = defaultdict(lambda: defaultdict(int))
        for i in range(0, len(names), a.batch):
            chunk = names[i:i + a.batch]
            imgs = []
            for n in chunk:
                im = torch.from_numpy(np.asarray(Image.open(Path(a.data) / scene / "images" / f"{n}.jpg").convert("RGB"))).permute(2, 0, 1)
                x = torch.zeros(3, PAD_H, im.shape[2], dtype=torch.uint8)
                x[:, : im.shape[1]] = im
                imgs.append(x)
            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                out = model(pixel_values=torch.stack(imgs).cuda().float() / 255.0)
            prob = out.logits.float().sigmoid().cpu().numpy()
            bx = out.pred_boxes.float().cpu().numpy()
            W = imgs[0].shape[2]
            for j, n in enumerate(chunk):
                sc, k = prob[j].max(-1), prob[j].argmax(-1)
                keep = sc >= a.score
                cx, cy, w, h = bx[j][keep].T
                pb = np.stack([(cx - w / 2) * W, (cy - h / 2) * PAD_H, (cx + w / 2) * W, (cy + h / 2) * PAD_H], 1) if keep.any() else np.zeros((0, 4))
                pk = k[keep]
                g = np.array([b[1:] for b in lab[n]], dtype=float).reshape(-1, 4)
                gk = np.array([b[0] for b in lab[n]], dtype=int)
                for c in range(len(CLASS_NAMES)):
                    gc = g[(gk == c) & ((g[:, 3] - g[:, 1]) >= a.min_h)] if len(g) else g
                    gsmall = g[(gk == c) & ((g[:, 3] - g[:, 1]) < a.min_h)] if len(g) else g
                    pc = pb[pk == c]
                    tp = 0
                    if len(gc) and len(pc):
                        M = iou_matrix(gc, pc)
                        r, cc = linear_sum_assignment(-M)
                        hit = M[r, cc] >= 0.5
                        tp = int(hit.sum())
                        used = set(cc[hit])
                        pc = pc[[q for q in range(len(pc)) if q not in used]]
                    # predictions on small labelled objects are not counted as false positives
                    if len(gsmall) and len(pc):
                        M2 = iou_matrix(gsmall, pc)
                        pc = pc[M2.max(0) < 0.5]
                    st[CLASS_NAMES[c]]["gt"] += len(gc)
                    st[CLASS_NAMES[c]]["tp"] += tp
                    st[CLASS_NAMES[c]]["fp"] += len(pc)
        report[scene] = {c: {"recall": round(v["tp"] / max(v["gt"], 1), 3), "precision": round(v["tp"] / max(v["tp"] + v["fp"], 1), 3), "n_gt": v["gt"]}
                         for c, v in st.items() if v["gt"] or v["fp"]}
        print(scene, json.dumps(report[scene]), flush=True)
    out = Path(a.model).parent / f"eval_score{a.score}.json"
    out.write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
