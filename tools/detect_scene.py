"""Run a fine-tuned detector on every frame of every camera of a scene and save the boxes.

Output .npz: frame, cam_idx, cls, x1, y1, x2, y2 (full 1920x1080 pixels), score, plus `cams` (camera names).

Usage: python tools/detect_scene.py Warehouse_022 --model runs/detector/<run>/model --out runs/dets/<run>/Warehouse_022.npz
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, IterableDataset, get_worker_info

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from mc3d.data import scene_dir  # noqa: E402

W, H, PAD_H = 960, 540, 544


class Frames(IterableDataset):
    def __init__(self, videos, max_frames, every=1, offset=0):
        self.videos, self.max_frames, self.every, self.offset = videos, max_frames, every, offset

    def __iter__(self):
        import cv2

        wi = get_worker_info()
        mine = self.videos[wi.id::wi.num_workers] if wi else self.videos
        for ci, v in mine:
            cap = cv2.VideoCapture(str(v))
            f = 0
            while f < self.max_frames:
                if (f - self.offset) % self.every:
                    if not cap.grab():
                        break
                    f += 1
                    continue
                ok, img = cap.read()
                if not ok:
                    break
                img = cv2.cvtColor(cv2.resize(img, (W, H), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
                x = torch.zeros(3, PAD_H, W, dtype=torch.uint8)
                x[:, :H] = torch.from_numpy(img).permute(2, 0, 1)
                yield ci, f, x
                f += 1
            cap.release()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("scene")
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--min_score", type=float, default=0.2)
    ap.add_argument("--max_frames", type=int, default=10**9)
    ap.add_argument("--every", type=int, default=1, help="run on every Nth frame only")
    ap.add_argument("--offset", type=int, default=0, help="with --every: start at this frame (1 = odd frames)")
    a = ap.parse_args()
    from transformers import AutoModelForObjectDetection

    vids = sorted((scene_dir(a.scene) / "videos").glob("*.mp4"))
    cams = [v.stem for v in vids]
    model = AutoModelForObjectDetection.from_pretrained(a.model).cuda().eval()
    dl = DataLoader(Frames(list(enumerate(vids)), a.max_frames, a.every, a.offset), batch_size=a.batch, num_workers=min(a.workers, len(vids)))
    cols = {k: [] for k in ("frame", "cam_idx", "cls", "x1", "y1", "x2", "y2", "score")}
    t0, n = time.time(), 0
    sx = 1920 / W
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        for ci, fr, x in dl:
            out = model(pixel_values=x.cuda(non_blocking=True).float() / 255.0)
            prob = out.logits.float().sigmoid()  # (B, Q, C)
            boxes = out.pred_boxes.float()  # (B, Q, 4) cx, cy, w, h normalised to the padded canvas
            sc, k = prob.max(-1)
            for b in range(x.shape[0]):
                keep = sc[b] >= a.min_score
                if not keep.any():
                    continue
                bx = boxes[b][keep]
                cx, cy, bw, bh = bx[:, 0] * W, bx[:, 1] * PAD_H, bx[:, 2] * W, bx[:, 3] * PAD_H
                m = int(keep.sum())
                cols["frame"].append(np.full(m, int(fr[b]), np.int32))
                cols["cam_idx"].append(np.full(m, int(ci[b]), np.int16))
                cols["cls"].append(k[b][keep].cpu().numpy().astype(np.int8))
                cols["x1"].append(((cx - bw / 2) * sx).cpu().numpy().astype(np.float32))
                cols["y1"].append(((cy - bh / 2) * sx).cpu().numpy().astype(np.float32))
                cols["x2"].append(((cx + bw / 2) * sx).cpu().numpy().astype(np.float32))
                cols["y2"].append(((cy + bh / 2) * sx).cpu().numpy().astype(np.float32))
                cols["score"].append(sc[b][keep].cpu().numpy().astype(np.float32))
            n += x.shape[0]
            if n % (a.batch * 200) == 0:
                print(f"{n} images, {n / (time.time() - t0):.1f} img/s", flush=True)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(a.out, cams=np.array(cams), **{k: np.concatenate(v) if v else np.zeros(0) for k, v in cols.items()})
    print(f"{a.scene}: {n} images in {time.time() - t0:.0f} s ({n / (time.time() - t0):.1f} img/s) -> {a.out}", flush=True)


if __name__ == "__main__":
    main()
