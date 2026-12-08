"""Fine-tune a COCO-pretrained RT-DETR v2 on the 7 warehouse classes, from the frames made by build_det_dataset.py.

Plain recipe on purpose (baseline): horizontal flip only, AdamW, backbone at 0.1x learning rate, bf16 autocast.

Usage: python tools/train_detector.py --scenes Warehouse_000,... --model PekingU/rtdetr_v2_r50vd \
          --epochs 3 --batch 8 --out runs/detector/rtdetrv2_r50_e3
"""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from mc3d.data import CLASS_NAMES  # noqa: E402

MEAN = torch.tensor([0.0, 0.0, 0.0]).view(3, 1, 1)  # RT-DETR expects plain 0..1 inputs (no mean/std)
PAD_H = 544  # 540 padded to a multiple of 32


class FrameSet(Dataset):
    def __init__(self, root: Path, scenes: list[str], train: bool):
        self.items = []
        for s in scenes:
            lab = json.loads((root / s / "labels.json").read_text())
            for name, boxes in lab["images"].items():
                p = root / s / "images" / f"{name}.jpg"
                if p.exists():
                    self.items.append((p, boxes))
        self.train = train

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        p, boxes = self.items[i]
        img = torch.from_numpy(np.asarray(Image.open(p).convert("RGB"))).permute(2, 0, 1).float() / 255.0
        _, h, w = img.shape
        b = torch.tensor([x[1:] for x in boxes], dtype=torch.float32).reshape(-1, 4)
        k = torch.tensor([x[0] for x in boxes], dtype=torch.long)
        if self.train and random.random() < 0.5:
            img = img.flip(-1)
            b = torch.stack([w - b[:, 2], b[:, 1], w - b[:, 0], b[:, 3]], 1) if len(b) else b
        out = torch.zeros(3, PAD_H, w)
        out[:, :h] = img
        # normalised (cx, cy, w, h) relative to the padded canvas
        cxcywh = torch.stack([(b[:, 0] + b[:, 2]) / 2 / w, (b[:, 1] + b[:, 3]) / 2 / PAD_H,
                              (b[:, 2] - b[:, 0]) / w, (b[:, 3] - b[:, 1]) / PAD_H], 1) if len(b) else b
        return out, {"class_labels": k, "boxes": cxcywh}


def collate(batch):
    return torch.stack([b[0] for b in batch]), [b[1] for b in batch]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenes", required=True)
    ap.add_argument("--data", default=str(ROOT / "data" / "det"))
    ap.add_argument("--model", default="PekingU/rtdetr_v2_r50vd")
    ap.add_argument("--epochs", type=float, default=3)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--max_steps", type=int, default=0, help="stop early (for timing runs)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    from transformers import AutoModelForObjectDetection

    torch.manual_seed(0)
    random.seed(0)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    ds = FrameSet(Path(a.data), a.scenes.split(","), train=True)
    dl = DataLoader(ds, batch_size=a.batch, shuffle=True, num_workers=a.workers, collate_fn=collate, drop_last=True,
                    persistent_workers=True, pin_memory=True)
    model = AutoModelForObjectDetection.from_pretrained(
        a.model, num_labels=len(CLASS_NAMES), ignore_mismatched_sizes=True,
        id2label=dict(enumerate(CLASS_NAMES)), label2id={n: i for i, n in enumerate(CLASS_NAMES)}).cuda()
    bb = [p for n, p in model.named_parameters() if "backbone" in n]
    rest = [p for n, p in model.named_parameters() if "backbone" not in n]
    opt = torch.optim.AdamW([{"params": bb, "lr": a.lr * 0.1}, {"params": rest, "lr": a.lr}], weight_decay=1e-4)
    total = int(a.epochs * len(dl)) if not a.max_steps else a.max_steps
    warm = min(500, total // 10)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / max(warm, 1)) * 0.5 * (1 + math.cos(math.pi * min(s, total) / total)))
    log = open(out / "train_log.jsonl", "a")
    meta = {"model": a.model, "scenes": a.scenes, "images": len(ds), "batch": a.batch, "lr": a.lr, "epochs": a.epochs, "steps": total}
    (out / "config.json").write_text(json.dumps(meta, indent=1))
    print(meta, flush=True)
    step, t0 = 0, time.time()
    model.train()
    while step < total:
        for x, tg in dl:
            x = x.cuda(non_blocking=True)
            tg = [{k: v.cuda(non_blocking=True) for k, v in t.items()} for t in tg]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                outp = model(pixel_values=x, labels=tg)
            loss = outp.loss
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 0.1)
            opt.step()
            sched.step()
            step += 1
            if step % 50 == 0 or step == total:
                rec = {"step": step, "loss": round(loss.item(), 4), "img_per_s": round(step * a.batch / (time.time() - t0), 1),
                       "elapsed_min": round((time.time() - t0) / 60, 1), "max_mem_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2)}
                log.write(json.dumps(rec) + "\n")
                log.flush()
                print(rec, flush=True)
            if step % 2000 == 0 or step == total:
                model.save_pretrained(out / "model")
            if step >= total:
                break
    model.save_pretrained(out / "model")
    print("saved", out / "model", flush=True)


if __name__ == "__main__":
    main()
