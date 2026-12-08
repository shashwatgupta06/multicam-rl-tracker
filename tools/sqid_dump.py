"""One detection pass of the frozen NGC Sparse4D detector (via SparseQID's PyTorch port), saving everything any tracker
needs, so trackers can be compared on identical detections without re-running the GPU.

Saved per detection with confidence >= --min_conf (npz): frame, cls (official class id), conf, box (x y z w l h yaw in the
official world frame), native_id (the detector's own instance id), xyz_rc (box centre in the recentred frame, input to
SparseQID's position tokens), feat (query feature, float16).

Usage: python tools/sqid_dump.py Warehouse_020 --out runs/sqid/dump/Warehouse_020.npz
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "third_party" / "SparseQID" / "src"))
from sparseqid.build import load_pipeline  # noqa: E402
from sparseqid.cli.infer import _world_offset  # noqa: E402
from sparseqid.constants import MODEL_IDX_TO_CLASS_ID  # noqa: E402
from sparseqid.data.frame_dataset import FrameJpgDataset, batch_to_device, collate_scene  # noqa: E402
from sparseqid.detector.decoder import decode_box  # noqa: E402

CKPT = ROOT / "third_party/sqid_ckpt/checkpoints/paper/ngc-frozen_v128_pe30_it6k.pth"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("scene")
    ap.add_argument("--split", default="val")
    ap.add_argument("--frames", type=int, default=9000)
    ap.add_argument("--min_conf", type=float, default=0.2)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    data_root = Path(os.environ.get("AICITY26_DATA", ROOT / "data/PhysicalAI-SmartSpaces/MTMC_Tracking_2026"))
    cache_root = Path(os.environ.get("AICITY26_CACHE", ROOT / "data/frames540"))
    device = torch.device("cuda")
    detector, *_ = load_pipeline(str(CKPT), device=device)
    ds = FrameJpgDataset(cache_root, data_root, a.split, [a.scene], recenter=True, recenter_mode="camera",
                         final_dim=(540, 960), max_frames=a.frames)
    offset = _world_offset(data_root, a.split, a.scene)
    detector.head.return_feature = True
    detector.head.instance_bank.reset()
    cols = {k: [] for k in ("frame", "cls", "conf", "box", "native_id", "xyz_rc", "feat")}
    t0 = time.time()
    for i, (_, frame_id) in enumerate(ds.samples):
        batch = batch_to_device(collate_scene([ds[i]]), device)
        with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            pred = detector.head(detector.extract_feat(batch["img"], batch), batch)
        conf, mcls = pred["classification"][-1][0].float().sigmoid().max(-1)
        sel = conf >= a.min_conf
        boxes = pred["prediction"][-1][0]
        dec = decode_box(boxes[sel])[:, :7].float().cpu().numpy()
        dec[:, 0] -= offset[0]
        dec[:, 1] -= offset[1]
        dec[:, 2] -= offset[2]
        n = int(sel.sum())
        cols["frame"].append(np.full(n, int(frame_id), np.int32))
        cols["cls"].append(np.array([MODEL_IDX_TO_CLASS_ID[int(c)] for c in mcls[sel].tolist()], np.int8))
        cols["conf"].append(conf[sel].cpu().numpy().astype(np.float32))
        cols["box"].append(dec.astype(np.float32))
        cols["native_id"].append(pred["instance_id"][0][sel].cpu().numpy().astype(np.int64))
        cols["xyz_rc"].append(boxes[sel, :3].float().cpu().numpy().astype(np.float32))
        cols["feat"].append(pred["instance_feature"][0][sel].float().cpu().numpy().astype(np.float16))
        if i % 500 == 0:
            print(f"{a.scene}: {i + 1}/{len(ds)} frames, {(i + 1) / (time.time() - t0):.2f} fps", flush=True)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez(a.out, scene=a.scene, **{k: np.concatenate(v) for k, v in cols.items()})
    print(f"{a.scene}: {len(ds)} frames in {time.time() - t0:.0f} s -> {a.out}", flush=True)


if __name__ == "__main__":
    main()
