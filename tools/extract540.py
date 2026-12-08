"""Low-memory replacement for `sqid extract`: same output layout and encoding (frame -> INTER_AREA x0.5 -> JPEG q90),
but reads each video sequentially with OpenCV instead of decord (decord's reader exceeded a 6 GB cap).

Usage: python tools/extract540.py --split val --scenes Warehouse_022 Warehouse_020 Warehouse_021 --workers 6
"""
from __future__ import annotations

import argparse
from multiprocessing import Pool
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def one(job):
    import cv2

    video, out, n = job
    out.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(video))
    w = 0
    for f in range(n):
        dst = out / f"{f:06d}.jpg"
        if dst.exists():
            if not cap.grab():
                break
            continue
        ok, img = cap.read()
        if not ok:
            break
        img = cv2.resize(img, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
        if not cv2.imwrite(str(dst), img, [cv2.IMWRITE_JPEG_QUALITY, 90]):
            raise OSError(dst)
        w += 1
    cap.release()
    return f"{video.parent.parent.name}/{video.stem}: wrote {w}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="val")
    ap.add_argument("--scenes", nargs="+", required=True)
    ap.add_argument("--num_frames", type=int, default=9000)
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    data = ROOT / "data/PhysicalAI-SmartSpaces/MTMC_Tracking_2026" / a.split
    jobs = [(v, ROOT / "data/frames540" / a.split / s / v.stem, a.num_frames) for s in a.scenes for v in sorted((data / s / "videos").glob("*.mp4"))]
    with Pool(a.workers) as p:
        for r in p.imap_unordered(one, jobs):
            print(r, flush=True)


if __name__ == "__main__":
    main()
