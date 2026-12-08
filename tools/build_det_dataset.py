"""Build a 2D detection training set from the scene videos: every Nth frame of every camera, resized, with the
dataset's visible 2D boxes as labels.

Output: <out>/<scene>/images/<camera>_<frame>.jpg and <out>/<scene>/labels.json
  labels.json = {"image_size": [w, h], "images": {"<camera>_<frame>": [[cls, x1, y1, x2, y2], ...]}}

Usage: python tools/build_det_dataset.py --split train --every 30 --width 960 --workers 6
"""
from __future__ import annotations

import argparse
import json
import sys
from multiprocessing import Pool
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from mc3d.data import CLASS_ID, DATA_ROOT  # noqa: E402


def extract(job):
    import cv2

    video, frames, out_dir, width = job
    out_dir.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(video))
    want = set(frames)
    last = max(frames)
    f, n = 0, 0
    while f <= last:
        if f in want:
            ok, img = cap.read()
            if not ok:
                break
            h = int(round(img.shape[0] * width / img.shape[1]))
            cv2.imwrite(str(out_dir / f"{video.stem}_{f:05d}.jpg"), cv2.resize(img, (width, h), interpolation=cv2.INTER_AREA),
                        [cv2.IMWRITE_JPEG_QUALITY, 92])
            n += 1
        elif not cap.grab():
            break
        f += 1
    cap.release()
    return video.parent.parent.name, video.stem, n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="train")
    ap.add_argument("--scenes", default="", help="comma-separated; default all with labels")
    ap.add_argument("--every", type=int, default=30)
    ap.add_argument("--width", type=int, default=960)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--out", default=str(ROOT / "data" / "det"))
    a = ap.parse_args()
    out = Path(a.out)
    scenes = [s for s in a.scenes.split(",") if s] or sorted(
        p.name for p in (DATA_ROOT / a.split).iterdir() if (p / "ground_truth.json").exists())
    jobs = []
    for s in scenes:
        d = DATA_ROOT / a.split / s
        gt = json.loads((d / "ground_truth.json").read_text())
        frames = sorted(int(f) for f in gt if int(f) % a.every == 0)
        scale = a.width / 1920
        labels = {}
        cams = sorted(p.stem for p in (d / "videos").glob("*.mp4"))
        for f in frames:
            for o in gt[str(f)]:
                k = CLASS_ID[o["object type"]]
                for cid, b in o.get("2d bounding box visible", {}).items():
                    x1, y1, x2, y2 = (v * scale for v in b)
                    if (x2 - x1) < 2 or (y2 - y1) < 2:
                        continue
                    labels.setdefault(f"{cid}_{f:05d}", []).append([k, round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1)])
        for c in cams:  # frames with no objects are kept as negatives
            for f in frames:
                labels.setdefault(f"{c}_{f:05d}", [])
        del gt
        (out / s).mkdir(parents=True, exist_ok=True)
        (out / s / "labels.json").write_text(json.dumps({"image_size": [a.width, int(round(1080 * a.width / 1920))], "images": labels}))
        jobs += [(d / "videos" / f"{c}.mp4", frames, out / s / "images", a.width) for c in cams]
        print(s, len(cams), "cameras", len(frames), "frames each", flush=True)
    with Pool(a.workers) as pool:
        for s, c, n in pool.imap_unordered(extract, jobs):
            print("done", s, c, n, flush=True)


if __name__ == "__main__":
    main()
