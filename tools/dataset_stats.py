"""Per-scene facts for choosing the dev split and the class size priors.

- finds scenes that share calibration and labels (simulated / restyled pairs, like Warehouse_020 and 021);
- counts cameras, frames and label rows per class;
- writes mean box size (scale[0], scale[1], scale[2]) per class over the given scenes.

Usage: python tools/dataset_stats.py --split train --sizes_out runs/stats/class_sizes_train.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from mc3d.data import CLASS_ID, DATA_ROOT  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="train")
    ap.add_argument("--sizes_out", default=None)
    ap.add_argument("--exclude", default="", help="comma-separated scenes left out of the size priors")
    a = ap.parse_args()
    excl = set(filter(None, a.exclude.split(",")))
    scenes = sorted(p.name for p in (DATA_ROOT / a.split).iterdir() if (p / "ground_truth.json").exists())
    calib_md5, label_md5, info = {}, {}, {}
    sizes = defaultdict(list)
    for s in scenes:
        d = DATA_ROOT / a.split / s
        calib_md5[s] = hashlib.md5((d / "calibration.json").read_bytes()).hexdigest()[:10]
        gt = json.loads((d / "ground_truth.json").read_text())
        h = hashlib.md5()
        counts = defaultdict(int)
        for f in sorted(gt, key=int):
            for o in gt[f]:
                k = CLASS_ID[o["object type"]]
                counts[k] += 1
                h.update(f'{f} {o["object id"]} {o["3d location"]}'.encode())
                if s not in excl and int(f) % 30 == 0:
                    sizes[k].append(o["3d bounding box scale"])
        label_md5[s] = h.hexdigest()[:10]
        ncam = len(json.loads((d / "calibration.json").read_text())["sensors"])
        info[s] = {"cameras": ncam, "frames": len(gt), "rows_by_class": dict(sorted(counts.items()))}
        del gt
        print(s, info[s], "calib", calib_md5[s], "labels", label_md5[s], flush=True)
    groups = defaultdict(list)
    for s in scenes:
        groups[(calib_md5[s], label_md5[s])].append(s)
    print("\nscenes sharing calibration AND labels:", [g for g in groups.values() if len(g) > 1])
    cg = defaultdict(list)
    for s in scenes:
        cg[calib_md5[s]].append(s)
    print("scenes sharing calibration only:", [g for g in cg.values() if len(g) > 1])
    if a.sizes_out:
        out = {k: [round(float(v), 3) for v in np.mean(sizes[k], axis=0)] for k in sorted(sizes)}
        Path(a.sizes_out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.sizes_out).write_text(json.dumps(out, indent=1))
        print("class sizes:", out, {k: len(v) for k, v in sizes.items()})
    (ROOT / "runs" / "stats").mkdir(parents=True, exist_ok=True)
    (ROOT / "runs" / "stats" / f"{a.split}_scenes.json").write_text(json.dumps(
        {"info": info, "calib_md5": calib_md5, "label_md5": label_md5}, indent=1))


if __name__ == "__main__":
    main()
