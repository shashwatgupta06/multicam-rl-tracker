"""Easy-to-picture tracking numbers: match predictions to true objects each frame (same class, centre within 1 m,
Hungarian), then follow every true object over time.

  seconds_per_id   mean length (s) of a stretch during which an object keeps the same predicted ID
  switches_per_min ID changes per object per minute of being seen
  main_id_share    share of an object's matched frames covered by its most common ID
  ids_per_object   distinct predicted IDs used for one true object
  found_share      share of an object's frames in which it was found at all

Usage: python tools/intuitive_metrics.py runs/gt/w020_gt.txt pred1.txt [pred2.txt ...]
"""
import sys
from collections import Counter, defaultdict

import numpy as np
from scipy.optimize import linear_sum_assignment


def load(p):
    d = np.loadtxt(p, ndmin=2)
    out = defaultdict(list)
    for r in d:
        out[(int(r[3]), int(r[1]))].append((int(r[2]), r[4], r[5]))
    return out


def metrics(gt, pr, fps=30.0):
    seq = defaultdict(list)  # gt id -> [(frame, pred id or None)]
    for (f, c), g in gt.items():
        p = pr.get((f, c), [])
        m = {}
        if p:
            D = np.array([[np.hypot(a[1] - b[1], a[2] - b[2]) for b in p] for a in g])
            r, cc = linear_sum_assignment(D)
            m = {g[i][0]: p[j][0] for i, j in zip(r, cc) if D[i, j] <= 1.0}
        for gi, _, _ in g:
            seq[gi].append((f, m.get(gi)))
    runs, sw, minutes, share, nids, found = [], 0, 0.0, [], [], []
    for gi, s in seq.items():
        s.sort()
        ids = [i for _, i in s if i is not None]
        found.append(len(ids) / len(s))
        minutes += len(s) / fps / 60
        if not ids:
            continue
        cnt = Counter(ids)
        share.append(cnt.most_common(1)[0][1] / len(ids))
        nids.append(len(cnt))
        cur, length = ids[0], 1
        for i in ids[1:]:
            if i == cur:
                length += 1
            else:
                runs.append(length / fps)
                sw += 1
                cur, length = i, 1
        runs.append(length / fps)
    return {"seconds_per_id": round(float(np.mean(runs)), 1), "switches_per_min": round(sw / minutes, 2),
            "main_id_share": round(float(np.mean(share)), 3), "ids_per_object": round(float(np.mean(nids)), 1),
            "found_share": round(float(np.mean(found)), 3)}


if __name__ == "__main__":
    gt = load(sys.argv[1])
    for p in sys.argv[2:]:
        print(p, metrics(gt, load(p)), flush=True)
