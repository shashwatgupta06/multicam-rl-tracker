"""Train the learned lifter on the training scenes' labelled 2D boxes and report per-view error on dev scenes.

Targets per view: log t (distance along the bearing to the true centre), s (sideways offset), and the log of the
absolute position error of a first model, learned by a second-stage model as the view's uncertainty.

Usage: python tools/train_lifter.py --every 30 --out runs/lifter/v1
"""
from __future__ import annotations

import argparse
import json
import pickle
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from mc3d.data import CLASS_ID, load_cameras, load_ground_truth  # noqa: E402
from mc3d.lifter import features  # noqa: E402
from mc3d.pipeline import Det2D  # noqa: E402


def collect(scenes, every, class_h, min_h, offset=0):
    X, T, S, C, meta = [], [], [], [], []
    for sc in scenes:
        cams = load_cameras(sc)
        gt = load_ground_truth(sc)
        for f in sorted(gt)[offset::every]:
            for o in gt[f]:
                k = CLASS_ID[o["object type"]]
                g = np.asarray(o["3d location"][:2])
                for cid, b in o.get("2d bounding box visible", {}).items():
                    if b[3] - b[1] < min_h or cid not in cams:
                        continue
                    x, br = features(Det2D(cid, k, tuple(b)), cams[cid], class_h)
                    if x is None:
                        continue
                    rel = g - br.c
                    t = float(rel @ br.d)
                    if t <= 0.3:
                        continue
                    n = np.array([-br.d[1], br.d[0]])
                    X.append(x)
                    T.append(np.log(t))
                    S.append(float(rel @ n))
                    C.append(k)
                    meta.append((sc, f))
        del gt
        print(sc, len(X), flush=True)
    return np.array(X), np.array(T), np.array(S), np.array(C)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--every", type=int, default=30)
    ap.add_argument("--min_h", type=float, default=20)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    from sklearn.ensemble import HistGradientBoostingRegressor as HGB

    split = json.loads((ROOT / "runs/stats/split.json").read_text())
    sizes = {int(k): v for k, v in json.loads((ROOT / "runs/stats/class_sizes_train.json").read_text()).items()}
    class_h = {k: v[2] for k, v in sizes.items()}
    X, T, S, _ = collect(split["train"], a.every, class_h, a.min_h)
    half = np.random.default_rng(0).random(len(X)) < 0.5
    kw = dict(max_iter=400, learning_rate=0.1, max_leaf_nodes=63, random_state=0)
    # stage 1 on one half; its errors on the other half train the uncertainty model; then refit stage 1 on all
    m_t = HGB(loss="absolute_error", **kw).fit(X[half], T[half])
    m_s = HGB(loss="absolute_error", **kw).fit(X[half], S[half])
    err = np.hypot(np.exp(m_t.predict(X[~half])) - np.exp(T[~half]), m_s.predict(X[~half]) - S[~half])
    m_err = HGB(loss="squared_error", **kw).fit(X[~half], np.log(err + 0.02))
    m_t = HGB(loss="absolute_error", **kw).fit(X, T)
    m_s = HGB(loss="absolute_error", **kw).fit(X, S)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "lifter.pkl", "wb") as fh:
        pickle.dump((m_t, m_s, m_err), fh)
    # dev report: per-view position error, learned vs bottom-centre floor projection
    Xd, Td, Sd, Cd = collect(split["dev"], 90, class_h, a.min_h, offset=45)
    pt, ps, pe = np.exp(m_t.predict(Xd)), m_s.predict(Xd), np.exp(m_err.predict(Xd))
    e_learn = np.hypot(pt - np.exp(Td), ps - Sd)
    t_bot = np.expm1(Xd[:, 0])
    e_bot = np.where(Xd[:, 1] > 0, np.hypot(t_bot - np.exp(Td), Sd), 99.0)
    rep = {"n_train": int(len(X)), "n_dev": int(len(Xd))}
    names = ["Person", "Forklift", "NovaCarter", "Transporter", "FourierGR1T2", "AgilityDigit", "PalletTruck"]
    for k in sorted(set(Cd)):
        m = Cd == k
        keep = m & (pe < 0.5)
        rep[names[k]] = {"bottom_median": round(float(np.median(e_bot[m])), 3), "learned_median": round(float(np.median(e_learn[m])), 3),
                         "learned_p75": round(float(np.percentile(e_learn[m], 75)), 3),
                         "kept_if_pred_err<0.5": round(float(keep.sum() / m.sum()), 3),
                         "kept_median": round(float(np.median(e_learn[keep])), 3) if keep.any() else None}
    (out / "report.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
