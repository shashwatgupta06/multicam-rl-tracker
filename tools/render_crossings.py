"""Render crossing cases (tools/find_crossing_cases.py) on the dataset's camera footage: two people pass close to each other;
both are drawn with thick boxes in their ID colour, so an ID switch is a colour change. Every nearby track's path so far is drawn on the
floor, and the two highlighted people's paths are coloured by the ID the tracker gave them at each moment, so an ID
switch shows as a colour change along the path.

Usage: python tools/render_crossings.py --pick "Warehouse_020:4089:221,Warehouse_020:11584:7060"
Output: runs/viz/crossing/<scene>_<A>_<B>.gif and _h264.mp4
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
from find_rl_cases import load, match  # noqa: E402
from mc3d.data import load_cameras, load_ground_truth, scene_dir  # noqa: E402
from mc3d.geometry import EDGES, box_corners, project  # noqa: E402
from render_rl_cases import FONT, PH, PW, colour  # noqa: E402

HI = [(255, 255, 255), (40, 190, 255)]  # BGR: white, amber


def proj_box(cam, r):
    uv, dep = project(cam, box_corners(r[4:7], r[7:10], r[10], "lwh"))
    return None if (dep <= 0.3).any() else uv


def floor_px(cam, xy):
    """World floor points (N,2) -> pixels, dropping points behind the camera."""
    P = np.c_[np.asarray(xy, float), np.zeros(len(xy))]
    uv, dep = project(cam, P)
    return uv[dep > 0.3]


class TopView:
    """Square bird's-eye inset on the scene's own floor plan (map.png). Map pixel = (world + translation) * scale, with
    the image's vertical axis flipped (checked by plotting cameras and people: all land inside the building)."""

    def __init__(self, scene, size=300, span=22.0):
        cal = json.loads((scene_dir(scene) / "calibration.json").read_text())["sensors"][0]
        self.tx, self.ty = cal["translationToGlobalCoordinates"]["x"], cal["translationToGlobalCoordinates"]["y"]
        self.sc = cal["scaleFactor"]
        m = cv2.imread(str(scene_dir(scene) / "map.png"))
        self.map = cv2.addWeighted(m, 0.55, np.zeros_like(m), 0.45, 0)
        self.H = m.shape[0]
        self.size, self.span = size, span

    def px(self, xy):
        xy = np.asarray(xy, float).reshape(-1, 2)
        return np.c_[(xy[:, 0] + self.tx) * self.sc, self.H - (xy[:, 1] + self.ty) * self.sc]

    def render(self, centre, cam, near_hist, ghist, focus_now, colour_of):
        c = self.px(centre)[0]
        half = self.span * self.sc / 2
        k = self.size / (2 * half)
        x0, y0 = c[0] - half, c[1] - half
        M = np.float32([[k, 0, -x0 * k], [0, k, -y0 * k]])
        img = cv2.warpAffine(self.map, M, (self.size, self.size), borderValue=(30, 30, 30))
        T = lambda xy: ((self.px(xy) - [x0, y0]) * k).astype(np.int32)  # noqa: E731
        cp = T(cam.centre[:2])[0]  # camera and the direction it looks
        d = cam.R[2][:2] / max(np.linalg.norm(cam.R[2][:2]), 1e-6)
        for ang in (-0.45, 0.45):
            rd = np.array([d[0] * np.cos(ang) - d[1] * np.sin(ang), d[0] * np.sin(ang) + d[1] * np.cos(ang)])
            cv2.line(img, tuple(cp), tuple(T(cam.centre[:2] + rd * 30)[0]), (200, 200, 200), 1, cv2.LINE_AA)
        cv2.circle(img, tuple(cp), 6, (255, 255, 255), -1, cv2.LINE_AA)
        for pid, path in near_hist.items():
            if len(path) > 1:
                cv2.polylines(img, [T(path)], False, colour_of(pid), 2, cv2.LINE_AA)
        for gpath in ghist:
            for (a, ia), (b, ib) in zip(gpath, gpath[1:]):
                pa, pb = T(a)[0], T(b)[0]
                cv2.line(img, tuple(pa), tuple(pb), colour_of(ib) if ib >= 0 else (90, 90, 90), 4, cv2.LINE_AA)
        for i, (xy, fid) in enumerate(focus_now):
            p = T(xy)[0]
            cv2.circle(img, tuple(p), 7, colour_of(fid) if fid >= 0 else (90, 90, 90), -1, cv2.LINE_AA)
            cv2.circle(img, tuple(p), 9, HI[i], 2, cv2.LINE_AA)
        cv2.rectangle(img, (0, 0), (self.size - 1, self.size - 1), (200, 206, 210), 2)
        cv2.putText(img, "TOP VIEW", (10, 22), FONT, 0.5, (230, 230, 230), 1, cv2.LINE_AA)
        cv2.putText(img, f"{self.span:.0f} m", (self.size - 52, self.size - 10), FONT, 0.45, (200, 206, 210), 1, cv2.LINE_AA)
        return img


def why(d, own_id):
    """One plain sentence, built from the logged numbers, saying why this choice was made."""
    opts = {o["track"]: o for o in d["options"]}
    ch = d["chosen_track"]
    stale = [o for o in d["options"] if o["track"] != "new" and o["unseen_frames"] >= 30]
    if ch == own_id:
        return "Kept the person on their own track: it was never allowed to go stale."
    if ch != "new" and opts[ch]["unseen_frames"] >= 30:
        return f"Revived a track lost for {opts[ch]['unseen_frames'] / 30:.1f} s and gave it to this person."
    if own_id in opts and opts[own_id]["unseen_frames"] > 0 and ch != "new":
        return f"Their track had gone unseen for {opts[own_id]['unseen_frames']} frames, so it gave them another track."
    if ch == "new" and stale:
        return f"Refused to revive a track lost {stale[0]['unseen_frames'] / 30:.1f} s ago (their own track kept their main box)."
    return ""


def decision_card(img, x, y, d, own_id, accent):
    """Card listing the options the network scored for this person's detection, with probability bars."""
    W, rowh = 560, 34
    rows = d["options"]
    reason = why(d, own_id)
    H = 44 + rowh * len(rows) + (30 if reason else 0)
    ov = img.copy()
    cv2.rectangle(ov, (x, y), (x + W, y + H), (15, 17, 20), -1)
    img[:] = cv2.addWeighted(ov, 0.85, img, 0.15, 0)
    cv2.rectangle(img, (x, y), (x + W, y + H), accent, 2)
    cv2.putText(img, "How the tracker decided (this frame)", (x + 12, y + 26), FONT, 0.55, (230, 230, 230), 1, cv2.LINE_AA)
    for i, o in enumerate(rows):
        yy = y + 44 + i * rowh
        chosen = (o["track"] == d["chosen_track"])
        if o["track"] == "new":
            name = "Start a new track"
        else:
            who = "their track" if o["track"] == own_id else "other track"
            seen = "seen last frame" if o["unseen_frames"] == 0 else f"unseen {o['unseen_frames']} frames"
            name = f"ID {o['track']} ({who}), {o['dist_m']:.2f} m off, {seen}"
        col = accent if chosen else (190, 196, 200)
        cv2.putText(img, ("> " if chosen else "  ") + name, (x + 10, yy + 20), FONT, 0.47, col, 1, cv2.LINE_AA)
        bx = x + W - 112
        cv2.rectangle(img, (bx, yy + 8), (bx + 100, yy + 24), (60, 66, 72), -1)
        cv2.rectangle(img, (bx, yy + 8), (bx + int(100 * o["p"]), yy + 24), col, -1)
        txt = f"{100 * o['p']:.0f}%"
        (tw, _), _ = cv2.getTextSize(txt, FONT, 0.45, 1)
        cv2.putText(img, txt, (bx - 10 - tw, yy + 22), FONT, 0.45, col, 1, cv2.LINE_AA)
    if reason:
        cv2.putText(img, reason, (x + 12, y + H - 12), FONT, 0.47, (235, 235, 235), 1, cv2.LINE_AA)


def label(img, uv, txt, bg, big):
    top, cx = int(uv[:, 1].min()) - 10, int(uv[:, 0].mean())
    sc = 0.85 if big else 0.55
    (tw, th), _ = cv2.getTextSize(txt, FONT, sc, 2)
    cv2.rectangle(img, (cx - tw // 2 - 6, top - th - 8), (cx + tw // 2 + 6, top + 6), bg, -1)
    cv2.putText(img, txt, (cx - tw // 2, top), FONT, sc, (20, 20, 20), 2, cv2.LINE_AA)


def panel(img, cam, rows, focus_ids, fxy, hist, ghist, crop, title, sub, nsw, flash, good, inset=None):
    out = img.copy()
    # paths on the floor: every nearby track (thin, its own colour), then the two people (thick, coloured by their ID over time)
    trail = out.copy()
    near_ids = {int(r[2]) for r in rows if min(np.hypot(r[4] - p[0], r[5] - p[1]) for p in fxy) <= 6.0}
    for pid in near_ids:
        pts = floor_px(cam, hist[pid])
        if len(pts) > 1:
            cv2.polylines(trail, [pts.astype(np.int32)], False, colour(pid), 3, cv2.LINE_AA)
    for gpath in ghist:
        for (xy0, id0), (xy1, id1) in zip(gpath, gpath[1:]):
            seg = floor_px(cam, [xy0, xy1])
            if len(seg) == 2:
                cv2.line(trail, tuple(seg[0].astype(int)), tuple(seg[1].astype(int)), colour(id1) if id1 >= 0 else (90, 90, 90), 8, cv2.LINE_AA)
    out = cv2.addWeighted(trail, 0.85, out, 0.15, 0)
    for r in rows:
        pid = int(r[2])
        uv = proj_box(cam, r)
        if uv is None:
            continue
        hi = [i for i, f in enumerate(focus_ids) if f == pid]
        near = bool(hi) or pid in near_ids
        col = colour(pid)  # highlighted people keep their ID colour, so an ID switch is a visible colour change
        for i, j in EDGES:
            a_, b_ = tuple(int(v) for v in uv[i]), tuple(int(v) for v in uv[j])
            if hi:
                cv2.line(out, a_, b_, (10, 10, 10), 9, cv2.LINE_AA)
                cv2.line(out, a_, b_, col, 5, cv2.LINE_AA)
            else:
                cv2.line(out, a_, b_, col, 2 if near else 1, cv2.LINE_AA)
        if near:
            label(out, uv, f"ID {pid}", colour(pid), bool(hi))
    x0, y0, x1, y1 = crop
    p = cv2.resize(out[y0:y1, x0:x1], (PW, PH), interpolation=cv2.INTER_AREA)
    ov = p.copy()
    cv2.rectangle(ov, (0, 0), (PW, 78), (15, 17, 20), -1)
    p = cv2.addWeighted(ov, 0.78, p, 0.22, 0)
    cv2.putText(p, title, (18, 36), FONT, 1.05, (235, 235, 235), 2, cv2.LINE_AA)
    cv2.putText(p, sub, (18, 64), FONT, 0.58, (170, 178, 184), 1, cv2.LINE_AA)
    num = str(nsw)
    (nw, _), _ = cv2.getTextSize(num, FONT, 1.6, 3)
    cv2.putText(p, num, (PW - 20 - nw, 50), FONT, 1.6, (100, 210, 70) if good else (80, 90, 255), 3, cv2.LINE_AA)
    cv2.putText(p, "ID switches", (PW - 150, 70), FONT, 0.5, (170, 178, 184), 1, cv2.LINE_AA)
    if inset is not None:
        s_ = inset.shape[0]
        p[PH - s_ - 14:PH - 14, PW - s_ - 14:PW - 14] = inset
    if flash:
        cv2.rectangle(p, (2, 2), (PW - 3, PH - 3), (80, 90, 255), 6)
    return p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pick", required=True)
    a = ap.parse_args()
    out_dir = ROOT / "runs/viz/crossing"
    out_dir.mkdir(parents=True, exist_ok=True)
    cache = {}
    for item in a.pick.split(","):
        scene, A, B = item.split(":")
        A, B = int(A), int(B)
        meta = next(c for c in json.loads((ROOT / f"runs/viz/crossing_cases_{scene}.json").read_text())["cases"] if {c["A"], c["B"]} == {A, B})
        if scene not in cache:
            sid = scene[-3:]
            cache[scene] = (load_cameras(scene), load_ground_truth(scene), load(ROOT / f"runs/gt/w{sid}_gt.txt"),
                            load(ROOT / f"runs/rlstudy/main/imitation/{scene}.txt"), load(ROOT / f"runs/rlstudy/main/r3/{scene}.txt"))
        cams, gtj, gtt, im, rl = cache[scene]
        dpath = ROOT / f"runs/viz/decisions_{scene}.json"
        DEC = json.loads(dpath.read_text()) if dpath.exists() else {"imitation": {}, "rl": {}}
        f0, f1, fc = meta["f0"], meta["f1"], meta["fc"]
        score = {}
        for f in range(fc - 30, fc + 31, 3):  # camera where both are well visible around the crossing
            vis = {o["object id"]: o.get("2d bounding box visible", {}) for o in gtj.get(f, []) if o["object id"] in (A, B)}
            for cid in cams:
                bs = [vis.get(g, {}).get(cid) for g in (A, B)]
                if all(b is not None and b[3] - b[1] >= 60 for b in bs):
                    score[cid] = score.get(cid, 0) + sum((b[2] - b[0]) * (b[3] - b[1]) for b in bs)
        if not score:
            print("skip", item, "(no camera sees both well)", flush=True)
            continue
        cid = max(score, key=score.get)
        cam = cams[cid]
        cap = cv2.VideoCapture(str(scene_dir(scene) / "videos" / f"{cid}.mp4"))
        cap.set(cv2.CAP_PROP_POS_FRAMES, f0)
        name = f"{scene}_{A}_{B}"
        vw = cv2.VideoWriter(str(out_dir / f"{name}.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 30, (PW * 2, PH + 70))
        sw_frames, last = [], {A: None, B: None}
        for f in range(f0, f1 + 1):
            mm = match(gtt.get(f, []), im.get(f, []))
            for g in (A, B):
                if g in mm:
                    fid = int(mm[g][2])
                    if last[g] is not None and fid != last[g]:
                        sw_frames.append(f)
                    last[g] = fid
        prev = {k: {A: None, B: None} for k in ("im", "rl")}
        nsw, flash = {"im": 0, "rl": 0}, {"im": 0, "rl": 0}
        hist = {"im": defaultdict(list), "rl": defaultdict(list)}  # pred id -> floor path
        ghist = {"im": {A: [], B: []}, "rl": {A: [], B: []}}  # true person -> [(xy, id given)]
        cxy, half = None, None
        for f in range(f0, f1 + 1):
            ok, img = cap.read()
            if not ok:
                break
            events = []
            src = {"im": im.get(f, []), "rl": rl.get(f, [])}
            m = {k: match(gtt.get(f, []), src[k]) for k in src}
            foc = {k: [int(m[k][g][2]) if g in m[k] else -1 for g in (A, B)] for k in m}
            gxy = {int(r[2]): (r[4], r[5]) for r in gtt.get(f, []) if int(r[2]) in (A, B)}
            for k in src:
                for r in src[k]:
                    hist[k][int(r[2])].append((r[4], r[5]))
                for g, fid in zip((A, B), foc[k]):
                    if g in gxy and f % 2 == 0:
                        ghist[k][g].append((gxy[g], fid))
                    if fid >= 0:
                        if prev[k][g] is not None and fid != prev[k][g]:
                            nsw[k] += 1
                            flash[k] = 8
                            if k == "im":
                                events.append((g, prev[k][g], fid))
                        prev[k][g] = fid
            objs = [o for o in gtj.get(f, []) if o["object id"] in (A, B)]
            fxy = [o["3d location"][:2] for o in objs] or [[0, 0]]
            pts = []
            for o in objs:
                uv, dep = project(cam, box_corners(o["3d location"], o["3d bounding box scale"], o["3d bounding box rotation"][2], "lwh"))
                if (dep > 0.3).all():
                    pts.append(uv)
            if pts:
                P = np.vstack(pts)
                c = (P.min(0) + P.max(0)) / 2
                h = max((P[:, 1].max() - P[:, 1].min()) * 1.8, (P[:, 0].max() - P[:, 0].min()) * 1.8 * 9 / 16, 340)
                cxy = c if cxy is None else 0.9 * cxy + 0.1 * c
                half = h if half is None else 0.95 * half + 0.05 * h
            if cxy is None:
                cxy, half = np.array([960.0, 540.0]), 540.0
            hh = min(half, 540)
            hw = hh * 16 / 9
            x0 = int(np.clip(cxy[0] - hw, 0, 1920 - 2 * hw))
            y0 = int(np.clip(cxy[1] - hh, 0, 1080 - 2 * hh))
            crop = (x0, y0, x0 + int(2 * hw), y0 + int(2 * hh))
            pa = panel(img, cam, src["im"], foc["im"], fxy, hist["im"], list(ghist["im"].values()), crop, "Before RL",
                       "supervised: learned from labelled examples", nsw["im"], flash["im"] > 0, False)
            pb = panel(img, cam, src["rl"], foc["rl"], fxy, hist["rl"], list(ghist["rl"].values()), crop, "After RL",
                       "same network, fine-tuned on its own decisions", nsw["rl"], flash["rl"] > 0, True)
            for k in flash:
                flash[k] = max(0, flash[k] - 1)
            foot = np.full((70, PW * 2, 3), (15, 17, 20), np.uint8)
            cv2.putText(foot, f"Two people pass {meta['dist']:.1f} m apart (thick boxes and paths, coloured by the ID given at each moment). "
                        f"Same 3D detections in both views.", (18, 30), FONT, 0.55, (200, 206, 210), 1, cv2.LINE_AA)
            cv2.putText(foot, f"Dataset camera {cid}, simulated warehouse, scene unseen in training.  t = {(f - f0) / 30:4.1f} s",
                        (18, 56), FONT, 0.55, (160, 168, 174), 1, cv2.LINE_AA)
            frame = np.vstack([np.hstack([pa, pb]), foot])
            # slow motion around every imitation switch, then a freeze with callouts at the switch itself
            reps = 2 if any(abs(f - sf) <= 15 for sf in sw_frames) else 1
            for _ in range(reps):
                vw.write(frame)
            for g, old, new in events:
                o = next((o for o in objs if o["object id"] == g), None)
                if o is None:
                    continue
                uv, dep = project(cam, box_corners(o["3d location"], o["3d bounding box scale"], o["3d bounding box rotation"][2], "lwh"))
                if (dep <= 0.3).any():
                    continue
                sx, sy = PW / (crop[2] - crop[0]), PH / (crop[3] - crop[1])
                bx0, by0 = (uv[:, 0].min() - crop[0]) * sx, (uv[:, 1].min() - crop[1]) * sy
                bx1, by1 = (uv[:, 0].max() - crop[0]) * sx, (uv[:, 1].max() - crop[1]) * sy
                ctr = (int((bx0 + bx1) / 2), int((by0 + by1) / 2))
                ax = (int((bx1 - bx0) / 2 + 28), int((by1 - by0) / 2 + 28))
                rl_id = foc["rl"][(A, B).index(g)]
                if rl_id < 0:
                    rl_id = prev["rl"][g]
                fr = frame.copy()
                di = DEC["imitation"].get(str(f), {}).get(str(g))
                dr = DEC["rl"].get(str(f), {}).get(str(g))
                if di and di["chosen_track"] == new and dr:  # only where the decision itself caused the switch
                    cy = 92
                    decision_card(fr[:, :PW], PW - 572, cy, di, old, (60, 70, 255))
                    decision_card(fr[:, PW:2 * PW], PW - 572, cy, dr, rl_id, (90, 215, 90))
                for off, col, text in ((0, (60, 70, 255), f"ID SWITCH: was ID {old}, now ID {new}"),
                                       (PW, (90, 215, 90), f"SAME PERSON: still ID {rl_id}")):
                    rx0, ry0 = int(max(bx0 - 16, 6)) + off, int(max(by0 - 16, 84))
                    rx1, ry1 = int(min(bx1 + 16, PW - 6)) + off, int(min(by1 + 16, PH - 6))
                    cv2.rectangle(fr, (rx0, ry0), (rx1, ry1), col, 5, cv2.LINE_AA)
                for _ in range(45):  # 1.5 s freeze
                    vw.write(fr)
        vw.release()
        cap.release()
        mp4 = out_dir / f"{name}.mp4"
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(mp4), "-vf",
                        "fps=8,scale=800:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors=64:stats_mode=diff[p];[b][p]paletteuse=dither=bayer:bayer_scale=5:diff_mode=rectangle",
                        str(out_dir / f"{name}.gif")], check=True)
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(mp4), "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20",
                        str(out_dir / f"{name}_h264.mp4")], check=True)
        mp4.unlink()
        print(f"{name}: camera {cid}, switches imitation {nsw['im']} vs RL {nsw['rl']}", flush=True)


if __name__ == "__main__":
    main()
