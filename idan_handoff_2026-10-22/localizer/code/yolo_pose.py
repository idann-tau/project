#!/usr/bin/env python3
"""
yolo_pose.py - where the camera is, from what YOLO recognised.

YOLO (yolo_room.py) names an object and gives its 4 corners in the picture.
The room model has the same object's 4 corners in metres. Four known points
on a flat thing are enough for PnP: the camera position and heading.

    picture frame -> 'picture'   (one in the room: the answer is unique)
    window        -> 'window above bed' or 'window' (same size: told apart
                     by the bed under the window above the bed, else by the
                     last position)
    door          -> 'door'      (only if all 4 corners are in the picture)

Accepted only if: the camera is inside the room, 0.2-2.4 m high, tilted less
than 35 deg, and the 4 corners fit within 6 px.

    # a recording, with the boxes and the position drawn
    python code\\yolo_pose.py --source results\\live\\neo_20261014_000855.mp4

    # just the numbers, from detections yolo_room.py already saved
    python code\\yolo_pose.py --detections results\\yolo\\yolo_neo_20261014_000855.csv ^
        --calib results\\live\\neo_20261014_000855_calib.npz

    # compare with the line tracker's positions on the same frames
    ... --compare results\\ref_000855.csv

Saves results\\yolo\\pose_<name>.csv (frame, object, x, y, z, yaw, pitch, px).
"""
from __future__ import annotations
import argparse, csv, json, math, os, sys
import numpy as np, cv2

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)

# YOLO word -> objects of room.json it can be
WORD_TO_MODEL = {"picture frame": ["picture"], "window": ["window above bed", "window"], "door": ["door"]}
LIMITS = dict(z=(0.2, 2.4), pitch=35.0, px=6.0, wall=0.10)
# What YOLO outlines is what is VISIBLE. The headboard hides the bottom of the
# window above the bed: fitted on the 00:08 recording (71 sightings), the 4
# corners agree best (median 2.4 px, vs 12.1 px with the frame's 1.09) with the
# outline ending at 1.15 m.
VISIBLE_BOTTOM = {"window above bed": 1.15}


def load_room(path):
    import from_room_json as F, detect_rects as D
    dm, _ = F.convert(json.load(open(path, encoding="utf-8")), False, set())
    cat = {it["name"]: np.asarray(it["corners"], float) for it in D.catalogue(dm)}
    r = dm["room"]
    L, W, H = (r["length"], r["width"], r["height"]) if isinstance(r, dict) else r[:3]
    return cat, (float(L), float(W), float(H))


def order_world(P, room):
    """A wall rectangle's corners as the camera sees them from inside the room:
    top-left, top-right, bottom-right, bottom-left."""
    c = P.mean(0)
    n = np.cross(P[1] - P[0], P[3] - P[0]); n /= np.linalg.norm(n)
    centre = np.array([room[0] / 2, room[1] / 2, c[2]])
    if np.dot(centre - c, n) < 0:
        n = -n                                  # n points into the room
    f = -n                                      # looking at the wall
    right = np.cross(f, [0, 0, 1.0])
    top = sorted(P, key=lambda p: -p[2])[:2]
    bot = sorted(P, key=lambda p: -p[2])[2:]
    tl, tr = sorted(top, key=lambda p: np.dot(p, right))
    bl, br = sorted(bot, key=lambda p: np.dot(p, right))
    return np.array([tl, tr, br, bl], float)


def order_image(q):
    q = np.asarray(q, float).reshape(4, 2)
    top = q[np.argsort(q[:, 1])[:2]]; bot = q[np.argsort(q[:, 1])[2:]]
    tl, tr = top[np.argsort(top[:, 0])]
    bl, br = bot[np.argsort(bot[:, 0])]
    return np.array([tl, tr, br, bl], float)


def pitch_yaw(R):
    f = R[2]                                   # camera forward, in the room
    return math.degrees(math.atan2(f[1], f[0])), math.degrees(math.asin(np.clip(f[2], -1, 1)))


def solve(q_img, P_world, K, dist, room):
    """All plausible camera poses from one object (IPPE gives up to two)."""
    out = []
    try:
        n, rvecs, tvecs, errs = cv2.solvePnPGeneric(P_world.astype(np.float64), q_img.astype(np.float64),
                                                    K, dist, flags=cv2.SOLVEPNP_IPPE)
    except cv2.error:
        return out
    for rv, tv, e in zip(rvecs, tvecs, errs):
        R = cv2.Rodrigues(rv)[0]
        C = (-R.T @ tv).ravel()
        yaw, pitch = pitch_yaw(R)
        px = float(np.ravel(e)[0])
        m = LIMITS["wall"]
        ok = (m < C[0] < room[0] - m and m < C[1] < room[1] - m
              and LIMITS["z"][0] < C[2] < LIMITS["z"][1]
              and abs(pitch) < LIMITS["pitch"] and px < LIMITS["px"])
        if ok:
            out.append({"C": C, "R": R, "yaw": yaw, "pitch": pitch, "px": px})
    return out


EDGE = 12      # px: a corner this close to the picture's edge may be where the object was cut


def cut(q, W, H):
    return any(x < EDGE or y < EDGE or x > W - 1 - EDGE or y > H - 1 - EDGE for x, y in np.asarray(q).reshape(4, 2))


def whole_corners(q, W, H):
    return np.array([not (x < EDGE or y < EDGE or x > W - 1 - EDGE or y > H - 1 - EDGE)
                     for x, y in np.asarray(q).reshape(4, 2)])


def refine_partial(qi, Pw, whole, R0, C0, K, dist, iters=15):
    """An object cut by the picture's edge (most windows when the drone is
    close): its WHOLE corners are still corners, and every side that has at
    least one whole end is still a real edge - its line is right even where it
    runs off the picture. Starting from the last position, move the camera
    until the model's corners land on the whole corners and its sides on those
    lines (Gauss-Newton, 6 numbers). Returns (R, C, rms px) or None."""
    edges = [(i, (i + 1) % 4) for i in range(4) if whole[i] or whole[(i + 1) % 4]]
    if whole.sum() < 2 or len(edges) < 2:
        return None
    lines = []
    for i, j in edges:
        d = qi[j] - qi[i]; n = np.array([-d[1], d[0]]) / (np.linalg.norm(d) + 1e-9)
        lines.append((i, j, n, float(n @ qi[i])))

    def res(x):
        rv, tv = x[:3], x[3:]
        pr = cv2.projectPoints(Pw, rv, tv, K, dist)[0].reshape(4, 2)
        r = [pr[k] - qi[k] for k in range(4) if whole[k]]
        r = list(np.concatenate(r)) if r else []
        for i, j, n, c in lines:
            r += [float(n @ pr[i] - c), float(n @ pr[j] - c)]
        return np.array(r)

    x = np.concatenate([cv2.Rodrigues(R0)[0].ravel(), -R0 @ C0])
    lam = 1e-2
    f = res(x)
    for _ in range(iters):
        J = np.zeros((len(f), 6))
        for k in range(6):
            dx = np.zeros(6); dx[k] = 1e-4 if k < 3 else 1e-3
            J[:, k] = (res(x + dx) - f) / dx[k]
        A = J.T @ J; g = J.T @ f
        step = np.linalg.solve(A + lam * np.diag(np.diag(A) + 1e-9), -g)
        f2 = res(x + step)
        if f2 @ f2 < f @ f:
            x, f, lam = x + step, f2, lam * 0.3
        else:
            lam *= 10
        if np.linalg.norm(step) < 1e-6:
            break
    R = cv2.Rodrigues(x[:3])[0]
    return R, (-R.T @ x[3:]).ravel(), float(np.sqrt(np.mean(f ** 2)))


def bed_under(win_box, dets):
    """The window above the bed has the bed (headboard) right under it."""
    x1, y1, x2, y2 = win_box
    for w, _cf, bx1, by1, bx2, by2, _q in dets:
        if w != "bed":
            continue
        overlap = min(x2, bx2) - max(x1, bx1)
        if overlap > 0.5 * (x2 - x1) and by1 > y1 + 0.5 * (y2 - y1):
            return True
    return False


def model_corners(name, cat, room):
    Pw = order_world(cat[name], room)
    if name in VISIBLE_BOTTOM:
        Pw = Pw.copy(); Pw[2:, 2] = VISIBLE_BOTTOM[name]
    return Pw


def plausible(R, C, room):
    yaw, pitch = pitch_yaw(R)
    m = LIMITS["wall"]
    return (m < C[0] < room[0] - m and m < C[1] < room[1] - m
            and LIMITS["z"][0] < C[2] < LIMITS["z"][1] and abs(pitch) < LIMITS["pitch"])


WALL_YAW = {"window above bed": 180.0, "window": -90.0}     # facing that window's wall


def frame_pose(dets, K, dist, cat, room, W, H, last_C=None, last_R=None, yaw_hint=None):
    """Best camera pose from this frame's detections, or None. A unique
    object (the picture) beats a window; between the two windows the bed
    decides, then the last position. An object cut by the picture's edge
    still counts when there is a recent position to start from."""
    cands = []
    for w, cf, x1, y1, x2, y2, q in dets:
        if q is None or w not in WORD_TO_MODEL:
            continue
        if cut(q, W, H):
            if last_R is None:
                continue
            qi = order_image(q)
            wh = whole_corners(qi, W, H)
            best = None
            # which of the same-looking objects: the one the last position
            # says is where the box is (19.10 idea: label + heading -> which one)
            names = [nm for nm in WORD_TO_MODEL[w] if nm in cat]
            if len(names) > 1:
                rv0, tv0 = cv2.Rodrigues(last_R)[0], -last_R @ last_C
                def off(nm):
                    Pc = (last_R @ cat[nm].T).T + tv0
                    if (Pc[:, 2] < 0.1).any():
                        return 1e9
                    pr = cv2.projectPoints(cat[nm], rv0, tv0, K, dist)[0].reshape(-1, 2).mean(0)
                    return float(np.hypot(pr[0] - (x1 + x2) / 2, pr[1] - (y1 + y2) / 2))
                o = {nm: off(nm) for nm in names}
                names = [min(o, key=o.get)] if min(o.values()) < 0.5 * W else []
            for name in names:
                r = refine_partial(qi, model_corners(name, cat, room), wh, last_R, last_C, K, dist)
                if r is None:
                    continue
                R, C, rms = r
                if rms > LIMITS["px"] or not plausible(R, C, room) or np.linalg.norm(C - last_C) > 0.6:
                    continue
                yaw, pitch = pitch_yaw(R)
                c = {"C": C, "R": R, "yaw": yaw, "pitch": pitch, "px": rms, "obj": name, "word": w,
                     "conf": cf, "partial": True}
                if best is None or c["px"] < best["px"]:
                    best = c
            if best is not None:
                cands.append(best)
            continue
        qi = order_image(q)
        objs = WORD_TO_MODEL[w]
        if w == "window":
            if bed_under((x1, y1, x2, y2), dets):
                objs = ["window above bed"]
            elif yaw_hint is not None:
                # the gyro says which wall we face: that wall's window
                near = [nm for nm, y in WALL_YAW.items() if abs((yaw_hint - y + 180) % 360 - 180) < 60]
                if not near:
                    continue
                objs = near
            elif last_C is None:
                continue    # two identical windows, no bed, no last position: cannot tell which
        per_obj = []
        for name in objs:
            if name not in cat:
                continue
            Pm = model_corners(name, cat, room)
            for s in solve(qi, Pm, K, dist, room):
                if yaw_hint is not None and abs((s["yaw"] - yaw_hint + 180) % 360 - 180) > 35:
                    continue        # the gyro says we do not face that way (the picture's mirror answer)
                s.update(obj=name, word=w, conf=cf, qi=qi, Pw=Pm, area=float(cv2.contourArea(qi.astype(np.float32))))
                per_obj.append(s)
        if not per_obj:
            continue
        names = {s["obj"] for s in per_obj}
        if len(names) > 1:                    # both windows fit
            if last_C is None:
                continue                      # cannot tell which - say nothing
            per_obj = [min(per_obj, key=lambda s: np.linalg.norm(s["C"] - last_C))]
        # of IPPE's two answers: the more level camera (the drone flies level)
        if last_C is not None:
            # of IPPE's two answers: the one nearer the last position (08.11 flight:
            # the answers flipped between z 0.6 and 1.0 frame to frame)
            cands.append(min(per_obj, key=lambda s: float(np.linalg.norm(s["C"] - last_C)) + 0.02 * s["px"]))
        else:
            cands.append(min(per_obj, key=lambda s: (abs(s["pitch"]) > 15, s["px"])))
    if not cands:
        return None
    whole = [c for c in cands if not c.get("partial")]
    objs = {c["obj"] for c in whole}
    if len(objs) >= 2:
        # two named objects in one picture (the window above the bed and the
        # picture, from near the bed): one PnP on all 8 corners. Each alone
        # can be off by 50 cm at a steep angle (20.10 flight, frames 3057/3081);
        # together the angle is pinned.
        base = max(whole, key=lambda c: c["area"])
        seen, qs, ps = set(), [], []
        for c in sorted(whole, key=lambda c: -c["area"]):
            if c["obj"] in seen:
                continue
            seen.add(c["obj"]); qs.append(c["qi"]); ps.append(c["Pw"])
        Q, Pm = np.vstack(qs).astype(np.float64), np.vstack(ps).astype(np.float64)
        rv0, tv0 = cv2.Rodrigues(base["R"])[0], (-base["R"] @ base["C"]).reshape(3, 1)
        ok, rv, tv = cv2.solvePnP(Pm, Q, K, dist, rv0, tv0, useExtrinsicGuess=True, flags=cv2.SOLVEPNP_ITERATIVE)
        if ok:
            R = cv2.Rodrigues(rv)[0]; C = (-R.T @ tv).ravel()
            pr = cv2.projectPoints(Pm, rv, tv, K, dist)[0].reshape(-1, 2)
            rms = float(np.sqrt(np.mean(np.sum((pr - Q) ** 2, 1))))
            if rms < LIMITS["px"] and plausible(R, C, room):
                yaw, pitch = pitch_yaw(R)
                return {"C": C, "R": R, "yaw": yaw, "pitch": pitch, "px": rms, "obj": "+".join(sorted(seen)),
                        "word": base["word"], "conf": base["conf"], "joint": str(len(seen))}
    if whole:
        # one object: the biggest in the picture (more pixels, firmer corners)
        return max(whole, key=lambda c: c["area"])
    rank = {"picture frame": 0, "window": 1, "door": 2}
    # a whole object beats one cut by the edge; then the unique picture first
    return min(cands, key=lambda s: (s.get("partial", False), rank.get(s["word"], 9), -s["conf"]))


def read_detections(path):
    by = {}
    for r in csv.DictReader(open(path)):
        q = np.array([float(v) for v in r["corners"].split()]).reshape(4, 2) if r.get("corners") else None
        by.setdefault(int(r["frame"]), []).append(
            (r["word"], float(r["conf"]), float(r["x1"]), float(r["y1"]), float(r["x2"]), float(r["y2"]), q))
    return by


def compare(rows, ref_path):
    ref = {}
    for r in csv.DictReader(open(ref_path)):
        if r["mode"] in ("TRACK", "SEARCH", "FOUND AGAIN", "SWITCH") and r["x"]:
            ref[int(r["frame"])] = (np.array([float(r["x"]), float(r["y"]), float(r["z"])]), float(r["yaw"]))
    d, dy, by_obj = [], [], {}
    for fr, obj, x, y, z, yaw, _p, _px, part in rows:
        if fr in ref:
            e = float(np.linalg.norm(np.array([x, y, z]) - ref[fr][0]))
            d.append(e); dy.append(abs((yaw - ref[fr][1] + 180) % 360 - 180))
            by_obj.setdefault(obj + (" (cut)" if part else ""), []).append(e)
    if not d:
        print("  no frame where both have a position")
        return
    d = np.array(d)
    print(f"\n  vs the line tracker, {len(d)} frames where both have a position:")
    print(f"    position difference  median {np.median(d) * 100:.0f} cm   80% under {np.percentile(d, 80) * 100:.0f} cm"
          f"   heading median {np.median(dy):.1f} deg")
    for o, v in by_obj.items():
        print(f"      from {o:23s} {len(v):4d} frames   median {np.median(v) * 100:.0f} cm")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--source", help="a recording: run YOLO and show the position")
    src.add_argument("--detections", help="a yolo_room.py csv (no YOLO needed)")
    ap.add_argument("--calib", help="the recording's _calib.npz (default: next to --source)")
    ap.add_argument("--model", default=os.path.join(ROOT, "models", "elhar_room", "room.json"))
    ap.add_argument("--compare", help="a localizer csv of the same recording")
    ap.add_argument("--every", type=int, default=5)
    ap.add_argument("--hold", type=int, default=30, help="show the last position this many frames (marked 'held')")
    ap.add_argument("--forget", type=int, default=90,
                    help="a cut object is used only if the last position is at most this many frames old")
    ap.add_argument("--no-show", action="store_true")
    a = ap.parse_args()

    calib = a.calib or (os.path.splitext(a.source)[0] + "_calib.npz" if a.source else None)
    if not calib or not os.path.exists(calib):
        sys.exit("need --calib (the recording's _calib.npz)")
    z = np.load(calib)
    K, dist = np.array(z["K"], float), np.array(z["dist"], float).ravel()
    W, H = int(z["width"]), int(z["height"])
    cat, room = load_room(a.model)

    rows, last_C, last_R, last_n = [], None, None, -10 ** 9
    name = os.path.splitext(os.path.basename(a.source or a.detections))[0].replace("yolo_", "")
    if a.detections:
        dets_by = read_detections(a.detections)
        for fr in sorted(dets_by):
            if fr - last_n > a.forget:
                last_C = last_R = None          # too long ago to start from
            s = frame_pose(dets_by[fr], K, dist, cat, room, W, H, last_C, last_R)
            if s is not None:
                last_C, last_R, last_n = s["C"], s["R"], fr
                rows.append([fr, s["obj"], *np.round(s["C"], 3), round(s["yaw"], 1), round(s["pitch"], 1), round(s["px"], 2),
                             int(s.get("partial", False))])
        n_frames = len(dets_by)
    else:
        import yolo_room as YR
        model = YR.load_model("yoloe_room.pt", YR.WORDS, 640, custom_words=False)
        cap = cv2.VideoCapture(a.source)
        n, n_frames = 0, 0
        WIN = "YOLO position  (q to stop)"
        while True:
            ok, f = cap.read()
            if not ok:
                break
            n += 1
            if (n - 1) % a.every:
                continue
            n_frames += 1
            r = model.predict(f, imgsz=640, conf=0.15, verbose=False)[0]
            polys = r.masks.xy if r.masks is not None else None
            dets = []
            for i, b in enumerate(r.boxes):
                w = r.names[int(b.cls[0])]
                x1, y1, x2, y2 = (float(v) for v in b.xyxy[0])
                q = YR.corners_of(polys[i]) if polys is not None and w in YR.FLAT else None
                dets.append((w, float(b.conf[0]), x1, y1, x2, y2, q))
            if n - last_n > a.forget:
                last_C = last_R = None
            s = frame_pose(dets, K, dist, cat, room, W, H, last_C, last_R)
            vis = f.copy()
            YR.draw(vis, dets, YR.WORDS, stale=False)
            if s is not None:
                last_C, last_R, last_n, last_s = s["C"], s["R"], n, s
                rows.append([n, s["obj"], *np.round(s["C"], 3), round(s["yaw"], 1), round(s["pitch"], 1), round(s["px"], 2),
                             int(s.get("partial", False))])
                txt = (f"camera  x {s['C'][0]:.2f}  y {s['C'][1]:.2f}  z {s['C'][2]:.2f}  yaw {s['yaw']:.0f}"
                       f"   (from {s['obj']}{', cut' if s.get('partial') else ''})")
            elif last_C is not None and n - last_n <= a.hold:
                txt = (f"camera  x {last_C[0]:.2f}  y {last_C[1]:.2f}  z {last_C[2]:.2f}"
                       f"   (held, {(n - last_n) / 30:.1f} s old)")
            else:
                txt = "no position (nothing named with its corners)"
            cv2.putText(vis, txt, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4, cv2.LINE_AA)
            cv2.putText(vis, txt, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
            if not a.no_show:
                cv2.imshow(WIN, vis)
                if (cv2.waitKey(1) & 0xFF) in (ord("q"), 27):
                    break
        if not a.no_show:
            cv2.destroyAllWindows()

    out = os.path.join(ROOT, "results", "yolo", f"pose_{name}.csv")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["frame", "object", "x", "y", "z", "yaw", "pitch", "px", "cut"])
        w.writerows(rows)
    by = {}
    for r in rows:
        by[r[1]] = by.get(r[1], 0) + 1
    print(f"  {len(rows)} of {n_frames} frames with a position   " + "  ".join(f"{k}: {v}" for k, v in by.items()))
    print(f"  saved {out}")
    if a.compare:
        compare(rows, a.compare)


if __name__ == "__main__":
    main()
