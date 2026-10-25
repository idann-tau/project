#!/usr/bin/env python3
"""
localize.py - where is the camera in the room, from the shapes it sees.

Every frame goes through one of two paths:

  SEARCH   no position yet (or it was lost). Find rectangles, NAME each one
           by its true aspect ratio, try every pose that rectangle allows,
           place the whole model at each, keep the one most edges agree with.
           Needs one complete rectangle in view. Needs nothing else.

  TRACK    we had a position a moment ago. Predict where the camera went
           (line_track.py: lines + a motion prior, edges clipped to the view),
           then pull the model onto whatever straight lines are visible -
           half a poster, the side of a window, a mattress corner. Needs no
           complete rectangle, which is exactly when SEARCH gives up.

A track is only started from SEARCH answers that agree with each other, and
it is re-checked by a fresh SEARCH every so often, because a track inherits
every error of the answer it started from.

Normally run through run.py with a config file, which is where it is decided
which video goes with which model and which calibration.

Colours: every object in the model has one colour, used for its edges on the
video, its rectangles, and its place on the map. Bright = seen in this frame.
"""
from __future__ import annotations
import argparse, copy, csv, json, math, os, sys, threading, time
import numpy as np, cv2

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import detect_rects as D
from auto_bootstrap import load_their, pose_candidates
from line_track import refine_prior
import line_track as LT

PALETTE = [  # BGR, 20 colours told apart on a dark map and on a white wall
    (0, 140, 255),    # orange
    (255, 190, 0),    # sky blue
    (230, 60, 230),   # magenta
    (60, 210, 60),    # green
    (0, 225, 255),    # yellow
    (255, 90, 40),    # blue
    (150, 110, 255),  # pink
    (40, 40, 230),    # red
    (200, 200, 120),  # teal-grey
    (120, 255, 200),  # mint
    (0, 90, 160),     # brown
    (255, 255, 255),  # white
    (180, 60, 120),   # purple
    (0, 180, 180),    # olive
    (255, 150, 200),  # lavender
    (90, 160, 255),   # peach
    (200, 120, 0),    # steel blue
    (0, 255, 170),    # chartreuse
    (130, 0, 0),      # navy
    (0, 0, 140),      # maroon
]
GREY = (150, 150, 150)
MODE_COL = {"SEARCH": (0, 225, 255), "TRACK": (90, 230, 90),
            "TRACK weak": (40, 170, 255), "SWITCH": (230, 60, 230), "FOUND AGAIN": (255, 200, 80),
            "MOTION ONLY": (170, 170, 170)}


KNOWN = set()   # object names in the model, filled in main()


# Optional callbacks for a caller that flies the drone (neo_fly.py):
#   frame(mode, fix)  every frame (fix None when lost)
#   key(k)            every key pressed in the window
#   rows()            extra lines for the on-screen HUD
# the same physical keys on a Hebrew keyboard layout
HEB_KEYS = {"\u05d0": "t", "\u05e8": "r", "\u05e2": "g", "\u05d9": "h", "\u05da": "l",
            "\u05d5": "u", "\u05d7": "j", "/": "q", "\u05e1": "x"}
HOOKS = {"frame": None, "key": None, "rows": None, "gyro": None, "banner": None}

# --video-out state. Module level so the writer is released exactly once, in
# the same place the capture is, however the run ends.
VOUT = {"w": None, "size": None, "n": 0, "path": None}


def banner_height(gray):
    """Height in px of a DJI Fly notification bar across the top of the
    picture ("Aircraft overheated...", 13.10), or 0. It is a flat dark grey
    band over the full width with a line of white text in it. Left in, it
    hid the top of the window (no rectangle), added a strong false line, and
    held the visual gyro still (a static band says 'no motion')."""
    H = gray.shape[0]
    top = gray[: max(4, H // 40)].astype(np.int16)
    med = np.median(top)
    if med > 70 or np.mean(np.abs(top - med) < 14) < 0.95:
        return 0
    last = 0
    for y in range(0, int(H * 0.35)):
        r = gray[y].astype(np.int16)
        m = np.median(r)
        if abs(m - med) < 14 and np.mean(np.abs(r - m) < 14) > 0.5:
            last = y
        elif y - last > 6:
            break
    return last + 4 if last > H * 0.03 else 0


def hide_banner(img, h):
    """Paint the bar with the colour just below it, so nothing in it is an
    edge and it does not join a dark window frame into one blob."""
    if h <= 0:
        return img
    out = img.copy()
    ref = img[min(h + 3, img.shape[0] - 1)]
    out[:h] = np.median(ref, axis=0)
    return out


def obj_of(label):
    """'door 3[2]' -> 'door 3';  'wardrobe face x-' -> 'wardrobe'.
    Names may contain spaces, so strip the edge index, then if that is not
    an object name take the longest object name it starts with."""
    n = label.split("[")[0].strip()
    if n in KNOWN or not KNOWN:
        return n
    best = max((k for k in KNOWN if n.startswith(k + " ")), key=len, default=None)
    return best or n


# ── the two paths ────────────────────────────────────────────────────

def segments(frame, ef, min_len):
    res = ef.detect_segments(frame, min_len=min_len)
    return res[0] if isinstance(res, tuple) else res


def inside(C, room, m):
    return (m <= C[0] <= room["length"] - m and m <= C[1] <= room["width"] - m
            and m <= C[2] <= room["height"] - m)


def agree(their, ef, R, t, K, dist, segs, W, H, a):
    """How well the model, placed at (R, t), lands on the image lines."""
    if a.clip:
        st = {}
        px, sup = LT.agreement(a._A, a._B, a._lab, R, t, K, dist, segs, W, H, stats=st)
        sup = Sup(sup); sup.ratio = len(sup) / max(1, st.get("expected", 0))
        if not colour_check(R, t, K, a):
            sup = Sup(); sup.ratio = 0.0         # treated as no support at all
        return px, sup
    px, sup = ef.agreement(their, R, t, K, dist, segs, W, H)
    sup = Sup(sup); sup.ratio = 1.0
    return px, sup


def colour_check(R, t, K, a):
    """Does the picture agree with where the model puts its COLOURED objects?
    The wardrobe is saturated brown; a pose that lays the wardrobe over a
    white wall or a cream blind is wrong however well its lines fit
    (measured: a wardrobe fit of 21 edges at 0.45 px on the bed window)."""
    pts = getattr(a, "_brown_pts", None)
    mask = getattr(a, "_brown_mask", None)
    if pts is None or mask is None:
        return True
    H, W = mask.shape
    Xc = pts @ R.T + np.asarray(t, float).ravel()
    z = Xc[:, 2]; front = z > 0.1
    if front.sum() == 0:
        inside_n = 0
    else:
        u = K[0, 0] * Xc[front, 0] / z[front] + K[0, 2]
        v = K[1, 1] * Xc[front, 1] / z[front] + K[1, 2]
        ok = (u >= 0) & (u < W) & (v >= 0) & (v < H)
        inside_n = int(ok.sum())
        if inside_n >= 25:
            frac = float(mask[v[ok].astype(int), u[ok].astype(int)].mean())
            if frac < a.brown_min:
                return False          # model says wardrobe here, picture says no
    if a._brown_img >= 0.25 and inside_n < 10:
        return False                  # picture full of wardrobe, model puts none in view
    return True


class Sup(list):
    """Supported edges; .ratio = supported / edges that SHOULD be visible.
    A wrong pose can still land 9 edges on some lines (a wardrobe's verticals
    on a window frame) - but then half of what it predicts is missing."""
    ratio = 1.0


def dark_quads(gray, min_area_frac):
    """Rectangles that are DARK against a light wall - a window frame, a TV,
    a picture frame. Canny breaks these up (the louvres inside a window give
    the contour a hundred corners); the outline of the dark region does not."""
    H, W = gray.shape[:2]
    out = []
    g = cv2.GaussianBlur(gray, (5, 5), 0)
    otsu, m = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    masks = [m]
    if otsu > 70:
        # a grey headboard right under the black window frame falls on the
        # dark side of Otsu and joins the frame into one blob; only the truly
        # dark pixels give the window alone
        masks.append(cv2.threshold(g, 60, 255, cv2.THRESH_BINARY_INV)[1])
    cnts = []
    for m in masks:
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        cnts += list(cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0])
    for c in cnts:
        a = cv2.contourArea(c)
        if a < min_area_frac * H * W or a > 0.55 * H * W:
            continue
        hull = cv2.convexHull(c)
        peri = cv2.arcLength(hull, True)
        for eps in (0.02, 0.035, 0.05):
            ap = cv2.approxPolyDP(hull, eps * peri, True)
            if len(ap) == 4:
                q = ap.reshape(4, 2).astype(np.float64)
                if q[:, 0].min() > 6 and q[:, 1].min() > 6 and q[:, 0].max() < W - 6 and q[:, 1].max() < H - 6:
                    out.append(D.order_quad(q))
                break
    return out


def bright_quads(gray, min_area_frac):
    """Bright panes inside a dark frame - each half of a window with its
    blinds down is a light rectangle bounded by the dark frame and mullion.
    Canny sees a hundred louvre lines; a bright blob sees one rectangle."""
    H, W = gray.shape[:2]
    out = []
    g = cv2.GaussianBlur(gray, (5, 5), 0)
    _, m = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    # close VERTICALLY: the dark gaps between louvres are horizontal, the
    # mullion and frame are vertical/thick, so only the gaps disappear
    kv = max(9, H // 20)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((kv, 5), np.uint8))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    cnts, _ = cv2.findContours(m, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    for c in cnts:
        a_ = cv2.contourArea(c)
        if a_ < min_area_frac * H * W or a_ > 0.4 * H * W:
            continue
        hull = cv2.convexHull(c)
        if a_ < 0.85 * cv2.contourArea(hull):      # a rectangle fills its hull
            continue
        peri = cv2.arcLength(hull, True)
        for eps in (0.02, 0.035, 0.05):
            ap = cv2.approxPolyDP(hull, eps * peri, True)
            if len(ap) == 4:
                q = ap.reshape(4, 2).astype(np.float64)
                sides = [np.linalg.norm(q[i] - q[(i + 1) % 4]) for i in range(4)]
                # a pane is ~2:1; a single louvre slat is 5:1 and is not a pane
                if (q[:, 0].min() > 6 and q[:, 1].min() > 6 and q[:, 0].max() < W - 6
                        and q[:, 1].max() < H - 6 and max(sides) < 3.5 * min(sides)):
                    out.append(D.order_quad(q))
                break
    return out


def expected_in_view(C, R, cat, K, W, H, margin=0.15, min_in=0.5):
    """Which named rectangles a camera at C looking along R should see now,
    and where in the image: {name: 4x2 corners}. The place is the last fix and
    R the visual gyro's heading, both a little off, so the frame is taken
    15% wider than it is and half of a rectangle inside is enough."""
    out = {}
    t = -R @ np.asarray(C, float)
    x_lo, x_hi, y_lo, y_hi = -margin * W, (1 + margin) * W, -margin * H, (1 + margin) * H
    for it in cat:
        P = np.asarray(it["corners"], float)
        Xc = P @ R.T + t
        if (Xc[:, 2] < 0.15).any():
            continue                    # behind the camera (or right at it)
        uv = (Xc @ K.T)
        uv = uv[:, :2] / uv[:, 2:3]
        x0, y0 = uv.min(0); x1, y1 = uv.max(0)
        area = (x1 - x0) * (y1 - y0)
        if area <= 0 or max(x1 - x0, y1 - y0) < 0.04 * max(W, H):
            continue                    # too small to be found as a rectangle
        ix = max(0.0, min(x1, x_hi) - max(x0, x_lo)); iy = max(0.0, min(y1, y_hi) - max(y0, y_lo))
        if ix * iy / area >= min_in:
            out[it["name"]] = uv
    return out


def search(frame, segs, their, ef, cat, room, K, dist, a):
    """From nothing: named rectangles -> candidate poses -> whole-model vote."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    H, W = frame.shape[:2]
    quads = D.find_quads(gray, min_area_frac=a.min_quad, max_area_frac=0.55,
                         angle_tol_deg=30.0, border_px=6, fast=True)
    quads = D.dedupe(list(quads) + dark_quads(gray, a.min_quad))
    # small and thin quads are louvres, drawer handles, app icons - not landmarks
    bh = getattr(a, "_banner", 0) or 0
    if bh:
        quads = [q for q in quads if q[:, 1].min() > bh + 8]   # cut off by the bar: not whole
    quads = [q for q in quads if min(np.linalg.norm(q[i] - q[(i + 1) % 4]) for i in range(4))
             >= a.min_side * max(H, W)]
    named = []                      # (quad, best-guess object name or None)
    props = []
    for q in quads:
        ok, aspect, orth = D.rectangle_test(q, K)
        if not ok or orth > 0.10:
            named.append((q, None)); continue
        cands, _ = D.match_aspect(aspect, cat, tol=0.12, same=0.08)
        named.append((q, obj_of(cands[0][0]["name"]) if cands else None))
        ex = getattr(a, "_expect_active", None)
        exp = getattr(a, "_expect_set", None)
        for it, _fl in (cands or []):
            if ex and not any(it["name"].startswith(e) for e in ex.split("|")):
                continue        # starting: only the objects we are told may be in front of us
            props.append((q, it))
    # re-finding: the rectangles the last place + the gyro say are in view
    # (and near where they should be) are tried first and win ties - of five
    # identical wardrobe doors / two identical windows, the one in front of us.
    # The others are still tried: if the last place was wrong (19.10 replay:
    # a fix 12 cm from the wall predicted the drawers, the picture was in view)
    # they need the full-strength answer, as before.
    exp = getattr(a, "_expect_set", None)

    def expected(q, it):
        pr = exp.get(it["name"]) if exp else None
        return pr is not None and np.linalg.norm(q.mean(0) - pr.mean(0)) <= 0.35 * max(H, W)
    if exp:
        props.sort(key=lambda p_: not expected(*p_))

    def score(r):
        return (len(r["sup"]) + (3 if r["expected"] else 0), -r["px"])
    best = None
    import globloc as GLM
    up = GLM.up_in_camera(segs, K) if segs is not None and len(segs) >= 8 else None
    if props and segs is not None and len(segs) >= 8:
        for q, it in props:
            pcs = list(pose_candidates(q, it["corners"], K, dist, room, wall_margin=a.wall_margin))
            # a flat rectangle seen face-on has a mirror-image pose (camera
            # above looking down vs below looking up - 2.07 m vs 1.3 m at the
            # bed window). The vertical lines say which way is up: keep only
            # the candidates about as level as the most level one.
            if up is not None and len(pcs) > 1:
                tl = [math.degrees(math.acos(float(np.clip(np.dot(R_[:, 2], up), -1, 1)))) for R_, _t, _c in pcs]
                pcs = [p_ for p_, t_ in zip(pcs, tl) if t_ <= min(tl) + 8.0]
            for R, t, C in pcs:
                try:
                    px, sup = agree(their, ef, R, t, K, dist, segs, W, H, a)
                except Exception:
                    continue
                if px is None or not np.isfinite(px):
                    continue
                r = {"R": R, "t": np.asarray(t).ravel(), "C": C, "px": float(px),
                     "sup": sup, "via": obj_of(it["name"]), "quad": q, "expected": expected(q, it)}
                rmin = getattr(a, "_rect_ratio", None) or a.min_ratio
                if (len(sup) < a.min_edges or px > a.max_px or sup.ratio < rmin) \
                        and len(sup) >= 3 and px <= 12.0:
                    # the four corners of a dark window frame are a few px off,
                    # so the raw pose misses by ~7 px; the ICP pulls it onto the
                    # lines (13.10: the bed window went 10 edges @ 6.8 px -> 1.3 px)
                    pol = polish(dict(r, sup=Sup()), segs, their, ef, room, K, dist, a, W, H)
                    if pol is not None:
                        r.update(pol); sup, px = r["sup"], r["px"]
                if len(sup) < a.min_edges or px > a.max_px or sup.ratio < rmin:
                    continue
                if best is None or score(r) > score(best):
                    best = r
    if best is not None:
        polished = polish(best, segs, their, ef, room, K, dist, a, W, H)
        if polished is not None:
            best.update(polished)
        if abs(pitch_of(best["R"])) > 12.0 and segs is not None:
            lv = level_retry(best, segs, their, ef, K, dist, a, W, H)
            if lv is not None:
                best.update(lv)
    return best, named


def level_retry(best, segs, their, ef, K, dist, a, W, H):
    """The window above the bed seen from ~2.7 m has a second answer: the
    camera low (z ~0.45) and tilted ~22 deg up, instead of ~1.2 m and level.
    The Neo's camera is level, so from the same x, y and heading try level
    cameras at 1.0-1.6 m and keep the best one that explains about as many
    edges (20.10 flights: every window lock came out low and tilted)."""
    x, y = float(best["C"][0]), float(best["C"][1])
    yw = math.radians(yaw_of(best["R"]))
    n0 = len(best["sup"])
    out = None
    for z in (1.0, 1.2, 1.4, 1.6):
        for pd in (0.0, 8.0):
            p_ = math.radians(pd)
            f = np.array([math.cos(p_) * math.cos(yw), math.cos(p_) * math.sin(yw), math.sin(p_)])
            r = np.cross(f, [0, 0, 1.0]); r /= np.linalg.norm(r); dn = np.cross(f, r)
            R0 = np.vstack([r, dn, f]); C0 = np.array([x, y, z])
            try:
                res = refine_prior(ef, a._A, a._B, R0, C0, R0, C0, K, dist, segs, W, H,
                                   pos_sigma=0.3, rot_sigma_deg=15.0)
                if res is None:
                    continue
                R2, t2, _ = res
                t2 = np.asarray(t2).ravel()
                px, sup = agree(their, ef, R2, t2, K, dist, segs, W, H, a)
            except Exception:
                continue
            if px is None or not np.isfinite(px) or abs(pitch_of(R2)) > 12.0:
                continue
            if len(sup) < max(a.min_edges, n0 - 2) or px > a.max_px:
                continue
            c = {"R": R2, "t": t2, "C": -R2.T @ t2, "px": float(px), "sup": sup}
            if out is None or (len(c["sup"]), -c["px"]) > (len(out["sup"]), -out["px"]):
                out = c
    if out is not None:
        slog(f"  level camera instead of {np.round(best['C'], 2).tolist()} pitch {pitch_of(best['R']):.0f}: "
             f"{np.round(out['C'], 2).tolist()} pitch {pitch_of(out['R']):.0f}, {len(out['sup'])} edges {out['px']:.2f} px")
    return out


def polish(seed, segs, their, ef, room, K, dist, a, W, H):
    """Their ICP from a seed; keep it only if the model still agrees."""
    try:
        R2, t2, _ = ef.refine(their, seed["R"], seed["t"], K, dist, segs, W, H,
                              verbose=False)
        t2 = np.asarray(t2).ravel()
        px, sup = agree(their, ef, R2, t2, K, dist, segs, W, H, a)
    except Exception:
        return None
    if px is None or not np.isfinite(px):
        return None
    C2 = -R2.T @ t2
    if not inside(C2, room, a.wall_margin):
        return None
    if len(sup) < len(seed["sup"]) or px > seed["px"] + 0.5:
        return None
    return {"R": R2, "t": t2, "C": C2, "px": float(px), "sup": sup}


def track(hist, segs, their, ef, room, K, dist, a, W, H):
    """Follow the last fix using whatever straight lines are visible.

    Two seeds are tried - where the camera was, and where it would be if it
    kept moving the way it just did - because a hand-held drone swings, and
    the ICP only converges from close by.
    """
    last = hist[-1]
    seeds = [last]
    if len(hist) >= 2 and a.damp > 0:
        v = hist[-1]["C"] - hist[-2]["C"]
        if np.linalg.norm(v) < a.max_jump:
            C = last["C"] + a.damp * v
            seeds.insert(0, {"R": last["R"], "t": -last["R"] @ C, "C": C})
    best = None
    C_pred = seeds[0]["C"]
    for s in seeds:
        try:
            if a.tracker == "prior":
                out = refine_prior(ef, a._A, a._B, s["R"], s["C"], last["R"], C_pred,
                                   K, dist, segs, W, H, pos_sigma=a.pos_sigma,
                                   rot_sigma_deg=a.rot_sigma)
                if out is None:
                    continue
                R2, t2, _n = out
            else:
                R2, t2, _ = ef.refine(their, s["R"], s["t"], K, dist, segs, W, H,
                                      verbose=False)
            t2 = np.asarray(t2).ravel()
            px, sup = agree(their, ef, R2, t2, K, dist, segs, W, H, a)
        except Exception:
            continue
        if px is None or not np.isfinite(px):
            continue
        C2 = -R2.T @ t2
        if not inside(C2, room, a.wall_margin):
            continue
        if np.linalg.norm(C2 - last["C"]) > a.max_jump:
            continue
        if abs((yaw_of(R2) - yaw_of(last["R"]) + 180) % 360 - 180) > a.max_turn:
            continue        # the lines would snap us back to where we WERE looking
        r = {"R": R2, "t": t2, "C": C2, "px": float(px), "sup": sup,
             "via": "lines", "quad": None}
        if best is None or (len(sup), -px) > (len(best["sup"]), -best["px"]):
            best = r
        if len(sup) >= a.min_edges + 2 and px <= a.max_px:
            break                    # the predicted seed was enough - skip the other
    if best is None:
        return None, None
    n = len(best["sup"]); ratio = getattr(best["sup"], "ratio", 1.0)
    need = a._need_ratio
    if n >= a.min_edges and best["px"] <= a.max_px and ratio >= need:
        return best, "TRACK"
    # the visual gyro already fixes the heading: a few lines (a window's two
    # sides and sill) are enough to fix the PLACE, if they agree with it
    if (getattr(a, "_gyro_ok", False) and n >= a.gyro_min_edges and best["px"] <= a.max_px
            and abs((yaw_of(best["R"]) - yaw_of(last["R"]) + 180) % 360 - 180) <= a.gyro_tight):
        return best, "TRACK"
    if n >= a.track_min_edges and best["px"] <= a.track_max_px and ratio >= need:
        return best, "TRACK weak"
    return None, None


def visual_rotation(g0, g1, K, iters=80, tol_px=1.5, seed=0):
    """How much the camera TURNED between two frames, from the image alone
    (a 'visual gyroscope'). Corners are followed with optical flow; for a
    pure rotation every bearing turns by the same R, so R is fitted to the
    flow with RANSAC. Returns (Rd, inliers): bearing_now = Rd @ bearing_before,
    or (None, n) when the frames do not allow it (blur, a blank wall)."""
    p0 = cv2.goodFeaturesToTrack(g0, 300, 0.01, 7)
    if p0 is None or len(p0) < 20:
        return None, 0
    p1, st, _ = cv2.calcOpticalFlowPyrLK(g0, g1, p0, None, winSize=(21, 21), maxLevel=3)
    if p1 is None:
        return None, 0
    ok = st.ravel() == 1
    a = p0[ok].reshape(-1, 2); b = p1[ok].reshape(-1, 2)
    if len(a) < 15:
        return None, len(a)
    Ki = np.linalg.inv(K)
    ba = np.c_[a, np.ones(len(a))] @ Ki.T; ba /= np.linalg.norm(ba, axis=1)[:, None]
    bb = np.c_[b, np.ones(len(b))] @ Ki.T; bb /= np.linalg.norm(bb, axis=1)[:, None]

    def kabsch(x, y):
        U, _, Vt = np.linalg.svd(y.T @ x)
        d = np.sign(np.linalg.det(U @ Vt))
        return U @ np.diag([1, 1, d]) @ Vt

    rng = np.random.default_rng(seed)
    thr = tol_px / K[0, 0]
    best = None
    for _ in range(iters):
        i = rng.choice(len(ba), 3, replace=False)
        R = kabsch(ba[i], bb[i])
        e = np.linalg.norm(ba @ R.T - bb, axis=1)
        inl = e < thr
        if best is None or inl.sum() > best.sum():
            best = inl
    if best.sum() < 12:
        return None, int(best.sum())
    return kabsch(ba[best], bb[best]), int(best.sum())


_HANN = {}


def phase_rotation(g0, g1, K, min_resp=0.04):
    """Visual gyro, whole-image version: the global shift between two frames
    (phase correlation) is the turn - yaw from the horizontal shift, pitch from
    the vertical. Works on a blank-ish wall where corner tracking starves, and
    measured closer to the true turn than corner flow on fast swings
    (85 vs 47 deg on a 90 deg turn). Returns (Rd, response) or (None, resp)."""
    key = g0.shape
    if key not in _HANN:
        _HANN[key] = cv2.createHanningWindow((g0.shape[1], g0.shape[0]), cv2.CV_32F)
    a0, a1 = g0.astype(np.float32), g1.astype(np.float32)
    (dx, dy), resp = cv2.phaseCorrelate(a0, a1, _HANN[key])
    # a JUMP (dropped frames, a whip turn): nothing lines up after the shift.
    # Measured: normal steps leave 0.3-3 grey levels, the jumps 40-60.
    h, w = a0.shape
    shifted = cv2.warpAffine(a0, np.float32([[1, 0, dx], [0, 1, dy]]), (w, h))
    # compare only where the two frames overlap after the shift
    x0, x1 = int(max(0, dx)) + 2, int(min(w, w + dx)) - 2
    y0, y1 = int(max(0, dy)) + 2, int(min(h, h + dy)) - 2
    if x1 - x0 < w * 0.3 or y1 - y0 < h * 0.3:
        return None, -1.0                      # moved more than the picture: a real jump
    resid = float(np.mean(np.abs(shifted[y0:y1, x0:x1] - a1[y0:y1, x0:x1])))
    if resp < min_resp or resid > 14.0:
        return None, -1.0 if resid > 14.0 else resp
    th = math.atan2(dx, K[0, 0]); ph = math.atan2(dy, K[1, 1])
    Ry = np.array([[math.cos(th), 0, math.sin(th)], [0, 1, 0], [-math.sin(th), 0, math.cos(th)]])
    Rx = np.array([[1, 0, 0], [0, math.cos(-ph), -math.sin(-ph)], [0, math.sin(-ph), math.cos(-ph)]])
    return Rx @ Ry, resp


_ORB = None


def orb_rotation(g0, g1, K, tol_px=1.5):
    """For a JUMP (frames dropped mid-turn): match ORB features across it and
    fit a pure rotation. Slower than phase correlation, used only then."""
    global _ORB
    if _ORB is None:
        _ORB = cv2.ORB_create(nfeatures=600, scaleFactor=1.2, nlevels=4, edgeThreshold=11,
                              patchSize=11, fastThreshold=7)
    k0, d0 = _ORB.detectAndCompute(g0, None); k1, d1 = _ORB.detectAndCompute(g1, None)
    if d0 is None or d1 is None or len(k0) < 15 or len(k1) < 15:
        return None
    m = cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(d0, d1, k=2)
    good = [p[0] for p in m if len(p) == 2 and p[0].distance < 0.8 * p[1].distance]
    if len(good) < 12:
        return None
    a = np.float32([k0[g.queryIdx].pt for g in good]); b = np.float32([k1[g.trainIdx].pt for g in good])
    Ki = np.linalg.inv(K)
    ba = np.c_[a, np.ones(len(a))] @ Ki.T; ba /= np.linalg.norm(ba, axis=1)[:, None]
    bb = np.c_[b, np.ones(len(b))] @ Ki.T; bb /= np.linalg.norm(bb, axis=1)[:, None]

    def kabsch(x, y):
        U, _, Vt = np.linalg.svd(y.T @ x); d = np.sign(np.linalg.det(U @ Vt))
        return U @ np.diag([1, 1, d]) @ Vt
    rng = np.random.default_rng(0); thr = tol_px / K[0, 0]; best = None
    for _ in range(150):
        i = rng.choice(len(ba), 2, replace=False)
        R = kabsch(ba[i], bb[i]); inl = np.linalg.norm(ba @ R.T - bb, axis=1) < thr
        if best is None or inl.sum() > best.sum():
            best = inl
    if best.sum() < 10 or best.sum() < 0.3 * len(ba):
        return None
    return kabsch(ba[best], bb[best])


def gyro_step(g0, g1, K):
    """Phase correlation first, corner flow when the shift is unclear.
    None = could not follow (a jump): the heading is no longer known."""
    R, resp = phase_rotation(g0, g1, K, min_resp=0.15)
    gyro_step.jump = False
    if R is not None:
        return R
    if resp == -1.0:
        R = orb_rotation(g0, g1, K)            # across the jump, or None
        gyro_step.jump = R is None             # a jump nobody could follow
        return R
    R, _ = visual_rotation(g0, g1, K, tol_px=1.0)
    return R


def pitch_of(R):
    """Camera pitch in degrees, + = looking up (R: world -> camera, z up)."""
    return math.degrees(math.asin(float(np.clip(R[2, 2], -1.0, 1.0))))


def yaw_of(R):
    f = R[2]
    return math.degrees(math.atan2(f[1], f[0]))


def turn_about_z(R, deg):
    c, s_ = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    Rz = np.array([[c, -s_, 0], [s_, c, 0], [0, 0, 1.0]])
    return R @ Rz.T          # world->camera, camera turned by deg about world up


def place_search(R_hint, segs, their, ef, room, K, dist, a, W, H, top=6):
    """Heading known (visual gyro), place unknown: slide the camera through
    the whole room with that heading (vectorised, globloc.py), pull the best
    few onto the lines, and accept only a clear winner."""
    import globloc as GLM
    gl = a._gl
    tex = GLM.texture_mask(segs) if len(segs) else np.zeros(0, bool)
    S = segs[~tex] if len(segs) else segs
    if len(S) < 6:
        return None
    up = GLM.up_in_camera(S, K)          # pitch/roll from the vertical lines,
    if up is not None:                   # heading from the gyro
        R_hint = GLM.level_R(yaw_of(R_hint), up)
    dtm = GLM.oriented_dt(S, W, H)
    G = gl.grid(step=0.2, z=(0.4, 1.8), z_step=0.35, margin=0.3)
    G = G[[free_space(c, a) for c in G]]
    cands = []
    fan = getattr(a, "_hint_fan", 12)
    for d in sorted({0, -8, 8} | {s_ * k for k in range(16, int(fan) + 1, 16) for s_ in (-1, 1)}):
        R = turn_about_z(R_hint, d)
        sc, ni, nv = gl.score(R, G, K, dtm, W, H)
        for i in np.argsort(-sc)[:top]:
            cands.append((sc[i], R, G[i]))
    cands.sort(key=lambda c: -c[0])
    # several near-identical seeds are one seed: keep distinct places
    seeds = []
    for c in cands:
        if all(np.linalg.norm(c[2] - q[2]) > 0.25 for q in seeds):
            seeds.append(c)
        if len(seeds) >= top:
            break
    allc, best = [], None
    for _s, R0, C0 in seeds:
        if not free_space(C0, a):
            continue
        out = refine_prior(ef, a._A, a._B, R0, C0, R0, C0, K, dist, segs, W, H,
                           pos_sigma=0.3, rot_sigma_deg=8.0)
        if out is None:
            continue
        R2, t2, _ = out; t2 = np.asarray(t2).ravel(); C2 = -R2.T @ t2
        if not free_space(C2, a):
            continue
        if abs((yaw_of(R2) - yaw_of(R_hint) + 180) % 360 - 180) > max(15, getattr(a, "_hint_fan", 0) + 8):
            continue
        px, sup = agree(their, ef, R2, t2, K, dist, segs, W, H, a)
        if px is None or not np.isfinite(px):
            continue
        c = {"R": R2, "t": t2, "C": C2, "px": float(px), "sup": sup, "via": "turn", "quad": None}
        allc.append(c)
        if best is None or (len(sup), -px) > (len(best["sup"]), -best["px"]):
            best = c
    if best is None:
        return None
    second = second_best(best, allc)
    g_ok = getattr(a, "_gyro_ok", False)
    # anywhere in the room is a big search: a handful of edges fits somewhere
    # by chance (6 edges put the camera 1.8 m off on 13.10), so ask for more
    need_n = a.min_edges + 1 if g_ok else a.min_edges + 2
    margin = 3 if g_ok else a.reloc_margin
    if (len(best["sup"]) >= need_n and best["px"] <= a.reloc_px
            and best["sup"].ratio >= a.min_ratio and len(best["sup"]) - second >= margin):
        return best
    return None


def sees_expected(c, a, need=2):
    """At the start, with --expect: the answer must explain at least `need`
    edges of the object the camera is known to face (its glass and mullion
    count). This is what removes the second, identical window."""
    ex = getattr(a, "_expect_active", None)
    if not ex:
        return True
    labs = [str(l) for l, _d in c["sup"]]
    if not any(sum(1 for l in labs if l.startswith(e)) >= need for e in ex.split("|")):
        return False
    # and the straight line that only THIS window has under it (the top of
    # the headboard) must be on a line in the picture
    must = getattr(a, "expect_line", None)
    if must:
        return any(l in must.split("|") for l in labs)
    return True


def second_best(best, allc, yaw_tol=None, dist_tol=0.3):
    """Edge count of the strongest DIFFERENT answer.  A rival that explains
    no more edges AND fits them much worse (px 1.8x and +0.4) is the same
    view seen from a wrong distance, not a look-alike - it does not count.
    Real look-alikes (the next identical door, the other window) fit just as
    tightly, so they still block."""
    out = 0
    nb, pb = len(best["sup"]), best["px"]
    for c in allc:
        far = np.linalg.norm(c["C"] - best["C"]) > dist_tol
        if yaw_tol is not None:
            far = far or abs((yaw_of(c["R"]) - yaw_of(best["R"]) + 180) % 360 - 180) > yaw_tol
        if not far:
            continue
        n = len(c["sup"])
        if n <= nb and c["px"] >= max(1.8 * pb, pb + 0.4):
            continue
        out = max(out, n)
    return out


def global_start(segs, their, ef, room, K, dist, a, W, H, top=16):
    """No idea where we are (start, or after a jump): every heading, every
    place. Pitch and roll come from the vertical lines. The winner must beat
    every DIFFERENT answer clearly - in a room with five identical wardrobe
    doors and two identical windows, a near-tie is a guess, not a position."""
    import globloc as GLM
    gl = a._gl
    tex = GLM.texture_mask(segs) if len(segs) else np.zeros(0, bool)
    S = segs[~tex] if len(segs) else segs
    if len(S) < 10:
        return None
    up = GLM.up_in_camera(S, K)
    yaws = None
    if getattr(a, "_expect_active", None) and getattr(a, "_expect_yaw", None):
        # facing one of the expected objects' walls, +-60 deg
        yaws = sorted({int(round(y0 + d)) % 360 for y0 in a._expect_yaw for d in range(-60, 61, 10)})
    cands = GLM.search_yaw(gl, S, K, W, H, up, top=top * 2, yaws=yaws)
    allc, best = [], None
    seen = []
    for _s, R0, C0, _ni, _nv in cands:
        if not free_space(C0, a):
            continue
        if any(np.linalg.norm(C0 - q[0]) < 0.2 and abs((yaw_of(R0) - q[1] + 180) % 360 - 180) < 10 for q in seen):
            continue
        seen.append((C0, yaw_of(R0)))
        if len(seen) > top:
            break
        R, C = R0, C0
        out = None
        for _ in range(2):
            out = refine_prior(ef, a._A, a._B, R, C, R, C, K, dist, segs, W, H,
                               pos_sigma=0.25, rot_sigma_deg=10.0)
            if out is None:
                break
            R, t_, _ = out; t_ = np.asarray(t_).ravel(); C = -R.T @ t_
        if out is None or not free_space(C, a):
            continue
        t_ = -R @ C
        px, sup = agree(their, ef, R, t_, K, dist, segs, W, H, a)
        if px is None or not np.isfinite(px):
            continue
        c = {"R": R, "t": t_, "C": C, "px": float(px), "sup": sup, "via": "global", "quad": None}
        if not sees_expected(c, a):
            continue
        allc.append(c)
        if best is None or (len(sup), -px) > (len(best["sup"]), -best["px"]):
            best = c
    global_start.last = (best, allc)
    if best is None:
        return None
    second = second_best(best, allc, yaw_tol=15)
    if (len(best["sup"]) >= a.min_edges + 3 and best["px"] <= 2.0 and best["sup"].ratio >= a.min_ratio):
        gap = len(best["sup"]) - second
        if gap >= a.reloc_margin:
            return best
        if gap >= 1:
            # a narrow win: only a hint. The caller believes it when a second
            # look, on a later frame, lands on the same answer.
            return dict(best, tentative=True)
    return None


class SearchWorker:
    """Runs one heavy search at a time in the background, so the picture and
    the map keep moving while it thinks (a whole-room search is ~1-2 s)."""

    thread_mode = True

    def __init__(self, ctx=None):
        self.th, self.res, self.done, self.kind = None, None, False, None
        self.ctx = ctx          # (their, ef, cat, room, K, dist)

    def busy(self):
        return self.th is not None and self.th.is_alive()

    def submit(self, kind, fn, sync=False):
        self.kind, self.res, self.done = kind, None, False

        def run():
            try:
                self.res = fn()
            except Exception as e:          # a failed search is just no answer
                print(f"  ({kind} search failed: {e})")
                slog(f"{kind} search FAILED: {e}")
                self.res = None
            self.done = True
        if sync:
            run()
        else:
            self.th = threading.Thread(target=run, daemon=True)
            self.th.start()

    def job(self, kind, name, args, a, sync=False):
        slog(f"frame {globals().get('_frame_no', 0)}: start {kind} search (thread)")
        aj = copy.copy(a)
        their, ef, cat, room, dist = self.ctx
        ctx = (their, ef, cat, room, aj._K, dist, aj)
        self.submit(kind, lambda: JOBS[name](ctx, *args), sync)

    def close(self, wait=10):
        if self.busy():
            self.th.join(timeout=wait)

    def take(self):
        if self.done:
            self.done = False
            r, self.res = self.res, None
            return self.kind, r
        return None


# ── the heavy searches, as plain functions (a thread OR a process runs them) ──

DYN = ("_brown_mask", "_brown_img", "_gyro_ok", "_hint_fan", "_need_ratio", "_K", "_banner", "_expect_active")


def job_global(ctx, anc0, segs, frame, W, H):
    their, ef, cat, room, K, dist, aj = ctx
    # after a jump: same place, any heading (strict) first
    near = None
    if anc0 is not None:
        near = relocalize(anc0, segs, their, ef, room, K, dist, aj, W, H, R_hint=None)
        # a weak answer near the old place is not trusted on its own: the two
        # windows are the same size, and "near where we were" may itself be wrong
        if near is not None and len(near["sup"]) >= aj.min_edges + 3:
            return near
    # a complete named rectangle (a drawer, the picture) is the quickest
    # certain start; otherwise the whole-room line search
    # (only a STRONG rectangle answer: with the window panes added, a pane
    # matches many places and 8 weak edges put us all over the room live)
    r_, _named = search(frame, segs, their, ef, cat, room, K, dist, aj)
    if r_ is not None and len(r_["sup"]) >= aj.min_edges + 3 and r_["px"] <= 2.5:
        return r_
    g_ = global_start(segs, their, ef, room, K, dist, aj, W, H)
    if near is not None and (g_ is None or len(near["sup"]) >= len(g_["sup"])):
        return near
    return g_


def job_lost(ctx, anc, hint, segs, W, H):
    their, ef, cat, room, K, dist, aj = ctx
    r_ = relocalize(anc, segs, their, ef, room, K, dist, aj, W, H, R_hint=hint)
    if r_ is None and hint is not None:
        r_ = place_search(hint, segs, their, ef, room, K, dist, aj, W, H)
    return r_


def job_challenge(ctx, f_, segs, W, H):
    # nearby headings, and - when the fit is thin - the same heading from
    # anywhere in the room (a wrong distance or the next door over keeps a
    # few edges and never lets go)
    their, ef, cat, room, K, dist, aj = ctx
    r_ = relocalize(f_, segs, their, ef, room, K, dist, aj, W, H, R_hint=f_["R"])
    if len(f_.get("sup", [])) < aj.challenge_edges:
        r2 = place_search(f_["R"], segs, their, ef, room, K, dist, aj, W, H)
        if r2 is not None and (r_ is None or len(r2["sup"]) > len(r_["sup"])):
            r_ = r2
    return r_


JOBS = {"global": job_global, "lost": job_lost, "challenge": job_challenge}
_PCTX = None


_PERR = None
_SLOG = [None]


def slog(msg):
    """The search log: what the background search did, one line each, next to
    the recording (results/live/neo_<time>.csv.search.txt)."""
    f = _SLOG[0]
    if f is not None:
        try:
            f.write(time.strftime("%H:%M:%S ") + msg + "\n"); f.flush()
        except Exception:
            pass


def _proc_ping():
    import os as _os
    return {"pid": _os.getpid(), "ready": _PCTX is not None, "error": _PERR}


def _proc_init(static):
    global _PCTX, _PERR
    try:
        _proc_init_inner(static)
    except Exception:
        import traceback
        _PERR = traceback.format_exc()


def _proc_init_inner(static):
    global _PCTX
    try:                        # Ctrl+C is for the main program; it closes us
        import signal
        signal.signal(signal.SIGINT, signal.SIG_IGN)
    except Exception:
        pass
    their, cat, room, dist, a, known, solver = static
    _rm, ef = load_their(solver)
    KNOWN.update(known)
    _PCTX = (their, ef, cat, room, dist, a)


def _proc_run(name, dyn, args):
    if _PCTX is None:
        raise RuntimeError(f"search process not set up: {_PERR}")
    their, ef, cat, room, dist, a = _PCTX
    aj = copy.copy(a)
    aj.__dict__.update(dyn)
    try:
        return JOBS[name]((their, ef, cat, room, aj._K, dist, aj), *args)
    except Exception:
        import traceback
        raise RuntimeError(traceback.format_exc())


class ProcWorker:
    """The same searches in a separate PROCESS. Live, a thread got almost no
    CPU: the phone decoder, the recorder, the gyro and the picture all share
    Python's one lock, so a 4 s search took minutes and nothing was ever found
    (13.10, 20:23 - 343 frames, all LOST). A process has its own lock and core."""

    thread_mode = property(lambda self: self.thread is not None)

    def __init__(self, static, timeout=45.0, probe_secs=30.0):
        self.static, self.timeout = static, timeout
        self.ar, self.kind, self.t0 = None, None, 0.0
        self.restarts, self.thread = 0, None
        self._start()
        # Prove the process answers BEFORE relying on it. On 13.10 it never
        # answered on Windows and nothing said so - every run was LOST.
        t0 = time.time()
        try:
            info = self.pool.apply_async(_proc_ping).get(timeout=probe_secs)
        except Exception as e:
            self.pool.terminate()
            raise RuntimeError(f"no answer from the search process in {probe_secs:.0f} s ({type(e).__name__})")
        if info.get("error") or not info.get("ready"):
            self.pool.terminate()
            raise RuntimeError(f"search process failed to set up:\n{info.get('error')}")
        slog(f"search process {info['pid']} ready in {time.time() - t0:.1f} s")

    def _to_thread(self):
        """The process keeps failing (Windows, antivirus...): fall back to a
        thread - slower live, but it works."""
        their, cat, room, dist, a, known, solver = self.static
        _rm, ef = load_their(solver)
        self.thread = SearchWorker((their, ef, cat, room, dist))
        print("  (search process keeps failing - searching in a thread instead)")

    def _start(self):
        import multiprocessing as mp
        # one maths thread in the search process, so it never starves the
        # picture loop of cores (the child reads these when it starts)
        old = {k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")}
        for k in old:
            os.environ[k] = "1"
        try:
            self.pool = mp.get_context("spawn").Pool(1, initializer=_proc_init, initargs=(self.static,))
        finally:
            for k, v in old.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v

    def busy(self):
        if self.thread is not None:
            return self.thread.busy()
        # busy until the answer is TAKEN, so a result can never be overwritten
        if self.ar is None:
            return False
        if not self.ar.ready() and time.time() - self.t0 > self.timeout:
            # a search process that died never answers - start a new one
            print(f"  ({self.kind} search: no answer in {self.timeout:.0f} s, restarting the search process)")
            slog(f"{self.kind} search: no answer in {self.timeout:.0f} s - restarting the process")
            try:
                self.pool.terminate()
            except Exception:
                pass
            self.ar = None
            self.restarts += 1
            if self.restarts >= 2:
                self._to_thread()
            else:
                self._start()
            return False
        return True

    def job(self, kind, name, args, a, sync=False):
        if self.thread is not None:
            return self.thread.job(kind, name, args, a, sync)
        self.kind, self.t0 = kind, time.time()
        slog(f"frame {globals().get('_frame_no', 0)}: start {kind} search (process)")
        dyn = {k: getattr(a, k, None) for k in DYN}
        self.ar = self.pool.apply_async(_proc_run, (name, dyn, args))
        if sync:
            self.ar.wait()

    def take(self):
        if self.thread is not None:
            return self.thread.take()
        if self.ar is not None and self.ar.ready():
            ar, self.ar = self.ar, None
            try:
                return self.kind, ar.get()
            except Exception as e:
                print(f"  ({self.kind} search failed: {e})")
                slog(f"{self.kind} search FAILED: {e}")
                return self.kind, None
        return None

    def close(self, wait=10):
        if self.thread is not None:
            self.thread.close(wait)
        elif self.ar is not None:
            self.ar.wait(wait)
        try:
            self.pool.terminate()
        except Exception:
            pass


def free_space(C, a, wall=0.25, furn=0.2):
    """Not inside or against furniture, not in a wall: where a drone can be."""
    L, Wr, Hr = a._room_dims
    if not (wall < C[0] < L - wall and wall < C[1] < Wr - wall and 0.12 < C[2] < Hr - 0.25):
        return False
    for lo, hi in a._boxes:
        if np.all(C > lo - furn) and np.all(C < hi + furn):
            return False
    return True


def relocalize(anchor, segs, their, ef, room, K, dist, a, W, H, R_hint=None):
    """Lost, but we know roughly WHERE we were: a hovering drone mostly turns
    in place. Try the last position looking every 30 degrees around, pull
    each onto the lines, keep the one the image clearly supports."""
    C = anchor["C"]
    best = None
    allc = []
    seeds = []
    if R_hint is not None:
        import globloc as GLM
        up = GLM.up_in_camera(segs, K) if len(segs) else None
        if up is not None:
            R_hint = GLM.level_R(yaw_of(R_hint), up)
    if R_hint is not None:       # the visual gyro says roughly which way we face
        # the gyro drifts on fast turns (measured: up to ~60 deg after a quick
        # swing), so look around its heading, nearest first
        fan = getattr(a, "_hint_fan", 25)
        seeds = [turn_about_z(R_hint, d) for d in sorted({0} | {s_ * k for k in range(12, int(fan) + 13, 13) for s_ in (-1, 1)}, key=abs)]
    else:
        for yaw in range(0, 360, 30):
            for pitch in (0.0, -15.0):
                y, p_ = math.radians(yaw), math.radians(pitch)
                f = np.array([math.cos(p_) * math.cos(y), math.cos(p_) * math.sin(y), math.sin(p_)])
                r = np.cross(f, [0, 0, 1.0]); r /= np.linalg.norm(r); dn = np.cross(f, r)
                seeds.append(np.vstack([r, dn, f]))
    for R0 in seeds:
        if True:
            out = refine_prior(ef, a._A, a._B, R0, C, R0, C, K, dist, segs, W, H,
                               pos_sigma=0.25, rot_sigma_deg=25.0)
            if out is None:
                continue
            R2, t2, _ = out
            t2 = np.asarray(t2).ravel(); C2 = -R2.T @ t2
            if not inside(C2, room, a.wall_margin) or np.linalg.norm(C2 - C) > 0.6:
                continue
            px, sup = agree(their, ef, R2, t2, K, dist, segs, W, H, a)
            if px is None or not np.isfinite(px):
                continue
            if R_hint is not None and abs((yaw_of(R2) - yaw_of(R_hint) + 180) % 360 - 180) > max(a.hint_tol, getattr(a, "_hint_fan", 0) + 10):
                continue
            cand = {"R": R2, "t": t2, "C": C2, "px": float(px), "sup": sup, "via": "turn", "quad": None}
            allc.append(cand)
            if best is None or (len(sup), -px) > (len(best["sup"]), -best["px"]):
                best = cand
    strict = R_hint is None
    need_n = a.min_edges + (1 if strict else 2)      # strict = the clear-winner margin below
    if not strict and getattr(a, "_gyro_ok", False):
        need_n = a.gyro_min_edges + 1
    need_r = max(a._need_ratio, a.min_ratio)
    need_px = min(a.reloc_px, 2.0) if strict else a.reloc_px
    if best is not None and strict:
        # looking all around: the winner must clearly beat every DIFFERENT
        # answer (another heading or place), or it is a guess between look-alikes
        second = second_best(best, allc, yaw_tol=15)
        if len(best["sup"]) - second < a.reloc_margin:
            return None
    if (best is not None and len(best["sup"]) >= need_n and best["px"] <= need_px
            and best["sup"].ratio >= need_r):
        return best
    return None


# ── drawing ──────────────────────────────────────────────────────────

class Colours:
    def __init__(self, their):
        self.c = {}
        for o in their.objects:
            n = o.get("name")
            if n not in self.c:
                self.c[n] = PALETTE[len(self.c) % len(PALETTE)]

    def __call__(self, name, dim=False):
        c = self.c.get(name, GREY)
        return tuple(int(v * 0.35) for v in c) if dim else c


def draw_model(img, A, B, lab, R, t, K, dist, col, seen_edges):
    """Each edge cut to the part the camera sees, then drawn as a short
    polyline so lens distortion bends it the way the real edge is bent."""
    H, W = img.shape[:2]
    rv = cv2.Rodrigues(R)[0]; tv = np.asarray(t, float).reshape(3, 1)
    A2, B2, idx = LT.clip_edges(A, B, R, t, K, W, H, margin=0.02)
    for a_, b_, i in zip(A2, B2, idx):
        pts = np.linspace(a_, b_, 12)
        p = cv2.projectPoints(pts, rv, tv, K, dist)[0].reshape(-1, 2)
        if not np.isfinite(p).all():
            continue
        l = lab[i]; on = l in seen_edges
        cv2.polylines(img, [np.int32(np.round(p))], False,
                      col(obj_of(l), dim=not on), 3 if on else 1, cv2.LINE_AA)


def panel(their, rm, col, track_pts, fix, mode, K, W, seen_objs, size=440):
    """The black map, with a legend under it."""
    L, Wr, _ = their.room
    m = 26
    s = (size - 2 * m) / max(L, Wr)
    mh = int(Wr * s) + 2 * m + 24
    names = list(col.c)
    lh = 22 * len(names) + 40
    img = np.full((mh + lh, size, 3), 18, np.uint8)
    P = lambda p: (m + int(p[0] * s), m + 24 + int(p[1] * s))
    cv2.putText(img, "TOP VIEW   x right, y down", (10, 18),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (210, 210, 210), 1, cv2.LINE_AA)
    cv2.rectangle(img, P((0, 0)), P((L, Wr)), (110, 110, 110), 1)
    g = 0.5
    while g < max(L, Wr):
        if g < L: cv2.line(img, P((g, 0)), P((g, Wr)), (38, 38, 38), 1)
        if g < Wr: cv2.line(img, P((0, g)), P((L, g)), (38, 38, 38), 1)
        g += 0.5
    for o in their.objects:
        n = o.get("name")
        try:
            if rm.missing_fields(their, o):
                continue
            C = np.asarray(rm.box_corners(o) if o.get("kind") == "box"
                           else rm.rect_corners(o, their.room), float)
        except Exception:
            continue
        lo, hi = C[:, :2].min(0), C[:, :2].max(0)
        seen = n in seen_objs
        c = col(n, dim=not seen)
        a_, b_ = P(lo), P(hi)
        if o.get("kind") == "box":
            if seen:
                ov = img.copy()
                cv2.rectangle(ov, a_, b_, col(n), -1)
                cv2.addWeighted(ov, 0.25, img, 0.75, 0, img)
            cv2.rectangle(img, a_, b_, c, 3 if seen else 1)
        else:
            cv2.line(img, a_, b_, c, 7 if seen else 3, cv2.LINE_AA)
    for (p0, m0), (p1, _m1) in zip(track_pts[:-1], track_pts[1:]):
        if p0 is None or p1 is None:
            continue
        cv2.line(img, P(p0), P(p1), MODE_COL.get(m0, GREY), 1, cv2.LINE_AA)
    if fix is not None:
        C = fix["C"]
        f = np.asarray(fix["R"])[2][:2]
        nf = np.linalg.norm(f)
        if nf > 1e-6:
            f = f / nf
            half = math.atan(W / 2.0 / K[0, 0])
            for sgn in (-1, 1):
                ang = math.atan2(f[1], f[0]) + sgn * half
                q = C[:2] + 0.9 * np.array([math.cos(ang), math.sin(ang)])
                cv2.line(img, P(C), P(q), (200, 200, 200), 1, cv2.LINE_AA)
            cv2.arrowedLine(img, P(C), P(C[:2] + 0.35 * f), (255, 255, 255), 2,
                            cv2.LINE_AA, tipLength=0.35)
        cv2.circle(img, P(C), 7, MODE_COL.get(mode, GREY), -1, cv2.LINE_AA)
    y = mh + 10
    cv2.putText(img, "objects  (bright = edges seen now)", (10, y + 6),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (210, 210, 210), 1, cv2.LINE_AA)
    for n in names:
        y += 22
        seen = n in seen_objs
        cv2.rectangle(img, (12, y - 10), (30, y + 4), col(n), -1 if seen else 1)
        txt = f"{n}" + (f"   {seen_objs[n]} edges" if seen else "")
        cv2.putText(img, txt, (40, y + 2), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    col(n) if seen else (110, 110, 110), 1, cv2.LINE_AA)
    return img


def hud(img, rows):
    """Text on a dark translucent box - readable on a white wall."""
    if not rows:
        return
    f, sc = cv2.FONT_HERSHEY_SIMPLEX, 0.58
    w = max(cv2.getTextSize(t, f, sc, 1)[0][0] for t, _ in rows) + 24
    h = 14 + 25 * len(rows)
    box = img[0:h, 0:w]
    img[0:h, 0:w] = (box * 0.35).astype(img.dtype)
    y = 28
    for t, c in rows:
        cv2.putText(img, t, (12, y), f, sc, c, 1, cv2.LINE_AA)
        y += 25


# ── main loop ────────────────────────────────────────────────────────

def build_parser():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_argument_group("inputs - which video, which room, which camera")
    g.add_argument("--source", required=True, help="video file, camera index, or stream URL")
    g.add_argument("--model", required=True, help="room model, partner format (room.json)")
    g.add_argument("--detector-model", required=True, help="same room, detector format")
    g.add_argument("--calib", required=True, help="camera .npz: K, dist, width, height [, crop]")
    g.add_argument("--solver", required=True, help="folder with the partner's solver code")
    g.add_argument("--title", default="")
    g = ap.add_argument_group("when to believe an answer")
    g.add_argument("--min-edges", type=int, default=6,
                   help="SEARCH, and a full-strength TRACK: model edges that must land on lines")
    g.add_argument("--max-px", type=float, default=4.0, help="...within this median distance")
    g.add_argument("--track-min-edges", type=int, default=4,
                   help="a TRACK may continue on this few edges (4 is the solver's minimum)")
    g.add_argument("--track-max-px", type=float, default=5.0)
    g.add_argument("--max-weak", type=int, default=45,
                   help="processed frames in a row allowed on a weak track before a fresh SEARCH is demanded")
    g.add_argument("--edge-skip", nargs="*", default=[],
                   help="objects whose edges are NOT used to fit or score a pose "
                        "(e.g. a soft bed base whose drawn edges are not real lines)")
    g.add_argument("--min-ratio", type=float, default=0.5,
                   help="SEARCH: of the model edges that should be visible, at least this fraction must be found")
    g.add_argument("--keep-ratio", type=float, default=0.7,
                   help="TRACK: the found fraction may not drop below this x its recent median. "
                        "Measured on a turn from the wardrobe to the window: right pose 0.77-0.93, "
                        "the wardrobe wrongly stuck on the window frame 0.50")
    g.add_argument("--ratio-floor", type=float, default=0.35)
    g.add_argument("--min-quad", type=float, default=0.012,
                   help="smallest rectangle the search looks at, as a fraction of the picture area")
    g.add_argument("--min-side", type=float, default=0.05,
                   help="shortest rectangle side, as a fraction of the picture width")
    g.add_argument("--start-pose", type=float, nargs=4, metavar=("X", "Y", "Z", "YAW"),
                   help="where the camera starts (metres, degrees), e.g. the take-off spot. "
                        "Tracking starts from here and is checked against the lines; if they "
                        "disagree it falls back to SEARCH")
    g.add_argument("--wall-margin", type=float, default=0.05, help="metres inside every wall")
    g = ap.add_argument_group("tracking")
    g.add_argument("--no-track", dest="track", action="store_false", help="SEARCH every frame")
    g.add_argument("--no-clip", dest="clip", action="store_false",
                   help="score edges the old way (endpoints projected even far outside the view)")
    g.add_argument("--tracker", choices=["prior", "icp"], default="prior",
                   help="prior: lines + 'the camera moved only a little' (default); "
                        "icp: lines only, the partner's refine")
    g.add_argument("--pos-sigma", type=float, default=0.04,
                   help="metres the camera is expected to move between processed frames")
    g.add_argument("--rot-sigma", type=float, default=8.0,
                   help="degrees it is expected to turn between processed frames")
    g.add_argument("--coast", type=int, default=45,
                   help="frames to keep trying from the last pose after losing it (blur, a quick turn)")
    g.add_argument("--no-reloc", dest="reloc", action="store_false",
                   help="when lost, do NOT try 'same place, turned' before a full SEARCH")
    g.add_argument("--reloc-frames", type=int, default=450,
                   help="how long (frames) the last good position is trusted for that")
    g.add_argument("--reloc-px", type=float, default=2.5)
    g.add_argument("--no-gyro", dest="gyro", action="store_false",
                   help="do not use the image-motion 'visual gyro' for heading")
    g.add_argument("--wide-after", type=int, default=100000,
                   help="video frames without lines after which the re-find stops trusting the gyro "
                        "heading and looks all around (with a stricter test)")
    g.add_argument("--reloc-margin", type=int, default=4,
                   help="looking all around: edges by which the winner must beat any different answer")
    g.add_argument("--hint-tol", type=float, default=35.0,
                   help="re-finding may differ from the gyro heading by at most this (deg)")
    g.add_argument("--no-colour", dest="colour", action="store_false",
                   help="do not check the wardrobe's colour against the picture")
    g.add_argument("--brown-sat", type=int, default=140, help="HSV saturation of 'wardrobe brown'")
    g.add_argument("--brown-min", type=float, default=0.4,
                   help="fraction of the projected wardrobe that must be brown in the picture")
    g.add_argument("--no-room-edges", dest="room_edges", action="store_false",
                   help="do not use the floor lines and wall corners in the fit")
    g.add_argument("--search-process", type=int, default=1,
                   help="1: heavy searches in a separate process (needed live), 0: a thread")
    g.add_argument("--challenge-edges", type=int, default=14,
                   help="while following fewer edges than this, the periodic check "
                        "also searches the whole room at the current heading")
    g.add_argument("--gyro-min-edges", type=int, default=4,
                   help="edges enough to fix the place when the gyro already fixes the heading")
    g.add_argument("--gyro-tight", type=float, default=8.0,
                   help="...and the line fit agrees with the gyro heading within this (deg)")
    g.add_argument("--gyro-fail-max", type=int, default=3,
                   help="gyro steps that may fail before its heading is not trusted at all")
    g.add_argument("--no-global", dest="global_search", action="store_false",
                   help="do not search the whole room when there is no idea where we are")
    g.add_argument("--global-every", type=int, default=8,
                   help="run the whole-room search every N processed frames while it is needed (~2 s each)")
    g.add_argument("--sync-search", action="store_true",
                   help="run the heavy searches in line (repeatable results; the picture pauses)")
    g.add_argument("--no-rect-search", dest="rect_search", action="store_false",
                   help="skip the old named-rectangle search (the line searches cover it)")
    g.add_argument("--max-turn", type=float, default=20.0,
                   help="degrees a line fit may differ from the heading the visual gyro predicts")
    g.add_argument("--max-jump", type=float, default=0.30, help="metres between processed frames")
    g.add_argument("--damp", type=float, default=0.7, help="how much of the last motion to predict ahead")
    g.add_argument("--confirm", type=int, default=2, help="SEARCH answers that must agree before tracking")
    g.add_argument("--confirm-dist", type=float, default=0.10)
    g.add_argument("--recheck", type=int, default=15, help="run a fresh SEARCH every N tracked frames")
    g.add_argument("--switch-margin", type=int, default=2,
                   help="a re-check overrules the track only with this many more supporting edges")
    g = ap.add_argument_group("speed and display")
    g.add_argument("--scale", type=float, default=0.5)
    g.add_argument("--every", type=int, default=1)
    g.add_argument("--debug-jobs", action="store_true", help="print every background search answer")
    g.add_argument("--expect-line", default=None,
                   help="with --expect: model edge(s) that must also be seen, e.g. 'headboard[5]|headboard[7]'")
    g.add_argument("--expect", default=None,
                   help="the object the camera faces at the START (e.g. 'window above bed'): "
                        "until the first fix, only answers that see it count")
    g.add_argument("--no-predict-view", dest="predict_view", action="store_false",
                   help="when lost, do NOT limit the rectangle search to what the gyro says is in view")
    g.add_argument("--pace", type=float, default=0.0,
                   help="replay: wait this long per frame (0.08 with --every 6 is about live speed)")
    g.add_argument("--start", type=int, default=0)
    g.add_argument("--max-frames", type=int, default=0)
    g.add_argument("--min-len", type=float, default=20.0, help="shortest line segment, px")
    g.add_argument("--truth", type=float, nargs=3, default=None, help="laser position X Y Z")
    g.add_argument("--log", default=None)
    g.add_argument("--no-show", action="store_true")
    g.add_argument("--show-quads", action="store_true",
                   help="draw every rectangle candidate the search looked at (debug)")
    g.add_argument("--snap", type=int, nargs="*", default=[],
                   help="save the full screen (video + map) as PNG at these frame numbers")
    g.add_argument("--snap-dir", default="results/snaps")
    g.add_argument("--video-fps", type=float, default=10.0,
                   help="frames per second written into --video-out")
    g.add_argument("--video-out", default=None,
                   help="write the annotated screen (video + model + map + status) to this "
                        ".mp4. Works live and on a replay; on a LIVE flight it costs encoding "
                        "time inside the loop, so prefer replaying the recording afterwards")
    g.add_argument("--display-width", type=int, default=1500)
    return ap


def main(argv=None):
    a = build_parser().parse_args(argv)
    rm, ef = load_their(a.solver)
    full = rm.RoomModel.load(a.model)          # everything: drawn on video and map
    their = rm.RoomModel.load(a.model)         # what the pose is fitted to
    if a.edge_skip:
        keep = [o for o in their.objects if o["name"] not in a.edge_skip]
        their.data = dict(their.data, objects=keep); their.objects = keep
    A, B, lab = ef.model_edges(full)
    bp = []
    for o in full.objects:
        if o.get("appearance") == "brown" and full.kind(o) == "box":
            c = np.array(full.corners(o)); lo, hi = c.min(0), c.max(0)
            g = np.linspace(0.04, 0.96, 12)
            for ax in range(3):
                for side in (lo[ax], hi[ax]):
                    o1, o2 = [k for k in range(3) if k != ax]
                    U, V = np.meshgrid(lo[o1] + g * (hi[o1] - lo[o1]), lo[o2] + g * (hi[o2] - lo[o2]))
                    P = np.zeros((U.size, 3)); P[:, ax] = side; P[:, o1] = U.ravel(); P[:, o2] = V.ravel()
                    bp.append(P)
    a._brown_pts = np.concatenate(bp) if bp else None
    import globloc as GLM
    a._room_dims = tuple(float(v) for v in full.room)
    a._boxes = []
    for o in full.objects:
        if full.kind(o) == "box" and not rm.missing_fields(full, o):
            c = np.array(full.corners(o)); a._boxes.append((c.min(0), c.max(0)))
    a._brown_mask, a._brown_img = None, 0.0
    a._A, a._B, a._lab = ef.model_edges(their)
    if a.room_edges:
        # the room itself: floor-wall lines and the four vertical corners (up to
        # 2.2 m - the ceiling height is not measured). Fit-only, not drawn.
        Lr, Wr, Hr = (float(v) for v in full.room)
        P = [(0, 0), (Lr, 0), (Lr, Wr), (0, Wr)]
        ra, rb = [], []
        for i in range(4):
            (x0, y0), (x1, y1) = P[i], P[(i + 1) % 4]
            ra.append([x0, y0, 0.0]); rb.append([x1, y1, 0.0])
            ra.append([x0, y0, 0.0]); rb.append([x0, y0, min(2.2, Hr - 0.2)])
        a._A = np.vstack([a._A, ra]); a._B = np.vstack([a._B, rb])
        a._lab = list(a._lab) + [f"room[{i}]" for i in range(len(ra))]
    a._gl = GLM.GlobalLocalizer(a._A, a._B, a._room_dims)
    cal = np.load(a.calib, allow_pickle=True)
    K0 = np.array(cal["K"], float).reshape(3, 3)
    dist = np.array(cal["dist"], float).ravel()
    cw, ch = int(cal["width"]), int(cal["height"])
    crop = tuple(int(v) for v in np.array(cal["crop"]).ravel()) if "crop" in cal else None
    dm = json.load(open(a.detector_model))
    cat = D.catalogue(dm); room = dm["room"]
    col = Colours(full)
    KNOWN.update(o.get("name") for o in full.objects)

    cap = cv2.VideoCapture(int(a.source) if str(a.source).isdigit() else a.source)
    if not cap.isOpened():
        sys.exit(f"cannot open {a.source}")
    if a.start:
        cap.set(cv2.CAP_PROP_POS_FRAMES, a.start)
    print(f"{a.title or os.path.basename(str(a.source))}")
    print(f"  model {os.path.basename(a.model)}: {len(full.objects)} objects, {len(A)} edges"
          + (f"; fitted without {', '.join(a.edge_skip)} ({len(a._A)} edges)" if a.edge_skip else ""))
    print(f"  camera {os.path.basename(a.calib)}: {cw}x{ch}, fx {K0[0,0]:.0f}"
          + (f", crop {crop}" if crop else ""))

    logw = None
    if a.log:
        os.makedirs(os.path.dirname(os.path.abspath(a.log)), exist_ok=True)
        lf = open(a.log, "w", newline=""); logw = csv.writer(lf)
        logw.writerow(["frame", "mode", "x", "y", "z", "yaw", "pitch", "roll",
                       "px", "edges", "via", "seen", "ms"])

    hist, pending, weak_run, since_check, challenger = [], [], 0, 0, None
    sights = []                     # weak rectangle sightings while lost (label + gyro check)
    coast = 0
    anchor, anchor_n = None, 0
    tent = None             # a narrow global win waiting for a second look
    ratios = []
    a._need_ratio = a.ratio_floor
    prev_small, dr_R = None, None
    acc_R, acc_ok = np.eye(3), False
    since_alt = 0
    a._expect_yaw, a._expect_active = None, None
    a._expect_set = a._expect_shown = None
    if a.expect:
        # one object, or several separated by | ("window above bed|picture|tv"):
        # until the first fix only answers that see one of them count
        a._expect_yaw = []
        for name in a.expect.split("|"):
            ob = [o for o in full.objects if o.get("name") == name]
            if not ob:
                raise SystemExit(f"--expect: no object called {name!r} in the model")
            wall = ob[0].get("on")
            if wall is None and ob[0].get("corners_m"):
                P = np.asarray(ob[0]["corners_m"], float); L_, W_ = a._room_dims[:2]
                for w_, v_ in (("x0", abs(P[:, 0]).max()), ("xL", abs(P[:, 0] - L_).max()),
                               ("y0", abs(P[:, 1]).max()), ("yW", abs(P[:, 1] - W_).max())):
                    if v_ < 0.12:
                        wall = w_
            y_ = {"x0": 180.0, "xL": 0.0, "y0": -90.0, "yW": 90.0}.get(wall)
            if y_ is None:
                a._expect_yaw = None      # not on a wall: no heading limit at all
                break
            a._expect_yaw.append(y_)
        print(f"  start: expecting to face: {a.expect.replace('|', ' or ')}"
              + (f" (heading {', '.join(f'{v:.0f}' for v in a._expect_yaw)} +-60 deg)" if a._expect_yaw else ""))
    if HOOKS.get("args") is not None:
        HOOKS["args"]["a"] = a          # the flight code checks targets with free_space(a)
    worker, job_R = None, np.eye(3)
    if a.log:
        try:
            _SLOG[0] = open(a.log + ".search.txt", "w", encoding="utf-8")
        except Exception:
            pass
    if a.search_process and not a.sync_search:
        try:
            import pickle
            a._K = None
            static = (their, cat, room, dist, a, sorted(k for k in KNOWN if k), a.solver)
            pickle.dumps(static)
            print("  starting the search process (up to 30 s)...", flush=True)
            worker = ProcWorker(static)
            print("  searches run in their own process - it answered")
        except Exception as e:
            print(f"  ** search process unavailable: {e}\n  ** searching in a thread instead")
            slog(f"search process unavailable: {e}")
    if worker is None:
        worker = SearchWorker((their, ef, cat, room, dist))
        slog("searching in a thread")
    last_segs, lost_n = None, 0
    gyro_fails = 0           # steps the gyro could not follow since the last fix
    if a.start_pose:
        x, y, z, yaw = a.start_pose
        f = np.array([math.cos(math.radians(yaw)), math.sin(math.radians(yaw)), 0.0])
        r = np.cross(f, [0, 0, 1.0]); dn = np.cross(f, r)
        R0 = np.vstack([r, dn, f]); C0 = np.array([x, y, z], float)
        hist = [{"R": R0, "t": -R0 @ C0, "C": C0, "px": 0.0, "sup": [], "via": "start"}]
        print(f"  starting from the given pose {C0} yaw {yaw}")
    trail, n, counts, errs, times = [], 0, {}, [], []
    WIN = "localize  -  q quit   space pause   s save"
    paused, vis = False, None
    # Ctrl+C or closing the window ends the run the same way as q, so the
    # log, the recording and the search process are all closed properly
    import signal
    stop_req = [False]
    def _on_ctrl_c(*_):
        if stop_req[0]:
            raise KeyboardInterrupt      # a second Ctrl+C: really stop now
        stop_req[0] = True
        print("\n  Ctrl+C - stopping and saving...")
    try:
        signal.signal(signal.SIGINT, _on_ctrl_c)
    except Exception:
        pass
    shown = False
    while True:
        if stop_req[0] or getattr(cap, "stop_requested", False):
            break
        if not paused:
            ok, frame = cap.read()
            if not ok:
                break
            n += 1
            globals()['_frame_no'] = n
            if a.pace:
                time.sleep(a.pace)      # replay at live speed, so background searches finish as they would live
            if a.max_frames and n > a.max_frames:
                break
            if crop:
                x, y, w, h = crop
                frame = frame[y:y + h, x:x + w]
            # visual gyro on EVERY frame (cheap, quarter size): small steps
            # survive fast turns that a skip-every-other-frame step does not
            if a.gyro:
                if hasattr(cap, "take_rotation"):          # live: done in the capture thread
                    cap.gyro_K = D.scale_K(K0, (cw, ch), (cw // 4, ch // 4))
                else:
                    g_small = cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY),
                                         (frame.shape[1] // 4, frame.shape[0] // 4),
                                         interpolation=cv2.INTER_AREA)
                    bh_ = banner_height(g_small)
                    if bh_:
                        g_small = hide_banner(g_small, bh_)
                    if prev_small is not None and prev_small.shape == g_small.shape:
                        Ks = D.scale_K(K0, (cw, ch), (g_small.shape[1], g_small.shape[0]))
                        Rstep = gyro_step(prev_small, g_small, Ks)
                        if Rstep is not None:
                            acc_R = Rstep @ acc_R; acc_ok = True
                        else:
                            # a whole-picture jump means the heading is gone;
                            # a blurred step only blurs it
                            gyro_fails += 100 if gyro_step.jump else 1
                    prev_small = g_small
            if (n - 1) % a.every:
                continue
            fh, fw = frame.shape[:2]
            if a.scale != 1.0:
                frame = cv2.resize(frame, None, fx=a.scale, fy=a.scale,
                                   interpolation=cv2.INTER_AREA)
            H, W = frame.shape[:2]
            K = D.scale_K(K0, (cw, ch), (W, H))
            a._K = K
            t0 = time.time()
            a._expect_active = a.expect if (a.expect and anchor is None) else None
            a._banner = banner_height(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))
            if HOOKS["banner"] is not None:
                HOOKS["banner"](a._banner)
            if a._banner:
                frame = hide_banner(frame, a._banner)
                if not getattr(a, "_banner_said", False):
                    print(f"  (DJI notification bar over the top {a._banner} px - ignoring it. "
                          f"Close it on the phone for a better picture)")
                    slog(f"frame {n}: DJI notification bar {a._banner} px")
                    a._banner_said = True
            if not hist and worker.thread_mode and worker.busy() and last_segs is not None:
                # lost, and the search shares this process: give it the CPU -
                # there is nothing to follow anyway, just show the picture
                segs = last_segs
                fresh = False
                time.sleep(0.03)
            else:
                segs = segments(frame, ef, a.min_len)
                if a._banner and len(segs):
                    segs = segs[np.minimum(segs[:, 1], segs[:, 3]) > a._banner + 6]
                last_segs, fresh = segs, True
            if a._brown_pts is not None and a.colour:
                hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
                a._brown_mask = ((hsv[..., 0] >= 5) & (hsv[..., 0] <= 25) & (hsv[..., 1] >= a.brown_sat)
                                 & (hsv[..., 2] >= 35)).astype(np.uint8)
                a._brown_img = float(a._brown_mask.mean())
            Rd = None
            if a.gyro:
                if hasattr(cap, "take_rotation"):
                    Rd = cap.take_rotation()
                    gyro_fails += getattr(cap, "last_fails", 0)
                elif acc_ok:
                    Rd = acc_R
                acc_R, acc_ok = np.eye(3), False
            if Rd is not None:
                if tent is not None:
                    tent = dict(tent, R=Rd @ tent["R"])
                if dr_R is not None:
                    dr_R = Rd @ dr_R
                if hist:            # predict: the camera turned by Rd since the last fix
                    Rp = Rd @ hist[-1]["R"]
                    hist[-1] = dict(hist[-1], R=Rp, t=-Rp @ hist[-1]["C"])

            gyro_broken = gyro_fails > a.gyro_fail_max
            if HOOKS["gyro"] is not None:
                # the flight code counts turns from the gyro itself, so a scan
                # works even when the room was never recognised
                try:
                    HOOKS["gyro"](Rd, getattr(cap, "last_fails", 0))
                except Exception as e:
                    print(f"  (gyro hook: {e})")
            a._gyro_ok = bool(a.gyro and not gyro_broken)
            a._hint_fan = 12 + 12 * gyro_fails
            if Rd is not None and worker.busy():
                job_R = Rd @ job_R          # the camera keeps turning while a search runs
            fix, mode, named = None, None, []

            # 1. a background search finished: bring its answer up to now
            #    (turn it by what the gyro saw meanwhile) and let the CURRENT
            #    frame's lines confirm it before believing it
            done = worker.take()
            if done is not None:
                kind, res = done
                slog(f"frame {n}: {kind} answered " + ("nothing" if res is None else
                     f"{len(res['sup'])} edges {res['px']:.2f} px at {np.round(res['C'], 2).tolist()}"
                     + (" (narrow - needs a 2nd look)" if res.get("tentative") else "")))
                if res is not None and res.get("tentative"):
                    Rn = job_R @ res["R"]; Cn = res["C"]
                    same = (tent is not None and np.linalg.norm(Cn - tent["C"]) <= 0.35
                            and abs((yaw_of(Rn) - yaw_of(tent["R"]) + 180) % 360 - 180) <= 12)
                    tent = {"R": Rn, "C": Cn}
                    if not same:
                        res = None              # first sighting: remember it, look again
                if res is not None and getattr(a, "_boxes", None) is not None and not free_space(res["C"], a, wall=0.25, furn=0.3):
                    res = None          # inside the wardrobe or a wall: a look-alike, not us
                if res is not None and not (0.4 <= res["C"][2] <= 2.0):
                    res = None          # hand-held / flying height only (2.02 m was a mirror pose)
                if res is not None and kind == "global" and not sees_expected(res, a):
                    res = None
                if res is not None:
                    Rn = job_R @ res["R"]; Cn = res["C"]
                    cand = {"R": Rn, "t": -Rn @ Cn, "C": Cn, "px": 0.0, "sup": Sup(), "via": "search"}
                    v, vmode = track([cand], segs, their, ef, room, K, dist, a, W, H)
                    turned = math.degrees(math.acos(max(-1.0, min(1.0, (np.trace(job_R) - 1) / 2))))
                    if v is None or len(v["sup"]) < len(res["sup"]) - 2:
                        # the tracker's gates are tuned for frame-to-frame motion and
                        # threw away good answers (13.10: 12 and 10 edges -> "None").
                        # Check the gyro-corrected answer against THIS frame's lines
                        # directly, and let the ICP pull it in if the camera moved.
                        pxv, supv = agree(their, ef, Rn, -Rn @ Cn, K, dist, segs, W, H, a)
                        bv = None
                        if supv is not None and np.isfinite(pxv):
                            bv = dict(cand, px=float(pxv), sup=supv, via="lines")
                        if bv is None or turned >= 5.0 or bv["px"] > 2.0:
                            pol = polish(dict(cand, sup=Sup(), px=bv["px"] if bv else 99.0),
                                         segs, their, ef, room, K, dist, a, W, H)
                            if pol is not None and (bv is None or len(pol["sup"]) > len(bv["sup"])):
                                bv = dict(cand, via="lines", **pol)
                        need_v = a.min_edges if kind == "global" else max(5, a.min_edges - 1)
                        if (bv is not None and len(bv["sup"]) >= need_v and bv["px"] <= 3.0
                                and (v is None or len(bv["sup"]) > len(v["sup"]))):
                            v, vmode = bv, "TRACK"
                    msg = (f"  job {kind}: {len(res['sup'])} edges -> on this frame "
                           f"{vmode} {0 if v is None else len(v['sup'])} edges")
                    slog(msg.strip())
                    if a.debug_jobs:
                        print(msg, flush=True)
                    if v is not None and vmode == "TRACK":
                        if kind == "challenge":
                            # a clearly better answer at another heading OR another
                            # place (the same doors seen from the wrong distance)
                            # (a different place needs a bigger lead: the wardrobe front
                            # is a flat face, so a step sideways or closer often keeps
                            # nearly as many edges)
                            n_now = len(hist[-1].get("sup", [])) if hist else 99
                            turned = abs((yaw_of(v["R"]) - yaw_of(hist[-1]["R"]) + 180) % 360 - 180) > 8 if hist else False
                            moved = np.linalg.norm(v["C"] - hist[-1]["C"]) > 0.35 if hist else False
                            if hist and ((turned and len(v["sup"]) >= n_now + 3)
                                         or (moved and len(v["sup"]) >= n_now + 5)):
                                fix, mode = v, "SWITCH"
                        elif len(v["sup"]) < (a.min_edges + 1 if anchor is None else max(5, a.min_edges - 1)):
                            pass        # confirmed on this frame by too few edges to start from
                        else:
                            fix, mode = v, ("SEARCH" if kind == "global" else "FOUND AGAIN")
                            if kind == "global":
                                gyro_fails = 0
                job_R = np.eye(3)

            # 2. follow the lines from where the gyro says we now look (cheap)
            if fix is None and a.track and hist:
                fix, mode = track(hist, segs, their, ef, room, K, dist, a, W, H)
                if mode == "TRACK weak":
                    weak_run += 1
                    if weak_run > a.max_weak:
                        fix, mode = None, None
                elif mode == "TRACK":
                    weak_run = 0

            # 3. every so often while tracking: does a nearby heading explain the
            #    picture clearly better? (in the background)
            if fix is not None and mode in ("TRACK", "TRACK weak") and a.reloc:
                since_alt += 1
                if since_alt >= a.recheck and not worker.busy():
                    since_alt = 0
                    aj = copy.copy(a); job_R = np.eye(3)
                    f_ = fix
                    worker.job("challenge", "challenge", (f_, segs, W, H), a, a.sync_search)
            if fix is not None and a.rect_search and not a.global_search:
                since_check += 1
                if since_check >= a.recheck or challenger is not None:
                    since_check = 0
                    s, named = search(frame, segs, their, ef, cat, room, K, dist, a)
                    if s is not None:
                        d = np.linalg.norm(s["C"] - fix["C"])
                        if d <= 0.20:
                            challenger = None
                        elif len(s["sup"]) >= len(fix["sup"]) + a.switch_margin:
                            if (challenger is not None and
                                    np.linalg.norm(s["C"] - challenger["C"]) <= a.confirm_dist):
                                fix, mode, challenger = s, "SWITCH", None
                            else:
                                challenger = s
                        else:
                            challenger = None

            # 4. lost: start a background search (never blocks the picture)
            if fix is None and a.reloc and not worker.busy():
                aj = copy.copy(a); job_R = np.eye(3)
                if a.global_search and (anchor is None or gyro_broken):
                    anc0 = dict(anchor) if anchor is not None else None

                    worker.job("global", "global", (anc0, segs, frame, W, H), a, a.sync_search)
                elif anchor is not None:
                    anc = dict(hist[-1]) if hist else dict(anchor)
                    hint = dr_R if aj._gyro_ok else None

                    worker.job("lost", "lost", (anc, hint, segs, W, H), a, a.sync_search)

            if fix is None and hist and coast < a.coast and weak_run <= a.max_weak:
                # a blurred or empty frame: keep the last pose as the seed for a
                # few frames instead of forgetting it
                coast += 1
                hist = hist[-1:]
            elif fix is None:
                hist, weak_run, since_check, coast = [], 0, 0, 0
                ratios, a._need_ratio = [], a.ratio_floor
                # (with the background search on, the rectangle search is part
                # of it; running it HERE too cost the live loop ~60 ms a frame
                # and let a single weak rectangle make a SEARCH)
                lost_n += 1
                if a.rect_search and fresh and lost_n % 3 == 1:
                    # a whole named rectangle on THIS frame (the window, a drawer):
                    # no delay, nothing to verify later. Only a strong answer counts.
                    # re-finding with a working gyro: a lone picture shows ~1/3 of
                    # the edges the model expects in view (the rest is plain wall)
                    # (and at the start, low down - 20.10 flight at ~1 m: the picture fit
                    # 9 edges at 1.8 px, but the bed, nightstands and TV the model
                    # expects in view were hidden, ratio 0.3; two sightings must agree)
                    a._rect_ratio = 0.3 if ((anchor is not None and a._gyro_ok)
                                            or getattr(a, "_expect_active", None)) else None
                    # the labels + the gyro: which rectangles should be in front of
                    # us now (from the last place, turned by the gyro), and where
                    a._expect_set = a._expect_shown = None
                    if a.predict_view and anchor is not None and a._gyro_ok and dr_R is not None:
                        a._expect_set = expected_in_view(anchor["C"], dr_R, cat, K, W, H) or None
                        a._expect_shown = a._expect_set
                        key_ = tuple(sorted(a._expect_set or ()))
                        if a.debug_jobs and key_ != getattr(a, "_expect_logged", None):
                            a._expect_logged = key_
                            slog(f"frame {n}: expected in view (gyro yaw {yaw_of(dr_R):.0f}): "
                                 f"{sorted(a._expect_set) if a._expect_set else 'nothing named'}")
                    s, named = search(frame, segs, their, ef, cat, room, K, dist, a)
                    a._rect_ratio = None
                    a._expect_set = None
                    # starting in front of the expected window (only it is tried,
                    # the mirror pose is gone, two answers must agree): 8 edges
                    # within 3 px is enough; otherwise 9 within 2.5
                    # (live 14.10: the bed window was seen 5 times in a row at the same
                    # place, 9-10 edges, but at 3.7-4.0 px - the soft phone picture - and
                    # every one was thrown away. Up to 4 px is allowed in; a looser fit
                    # just needs one more agreeing sighting below.)
                    n_need, px_need = ((a.min_edges + 2, 4.0) if getattr(a, "_expect_active", None)
                                       else (a.min_edges + 3, 2.5))
                    if a.debug_jobs and s is not None:
                        slog(f"frame {n}: (rect seen: {s['via']}{' [expected]' if s.get('expected') else ''} {len(s['sup'])} edges {s['px']:.2f} px at "
                             f"{np.round(s['C'], 2).tolist()} yaw {yaw_of(s['R']):.0f}; gyro yaw "
                             f"{'-' if dr_R is None else round(yaw_of(dr_R))} ok={a._gyro_ok} "
                             f"anchor {'-' if anchor is None else np.round(anchor['C'], 2).tolist()})")
                    refind = False
                    if (s is not None and anchor is not None and a._gyro_ok and dr_R is not None
                            and np.linalg.norm(s["C"] - anchor["C"]) <= 1.2
                            and abs((yaw_of(s["R"]) - yaw_of(dr_R) + 180) % 360 - 180) <= 30
                            and len(s["sup"]) >= a.min_edges and s["px"] <= 3.0):
                        # lost, but the gyro knows where we look and the place is
                        # near where we were: one whole rectangle (the picture, a
                        # drawer) that agrees with both is enough
                        refind = True
                        n_need, px_need = a.min_edges, 3.0
                    # a weaker sighting (>= min_edges, <= 4 px) is kept for the
                    # label + gyro check below even when it is not enough alone
                    sight = s if (s is not None and anchor is not None
                                  and len(s["sup"]) >= a.min_edges and s["px"] <= 4.0
                                  and free_space(s["C"], a, wall=0.25, furn=0.3)
                                  and 0.4 <= s["C"][2] <= 2.0 and sees_expected(s, a)) else None
                    confirmed_now = False
                    if s is not None and (len(s["sup"]) < n_need or s["px"] > px_need
                                          or not free_space(s["C"], a, wall=0.25, furn=0.3)
                                          or not (0.4 <= s["C"][2] <= 2.0)
                                          or not sees_expected(s, a)):
                        s = None        # (z 2.25 = the window's mirror-image pose, seen from above)
                    if s is not None:
                        slog(f"frame {n}: rectangle {s['via']} on this frame: {len(s['sup'])} edges "
                             f"{s['px']:.2f} px at {np.round(s['C'], 2).tolist()}")
                        fix, mode = s, ("FOUND AGAIN" if refind else "SEARCH")
                        if refind:
                            hist, pending = [s], []
                            confirmed_now = True
                            slog(f"frame {n}: re-found by the {s['via']} rectangle (agrees with the gyro)")
                        # the window is found on some frames and missed on the ones
                        # between, so a miss does not reset: two answers that agree
                        # within the last ~45 frames confirm it
                        s["_n"] = n
                        win_n, dist_ok = (90, 0.30) if getattr(a, "_expect_active", None) else (45, a.confirm_dist)
                        # two answers that agree within dist_ok in the last win_n frames
                        # confirm; so do two that agree TIGHTLY (10 cm, 5 deg) however far
                        # apart in time - hovering in place, the 20.10 flight saw the
                        # picture at (2.03, 1.10, 0.93) and 35 s later at (2.06, 1.12, 0.94)
                        pending = pending[-10:] + [s]

                        def agrees_(q):
                            d_ = np.linalg.norm(q["C"] - s["C"])
                            if n - q.get("_n", n) <= win_n and d_ <= dist_ok:
                                return True
                            return d_ <= 0.10 and abs((yaw_of(q["R"]) - yaw_of(s["R"]) + 180) % 360 - 180) <= 5.0
                        agreeing = [q for q in pending if agrees_(q)]
                        agree_n = len(agreeing)
                        need_c = min(a.confirm, 2) if min(q["px"] for q in agreeing) <= 3.0 else 3
                        if agree_n >= need_c:
                            hist = [s]
                            confirmed_now = True
                            slog(f"frame {n}: rectangle confirmed ({agree_n} agreeing) - tracking")
                    if sight is not None and not confirmed_now:
                        # the label + the gyro (19.10): the same named rectangle seen
                        # 3 times within ~4 s, at the same place (25 cm), and turned
                        # between the sightings by what the visual gyro measured
                        # (10 deg) is the real thing, even if each sighting is weak.
                        # The gyro's ABSOLUTE heading may have drifted far (replay
                        # 00:08: 140 deg off after a bad track) - only its change
                        # between the sightings is used.
                        g_now = yaw_of(dr_R) if (a._gyro_ok and dr_R is not None) else None
                        sight["_n"], sight["_g"] = n, g_now
                        sights = [q for q in sights if n - q["_n"] <= 120] + [sight]
                        o_now = obj_of(sight["via"])

                        def same_(q):
                            o_ = obj_of(q["via"])
                            if not (o_.startswith(o_now) or o_now.startswith(o_)):
                                return False
                            if np.linalg.norm(q["C"] - sight["C"]) > 0.25:
                                return False
                            dy = yaw_of(sight["R"]) - yaw_of(q["R"])
                            if g_now is not None and q["_g"] is not None:
                                dy -= g_now - q["_g"]
                            return abs((dy + 180) % 360 - 180) <= 10.0
                        cl = [q for q in sights if same_(q)]
                        if len(cl) >= 3 and float(np.mean([q["px"] for q in cl])) <= 3.0:
                            fix, mode = sight, "FOUND AGAIN"
                            hist, pending, sights = [sight], [], []
                            slog(f"frame {n}: re-found by {len(cl)} sightings of the {o_now} that agree "
                                 f"with each other and with the gyro: {np.round(sight['C'], 2).tolist()} "
                                 f"yaw {yaw_of(sight['R']):.0f}")
            else:
                hist = (hist + [fix])[-3:]
                coast = 0
                dr_R = fix["R"]
                gyro_fails = 0
                tent = None
                if mode in ("TRACK", "SWITCH", "FOUND AGAIN", "SEARCH"):
                    anchor, anchor_n = fix, n
                    ratios = (ratios + [getattr(fix["sup"], "ratio", 1.0)])[-10:]
                    a._need_ratio = max(a.ratio_floor, a.keep_ratio * float(np.median(ratios)))
            if fix is None and a.gyro and dr_R is not None and anchor is not None:
                # no lines to confirm, but the image motion says how we turned:
                # show the last position with the heading from the visual gyro
                C_ = anchor["C"]
                fix = {"R": dr_R, "t": -dr_R @ C_, "C": C_, "px": 0.0, "sup": Sup(),
                       "via": "motion", "quad": None}
                mode = "MOTION ONLY"
            ms = (time.time() - t0) * 1000
            times.append(ms)
            fr = a.start + n
            seen_objs = {}
            if fix is not None:
                for l, _d in fix["sup"]:
                    o = obj_of(l); seen_objs[o] = seen_objs.get(o, 0) + 1
                counts[mode] = counts.get(mode, 0) + 1
                _, (rr, pp, yy) = rm.pose_6dof(fix["R"], fix["t"])
                if a.truth:
                    errs.append(np.linalg.norm(fix["C"] - np.array(a.truth)) * 100)
                trail.append((fix["C"].copy(), mode))
            else:
                trail.append((None, None))
            trail = trail[-400:]
            if logw:
                if fix is not None:
                    logw.writerow([fr, mode, *[f"{v:.4f}" for v in fix["C"]],
                                   f"{yy:.2f}", f"{pp:.2f}", f"{rr:.2f}", f"{fix['px']:.2f}",
                                   len(fix["sup"]), fix["via"],
                                   " ".join(f"{k}:{v}" for k, v in seen_objs.items()), f"{ms:.0f}"])
                else:
                    logw.writerow([fr, "LOST", "", "", "", "", "", "", "", 0, "", "", f"{ms:.0f}"])

            if HOOKS["frame"] is not None:
                try:
                    HOOKS["frame"](mode if fix is not None else "LOST", fix)
                except Exception as e:
                    print(f"  (flight hook: {e})")

            snap = (a.start + n) in a.snap
            # the canvas also has to be composed when it is only being written
            # to a file - otherwise --no-show --video-out produced no video
            if not a.no_show or snap or a.video_out:
                vis = frame.copy()
                if a.show_quads:
                    for q, nm in named:
                        cv2.polylines(vis, [q.astype(np.int32)], True,
                                      col(nm) if nm else GREY, 1, cv2.LINE_AA)
                rows = []
                if fix is not None:
                    seen_edges = {l for l, _d in fix["sup"]}
                    draw_model(vis, A, B, lab, fix["R"], fix["t"], K, dist, col, seen_edges)
                    if fix.get("quad") is not None:
                        cv2.polylines(vis, [fix["quad"].astype(np.int32)], True,
                                      col(fix["via"]), 4, cv2.LINE_AA)
                    c = fix["C"]
                    rows.append((f"{mode}", MODE_COL.get(mode, GREY)))
                    rows.append((f"x {c[0]:.2f}  y {c[1]:.2f}  z {c[2]:.2f} m", (245, 245, 245)))
                    rows.append((f"yaw {yy:6.1f}  pitch {pp:5.1f}  roll {rr:5.1f} deg", (245, 245, 245)))
                    how = ("following lines" if fix["via"] == "lines"
                           else "turned in place, re-found by lines" if fix["via"] == "turn"
                           else "heading from image motion only - no lines to confirm" if fix["via"] == "motion"
                           else f"from the {fix['via']} rectangle")
                    rows.append((f"{how}: {len(fix['sup'])} edges at {fix['px']:.1f} px", (220, 220, 220)))
                    if a.truth:
                        rows.append((f"vs laser {errs[-1]:.1f} cm", (80, 220, 255)))
                else:
                    rows.append(("LOST - searching for a named rectangle", (80, 80, 255)))
                rows.append((f"frame {fr}   {ms:.0f} ms", (170, 170, 170)))
                if mode in ("MOTION ONLY", "LOST") and getattr(a, "_expect_shown", None):
                    # what the gyro + the last place say should be in front of us
                    nm = sorted({obj_of(k) for k in a._expect_shown})
                    rows.append(("expecting: " + ", ".join(nm[:4]), (200, 170, 90)))
                    for k, uv in a._expect_shown.items():
                        if obj_of(k) == k:
                            cv2.polylines(vis, [np.int32(np.round(uv * (vis.shape[1] / W)))], True,
                                          (200, 170, 90), 1, cv2.LINE_AA)
                if HOOKS["rows"] is not None:
                    rows += HOOKS["rows"]()
                hud(vis, rows)
                side = panel(full, rm, col, trail, fix, mode, K, W, seen_objs)
                hh = max(vis.shape[0], side.shape[0])
                canvas = np.full((hh, vis.shape[1] + side.shape[1], 3), 18, np.uint8)
                canvas[:vis.shape[0], :vis.shape[1]] = vis
                canvas[:side.shape[0], vis.shape[1]:] = side
                if a.title:
                    cv2.putText(canvas, a.title, (14, hh - 12), cv2.FONT_HERSHEY_SIMPLEX,
                                0.5, (200, 200, 200), 1, cv2.LINE_AA)
                sc = a.display_width / canvas.shape[1]
                vis = cv2.resize(canvas, None, fx=sc, fy=sc) if abs(sc - 1) > 0.01 else canvas
                if snap:
                    os.makedirs(a.snap_dir, exist_ok=True)
                    cv2.imwrite(os.path.join(a.snap_dir, f"frame_{a.start + n:05d}.png"), vis)
                if a.video_out:
                    # Opened on the first composed frame, because only then is
                    # the canvas size known. Even height: some encoders refuse
                    # odd ones and then write a file that will not play.
                    if VOUT["w"] is None:
                        vw, vh = vis.shape[1] // 2 * 2, vis.shape[0] // 2 * 2
                        d = os.path.dirname(os.path.abspath(a.video_out))
                        if d:
                            os.makedirs(d, exist_ok=True)
                        fourcc = (cv2.VideoWriter.fourcc(*"mp4v")
                                  if hasattr(cv2.VideoWriter, "fourcc")
                                  else cv2.VideoWriter_fourcc(*"mp4v"))
                        VOUT["w"] = cv2.VideoWriter(a.video_out, fourcc,
                                                    max(2.0, float(a.video_fps)), (vw, vh))
                        VOUT["size"] = (vw, vh)
                        VOUT["path"] = a.video_out
                        print(f"  writing the annotated screen to {a.video_out} "
                              f"({vw}x{vh} at {a.video_fps} fps)")
                    f_out = vis[:VOUT["size"][1], :VOUT["size"][0]]
                    VOUT["w"].write(f_out)
                    VOUT["n"] += 1
                if not a.no_show:
                    cv2.imshow(WIN, vis)
                    shown = True
        if not a.no_show:
            k = cv2.waitKey(1)
            k = 255 if k == -1 else k
            if 0xE0 <= k <= 0xFA:           # Hebrew as a Windows-1255 byte
                k = ord(HEB_KEYS.get(bytes([k]).decode("cp1255"), chr(k)))
            elif k > 255:
                # 20.10: the keyboard was left in Hebrew (t = 'א'), and
                # "k & 0xFF" turned every key into garbage - map the same key
                ch = HEB_KEYS.get(chr(k & 0xFFFF))
                k = ord(ch) if ch else (k & 0xFF)
            if HOOKS["key"] is not None and k != 255:
                HOOKS["key"](k)
            if k in (27, ord("q")):
                break
            try:
                if shown and cv2.getWindowProperty(WIN, cv2.WND_PROP_VISIBLE) < 1:
                    print("  window closed - stopping and saving...")
                    break               # the X on the window
            except cv2.error:
                break
            if k == ord(" "):
                paused = not paused
            if k == ord("s") and vis is not None:
                cv2.imwrite(f"localize_{a.start + n:05d}.png", vis)
            try:
                if cv2.getWindowProperty(WIN, cv2.WND_PROP_VISIBLE) < 1:
                    break
            except cv2.error:
                break
    worker.close(10)                    # let a running search finish before exit
    if VOUT["w"] is not None:
        VOUT["w"].release()
        print(f"  annotated video: {VOUT['n']} frames -> {VOUT['path']}")
    cap.release()
    if not a.no_show:
        cv2.destroyAllWindows()
    if logw:
        lf.close()
    tot = len(times)
    got = sum(counts.values())
    print(f"\n{tot} frames, a position on {got} ({100 * got / max(1, tot):.0f}%), "
          f"median {np.median(times) if times else 0:.0f} ms per frame")
    print("  " + "   ".join(f"{k}: {v}" for k, v in sorted(counts.items())))
    if errs:
        e = np.array(errs)
        print(f"  vs laser: median {np.median(e):.1f} cm   p90 {np.percentile(e, 90):.1f} cm")


if __name__ == "__main__":
    main()
