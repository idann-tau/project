#!/usr/bin/env python3
"""
detect_rects.py - find rectangles in a frame, decide which ones are REAL
rectangles in 3D, and say which piece of the room each one is.

This is the shape-fitting front end: no SIFT, no descriptors, no learned model.
Edges -> quadrilaterals -> a geometric test -> a match against the room model.

The part that matters is the geometric test.  Any photo of a room is full of
four-sided blobs; almost none of them are rectangles in the world.  Given the
camera matrix K you can tell the difference without knowing anything else:

    Map the unit square to the detected quad with a homography H.
    A real rectangle of size (a, b) gives  H = K [ a*r1 | b*r2 | t ]
    with r1, r2 orthonormal.  So, writing  m1 = K^-1 h1 ,  m2 = K^-1 h2 :

        m1 . m2 = 0                 <- it IS a rectangle
        a / b   = |m1| / |m2|       <- and this is its true aspect ratio

    The dot product is the filter and the ratio is the identity.  A quad that
    is not a rectangle in 3D fails the first test; a rectangle that is not the
    one you are looking for fails the second.

Once a quad passes and its aspect matches a known piece of the room (the
wardrobe front, the window, the door, the bed top), its real-world corners are
known, so solvePnP gives the camera pose.  --pose turns that on.

    python detect_rects.py --source 0                       webcam
    python detect_rects.py --source clip.mp4                recorded flight
    python detect_rects.py --source rtmp://127.0.0.1:1935/live/neo
    python detect_rects.py --source shot.jpg --model elhars_room_model.json --pose
    python detect_rects.py --source clip.mp4 --save out.mp4 --log hits.json

Camera: --camera neo_camera.json, or --fx / --size.  Without a calibration the
rectangle test still runs, but the aspect ratios it reports are only as good as
the focal length you gave it.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time

import cv2
import numpy as np

try:
    from video_region import find_region, crop as crop_box
except ImportError:
    find_region = None
    def crop_box(f, b): return f


# ───────────────────────── camera ─────────────────────────

def load_camera(path=None, fx=None, size=None):
    """Returns K, dist, (w, h), the source note, and the screen crop if any.

    A chain calibration is only valid for the exact region it was measured on.
    neo_camera.json records that region as `crop_from_screen`, so the detector
    applies it automatically - otherwise K describes a 1080x608 camera feed
    while the frames arriving are the whole 1080x2340 phone screen, and every
    number is wrong by the ratio between them.
    """
    if path:
        with open(path) as f:
            c = json.load(f)
        w, h = c["size"]
        K = np.array(c["K"], float)
        dist = np.array(c.get("dist", [0, 0, 0, 0, 0]), float)
        cs = c.get("crop_from_screen")
        box = (int(cs["x"]), int(cs["y"]), int(cs["w"]), int(cs["h"])) if cs else None
        return K, dist, (w, h), c.get("source", path), box
    if fx is None or size is None:
        raise SystemExit("give --camera FILE, or both --fx and --size W H")
    w, h = size
    K = np.array([[fx, 0, w/2.0], [0, fx, h/2.0], [0, 0, 1]], float)
    return K, np.zeros(5), (w, h), "command line", None


def scale_K(K, from_wh, to_wh):
    sx = to_wh[0] / from_wh[0]
    sy = to_wh[1] / from_wh[1]
    S = np.array([[sx, 0, 0], [0, sy, 0], [0, 0, 1]], float)
    return S @ K


# ───────────────────────── quad finding ─────────────────────────

def find_quads(gray, min_area_frac=0.004, max_area_frac=0.55,
               angle_tol_deg=30.0, n_scales=3, border_px=6, fast=False):
    """Canny over a few blur scales, contours, polygon approximation.

    Several scales because one Canny threshold never gets both the hard-edged
    window frame and the soft edge of a wardrobe door in the same frame.
    """
    H, W = gray.shape[:2]
    area_img = float(H * W)
    cosmax = math.cos(math.radians(90.0 - angle_tol_deg))
    out = []

    # Furniture edges indoors are low contrast - a wardrobe door against a
    # beige wall can be 10 grey levels.  CLAHE before Canny is what makes those
    # edges survive; without it the detector only ever finds the dark, obvious
    # rectangles and misses exactly the big landmarks we want.
    clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
    boosted = clahe.apply(gray)

    # 12 edge passes find the most rectangles and cost ~67 ms at 960 px, which
    # is 15 fps.  Live off a drone, 2 passes at ~12 ms is the better trade: a
    # rectangle missed this frame is almost always caught in the next one,
    # whereas latency is never recovered.
    # What actually finds the rectangles is the LOW threshold pass, not the
    # extra blur scales - dropping it costs 7 detections out of 9, dropping the
    # scales costs almost none.  So fast mode keeps both thresholds on the
    # contrast-boosted image at one scale.
    bases = (boosted,) if fast else (gray, boosted)
    scales = range(1) if fast else range(n_scales)
    thr = ((0.66, 1.33), (0.33, 0.90))
    passes = []
    for base in bases:
        for k in scales:
            g = cv2.GaussianBlur(base, (0, 0), 1.0 + 1.5 * k)
            med = float(np.median(g))
            for flo, fhi in thr:
                passes.append((g, int(max(0, flo * med)),
                               int(min(255, fhi * med))))


    for g, lo, hi in passes:
        e = cv2.Canny(g, lo, hi, L2gradient=True)
        e = cv2.dilate(e, np.ones((3, 3), np.uint8), iterations=1)
        e = cv2.morphologyEx(e, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        cnts, _ = cv2.findContours(e, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        for c in cnts:
            a = cv2.contourArea(c)
            if a < min_area_frac * area_img or a > max_area_frac * area_img:
                continue
            peri = cv2.arcLength(c, True)
            for eps in (0.02, 0.035, 0.05):
                ap = cv2.approxPolyDP(c, eps * peri, True)
                if len(ap) != 4 or not cv2.isContourConvex(ap):
                    continue
                p = ap.reshape(4, 2).astype(np.float64)
                # corners must be roughly square
                ok = True
                for i in range(4):
                    v1 = p[(i - 1) % 4] - p[i]
                    v2 = p[(i + 1) % 4] - p[i]
                    n1, n2 = np.linalg.norm(v1), np.linalg.norm(v2)
                    if n1 < 8 or n2 < 8:
                        ok = False; break
                    if abs(float(v1 @ v2) / (n1 * n2)) > cosmax:
                        ok = False; break
                # A quad whose corners sit on the frame edge is almost always
                # the image boundary or a wall/ceiling junction traced around
                # the whole picture, not an object.  On the first run one of
                # these filled the frame and was confidently called "window".
                if ok and border_px:
                    if (p[:, 0].min() < border_px or p[:, 1].min() < border_px
                            or p[:, 0].max() > W - border_px
                            or p[:, 1].max() > H - border_px):
                        ok = False
                if ok:
                    out.append(order_quad(p))
                break
    return dedupe(out)


def order_quad(p):
    """Clockwise from the top-left, so the homography is always built the same
    way and the aspect ratio does not come out inverted at random."""
    c = p.mean(axis=0)
    ang = np.arctan2(p[:, 1] - c[1], p[:, 0] - c[0])
    p = p[np.argsort(ang)]
    s = p.sum(axis=1)
    k = int(np.argmin(s))                      # top-left-most
    return np.roll(p, -k, axis=0)


def quad_iou(a, b, shape=(400, 400)):
    def mask(q):
        m = np.zeros(shape, np.uint8)
        qq = q.copy()
        qq[:, 0] = qq[:, 0] - min(a[:, 0].min(), b[:, 0].min())
        qq[:, 1] = qq[:, 1] - min(a[:, 1].min(), b[:, 1].min())
        sc = (shape[0] - 2) / max(1.0, max(
            a[:, 0].max() - a[:, 0].min(), b[:, 0].max() - b[:, 0].min(),
            a[:, 1].max() - a[:, 1].min(), b[:, 1].max() - b[:, 1].min()))
        cv2.fillPoly(m, [(qq * sc).astype(np.int32)], 1)
        return m
    ma, mb = mask(a), mask(b)
    u = np.count_nonzero(ma | mb)
    return 0.0 if u == 0 else np.count_nonzero(ma & mb) / u


def dedupe(quads, thr=0.72):
    keep = []
    for q in sorted(quads, key=lambda q: -cv2.contourArea(q.astype(np.float32))):
        if all(quad_iou(q, k) < thr for k in keep):
            keep.append(q)
    return keep


# ───────────────────────── the geometric test ─────────────────────────

def rectangle_test(quad, K):
    """Is this quad the image of a real rectangle, and what is its aspect?

    Returns (ok, aspect, orthogonality) where orthogonality is the normalised
    |m1.m2| - zero for a perfect rectangle.  See the module docstring.
    """
    src = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], np.float64)
    H, _ = cv2.findHomography(src, quad.astype(np.float64), 0)
    if H is None:
        return False, None, None
    Ki = np.linalg.inv(K)
    m1 = Ki @ H[:, 0]
    m2 = Ki @ H[:, 1]
    n1, n2 = np.linalg.norm(m1), np.linalg.norm(m2)
    if n1 < 1e-12 or n2 < 1e-12:
        return False, None, None
    orth = abs(float(m1 @ m2)) / (n1 * n2)
    return True, float(n1 / n2), orth


# ───────────────────────── the room catalogue ─────────────────────────

def catalogue(model):
    """Every real rectangle in the room, with its 3D corners.

    A rectangle seen from the front and the same rectangle seen from behind
    give reciprocal aspect ratios, so each entry is matched against both
    a/b and b/a.
    """
    items = []
    for o in model.get("openings", []):
        w, h = o["size"]
        items.append({
            "name": o["name"], "w": w, "h": h,
            "corners": np.array(o["corners"], float),
        })
    for b in model.get("boxes", []):
        for q in b.get("panels", []):
            w, h = q["size"]
            items.append({"name": q["name"], "w": w, "h": h,
                          "corners": np.array(q["corners"], float)})
        c, s = b["centre"], b["size"]
        hx, hy, hz = s[0]/2, s[1]/2, s[2]/2
        # the top face - the only face of a bed worth matching
        items.append({
            "name": b["name"] + " top", "w": s[0], "h": s[1],
            "corners": np.array([
                [c[0]-hx, c[1]-hy, c[2]+hz], [c[0]+hx, c[1]-hy, c[2]+hz],
                [c[0]+hx, c[1]+hy, c[2]+hz], [c[0]-hx, c[1]+hy, c[2]+hz]], float),
        })
        # the four upright faces
        faces = {
            "x-": [[c[0]-hx, c[1]-hy, c[2]-hz], [c[0]-hx, c[1]+hy, c[2]-hz],
                   [c[0]-hx, c[1]+hy, c[2]+hz], [c[0]-hx, c[1]-hy, c[2]+hz]],
            "x+": [[c[0]+hx, c[1]-hy, c[2]-hz], [c[0]+hx, c[1]+hy, c[2]-hz],
                   [c[0]+hx, c[1]+hy, c[2]+hz], [c[0]+hx, c[1]-hy, c[2]+hz]],
            "y-": [[c[0]-hx, c[1]-hy, c[2]-hz], [c[0]+hx, c[1]-hy, c[2]-hz],
                   [c[0]+hx, c[1]-hy, c[2]+hz], [c[0]-hx, c[1]-hy, c[2]+hz]],
            "y+": [[c[0]-hx, c[1]+hy, c[2]-hz], [c[0]+hx, c[1]+hy, c[2]-hz],
                   [c[0]+hx, c[1]+hy, c[2]+hz], [c[0]-hx, c[1]+hy, c[2]+hz]],
        }
        dims = {"x-": (s[1], s[2]), "x+": (s[1], s[2]),
                "y-": (s[0], s[2]), "y+": (s[0], s[2])}
        for f, P in faces.items():
            w, h = dims[f]
            if w * h < 0.25:                   # ignore slivers
                continue
            items.append({"name": f"{b['name']} face {f}", "w": w, "h": h,
                          "corners": np.array(P, float)})
    for it in items:
        it["aspect"] = it["w"] / it["h"]
    return items


def match_aspect(aspect, cat, tol=0.12, margin=0.06, same=0.035):
    """Nearest catalogue entries by log aspect ratio, trying both orientations.

    Two conditions, and the second one is the important one.  Aspect ratio is
    weak evidence - a room model holds a dozen rectangles - so a match must be
    CLOSE (within tol) and UNAMBIGUOUS against rectangles of a DIFFERENT shape.
    Without that, a chest of drawers absent from the model gets labelled as the
    wardrobe and the pose that follows is nonsense.

    But five identical wardrobe doors are genuinely the same shape, and
    rejecting them as "ambiguous" throws away the best landmarks in the room.
    So rivals are counted per distinct aspect ratio, and a tie inside one group
    is returned as a LIST of candidates for the pose step to choose between -
    geometry can tell the doors apart even though shape cannot.
    """
    scored = []
    for it in cat:
        for a, flipped in ((it["aspect"], False), (1.0 / it["aspect"], True)):
            scored.append((abs(math.log(max(aspect, 1e-6) / a)), a, it, flipped))
    scored.sort(key=lambda t: t[0])
    if not scored or scored[0][0] > tol:
        return None, (scored[0][0] if scored else None)

    d0, a0 = scored[0][0], scored[0][1]
    # Objects of PRACTICALLY the same shape are candidates to be told apart by
    # geometry, not rivals that veto each other.  In the partner's room the two
    # posters are 429x299 and 300x428 - the same rectangle rotated a quarter
    # turn, 0.6% apart in aspect.  With an exact-match grouping they cancelled
    # out and every one of 25 clean detections was thrown away.  `same` is the
    # width of "practically the same".
    group = [(it, fl) for d, a, it, fl in scored
             if abs(math.log(a / a0)) < same and d <= tol]
    rival = next((d for d, a, it, fl in scored
                  if abs(math.log(a / a0)) >= same), 1e9)
    if rival - d0 < margin:
        return None, d0
    return group, d0


# ───────────────────────── pose from one rectangle ─────────────────────────

def pose_from_quad(quad, item, flipped, K, dist, room):
    """solvePnP on the four corners, with the corner-order ambiguity resolved.

    A rectangle has four indistinguishable corner orderings and IPPE returns two
    poses for each, so there are eight candidates.  They are scored on things we
    know must be true: the camera is inside the room, it is not upside down, and
    it is at a plausible height.  Without this the pose flips between frames.
    """
    P = item["corners"].astype(np.float64)
    L, W, H = room["length"], room["width"], room["height"]
    best = None
    for roll in range(4):
        obj = np.roll(P, roll, axis=0)
        if flipped:
            obj = obj[::-1].copy()
        try:
            ok, rvs, tvs, _ = cv2.solvePnPGeneric(
                obj, quad.astype(np.float64), K, dist,
                flags=cv2.SOLVEPNP_IPPE)
        except cv2.error:
            continue
        if not ok:
            continue
        for rv, tv in zip(rvs, tvs):
            R, _ = cv2.Rodrigues(rv)
            C = (-R.T @ tv.ravel())
            up = R[1]                         # camera's own down axis in world
            score = 0.0
            if -0.6 <= C[0] <= L + 0.6 and -0.6 <= C[1] <= W + 0.6:
                score += 2.0
            if 0.0 <= C[2] <= H:
                score += 2.0
            score += 1.5 * max(0.0, -float(up @ np.array([0, 0, 1.0])))
            rp, _ = cv2.projectPoints(obj, rv, tv, K, dist)
            err = float(np.mean(np.linalg.norm(
                rp.reshape(-1, 2) - quad, axis=1)))
            score -= 0.05 * err
            if best is None or score > best[0]:
                best = (score, C, R, err)
    if best is None:
        return None
    # A pose outside the room is not a worse answer, it is a wrong one.  Return
    # nothing rather than a number the caller might print.
    C = best[1]
    if not (-0.5 <= C[0] <= L + 0.5 and -0.5 <= C[1] <= W + 0.5
            and -0.2 <= C[2] <= H + 0.3):
        return None
    return {"centre": C, "R": best[2], "reproj_px": best[3],
            "score": best[0], "outside": False}


# ───────────────────────── drawing ─────────────────────────

WIN = "rectangles  -  click here, then q or Esc to quit"

PALETTE = [(90, 200, 90), (70, 170, 255), (235, 160, 60),
           (200, 120, 230), (90, 220, 220)]


def draw(frame, hits, info_lines):
    out = frame.copy()
    for i, h in enumerate(hits):
        col = PALETTE[i % len(PALETTE)] if h["match"] else (150, 150, 150)
        q = h["quad"].astype(np.int32)
        cv2.polylines(out, [q], True, col, 3 if h["match"] else 1,
                      cv2.LINE_AA)
        for p in q:
            cv2.circle(out, tuple(p), 5, col, -1, cv2.LINE_AA)
        lab = (f"{h['match']}  {h['aspect']:.2f}" if h["match"]
               else f"? {h['aspect']:.2f}")
        if h.get("pos") is not None:
            lab += f"   cam ({h['pos'][0]:.2f}, {h['pos'][1]:.2f}, {h['pos'][2]:.2f})"
        p0 = q[q[:, 1].argmin()]
        cv2.putText(out, lab, (int(p0[0]) + 6, int(p0[1]) - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(out, lab, (int(p0[0]) + 6, int(p0[1]) - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, col, 1, cv2.LINE_AA)
    y = 26
    for t in info_lines:
        cv2.putText(out, t, (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                    (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(out, t, (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                    (255, 255, 255), 1, cv2.LINE_AA)
        y += 26
    return out


# ───────────────────────── live source ─────────────────────────

class LatestFrame:
    """Keep only the newest frame from a live source.

    A network stream delivers frames whether or not anyone is reading them, and
    VideoCapture.read() hands back the OLDEST one it still holds.  Process at
    12 fps on a 30 fps stream and the backlog grows without bound: after a
    minute you are looking at something that happened half a minute ago, which
    looks exactly like the detector being slow when it is not.  So a thread
    reads continuously and throws away everything but the last frame.
    """

    def __init__(self, cap):
        import threading
        self.cap = cap
        self.lock = threading.Lock()
        self.frame = None
        self.stamp = 0.0
        self.n_read = 0
        self.alive = True
        self.t = threading.Thread(target=self._loop, daemon=True)
        self.t.start()

    def _loop(self):
        while self.alive:
            ok, f = self.cap.read()
            if not ok:
                self.alive = False
                break
            with self.lock:
                self.frame = f
                self.stamp = time.time()
                self.n_read += 1

    def read(self, timeout=10.0):
        t0 = time.time()
        while time.time() - t0 < timeout:
            with self.lock:
                if self.frame is not None:
                    f, age = self.frame, time.time() - self.stamp
                    self.frame = None
                    return True, f, age
            if not self.alive:
                return False, None, 0.0
            time.sleep(0.002)
        return False, None, 0.0

    def release(self):
        self.alive = False


# ───────────────────────── main loop ─────────────────────────

def process(frame, K, dist, cat, room, args):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    quads = find_quads(gray, min_area_frac=args.min_area,
                       max_area_frac=args.max_area,
                       angle_tol_deg=args.angle_tol,
                       border_px=args.border, fast=args.fast)
    hits = []
    for q in quads:
        ok, aspect, orth = rectangle_test(q, K)
        if not ok or orth > args.orth:
            continue
        cands, d = (match_aspect(aspect, cat, tol=args.aspect_tol,
                                 same=args.same_shape)
                    if cat else (None, None))
        label = None
        if cands:
            label = (cands[0][0]["name"] if len(cands) == 1
                     else f"{cands[0][0]['name']} (1 of {len(cands)})")
        h = {"quad": q, "aspect": aspect, "orth": orth,
             "match": label, "n_cand": len(cands) if cands else 0,
             "aspect_err": d, "pos": None}
        if cands and args.pose and room:
            # several identical doors: solve each and keep the best-scoring
            # pose, which is how geometry breaks a tie that shape cannot.
            best = None
            for it, fl in cands:
                pr = pose_from_quad(q, it, fl, K, dist, room)
                if pr is None or pr["reproj_px"] >= args.max_reproj:
                    continue
                if best is None or pr["score"] > best[0]["score"]:
                    best = (pr, it)
            if best:
                h["pos"] = best[0]["centre"]
                h["reproj_px"] = best[0]["reproj_px"]
                h["match"] = best[1]["name"]
        hits.append(h)
    hits.sort(key=lambda h: (h["match"] is None, h["orth"]))
    return hits[:args.max_hits]


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", required=True,
                    help="camera index, video file, image file, or rtmp:// url")
    ap.add_argument("--camera", default=None, help="camera json (K, dist, size)")
    ap.add_argument("--fx", type=float, default=None)
    ap.add_argument("--size", type=int, nargs=2, default=None)
    ap.add_argument("--model", default=None, help="room model json")
    ap.add_argument("--pose", action="store_true",
                    help="also solve the camera pose from each matched rectangle")
    ap.add_argument("--width", type=int, default=960,
                    help="working width; frames are resized to this")
    ap.add_argument("--orth", type=float, default=0.10,
                    help="max |m1.m2| - lower is a stricter rectangle test")
    ap.add_argument("--same-shape", type=float, default=0.035,
                    help="objects whose aspect ratios differ by less than this "
                         "are treated as candidates for the pose step to "
                         "choose between, not as rivals that cancel out")
    ap.add_argument("--aspect-tol", type=float, default=0.12,
                    help="max |log(aspect ratio error)| to call it a match")
    ap.add_argument("--min-area", type=float, default=0.004)
    ap.add_argument("--max-area", type=float, default=0.55,
                    help="reject quads bigger than this fraction of the frame")
    ap.add_argument("--border", type=int, default=6,
                    help="reject quads with a corner this close to the frame edge")
    ap.add_argument("--angle-tol", type=float, default=30.0)
    ap.add_argument("--max-reproj", type=float, default=6.0)
    ap.add_argument("--max-hits", type=int, default=6)
    ap.add_argument("--save", default=None, help="write an annotated video/image")
    ap.add_argument("--log", default=None, help="write detections as json")
    ap.add_argument("--no-window", action="store_true")
    ap.add_argument("--every", type=int, default=1, help="process every Nth frame")
    ap.add_argument("--no-camera-crop", action="store_true",
                    help="ignore crop_from_screen in the camera file")
    ap.add_argument("--autocrop", action="store_true",
                    help="find the live video inside a screen capture and use "
                         "only that region")
    ap.add_argument("--autocrop-secs", type=float, default=3.0)
    ap.add_argument("--open-timeout", type=float, default=25.0,
                    help="seconds to keep retrying a network source")
    ap.add_argument("--fast", action="store_true",
                    help="fewer edge passes: ~5x faster, finds slightly less. "
                         "Use this live.")
    ap.add_argument("--live", action="store_true",
                    help="drop stale frames instead of queueing them. Use for "
                         "any network stream.")
    args = ap.parse_args()

    K0, dist, cam_wh, cam_src, cam_box = load_camera(args.camera, args.fx, args.size)
    model = json.load(open(args.model)) if args.model else None
    cat = catalogue(model) if model else []
    room = model["room"] if model else None

    if cat:
        print(f"room catalogue, {len(cat)} rectangles:")
        for it in sorted(cat, key=lambda i: -i["w"] * i["h"]):
            print(f"   {it['name']:<22s} {it['w']:.2f} x {it['h']:.2f} m   "
                  f"aspect {it['aspect']:.3f}")
    print(f"\ncamera from {cam_src}:  fx={K0[0,0]:.1f} fy={K0[1,1]:.1f} "
          f"at {cam_wh[0]}x{cam_wh[1]}")

    is_image = os.path.splitext(str(args.source))[1].lower() in (
        ".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff")
    src = int(args.source) if str(args.source).isdigit() else args.source

    frames = []
    if is_image:
        im = cv2.imread(args.source)
        if im is None:
            raise SystemExit(f"cannot read {args.source}")
        frames = [im]
        cap = None
    else:
        # A network source is not there the instant we ask: the encoder may
        # still be starting and the decoder needs a keyframe.  Retry instead of
        # failing on the first attempt.
        net = isinstance(src, str) and "://" in src
        deadline = time.time() + (args.open_timeout if net else 0.0)
        cap = cv2.VideoCapture(src)
        while net and not cap.isOpened() and time.time() < deadline:
            cap.release()
            time.sleep(0.5)
            cap = cv2.VideoCapture(src)
        if not cap.isOpened():
            raise SystemExit(
                f"cannot open source {args.source!r}"
                + ("\n  for a udp:// source make sure nothing else is already "
                   "reading that port - only one reader at a time" if net else ""))
        try:
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        except Exception:
            pass
        _fps = cap.get(cv2.CAP_PROP_FPS)
        _fps_txt = (f"{_fps:.1f} fps declared" if 1 < _fps < 240
                    else "frame rate not declared (MPEG-TS reports its "
                         "90 kHz clock here, not a frame rate)")
        print(f"stream open: {int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))}x"
              f"{int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))}, {_fps_txt}")
        if args.live:
            cap = LatestFrame(cap)

    box = None
    if cam_box is not None and not args.no_camera_crop:
        box = cam_box
        print(f"cropping to the region this camera was calibrated on: "
              f"x={box[0]} y={box[1]} {box[2]}x{box[3]}")
    elif args.autocrop and find_region is not None and not is_image:
        print("finding the live video inside the screen capture ...")
        rd = (lambda: cap.read()[:2]) if args.live else cap.read
        box = find_region(rd, seconds=args.autocrop_secs)
        if box is None:
            print("  carrying on with the whole frame")

    writer, log, n, t0, nmatch = None, [], 0, time.time(), 0
    last_hits = []
    nquad, nproc = 0, 0
    try:
        while True:
            if frames:
                frame = frames.pop(0)
                more = False
            else:
                age = 0.0
                if args.live:
                    ok, frame, age = cap.read()
                else:
                    ok, frame = cap.read()
                if not ok:
                    break
                more = True
                n += 1
                if (n - 1) % args.every:
                    continue

            if box is not None and (frame.shape[1] != box[2] or
                                    frame.shape[0] != box[3]):
                frame = crop_box(frame, box)
            h0, w0 = frame.shape[:2]
            if args.width and w0 != args.width:
                frame = cv2.resize(frame, (args.width,
                                           int(h0 * args.width / w0)))
            K = scale_K(K0, cam_wh, (frame.shape[1], frame.shape[0]))

            hits = process(frame, K, dist, cat, room, args)
            last_hits = [{"match": h["match"], "aspect": h["aspect"],
                          "orth": h["orth"],
                          "pos": (None if h.get("pos") is None
                                  else [float(q) for q in h["pos"]])}
                         for h in hits]
            nmatch += sum(1 for h in hits if h["match"])
            nquad += len(hits)
            nproc += 1
            fps = n / max(1e-6, time.time() - t0) if more else 0.0
            lines = [f"quads {len(hits)}   matched "
                     f"{sum(1 for h in hits if h['match'])}"
                     + (f"   {fps:.1f} fps" if more else "")
                     + (f"   frame age {age*1000:.0f} ms" if args.live else "")
                     + (f"   dropped {cap.n_read - n}" if args.live else "")]
            for h in hits[:4]:
                lines.append(f"  {h['match'] or 'unmatched'}   "
                             f"aspect {h['aspect']:.2f}  orth {h['orth']:.3f}"
                             + (f"  cam ({h['pos'][0]:.2f},{h['pos'][1]:.2f},"
                                f"{h['pos'][2]:.2f})" if h.get("pos") is not None
                                else ""))
            vis = draw(frame, hits, lines)

            if args.log is not None:
                log.append({"frame": n, "hits": [
                    {"quad": h["quad"].tolist(), "aspect": h["aspect"],
                     "orth": h["orth"], "match": h["match"],
                     "pos": (None if h.get("pos") is None
                             else [float(q) for q in h["pos"]])}
                    for h in hits]})
            if args.save:
                if is_image:
                    cv2.imwrite(args.save, vis)
                else:
                    if writer is None:
                        # OpenCV 5 moved fourcc onto the class; 4.x has it as a
                        # module function. Accept either so the same file runs
                        # on both.
                        _f = getattr(cv2, "VideoWriter_fourcc", None)
                        if _f is None:
                            _f = cv2.VideoWriter.fourcc
                        src_fps = (cap.get(cv2.CAP_PROP_FPS)
                                   if not args.live else
                                   cap.cap.get(cv2.CAP_PROP_FPS))
                        writer = cv2.VideoWriter(
                            args.save, _f(*"mp4v"),
                            src_fps if src_fps and src_fps > 1 else 25.0,
                            (vis.shape[1], vis.shape[0]))
                    writer.write(vis)
            if not args.no_window:
                cv2.imshow(WIN, vis)
                # waitKey only reports a key when the IMAGE window has focus,
                # so q did nothing while the terminal was focused. Also watch
                # for the window being closed with the X, and accept Ctrl-C's
                # key codes, so there is always a way out that works.
                k = cv2.waitKey(1 if more else 0) & 0xFF
                if k in (27, ord("q"), ord("Q"), 3):
                    break
                try:
                    if cv2.getWindowProperty(WIN, cv2.WND_PROP_VISIBLE) < 1:
                        break
                except cv2.error:
                    break
            if not more:
                break
    finally:
        if cap:
            cap.release()
        if writer:
            writer.release()
        if not args.no_window:
            cv2.destroyAllWindows()
        if args.log:
            with open(args.log, "w") as f:
                json.dump(log, f)
            print(f"\nwrote {args.log}  ({len(log)} frames)")
        if n:
            seen = max(1, nproc)
            print(f"{n} frames, {nproc} processed: "
                  f"{nquad/seen:.2f} rectangles per frame"
                  + (f", {nmatch} matched ({nmatch/seen:.2f} per frame)"
                     if cat else "  (no model loaded, so nothing to match "
                                 "against - the rectangle count is the result)"))
        elif log or True:
            print()
            for h in (log[-1]["hits"] if log else last_hits):
                nm = h["match"] if isinstance(h, dict) else None
                print(f"  {str(nm or 'unmatched'):<22s} "
                      f"aspect {h['aspect']:.3f}  orth {h['orth']:.4f}"
                      + (f"  cam {tuple(round(q,2) for q in h['pos'])}"
                         if h.get("pos") is not None else ""))


if __name__ == "__main__":
    main()
