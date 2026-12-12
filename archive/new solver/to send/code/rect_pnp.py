#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
rect_pnp.py — can a hand-drawn rectangle place the camera? Measure it.

    python3 rect_pnp.py --selftest                      # no camera, no room
    python3 rect_pnp.py --image shot.jpg --size 0.82 2.02
    python3 rect_pnp.py --camera 0 --room room_rects.json

This is the first milestone of the shape-fitting direction, and nothing more
than that: mark a rectangle on one photograph by hand, hand its four corners
to PnP, and see whether the pose that comes back is right. No detector, no
descriptors, no model of the room beyond the numbers you measured with a tape.

Why a rectangle and not points
------------------------------
Every measurement in this project so far failed at the same place: deciding
WHICH model element an image feature corresponds to. A photometric peak could
not be named -- exact front-to-back weights put only 24.3% of a peak's light
on its largest contributing Gaussian, and 13 Gaussians are needed for 90%
(`dominance_exact.py`), so there is no single thing for a descriptor to
describe. Five implementations of that comparison step scored between 0.6%
and 17%.

A rectangle sidesteps it. Its four corners are defined by GEOMETRY -- the
intersection of two edges -- not by appearance, so no render has to resemble
a photograph for them to be found, and there is no domain gap to cross. And
four corners is exactly what PnP wants.

The catch, and what measuring it actually showed
------------------------------------------------
Four corners of one rectangle are COPLANAR, and a planar target admits TWO
poses in general -- the effect that makes a hollow mask flip between convex
and concave. The textbook worry is that both fit the image equally well, so
reprojection cannot choose. This file was written expecting that to be the
binding problem.

It is not, at room scale. `--selftest` measures it. Taking the pose with the
lower reprojection residual -- which is what this script hands you -- cost
more than 5 cm against the better candidate in 0% of trials at every range
and angle tested, with one exception: 9 m viewed nearly square-on, where it
cost something in 2% of trials. The ambiguity is a degeneracy of the WEAK-
perspective limit, and a two-metre door seen across a room is nowhere near
that limit. Expect it back for a small target or a narrow lens.

One caveat that turned out to matter more than the theory: every
non-iterative PnP solver works in undistorted coordinates, so it inherits
whatever cv2.undistortPoints returns, and that inversion diverges outside the
region the distortion model was fitted on. A final Levenberg-Marquardt pass
over the true distorted projection (`_polish`) removes the dependence
entirely -- and it also collapses most of IPPE's second candidates onto the
first, which is why the ambiguity reads as mild here and would not without
it.

What does bind is geometry of a duller kind:

  RANGE. Position error grows roughly with the SQUARE of distance. At one
  pixel of clicking noise, viewed 10 degrees off the normal: 0.4 cm at 1.5 m,
  1.8 cm at 2.6 m, 5.2 cm at 4 m, 15 cm at 6 m, 40 cm at 9 m. A rectangle
  that subtends few pixels constrains little.

  OBLIQUITY. Square-on is the badly conditioned end, because foreshortening
  is the signal. It costs a factor of about 1.8 at 2.6 m and 3.3 at 6 m --
  small near to, decisive far away.

  CLICKING. Error is very close to linear in corner noise: 0.6 cm per half
  pixel at 2.6 m. That is the budget any automatic detector has to meet.

Both of the first two are reasons to prefer several rectangles over one.
Section 4 measures that: two rectangles on perpendicular walls, seen
together from 4.95 m, place the camera to 1.5 cm -- better than ONE
rectangle manages at 4 m from any angle, and the ambiguity is gone outright.

Run --selftest first. It needs no camera and no measurements: a known
rectangle, a known camera pose, exact projection, then noise on the clicks.
It isolates the question the pivot actually asks -- is the GEOMETRY enough --
from every later question about detecting rectangles automatically. Read
table 2 as the accuracy budget any detector would have to meet.

Conventions
-----------
Corners are always given, clicked and stored in the order

    top-left, top-right, bottom-right, bottom-left

as seen by someone standing in front of the rectangle. Every other ordering
produces a pose that is quietly mirrored or rotated, which is easy to miss
and hard to debug, so the picker labels the corner it wants next.

R and t follow OpenCV: a room point X maps to the camera as R @ X + t, and
the camera centre in room coordinates is C = -R.T @ t.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
CALIB = os.path.join(HERE, "camera_calibration.npz")

CORNER_NAMES = ("top-left", "top-right", "bottom-right", "bottom-left")


# ══════════════════════════════════════════════════════════════════════
# Intrinsics
# ══════════════════════════════════════════════════════════════════════

def load_calibration(width, height, path=CALIB, verbose=True):
    """
    The real K if it has been measured, a flagged guess if it has not.

    A guessed focal length does not make the pose *noisy*, it makes it
    *wrong by a factor*: distance scales almost linearly with fx, so a 20%
    error in the guess puts the camera 20% too near or too far and no amount
    of careful clicking recovers it. Everything this script prints is
    therefore labelled with which of the two it used.

    If the calibration was taken at a different resolution than the image in
    hand, K is rescaled. That is exact for a plain resize and WRONG for a
    crop or a different sensor mode, so the aspect ratio is checked and a
    mismatch is reported rather than silently scaled.
    """
    if os.path.exists(path):
        d = np.load(path)
        K = np.asarray(d["K"], float).copy()
        dist = np.asarray(d["dist"], float).ravel()
        cw, ch = int(d["width"]), int(d["height"])
        if (cw, ch) != (width, height):
            ar_c, ar_i = cw / max(ch, 1), width / max(height, 1)
            if abs(ar_c - ar_i) > 0.02:
                if verbose:
                    print(f"  [WARN] calibration is {cw}x{ch} (aspect "
                          f"{ar_c:.3f}) but the image is {width}x{height} "
                          f"(aspect {ar_i:.3f}).")
                    print("         Different aspect ratios mean a crop or a "
                          "different sensor mode, and K cannot be rescaled")
                    print("         across that. Recalibrate through the same "
                          "source you are shooting with.")
            s = width / cw
            K[0, 0] *= s
            K[1, 1] *= s
            K[0, 2] *= s
            K[1, 2] *= s
            if verbose:
                print(f"  calibration rescaled {cw}x{ch} -> {width}x{height}")
        if verbose:
            print(f"  CALIBRATED   fx={K[0,0]:.1f} fy={K[1,1]:.1f} "
                  f"cx={K[0,2]:.1f} cy={K[1,2]:.1f}")
        return K, dist, True

    f = 0.9 * width
    K = np.array([[f, 0, width / 2.0], [0, f, height / 2.0], [0, 0, 1.0]])
    if verbose:
        print("  [UNCALIBRATED] no camera_calibration.npz — guessing "
              f"fx = fy = {f:.0f}")
        print("                 Distances below scale with this guess. Run")
        print("                 python3 calibrate_camera.py before believing "
              "any number in metres.")
    return K, np.zeros(5), False


# ══════════════════════════════════════════════════════════════════════
# The rectangle, in space
# ══════════════════════════════════════════════════════════════════════

def rect_in_own_plane(width_m, height_m):
    """
    A standalone rectangle, in the only frame available when it is alone.

    x runs right along the rectangle, y runs DOWN it, z comes out towards
    the viewer. y-down keeps the 3D ordering the same as the image ordering,
    which removes one place to get a sign wrong.
    """
    w, h = float(width_m), float(height_m)
    return np.array([[0.0, 0.0, 0.0],
                     [w,   0.0, 0.0],
                     [w,   h,   0.0],
                     [0.0, h,   0.0]])


def plane_frame(P):
    """
    An orthonormal frame for four nominally coplanar points.

    Returns (origin, M, local, flatness) where M's ROWS are the plane's x, y
    and normal axes, local = (P - origin) @ M.T has a near-zero third column,
    and flatness is the largest residual out of plane, in metres.

    Doing this explicitly rather than handing a general plane to OpenCV's
    planar solver means the planar case is entered deliberately and the
    departure from planarity is measured instead of assumed.
    """
    P = np.asarray(P, float)
    o = P[0]
    ex = P[1] - o
    ex = ex / max(np.linalg.norm(ex), 1e-12)
    v = P[3] - o
    n = np.cross(ex, v)
    n = n / max(np.linalg.norm(n), 1e-12)
    ey = np.cross(n, ex)
    M = np.stack([ex, ey, n])
    local = (P - o) @ M.T
    return o, M, local, float(np.abs(local[:, 2]).max())


def rectangle_report(P, name="rectangle"):
    """
    How rectangular are four hand-measured corners, really?

    Measurements taken with a tape against a skirting board are never exact,
    and a badly out-of-square quadrilateral produces a pose that is confidently
    wrong rather than obviously broken. This prints the departure so it can be
    judged, and does not refuse anything -- a door frame a centimetre out of
    true is still a perfectly good target.
    """
    P = np.asarray(P, float)
    e = [P[(i + 1) % 4] - P[i] for i in range(4)]
    L = [float(np.linalg.norm(x)) for x in e]
    angs = []
    for i in range(4):
        a, b = -e[i - 1], e[i]
        c = float(a @ b / max(np.linalg.norm(a) * np.linalg.norm(b), 1e-12))
        angs.append(np.degrees(np.arccos(np.clip(c, -1, 1))))
    _o, _M, _loc, flat = plane_frame(P)
    w_err = abs(L[0] - L[2]) * 100
    h_err = abs(L[1] - L[3]) * 100
    a_err = max(abs(a - 90.0) for a in angs)
    print(f"  {name}: {L[0]:.3f} x {L[1]:.3f} m   "
          f"opposite sides differ {w_err:.1f} / {h_err:.1f} cm   "
          f"worst angle {a_err:.1f} deg off square   "
          f"out of plane {flat*100:.2f} cm")
    if a_err > 6 or w_err > 4 or h_err > 4:
        print("     [WARN] this is not very rectangular. Re-measure, or the "
              "pose will be wrong in a way reprojection will not reveal.")
    return dict(sides=L, angles=angs, flatness=flat)


# ══════════════════════════════════════════════════════════════════════
# PnP
# ══════════════════════════════════════════════════════════════════════

def reproj_rms(P3, p2, K, dist, R, t):
    rvec, _ = cv2.Rodrigues(R)
    proj, _ = cv2.projectPoints(np.asarray(P3, float), rvec,
                                np.asarray(t, float).reshape(3, 1), K, dist)
    proj = proj.reshape(-1, 2)
    obs = np.asarray(p2, float).reshape(-1, 2)
    return float(np.sqrt(np.mean(np.sum((proj - obs) ** 2, axis=1)))), proj


def solve_planar(P3, p2, K, dist):
    """
    The single-rectangle case: return BOTH poses, best reprojection first.

    IPPE is an analytic planar solver and it returns the two-fold ambiguity
    honestly rather than picking one and hoping. The points are carried into
    their own plane first (see `plane_frame`) and the resulting pose is
    composed back out, so what comes back is expressed in the coordinates the
    caller handed in.

        X_cam = R_lc @ (M @ (X_room - o)) + t_lc
              = (R_lc @ M) @ X_room + (t_lc - R_lc @ M @ o)

    which is the composition performed below.
    """
    P3 = np.asarray(P3, float)
    o, M, local, flat = plane_frame(P3)
    obj = np.ascontiguousarray(
        np.column_stack([local[:, 0], local[:, 1],
                         np.zeros(len(local))]).astype(np.float64))
    img = np.ascontiguousarray(np.asarray(p2, float).reshape(-1, 1, 2))

    # The return arity of solvePnPGeneric differs between OpenCV versions
    # (4.x adds a reprojection-error array), so take it positionally rather
    # than pinning a shape that breaks on the next upgrade.
    res = cv2.solvePnPGeneric(obj, img, K, dist, flags=cv2.SOLVEPNP_IPPE)
    n, rvecs, tvecs = res[0], res[1], res[2]

    out = []
    for i in range(int(n)):
        R_lc, t_lc = _polish(obj, img, K, dist, rvecs[i], tvecs[i])
        R = R_lc @ M
        t = t_lc - R @ o
        rms, _proj = reproj_rms(P3, p2, K, dist, R, t)
        out.append((R, t, rms))
    out.sort(key=lambda s: s[2])

    # Deduplicate. IPPE always offers two candidates, but after the LM pass
    # the second frequently converges onto the first -- the "ambiguity" was
    # a poor initialisation rather than a second real minimum. Returning both
    # in that case fabricates a choice where none exists, and a metric that
    # then asks which was picked is scoring a coin flip. Distinct means
    # distinct enough to matter: a centimetre, or half a degree.
    keep = []
    for cand in out:
        if all(max(pose_gap(cand, k)[0] * 100, pose_gap(cand, k)[1] * 2)
               > 1.0 for k in keep):
            keep.append(cand)
    return keep, flat


def _polish(obj, img, K, dist, rvec, tvec):
    """
    Finish on the true reprojection error, whatever the solver started from.

    Every non-iterative PnP solver works in UNDISTORTED normalised
    coordinates, so it inherits whatever cv2.undistortPoints returns. That
    inversion is iterative and it diverges outside the region the distortion
    model was fitted on -- with a real calibration (k2 = -1.75, k3 = +4.12
    here) a point a few hundred pixels off the edge of the frame comes back
    as nonsense, and SQPNP then returns a pose 3 m out at 337 px residual
    while the iterative solver, which only ever projects FORWARD, is exact on
    the same data.

    Clicked corners are inside the image by construction, so this cannot
    normally arise. It arose while testing, from a synthetic pose whose
    corners fell off the frame, and the lesson generalises: a Levenberg-
    Marquardt pass over the real, distorted projection costs microseconds and
    removes the dependence on that inversion entirely.
    """
    try:
        rv, tv = cv2.solvePnPRefineLM(obj, img, K, dist,
                                      rvec.copy(), tvec.copy())
    except cv2.error:
        rv, tv = rvec, tvec
    R, _ = cv2.Rodrigues(rv)
    return R, tv.reshape(3)


def solve_general(P3, p2, K, dist):
    """
    Several rectangles, spanning more than one plane: one pose, no ambiguity.

    SQPNP is used rather than the iterative solver because it is global -- it
    needs no initial guess and cannot settle into the wrong basin, which
    matters precisely here, where the wrong basin is the flipped pose this
    file is about. It is then polished; see `_polish` for why.
    """
    P3 = np.asarray(P3, float)
    obj = np.ascontiguousarray(P3.reshape(-1, 1, 3))
    img = np.ascontiguousarray(np.asarray(p2, float).reshape(-1, 1, 2))
    ok, rvec, tvec = cv2.solvePnP(obj, img, K, dist, flags=cv2.SOLVEPNP_SQPNP)
    if not ok:
        return []
    R, t = _polish(obj, img, K, dist, rvec, tvec)
    rms, _proj = reproj_rms(P3, p2, K, dist, R, t)
    return [(R, t, rms)]


def pose_gap(a, b):
    """Separation between two candidate poses: metres apart, degrees apart."""
    Ra, ta = a[0], a[1]
    Rb, tb = b[0], b[1]
    Ca, Cb = -Ra.T @ ta, -Rb.T @ tb
    c = (np.trace(Ra @ Rb.T) - 1.0) / 2.0
    return float(np.linalg.norm(Ca - Cb)), \
        float(np.degrees(np.arccos(np.clip(c, -1, 1))))


# ══════════════════════════════════════════════════════════════════════
# Reporting
# ══════════════════════════════════════════════════════════════════════

def describe(R, t, P3, label, rms):
    """Where the camera is, in terms someone can check against the room."""
    C = -R.T @ t
    P3 = np.asarray(P3, float)
    centre = P3.reshape(-1, 3).mean(axis=0)
    _o, M, _l, _f = plane_frame(P3[:4])
    n = M[2]
    d = C - centre
    dist = float(np.linalg.norm(d))
    obliq = float(np.degrees(np.arccos(
        np.clip(abs(d @ n) / max(dist, 1e-12), 0, 1))))
    fwd = R[2]                         # camera's forward axis, in room coords
    print(f"  {label}")
    print(f"      camera centre     ({C[0]:+.3f}, {C[1]:+.3f}, {C[2]:+.3f}) m")
    print(f"      forward axis      ({fwd[0]:+.3f}, {fwd[1]:+.3f}, "
          f"{fwd[2]:+.3f})")
    print(f"      range to centre   {dist:.3f} m")
    print(f"      off the normal    {obliq:.1f} deg")
    print(f"      reprojection RMS  {rms:.2f} px")
    return dict(C=C, dist=dist, obliquity=obliq, rms=rms)


# ══════════════════════════════════════════════════════════════════════
# Drawing
# ══════════════════════════════════════════════════════════════════════

def draw_solution(img, P3, p2, K, dist, R, t, colour, depth=0.30,
                  axes=True):
    """
    Reproject, and extrude. A flat overlay hides a flipped pose; a box does
    not -- the wrong solution pushes its box through the wall.
    """
    out = img
    rms, proj = reproj_rms(P3, p2, K, dist, R, t)
    q = proj.astype(int)
    for i in range(0, len(q) - 3, 4):
        cv2.polylines(out, [q[i:i + 4].reshape(-1, 1, 2)], True, colour, 2,
                      cv2.LINE_AA)

    P = np.asarray(P3, float).reshape(-1, 3)[:4]
    _o, M, _l, _f = plane_frame(P)
    n = M[2]
    if (P.mean(axis=0) + n - (-R.T @ t)) @ n > 0:
        n = -n                                   # extrude away from the camera
    back = P + depth * n
    rv, _ = cv2.Rodrigues(R)
    bp, _ = cv2.projectPoints(back, rv, t.reshape(3, 1), K, dist)
    bp = bp.reshape(-1, 2).astype(int)
    faint = tuple(int(0.55 * c) for c in colour)
    cv2.polylines(out, [bp.reshape(-1, 1, 2)], True, faint, 1, cv2.LINE_AA)
    for a, b in zip(q[:4], bp):
        cv2.line(out, (int(a[0]), int(a[1])), (int(b[0]), int(b[1])),
                 faint, 1, cv2.LINE_AA)

    if axes:
        L = 0.25 * float(np.linalg.norm(P[1] - P[0]))
        o = P[0]
        pts = np.array([o, o + L * M[0], o + L * M[1], o + L * M[2]])
        ap, _ = cv2.projectPoints(pts, rv, t.reshape(3, 1), K, dist)
        ap = ap.reshape(-1, 2).astype(int)
        o2 = (int(ap[0][0]), int(ap[0][1]))
        for k, col in enumerate([(60, 60, 255), (60, 255, 60), (255, 160, 60)]):
            cv2.line(out, o2, (int(ap[k + 1][0]), int(ap[k + 1][1])), col, 2,
                     cv2.LINE_AA)
    return out, rms


# ══════════════════════════════════════════════════════════════════════
# Picking corners by hand
# ══════════════════════════════════════════════════════════════════════

def pick_corners(img, n_rect=1, names=None, refine=True, win="mark the rectangle"):
    """
    Click four corners per rectangle, in the documented order.

    A magnifier follows the cursor. That is not decoration: the self test
    below shows position error growing roughly linearly with clicking error,
    and a corner picked by eye at full-frame scale is easily three pixels out.
    Zooming costs nothing and buys most of that back.

    With `refine`, each click is then snapped by cv2.cornerSubPix, which pulls
    it onto the actual intensity corner when there is one within a few pixels.
    It is skipped silently where the neighbourhood has no corner to snap to,
    so a poster edge against a similar wall is simply left where it was put.
    """
    names = names or [f"rect {i+1}" for i in range(n_rect)]
    H, W = img.shape[:2]
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    pts, cur = [], [0, 0]
    state = {"done": False, "quit": False}

    def on_mouse(ev, x, y, _flags, _p):
        cur[0], cur[1] = x, y
        if ev == cv2.EVENT_LBUTTONDOWN and len(pts) < 4 * n_rect:
            p = np.array([[float(x), float(y)]], np.float32)
            if refine:
                try:
                    r = cv2.cornerSubPix(
                        gray, p.reshape(-1, 1, 2), (7, 7), (-1, -1),
                        (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER,
                         30, 0.01)).reshape(2)
                    if np.linalg.norm(r - p[0]) < 6.0:
                        p[0] = r
                except cv2.error:
                    pass
            pts.append((float(p[0][0]), float(p[0][1])))

    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(win, min(1500, W), int(min(1500, W) * H / W))
    cv2.setMouseCallback(win, on_mouse)

    PAL = [(60, 220, 255), (120, 255, 120), (255, 150, 90), (200, 140, 255)]

    while True:
        v = img.copy()
        for i, (x, y) in enumerate(pts):
            c = PAL[(i // 4) % len(PAL)]
            cv2.circle(v, (int(x), int(y)), 6, c, 2, cv2.LINE_AA)
            cv2.putText(v, str(i % 4), (int(x) + 9, int(y) - 9),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, c, 2)
            if i % 4:
                cv2.line(v, (int(pts[i-1][0]), int(pts[i-1][1])),
                         (int(x), int(y)), c, 1, cv2.LINE_AA)
            if i % 4 == 3:
                cv2.line(v, (int(x), int(y)),
                         (int(pts[i-3][0]), int(pts[i-3][1])), c, 1,
                         cv2.LINE_AA)

        k = len(pts)
        if k < 4 * n_rect:
            msg = f"{names[k // 4]}  —  click the {CORNER_NAMES[k % 4]}"
            col = (60, 220, 255)
        else:
            msg = "all corners marked — ENTER to solve"
            col = (120, 255, 120)
        cv2.rectangle(v, (0, 0), (W, 58), (24, 24, 24), -1)
        cv2.putText(v, msg, (16, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.85, col, 2)
        cv2.putText(v, "u undo | r reset | q quit", (16, H - 18),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (210, 210, 210), 1)

        # magnifier
        Z, R_ = 7, 26
        x0 = int(np.clip(cur[0] - R_, 0, W - 2 * R_))
        y0 = int(np.clip(cur[1] - R_, 0, H - 2 * R_))
        tile = cv2.resize(img[y0:y0 + 2 * R_, x0:x0 + 2 * R_],
                          (2 * R_ * Z, 2 * R_ * Z),
                          interpolation=cv2.INTER_NEAREST)
        th, tw = tile.shape[:2]
        cx, cy = (cur[0] - x0) * Z, (cur[1] - y0) * Z
        cv2.line(tile, (int(cx), 0), (int(cx), th), (0, 0, 255), 1)
        cv2.line(tile, (0, int(cy)), (tw, int(cy)), (0, 0, 255), 1)
        px, py = W - tw - 14, 72
        if px > 0 and py + th < H:
            v[py:py + th, px:px + tw] = tile
            cv2.rectangle(v, (px - 1, py - 1), (px + tw, py + th),
                          (200, 200, 200), 1)

        cv2.imshow(win, v)
        key = cv2.waitKey(16) & 0xFF
        if key == ord("q"):
            state["quit"] = True
            break
        if key == ord("u") and pts:
            pts.pop()
        if key == ord("r"):
            pts.clear()
        if key in (13, 10) and len(pts) == 4 * n_rect:
            break

    cv2.destroyWindow(win)
    if state["quit"] or len(pts) < 4 * n_rect:
        return None
    return np.array(pts, float)


# ══════════════════════════════════════════════════════════════════════
# The room model
# ══════════════════════════════════════════════════════════════════════

TEMPLATE = {
    "_note": [
        "Measure with a tape. Every corner is [x, y, z] in METRES, in one",
        "room frame you choose once -- a floor corner is the usual origin.",
        "Corner order is top-left, top-right, bottom-right, bottom-left as",
        "seen standing in front of the rectangle.",
        "",
        "Put at least two rectangles on DIFFERENT planes. One rectangle",
        "alone has a two-fold pose ambiguity that no amount of accuracy",
        "removes; a second plane removes it outright."
    ],
    "rectangles": [
        {"name": "door frame (wall y=0)",
         "corners_m": [[1.20, 0.0, 2.02], [2.02, 0.0, 2.02],
                       [2.02, 0.0, 0.00], [1.20, 0.0, 0.00]]},
        {"name": "poster (wall x=0)",
         "corners_m": [[0.0, 1.10, 1.95], [0.0, 1.70, 1.95],
                       [0.0, 1.70, 1.10], [0.0, 1.10, 1.10]]}
    ]
}


def load_room(path):
    with open(path, "r", encoding="utf-8") as f:
        d = json.load(f)
    rects = d["rectangles"]
    names = [r.get("name", f"rect {i+1}") for i, r in enumerate(rects)]
    P = [np.asarray(r["corners_m"], float).reshape(4, 3) for r in rects]
    return names, P


def planes_span(Ps):
    """Do these rectangles lie on more than one plane? The ambiguity hinges on it."""
    ns = []
    for P in Ps:
        _o, M, _l, _f = plane_frame(P)
        ns.append(M[2])
    for i in range(len(ns)):
        for j in range(i + 1, len(ns)):
            if abs(float(ns[i] @ ns[j])) < 0.94:      # ~20 deg apart
                return True
    return False


# ══════════════════════════════════════════════════════════════════════
# Self test
# ══════════════════════════════════════════════════════════════════════

def _synth_pose(centre_target, dist, az_deg, el_deg, normal, up=(0, 0, 1)):
    """Place a camera `dist` from a target, `az` off its normal, looking at it."""
    n = np.asarray(normal, float)
    n = n / np.linalg.norm(n)
    up = np.asarray(up, float)
    side = np.cross(up, n)
    side = side / max(np.linalg.norm(side), 1e-12)
    a, e = np.radians(az_deg), np.radians(el_deg)
    d = np.cos(e) * (np.cos(a) * n + np.sin(a) * side) + np.sin(e) * up
    C = np.asarray(centre_target, float) + dist * d / np.linalg.norm(d)
    fwd = np.asarray(centre_target, float) - C
    fwd = fwd / np.linalg.norm(fwd)
    right = np.cross(fwd, up)
    right = right / max(np.linalg.norm(right), 1e-12)
    down = np.cross(fwd, right)
    R = np.stack([right, down, fwd])
    return R, -R @ C


def selftest(seed=0):
    """
    Does PnP place the camera from four corners, and how accurately?

    Everything here is synthetic on purpose: a known rectangle, a known
    camera, exact projection, then noise added to the clicks. That isolates
    the question the pivot actually asks -- is the GEOMETRY sufficient -- from
    every downstream question about detecting rectangles in real images. If
    this fails, no detector helps.
    """
    rng = np.random.default_rng(seed)
    W, H = 1920, 1080
    K = np.array([[1450.0, 0, 958.0], [0, 1450.0, 542.0], [0, 0, 1.0]])
    dist = np.zeros(5)

    # A door-sized rectangle on the wall y = 0, upright, z up.
    door = np.array([[1.20, 0.0, 2.02], [2.02, 0.0, 2.02],
                     [2.02, 0.0, 0.00], [1.20, 0.0, 0.00]])
    door_c = door.mean(axis=0)
    door_n = np.array([0.0, 1.0, 0.0])

    # A second rectangle on a perpendicular wall x = 0.
    post = np.array([[0.0, 1.10, 1.95], [0.0, 1.70, 1.95],
                     [0.0, 1.70, 1.10], [0.0, 1.10, 1.10]])

    def shoot(P, R, t, noise):
        rv, _ = cv2.Rodrigues(R)
        p, _ = cv2.projectPoints(P, rv, t.reshape(3, 1), K, dist)
        p = p.reshape(-1, 2)
        if noise > 0:
            p = p + rng.normal(0, noise, p.shape)
        return p

    print("=" * 72)
    print("  SELF TEST — a rectangle of known size, a camera of known pose")
    print("=" * 72)
    print(f"  target   {np.linalg.norm(door[1]-door[0]):.2f} x "
          f"{np.linalg.norm(door[2]-door[1]):.2f} m door frame")
    print(f"  camera   {W}x{H}, fx {K[0,0]:.0f}  "
          f"({2*np.degrees(np.arctan(W/(2*K[0,0]))):.0f} deg horizontal)")

    # ── 1. exact, no noise ────────────────────────────────────────────
    R0, t0 = _synth_pose(door_c, 2.60, 28.0, -6.0, door_n)
    C0 = -R0.T @ t0
    p = shoot(door, R0, t0, 0.0)
    sols, flat = solve_planar(door, p, K, dist)
    print()
    print("  1. EXACT CORNERS, one rectangle")
    print(f"     true camera centre ({C0[0]:+.3f}, {C0[1]:+.3f}, "
          f"{C0[2]:+.3f}) m")
    for i, (R, t, rms) in enumerate(sols):
        C = -R.T @ t
        err = np.linalg.norm(C - C0)
        print(f"     solution {i+1}:  err {err*100:7.2f} cm   "
              f"RMS {rms:.3f} px   "
              f"centre ({C[0]:+.3f}, {C[1]:+.3f}, {C[2]:+.3f})")
    ok_exact = np.linalg.norm(-sols[0][0].T @ sols[0][1] - C0) < 0.005
    print(f"     -> the geometry is sufficient: "
          f"{'YES' if ok_exact else 'NO'}")
    print(f"     -> distinct solutions after refinement: {len(sols)}")
    if len(sols) > 1:
        dm, dd = pose_gap(sols[0], sols[1])
        print(f"        the second is {dm*100:.0f} cm and {dd:.0f} deg away, "
              f"at {sols[1][2]:.3f} px against {sols[0][2]:.3f}")
    else:
        print("        IPPE's second candidate converged onto the first, so")
        print("        there is nothing here to be ambiguous about.")

    # ── 2. how accurately must corners be clicked? ────────────────────
    print()
    print("  2. CLICKING NOISE, one rectangle at 2.6 m, 28 deg off normal,")
    print("     200 trials each.")
    print()
    print("     noise px | error of the pose you would ACTUALLY take (cm)")
    print("              |  median      90th      worst   | ambiguity cost")
    print("     ---------+--------------------------------+---------------")
    for noise in (0.0, 0.5, 1.0, 2.0, 3.0, 5.0):
        taken, bad = [], 0
        for _ in range(200):
            q = shoot(door, R0, t0, noise)
            s, _f = solve_planar(door, q, K, dist)
            e = [float(np.linalg.norm(-R.T @ t - C0)) for R, t, _ in s]
            taken.append(e[0])              # e[0] is the lowest-residual pose
            if e[0] - min(e) > 0.05:
                bad += 1
        taken = np.array(taken) * 100
        print(f"     {noise:6.1f}   | {np.median(taken):7.2f}  "
              f"{np.percentile(taken,90):8.2f}  {taken.max():8.2f}   |"
              f" {100.0*bad/200:5.1f}%")
    print()
    print("     The error reported is the pose the script would HAND YOU --")
    print("     lowest reprojection residual -- not the best of the")
    print("     candidates, so nothing here is flattered by hindsight. The")
    print("     last column is how often taking the lowest residual cost more")
    print("     than 5 cm against the better candidate: that is the ambiguity")
    print("     priced in the only units that matter.")

    # ── 3. range and obliquity, which is what actually binds ──────────
    print()
    print("  3. RANGE AND VIEWING ANGLE, one rectangle, 1.0 px noise,")
    print("     200 trials each.")
    print()
    print("     range  off-normal | error of the pose taken (cm) | ambiguity")
    print("                       |   median         90th       |   cost")
    print("     ------------------+-----------------------------+----------")
    risky = []
    for rng_m in (1.5, 2.6, 4.0, 6.0, 9.0):
        for az in (10.0, 30.0, 50.0):
            R1, t1 = _synth_pose(door_c, rng_m, az, -6.0, door_n)
            C1 = -R1.T @ t1
            taken, bad = [], 0
            for _ in range(200):
                q = shoot(door, R1, t1, 1.0)
                s, _f = solve_planar(door, q, K, dist)
                e = [float(np.linalg.norm(-R.T @ t - C1)) for R, t, _ in s]
                taken.append(e[0])
                if e[0] - min(e) > 0.05:
                    bad += 1
            taken = np.array(taken) * 100
            if bad:
                risky.append((rng_m, az, 100.0 * bad / 200))
            print(f"     {rng_m:4.1f} m  {az:6.0f}     | "
                  f"{np.median(taken):8.2f}     {np.percentile(taken,90):8.2f}"
                  f"    | {100.0*bad/200:5.1f}%")
    print()
    print("     ACCURACY is set by range and obliquity. Error grows roughly")
    print("     as the SQUARE of range, and square-on is the badly")
    print("     conditioned end -- foreshortening is the signal, so a view")
    print("     with none carries little. At 1.5 m it barely matters; past")
    print("     4 m, standing square-on costs more than doubling the range.")
    print()
    print("     THE AMBIGUITY is close to a non-event at room scale. After")
    print("     refinement IPPE's second candidate either converges onto the")
    print("     first or reprojects clearly worse, so taking the lower")
    print("     residual is safe: it is a WEAK-PERSPECTIVE degeneracy, and a")
    print("     2 m door across a room is nowhere near that limit. Where it")
    print("     did cost anything at all:")
    if risky:
        for rng_m, az, pc in risky:
            print(f"        {rng_m:.1f} m at {az:.0f} deg off normal -> "
                  f"{pc:.1f}% of poses cost >5 cm")
        print("     -- the far, square-on corner of the sweep, which is also")
        print("     where the pose is worthless for other reasons. Expect it")
        print("     to matter for a small target or a narrow lens, neither of")
        print("     which describes this room.")
    else:
        print("        nowhere in this sweep.")

    # ── 4. two rectangles on different planes ─────────────────────────
    print()
    print("  4. TWO RECTANGLES ON DIFFERENT PLANES, 1.0 px noise")
    # Both walls in one shot means standing back and off to one side. This
    # pose was picked by searching for one that keeps all eight corners
    # inside the frame with a margin -- see the in-frame assertion below,
    # which exists because the first version of this test did NOT, and a
    # corner several hundred pixels off the edge silently broke the solver.
    R2, t2 = _synth_pose(np.array([1.0, 1.4, 1.5]), 4.2, 30.0, 10.0,
                         np.array([0.6, 0.8, 0.0]))
    C2 = -R2.T @ t2
    P_all = np.vstack([door, post])
    clean = shoot(P_all, R2, t2, 0.0)
    inside = ((clean[:, 0] >= 0) & (clean[:, 0] < W) &
              (clean[:, 1] >= 0) & (clean[:, 1] < H)).all()
    print(f"     all 8 corners in frame: {inside}")
    if not inside:
        print("     [BUG] the test pose puts corners off the frame; the")
        print("           numbers below would not mean anything.")
    errs, single = [], 0
    for _ in range(200):
        q = shoot(P_all, R2, t2, 1.0)
        s = solve_general(P_all, q, K, dist)
        if s:
            single += 1
            errs.append(float(np.linalg.norm(-s[0][0].T @ s[0][1] - C2)))
    errs = np.array(errs) * 100
    print(f"     range to the room : {np.linalg.norm(C2 - P_all.mean(0)):.2f} m"
          f"  (both walls have to fit in one frame)")
    print(f"     spans two planes  : {planes_span([door, post])}")
    print(f"     position err      : median {np.median(errs):.2f} cm, "
          f"90th {np.percentile(errs,90):.2f} cm")
    print(f"     solutions returned: 1 in {single}/200 "
          f"(the ambiguity is gone)")
    print("     Compare against table 3 at a comparable range: two planes")
    print("     buy accuracy as well as uniqueness.")

    print()
    print("=" * 72)
    print("  VERDICT")
    print("=" * 72)
    print("  The geometry is sufficient: exact corners give the exact pose.")
    print()
    print("  The planar ambiguity is NOT the obstacle it is usually described")
    print("  as, at this scale. A door-sized rectangle through a 67 degree")
    print("  lens is far from the weak-perspective limit, so the wrong pose")
    print("  reprojects badly and the lower residual was correct essentially")
    print("  always. It would matter for a small target, a long lens, or a")
    print("  range past roughly 9 m.")
    print()
    print("  What binds instead is range and obliquity. Read table 2 as the")
    print("  accuracy budget a detector must meet, and table 3 as where the")
    print("  camera has to be standing for that budget to buy anything.")
    print("  Several rectangles help on both counts -- table 4.")
    print("=" * 72)
    return 0 if ok_exact else 1


# ══════════════════════════════════════════════════════════════════════

def grab_frame(src):
    """
    One frozen frame from a camera index or a stream URL.

    The conversion below is not cosmetic. A webcam is an INTEGER index into
    an OS device list; a phone arrives as an MJPEG URL and is a string. A
    string "0" coming straight from argparse is neither, and `open_camera`
    honours an index only when it really is an int -- handed "0" it takes
    the search path instead, which on a laptop opens the built-in webcam
    pointing at your face rather than the camera you calibrated. Nothing
    raises; you simply get the wrong camera and a pose scaled by the wrong
    focal length.
    """
    try:
        from main_tracker import camera_source, open_camera
        src = camera_source(src)
        cap, idx = open_camera(src)
    except Exception:
        s = str(src).strip()
        cap = cv2.VideoCapture(int(s) if s.lstrip("-").isdigit() else s)
        idx = src
    if cap is None or not cap.isOpened():
        print("[ERROR] no working camera.")
        return None
    print(f"  camera {idx} — SPACE to freeze the frame, q to quit")
    win = "live — SPACE to freeze"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    shot = None
    while True:
        ok, f = cap.read()
        if not ok:
            break
        v = f.copy()
        cv2.putText(v, "SPACE freeze | q quit", (16, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (60, 220, 255), 2)
        cv2.imshow(win, v)
        k = cv2.waitKey(1) & 0xFF
        if k == ord(" "):
            shot = f.copy()
            break
        if k == ord("q"):
            break
    cap.release()
    cv2.destroyWindow(win)
    return shot


def main():
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--image", help="a still to mark up")
    ap.add_argument("--camera", help="camera index or stream URL; "
                                     "SPACE freezes a frame")
    ap.add_argument("--size", nargs=2, type=float, metavar=("W", "H"),
                    help="one rectangle, width and height in metres. The pose "
                         "comes back in the rectangle's own frame.")
    ap.add_argument("--room", help="a room model JSON: several rectangles in "
                                   "real room coordinates")
    ap.add_argument("--make-template", action="store_true",
                    help="write room_rects.json to fill in with tape "
                         "measurements")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--no-refine", action="store_true",
                    help="do not snap clicks to the nearest intensity corner")
    ap.add_argument("--out", default="rect_pnp_result",
                    help="basename for the annotated image and the .npz")
    args = ap.parse_args()

    if args.selftest:
        return selftest()

    if args.make_template:
        p = os.path.join(HERE, "room_rects.json")
        with open(p, "w", encoding="utf-8") as f:
            json.dump(TEMPLATE, f, indent=2, ensure_ascii=False)
        print(f"  wrote {p}")
        print("  Replace the numbers with your own tape measurements, then:")
        print("      python3 rect_pnp.py --image shot.jpg --room "
              "room_rects.json")
        return 0

    if not args.size and not args.room:
        print("Give either --size W H (one rectangle) or --room model.json "
              "(several).")
        print("Or start with:  python3 rect_pnp.py --selftest")
        return 1

    # ── the image ─────────────────────────────────────────────────────
    if args.image:
        img = cv2.imread(args.image)
        if img is None:
            print(f"[ERROR] cannot read {args.image}")
            return 1
    elif args.camera:
        img = grab_frame(args.camera)
        if img is None:
            return 1
    else:
        print("Need --image or --camera.")
        return 1
    H, W = img.shape[:2]
    print()
    print(f"  image {W}x{H}")
    K, dist, calibrated = load_calibration(W, H)

    # ── the model ─────────────────────────────────────────────────────
    if args.room:
        names, Ps = load_room(args.room)
        print()
        for nm, P in zip(names, Ps):
            rectangle_report(P, nm)
        multi_plane = planes_span(Ps)
        print(f"  rectangles span more than one plane: {multi_plane}")
        if not multi_plane:
            print("     [WARN] all of them are coplanar, so the two-fold")
            print("            ambiguity is still present. Add a rectangle on")
            print("            another wall, or on the floor.")
    else:
        names = ["rectangle"]
        Ps = [rect_in_own_plane(*args.size)]
        multi_plane = False
        print()
        rectangle_report(Ps[0], "rectangle")
        print("  one rectangle: the pose is in ITS frame, x right along it,")
        print("  y down it, z out of the wall towards you.")

    # ── the clicks ────────────────────────────────────────────────────
    print()
    pts = pick_corners(img, n_rect=len(Ps), names=names,
                       refine=not args.no_refine)
    if pts is None:
        print("  cancelled.")
        return 1

    P3 = np.vstack(Ps)

    # ── solve ─────────────────────────────────────────────────────────
    print()
    print("=" * 72)
    print("  RESULT" + ("" if calibrated else "   [scale is a GUESS — "
                                              "see the warning above]"))
    print("=" * 72)
    if len(Ps) == 1:
        sols, flat = solve_planar(P3, pts, K, dist)
    else:
        sols = solve_general(P3, pts, K, dist)
        flat = 0.0
    if not sols:
        print("  PnP failed.")
        return 1

    for i, (R, t, rms) in enumerate(sols):
        describe(R, t, P3, f"solution {i+1} of {len(sols)}", rms)
        print()

    if len(sols) > 1:
        dm, dd = pose_gap(sols[0], sols[1])
        print(f"  THE TWO SOLUTIONS ARE {dm*100:.1f} cm AND {dd:.1f} deg "
              f"APART.")
        print(f"  Reprojection: {sols[0][2]:.2f} px against "
              f"{sols[1][2]:.2f} px.")
        if abs(sols[0][2] - sols[1][2]) < 0.5:
            print("  That difference is too small to choose on. This is the")
            print("  planar ambiguity, not a bug. Mark a second rectangle on")
            print("  another plane -- see --make-template.")
        print()

    # ── show and save ─────────────────────────────────────────────────
    v = img.copy()
    cols = [(90, 255, 120), (80, 140, 255)]
    for i, (R, t, _rms) in enumerate(sols[:2]):
        draw_solution(v, P3, pts, K, dist, R, t, cols[i % 2],
                      axes=(i == 0))
    for x, y in pts:
        cv2.circle(v, (int(x), int(y)), 5, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.rectangle(v, (0, 0), (W, 34), (24, 24, 24), -1)
    lab = "green = best reprojection"
    if len(sols) > 1:
        lab += "   |   orange = the other planar solution"
    lab += "   |   white = your clicks"
    cv2.putText(v, lab, (14, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.62,
                (230, 230, 230), 1)

    png = os.path.join(HERE, args.out + ".png")
    npz = os.path.join(HERE, args.out + ".npz")
    cv2.imwrite(png, v)
    np.savez(npz,
             corners_2d=pts, corners_3d=P3, K=K, dist=dist,
             calibrated=calibrated,
             R=np.stack([s[0] for s in sols]),
             t=np.stack([s[1] for s in sols]),
             rms=np.array([s[2] for s in sols]),
             names=np.array(names))
    print(f"  wrote {png}")
    print(f"  wrote {npz}")
    print()
    print("  Look at the overlay before believing the numbers. The box is")
    print("  extruded through the wall on purpose: a right pose keeps it")
    print("  square against the surface and a flipped one visibly shears it,")
    print("  which is the quickest check available on a real photograph,")
    print("  where there is no ground truth to compare against.")

    win = "result — any key to close"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(win, min(1500, W), int(min(1500, W) * H / W))
    cv2.imshow(win, v)
    cv2.waitKey(0)
    cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    sys.exit(main())
