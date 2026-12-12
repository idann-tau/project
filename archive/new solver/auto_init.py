#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
auto_init.py — find the camera pose in the room with NO clicking at all.

    python3 "new solver/auto_init.py" --image frame.png --model room.json \
            --calib camera_calibration.npz

Why this file exists
--------------------
Everything else in this project needs a human to say which image line is
which model edge. `mark_edges.py` asks you to click them; `solve_from_edges`
then has the correspondence it needs. That is fine for a measurement, and it
is how the 11.4 cm result was obtained -- but it cannot run per frame, and a
live tracker has to start somehow.

`init_by_search` already searched over poses, but it scored each one with
`line_cost`, which needs the same correspondence. So it could not bootstrap
either. The thing that was missing is a score that needs no correspondence.

The score used here
-------------------
Oriented chamfer matching. Rasterise the detected segments into a handful of
orientation channels, distance-transform each channel once, and then score a
candidate pose by projecting the model edges and asking, for points along
each edge, how far the nearest detected line *of about the same direction*
is. That is one bilinear lookup per sample, so thousands of poses cost what
a single `agreement` call costs.

The orientation channels matter. Plain chamfer -- distance to the nearest
edge pixel of any direction -- is happy to park a model edge on top of a
line crossing it at right angles, and in a room full of perpendicular
structure that is a very easy way to be confidently wrong. Splitting by
direction removes most of those false matches for the price of a few more
distance transforms.

Two things this does NOT claim
-----------------------------
It is not more accurate than clicking. The chamfer score is deliberately
coarse -- truncated, sampled, binned by angle -- so it finds the basin, and
then `edge_fit.refine` does the actual fitting. The accuracy you get is
refine's accuracy, which the project measured at about 11 cm, not better.

It is not guaranteed. A room has symmetries, and a pose reflected across the
room's mid-plane can explain the same lines. The function therefore returns
a ranked list with its scores, so the caller can see whether the winner won
by a margin or by a hair -- the self-test below reports exactly that.
"""

from __future__ import annotations

import argparse
import math
import os
import sys
import time

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
for p in (HERE, os.path.dirname(HERE)):
    if p not in sys.path:
        sys.path.insert(0, p)

N_ORIENT = 8          # orientation channels; lines are undirected, so 0..180
TRUNC_PX = 24.0       # distances beyond this count as "no support"
SAMPLES_PER_EDGE = 12


# --------------------------------------------------------------------------
# the distance transform
# --------------------------------------------------------------------------

def oriented_dt(segs, W, H, n_orient=N_ORIENT, trunc=TRUNC_PX):
    """
    One distance transform per orientation band.

    Returns an (n_orient, H, W) float32 array where entry [k, y, x] is the
    distance from (x, y) to the nearest detected segment whose direction
    falls in band k, clipped at `trunc`.

    A segment is drawn into its own band and also into the two neighbouring
    bands. Without that, a model edge predicted at 22.4 deg and an image line
    at 22.6 deg can land either side of a bin boundary and score as if they
    were unrelated, which makes the cost surface jump for no physical
    reason.
    """
    dt = np.empty((n_orient, H, W), np.float32)
    masks = [np.zeros((H, W), np.uint8) for _ in range(n_orient)]
    if len(segs):
        ang = np.degrees(np.arctan2(segs[:, 3] - segs[:, 1],
                                    segs[:, 2] - segs[:, 0])) % 180.0
        band = np.floor(ang / (180.0 / n_orient)).astype(int) % n_orient
        for s, b in zip(segs, band):
            p = (int(round(s[0])), int(round(s[1])))
            q = (int(round(s[2])), int(round(s[3])))
            for d in (-1, 0, 1):
                cv2.line(masks[(b + d) % n_orient], p, q, 255, 1,
                         cv2.LINE_8)
    for k in range(n_orient):
        if masks[k].any():
            d = cv2.distanceTransform(255 - masks[k], cv2.DIST_L2, 3)
        else:
            d = np.full((H, W), trunc, np.float32)
        np.minimum(d, trunc, out=d)
        dt[k] = d
    return dt


def _sample_points(A, B, n=SAMPLES_PER_EDGE):
    """Points along each model edge, as one flat array plus an index."""
    w = np.linspace(0.12, 0.88, n)[None, :, None]
    P = A[:, None, :] * (1 - w) + B[:, None, :] * w
    return P.reshape(-1, 3)


def chamfer_score(A, B, R, t, K, dist, dt, W, H,
                  n=SAMPLES_PER_EDGE, trunc=TRUNC_PX):
    """
    Mean truncated oriented-chamfer distance over the visible model edges.

    Edges behind the camera, or projecting outside the frame, are not
    evidence against a pose -- the room is bigger than the field of view, so
    most edges are legitimately absent. They are excluded, and the score is
    the mean over what remains, with a penalty if almost nothing remains so
    that a pose staring at a blank wall cannot win by having no obligations.
    """
    ne = len(A)
    P = _sample_points(A, B, n)
    Pc = (R @ P.T).T + t
    ok = Pc[:, 2] > 0.05
    uv = np.full((len(P), 2), np.nan)
    if ok.any():
        pr, _ = cv2.projectPoints(P[ok], cv2.Rodrigues(R)[0], t, K, dist)
        uv[ok] = pr.reshape(-1, 2)
    uv = uv.reshape(ne, n, 2)

    # direction of each edge in the image, from its own endpoints
    e0, e1 = uv[:, 0, :], uv[:, -1, :]
    d = e1 - e0
    ang = np.degrees(np.arctan2(d[:, 1], d[:, 0])) % 180.0
    ang = np.nan_to_num(ang, nan=0.0, posinf=0.0, neginf=0.0)
    band = np.floor(ang / (180.0 / dt.shape[0])).astype(np.int64)
    band = np.clip(band, 0, dt.shape[0] - 1)

    x = uv[:, :, 0]
    y = uv[:, :, 1]
    inside = (np.isfinite(x) & np.isfinite(y) &
              (x >= 0) & (x < W - 1) & (y >= 0) & (y < H - 1))
    per_edge = np.full(ne, np.nan)
    xi = np.clip(np.nan_to_num(x), 0, W - 1).astype(np.int64)
    yi = np.clip(np.nan_to_num(y), 0, H - 1).astype(np.int64)
    for i in range(ne):
        m = inside[i]
        if m.sum() < max(3, n // 3):
            continue
        per_edge[i] = dt[band[i], yi[i][m], xi[i][m]].mean()

    vis = np.isfinite(per_edge)
    nv = int(vis.sum())
    if nv < 4:
        return trunc * 2.0, nv
    return float(per_edge[vis].mean()), nv


# --------------------------------------------------------------------------
# the search
# --------------------------------------------------------------------------

def _look_at(C, target, up=(0, 0, 1)):
    f = np.asarray(target, float) - np.asarray(C, float)
    f /= np.linalg.norm(f)
    up = np.asarray(up, float)
    r = np.cross(f, up)
    if np.linalg.norm(r) < 1e-8:
        r = np.cross(f, np.array([1.0, 0, 0]))
    r /= np.linalg.norm(r)
    d = np.cross(r, f)
    R = np.stack([r, d, f])
    return R, -R @ np.asarray(C, float)


def _pose(C, yaw_deg, pitch_deg):
    y, p = math.radians(yaw_deg), math.radians(pitch_deg)
    d = np.array([math.cos(p) * math.cos(y),
                  math.cos(p) * math.sin(y),
                  math.sin(p)])
    return _look_at(C, np.asarray(C, float) + d)


def auto_init(model, K, dist, segs, W, H, room,
              step=0.45, yaws=24, pitches=(-20.0, -8.0, 4.0),
              eyes=(1.2, 1.6), keep=8, verbose=True):
    """
    Pose from an image and a room model, with no correspondence given.

    Coarse chamfer sweep over the room, then `edge_fit.refine` on the best
    few candidates, then rank what comes back by `agreement` -- the same
    health metric the rest of the project uses, so the number reported here
    means the same thing it means everywhere else.

    Returns (R, t, report) where report lists the survivors with their
    agreement in px, best first, so the margin is visible.
    """
    import edge_fit as ef

    A, B, _lab = ef.model_edges(model)
    A, B = np.asarray(A, float), np.asarray(B, float)
    L, Wr, Hr = room

    t0 = time.perf_counter()
    dt = oriented_dt(segs, W, H)
    t_dt = time.perf_counter() - t0

    cand = []
    t0 = time.perf_counter()
    for x in np.arange(0.4, L - 0.25, step):
        for y in np.arange(0.4, Wr - 0.25, step):
            for z in eyes:
                C = np.array([x, y, z])
                for yaw in np.linspace(0, 360, yaws, endpoint=False):
                    for pit in pitches:
                        R, t = _pose(C, yaw, pit)
                        s, nv = chamfer_score(A, B, R, t, K, dist, dt, W, H)
                        cand.append((s, nv, R, t))
    t_sweep = time.perf_counter() - t0
    cand.sort(key=lambda c: c[0])

    # spread the shortlist out: the top of a chamfer list is usually the same
    # pose jittered, and refining eight copies of one hypothesis tests one
    # hypothesis.
    picked = []
    for s, nv, R, t in cand:
        C = -R.T @ t
        if all(np.linalg.norm(C - (-r.T @ tt)) > 0.5 for _, _, r, tt in picked):
            picked.append((s, nv, R, t))
        if len(picked) >= keep:
            break

    t0 = time.perf_counter()
    out = []
    for s, nv, R, t in picked:
        try:
            Rr, tr, _ = ef.refine(model, R, t, K, dist, segs, W, H,
                                  verbose=False)
            ag, rows = ef.agreement(model, Rr, tr, K, dist, segs, W, H)
        except Exception:
            continue
        if not np.isfinite(ag):
            continue
        out.append((ag, len(rows), s, Rr, tr))
    t_ref = time.perf_counter() - t0
    out.sort(key=lambda c: c[0])

    if verbose:
        print(f"    chamfer DT {t_dt*1000:.0f} ms, sweep {len(cand)} poses "
              f"{t_sweep*1000:.0f} ms, refined {len(picked)} "
              f"{t_ref*1000:.0f} ms")
        print(f"     rank | agreement | edges | chamfer | position (m)")
        print(f"     -----+-----------+-------+---------+-------------")
        for i, (ag, nsup, s, Rr, tr) in enumerate(out[:5]):
            C = -Rr.T @ tr
            print(f"     {i+1:4d} | {ag:7.1f}px | {nsup:5d} | {s:6.1f}  | "
                  f"({C[0]:5.2f},{C[1]:5.2f},{C[2]:5.2f})")

    if not out:
        return None, None, []
    ag, nsup, s, R, t = out[0]
    report = [(a, n, -r.T @ tt) for a, n, _s, r, tt in out]
    return R, t, report


# --------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--image", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--calib", default=None)
    ap.add_argument("--scale", type=float, default=1.0,
                    help="detect on a downscaled copy (0.5 is ~2.3x faster "
                         "at no measured accuracy cost)")
    ap.add_argument("--save", default=None)
    args = ap.parse_args()

    from room_model import RoomModel
    import edge_fit as ef
    from rect_pnp import load_calibration

    m = RoomModel.load(args.model)
    img = cv2.imread(args.image)
    if img is None:
        print(f"[ERROR] cannot read {args.image}")
        return 1
    H, W = img.shape[:2]
    kw = {"path": args.calib} if args.calib else {}
    K, dist, ok = load_calibration(W, H, verbose=False, **kw)
    if not ok:
        print("[WARN] no calibration — the answer will be meaningless")

    s = args.scale
    if s != 1.0:
        img_d = cv2.resize(img, (int(W * s), int(H * s)),
                           interpolation=cv2.INTER_AREA)
        Ks = K.copy()
        Ks[:2] *= s
    else:
        img_d, Ks = img, K
    Hd, Wd = img_d.shape[:2]

    segs, how = ef.detect_segments(img_d, max(8.0, 15.0 * s))
    print(f"\n  {os.path.basename(args.image)}  {W}x{H}"
          f"{'' if s == 1 else f' -> {Wd}x{Hd}'}   {how}: {len(segs)} segments")
    print(f"\n  searching the whole room, no clicks:")

    R, t, rep = auto_init(m, Ks, dist, segs, Wd, Hd, m.room)
    if R is None:
        print("\n  [FAIL] no pose survived. Is the model the right room?")
        return 1

    print()
    from room_model import print_6dof
    print_6dof(R, t, m)
    if len(rep) > 1:
        margin = rep[1][0] - rep[0][0]
        print(f"\n  margin over the runner-up: {margin:.1f} px "
              f"({'clear' if margin > 3 else 'NARROW — check the overlay'})")
        d = np.linalg.norm(rep[0][2] - rep[1][2])
        print(f"  runner-up sits {d*100:.0f} cm away")

    if args.save:
        from room_model import overlay, draw_6dof
        vis = ef.draw_segments(img_d, segs) if hasattr(ef, "draw_segments") \
            else img_d.copy()
        vis = overlay(vis, m, R, t, Ks, dist)
        vis = draw_6dof(vis, R, t, m)
        cv2.imwrite(args.save, vis)
        print(f"\n  wrote {args.save}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
