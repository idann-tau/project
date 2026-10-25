#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
vp_init.py — bootstrap the pose with NO clicking, using the room's own axes.

    python3 "new solver/vp_init.py" --image frame.png --model room.json \
            --calib camera_calibration.npz

Why this exists, and why the previous attempt failed
----------------------------------------------------
`auto_init.py` searches the whole room with a correspondence-free chamfer
score. Measured on the three laser-checked frames it landed 85 to 182 cm
out, and the right answer was not even in its shortlist. The reason was
arithmetic, not a bug: `edge_fit.refine` recovers from a start 7 cm away and
fails from 14 cm, so the search grid has to be finer than ~10 cm, and over
six degrees of freedom that is about 113,000 poses for this bedroom and far
more for a larger room.

Of those six, three are rotation -- and rotation is what makes the count
explode, because it multiplies every position. So the question is whether
rotation can be had without searching for it.

In a room it can. Walls, floor, ceiling, door frames, window frames, bed
frames: almost every straight line in a built room runs along one of three
mutually perpendicular directions. That is the Manhattan-world assumption,
and it is not an approximation here -- the model is literally a set of boxes
and wall rectangles aligned to the room axes. Parallel 3D lines project to
lines meeting at a vanishing point, so the three families of parallel lines
give three vanishing points, and with a calibrated camera each vanishing
point gives the direction of one room axis in camera coordinates.

Three orthogonal directions ARE the rotation. What is left is translation:
three degrees of freedom, a grid over a room, which is thousands of poses
rather than hundreds of thousands.

What is still ambiguous
-----------------------
A vanishing point gives an axis, not which axis, and not which end. That
leaves the 24 rotations of a cube. Two things cut it down. The camera is
roughly upright, so the room's vertical axis must appear near-vertical in
the image and point up, which removes most of them. And the survivors are
cheap to test: each is one translation sweep, and the chamfer score decides
between them on evidence.

What this does NOT fix
----------------------
It cannot invent structure that is not in the picture. A frame showing one
blank wall has one or two line families, not three, and then the rotation is
underdetermined and this returns nothing rather than guessing. The function
reports how many families it found, so the caller can tell the difference
between "no pose" and "not enough lines to try".
"""

from __future__ import annotations

import argparse
import os
import sys
import time

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
for p in (HERE, os.path.dirname(HERE)):
    if p not in sys.path:
        sys.path.insert(0, p)

MIN_FAMILY = 6          # segments needed before a direction is believed
ANG_TOL_DEG = 2.0       # a segment belongs to a VP within this angle


# --------------------------------------------------------------------------
# vanishing points
# --------------------------------------------------------------------------

def _lines_and_mids(segs):
    p1 = np.c_[segs[:, 0], segs[:, 1], np.ones(len(segs))]
    p2 = np.c_[segs[:, 2], segs[:, 3], np.ones(len(segs))]
    L = np.cross(p1, p2)
    mid = (p1 + p2) / 2.0
    length = np.hypot(segs[:, 2] - segs[:, 0], segs[:, 3] - segs[:, 1])
    d = np.c_[segs[:, 2] - segs[:, 0], segs[:, 3] - segs[:, 1]]
    d /= (np.linalg.norm(d, axis=1, keepdims=True) + 1e-12)
    return L, mid, length, d


def _consistency(v, mid, d, length, tol_deg=ANG_TOL_DEG):
    """
    Which segments point at the vanishing point v, and how much length.

    Scored by angle rather than by point-line distance, because a segment far
    from v has a large distance for a tiny angular error, which would make
    the score depend on where in the image the segment happens to lie.
    """
    w = v[None, :2] - mid[:, :2] * v[2]
    n = np.linalg.norm(w, axis=1)
    ok = n > 1e-9
    w = np.where(ok[:, None], w / np.maximum(n, 1e-9)[:, None], 0.0)
    cosang = np.abs((w * d).sum(1))
    sel = ok & (cosang > np.cos(np.deg2rad(tol_deg)))
    return sel, float(length[sel].sum())


def vanishing_points(segs, K, min_len=25.0, trials=600, seed=0,
                     tol_deg=ANG_TOL_DEG):
    """
    Three mutually orthogonal vanishing directions, in camera coordinates.

    RANSAC over pairs of segments: each pair gives a candidate vanishing
    point as the intersection of their lines. The first direction is the one
    with the most supporting line LENGTH, not the most segments -- a long
    wall line is better evidence than three short ones on a radiator grille,
    and in a room full of slats and planks the count is easy to spoof.

    The second direction is chosen among candidates that are orthogonal to
    the first once mapped through K, and the third is their cross product,
    which is exact rather than fitted.
    """
    rng = np.random.default_rng(seed)
    keep = np.hypot(segs[:, 2] - segs[:, 0], segs[:, 3] - segs[:, 1]) >= min_len
    S = segs[keep]
    if len(S) < 2 * MIN_FAMILY:
        return None, 0, len(S)
    L, mid, length, d = _lines_and_mids(S)
    Kinv = np.linalg.inv(K)

    def direction(v):
        u = Kinv @ v
        n = np.linalg.norm(u)
        return u / n if n > 1e-12 else None

    cands = []
    for _ in range(trials):
        i, j = rng.integers(0, len(S), 2)
        if i == j:
            continue
        v = np.cross(L[i], L[j])
        if abs(v[2]) < 1e-9:
            v = v / (np.linalg.norm(v[:2]) + 1e-12)   # point at infinity
        else:
            v = v / v[2]
        sel, score = _consistency(v, mid, d, length, tol_deg)
        if int(sel.sum()) >= MIN_FAMILY:
            cands.append((score, v, sel))
    if not cands:
        return None, 0, len(S)
    cands.sort(key=lambda c: -c[0])

    s1, v1, sel1 = cands[0]
    d1 = direction(v1)
    if d1 is None:
        return None, 0, len(S)

    best2 = None
    for s, v, sel in cands:
        d2 = direction(v)
        if d2 is None:
            continue
        if abs(float(d1 @ d2)) > np.sin(np.deg2rad(8.0)):
            continue                      # not perpendicular enough
        if best2 is None or s > best2[0]:
            best2 = (s, d2, sel)
    if best2 is None:
        return None, 1, len(S)

    d2 = best2[1]
    d2 = d2 - d1 * float(d1 @ d2)          # force exact orthogonality
    d2 /= np.linalg.norm(d2)
    d3 = np.cross(d1, d2)
    d3 /= np.linalg.norm(d3)

    # how much evidence does the third family actually have?
    v3 = K @ d3
    sel3, s3 = _consistency(v3 / (v3[2] if abs(v3[2]) > 1e-9 else 1.0),
                            mid, d, length, tol_deg)
    n_fam = 2 + (1 if int(sel3.sum()) >= MIN_FAMILY else 0)
    return np.stack([d1, d2, d3]), n_fam, len(S)


def _rpy(R):
    """
    Roll, pitch, yaw in the project's convention, from R alone.

    Taken from `room_model.pose_6dof` rather than re-derived, so the
    numbers filtered on here are the same numbers printed on the overlay.
    R is world->camera with rows [right, down, forward].
    """
    up = np.array([0.0, 0.0, 1.0])
    right, fwd = R[0], R[2]
    pitch = float(np.degrees(np.arcsin(np.clip(float(fwd @ up), -1, 1))))
    yaw = float(np.degrees(np.arctan2(float(fwd @ np.array([0.0, 1.0, 0.0])),
                                      float(fwd @ np.array([1.0, 0.0, 0.0])))))
    roll = float(np.degrees(np.arcsin(np.clip(float(right @ up), -1, 1))))
    return roll, pitch, yaw


def candidate_rotations(dirs, max_roll_deg=30.0, max_pitch_deg=60.0):
    """
    The 24 cube rotations, filtered by "the camera is roughly upright".

    `dirs` are three orthogonal directions in camera coordinates, in no
    particular order and with arbitrary sign. The world axes X, Y, Z must be
    some signed permutation of them, which is 24 proper rotations. Nothing in
    the image says which, but a camera held by a person or carried by a drone
    is not upside down and is not rolled 70 degrees, so most of the 24 can be
    discarded before any of them costs a translation sweep.
    """
    out = []
    idx = [(0, 1, 2), (0, 2, 1), (1, 0, 2), (1, 2, 0), (2, 0, 1), (2, 1, 0)]
    for perm in idx:
        for sx in (1, -1):
            for sy in (1, -1):
                cx = sx * dirs[perm[0]]
                cy = sy * dirs[perm[1]]
                cz = np.cross(cx, cy)      # right-handed by construction
                R = np.stack([cx, cy, cz], axis=1)   # columns = world axes
                if abs(np.linalg.det(R) - 1.0) > 1e-6:
                    continue
                # The two limits in the signature were not applied.
                #
                # The function advertised max_roll_deg and max_pitch_deg,
                # computed roll and pitch, and then tested `abs(roll) > 180`
                # -- which arctan2 can never satisfy. So every upright-ish
                # candidate survived, including some that are upright only
                # in the sense of not being upside down. One wrong recovery
                # that got all the way through the gate came back with a
                # roll of 47 degrees on a frame that is visibly level; this
                # filter is what should have stopped it.
                #
                # Both limits are deliberately loose. A hand-carried drone
                # does tilt, and the point is to remove the impossible, not
                # to assume the camera is on a tripod.
                roll, pitch, _ = _rpy(R)
                if abs(roll) > max_roll_deg or abs(pitch) > max_pitch_deg:
                    continue
                out.append(R)
    return out


# --------------------------------------------------------------------------
# translation, with the rotation already known
# --------------------------------------------------------------------------

def sweep_translation(A, B, R, K, dist, dt, W, H, room,
                      step=0.12, z_range=(0.7, 1.9), z_step=0.12,
                      min_vis=8, top=8):
    """
    Slide the camera through the room with its orientation fixed.

    Affordable only because the rotation is no longer a search dimension:
    this is a few thousand chamfer evaluations at about a millisecond each,
    where the full six-degree search was over a hundred thousand.

    `min_vis` is what stops a pose facing a blank wall from winning. With
    four model edges in view almost any position can explain them, and that
    is exactly how the earlier blind search produced a confident answer
    85 cm wrong. Demanding eight makes the score a claim about the room
    rather than about a corner of it.
    """
    import auto_init as ai

    L, Wr, _Hr = room
    out = []
    for x in np.arange(0.25, L - 0.15, step):
        for y in np.arange(0.25, Wr - 0.15, step):
            for z in np.arange(z_range[0], z_range[1] + 1e-9, z_step):
                C = np.array([x, y, z])
                s, nv = ai.chamfer_score(A, B, R, -R @ C, K, dist, dt, W, H)
                if nv >= min_vis:
                    out.append((s, C))
    out.sort(key=lambda b: b[0])
    return out[:top]


def vp_init(model, K, dist, segs, W, H, room, keep=6, verbose=True):
    """
    Pose from one image, no correspondence and no clicking.

    Returns (R, t, report). `report` carries the diagnosis when it fails, so
    a caller can tell "this frame has no structure" from "it searched and
    found nothing".
    """
    import edge_fit as ef

    dirs, n_fam, n_seg = vanishing_points(segs, K)
    if dirs is None or n_fam < 2:
        if verbose:
            print(f"    only {n_fam} line families in {n_seg} long segments "
                  f"— not enough structure to fix the rotation")
        return None, None, {"families": n_fam, "segments": n_seg}
    rots = candidate_rotations(dirs)
    if verbose:
        print(f"    {n_fam} orthogonal line families from {n_seg} segments "
              f"-> {len(rots)} upright rotations to test")

    import auto_init as ai
    A, B, _lab = ef.model_edges(model)
    A, B = np.asarray(A, float), np.asarray(B, float)
    dt = ai.oriented_dt(segs, W, H)

    # Two passes, because the grid has to be finer than refine's 5 cm basin
    # and that is unaffordable across twenty rotations. A coarse pass only
    # has to rank the rotations, which it can do from a position 20 cm off;
    # the fine pass then runs on the few that look plausible. Measured: with
    # the true rotation and a 7 cm grid, two of the three laser-checked
    # frames land within 9 cm, which is the hand-marked accuracy.
    t0 = time.perf_counter()
    coarse = []
    for R in rots:
        best = sweep_translation(A, B, R, K, dist, dt, W, H, room,
                                 step=0.22, z_step=0.20, top=1)
        if best:
            coarse.append((best[0][0], R))
    coarse.sort(key=lambda c: c[0])
    t_coarse = time.perf_counter() - t0

    t0 = time.perf_counter()
    cands = []
    for s, R in coarse[:3]:
        for s2, C in sweep_translation(A, B, R, K, dist, dt, W, H, room,
                                       step=0.07, z_step=0.10, top=6):
            cands.append((s2, R, C))
    t_fine = time.perf_counter() - t0
    cands.sort(key=lambda c: c[0])

    out = []
    for s, R, C in cands[:keep * 3]:
        try:
            Rr, tr, _ = ef.refine(model, R, -R @ C, K, dist, segs, W, H,
                                  verbose=False)
            ag, sup = ef.agreement(model, Rr, tr, K, dist, segs, W, H)
        except Exception:
            continue
        if np.isfinite(ag):
            out.append((ag, len(sup), Rr, tr))

    # Select with the tracker's own gate, not with agreement alone. A pose
    # supported by four edges can score better than the truth simply by
    # having less to explain -- that is how the first blind search went
    # 85 cm wrong at 0.9 px.
    import live_track as lt
    good = [o for o in out if o[1] >= lt.MIN_EDGES and o[0] < lt.AGREE_MAX]
    ranked = sorted(good or out, key=lambda o: o[0])

    if verbose:
        print(f"    coarse {t_coarse:.0f} s over {len(rots)} rotations, "
              f"fine {t_fine:.0f} s over the best 3")
        print(f"     rank | agreement | edges | position (m)      | gate")
        print(f"     -----+-----------+-------+-------------------+-----")
        for i, (ag, n, Rr, tr) in enumerate(ranked[:5]):
            C = -Rr.T @ tr
            ok = "pass" if (n >= lt.MIN_EDGES and ag < lt.AGREE_MAX) else "FAIL"
            print(f"     {i+1:4d} | {ag:7.1f}px | {n:5d} | "
                  f"({C[0]:5.2f},{C[1]:5.2f},{C[2]:5.2f})  | {ok}")
    if not ranked:
        return None, None, {"families": n_fam, "segments": n_seg}
    ag, n, R, t = ranked[0]
    return R, t, {"families": n_fam, "segments": n_seg,
                  "agreement": ag, "edges": n,
                  "passed_gate": bool(good),
                  "ranked": [(a, k, -r.T @ tt) for a, k, r, tt in ranked]}


def main():
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--image", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--calib", default=None)
    ap.add_argument("--scale", type=float, default=0.5)
    ap.add_argument("--save", default=None)
    args = ap.parse_args()

    from room_model import RoomModel, print_6dof
    from rect_pnp import load_calibration
    import edge_fit as ef

    m = RoomModel.load(args.model)
    img = cv2.imread(args.image)
    if img is None:
        print(f"[ERROR] cannot read {args.image}")
        return 1
    H, W = img.shape[:2]
    kw = {"path": args.calib} if args.calib else {}
    K, dist, _ok = load_calibration(W, H, verbose=False, **kw)
    s = args.scale
    if s != 1.0:
        img = cv2.resize(img, (int(W * s), int(H * s)),
                         interpolation=cv2.INTER_AREA)
        K = K.copy()
        K[:2] *= s
        H, W = img.shape[:2]
    segs, how = ef.detect_segments(img, 10.0)
    print(f"\n  {os.path.basename(args.image)} at {W}x{H}: {how}, "
          f"{len(segs)} segments")
    R, t, rep = vp_init(m, K, dist, segs, W, H, m.room)
    if R is None:
        print("\n  [no pose]", rep)
        return 1
    print()
    print_6dof(R, t, m)
    if args.save:
        from room_model import draw_6dof
        v = m.overlay(img, R, t, K, dist)
        cv2.imwrite(args.save, draw_6dof(v, R, t))
        print(f"\n  wrote {args.save}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
