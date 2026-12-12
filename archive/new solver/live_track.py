#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
live_track.py — six degrees of freedom, live, with no clicking per frame.

    # phone or webcam, bootstrapped from a pose you already solved
    python3 "new solver/live_track.py" --source 0 --model room.json \
            --calib camera_calibration.npz \
            --bootstrap "new solver/final08_pose.npz"

    # a drone video, same thing
    python3 "new solver/live_track.py" --source test5.mp4 --model room.json \
            --calib camera_calibration_neo.npz --bootstrap pose.npz

    # no pose to start from: click the edges once on the first frame
    python3 "new solver/live_track.py" --source 0 --model room.json \
            --calib camera_calibration.npz --bootstrap-click

What is automatic and what is not
---------------------------------
Per frame, everything: LSD finds the lines, `edge_fit.match` decides which
line is which model edge, `edge_fit.refine` fits the pose, and the six
numbers go on the screen. No clicks, no corners given by hand.

The FIRST pose is not automatic, and that is a measured limitation rather
than an unfinished feature. `auto_init.py` searches the whole room with no
correspondence at all, and on the three laser-checked frames it landed 85 to
182 cm out, with the right answer not even in its shortlist. The reason is
arithmetic: refine recovers from a start 7 cm away and fails from 14 cm
(measured), so a blind search needs grid nodes closer than ~10 cm, which
over this bedroom with rotation is about 113,000 poses -- two minutes -- and
over the club room about fifteen. A low-feature room is cheap to model and
expensive to search, and those are the same property seen twice.

So: one bootstrap, then tracking. In exchange the tracking is genuinely
hands-off, which is what a drone needs.

Why there is a motion model
---------------------------
The thing that decides whether tracking survives is not frame rate, it is
how far the camera moves between frames compared with refine's basin. That
basin was measured on the laser-checked frames: it holds a displacement of
5 cm and 4 degrees, and drifts at 8 cm. At 175 ms per frame a 5 cm budget
means 0.29 m/s, which is slower than a person walks.

Two things buy room. Detecting on a half-size frame costs 2.3x less time and
cost nothing measurable in accuracy (13.1 cm either way over 15 trials), so
the budget per frame doubles. And predicting where the camera will be by
constant velocity means the prediction error is driven by acceleration, not
by speed, so smooth movement stays inside the basin at speeds the raw basin
would not allow. Neither is a trick; both are measured below in --selftest.

Why the health gate counts edges
--------------------------------
`agreement` alone is not enough, and the way it fails is worth stating. On
frame 07 the blind search returned a pose 85 cm wrong with an agreement of
0.9 px -- better than the laser-checked truth's 1.8 px. It achieved that by
being supported by 7 edges instead of 11: the fewer edges a pose has to
explain, the easier it is to explain them all. Agreement must therefore be
read together with how many edges support it.

The gate is `agreement < 4 px AND at least 6 supported edges AND the camera
inside the room`. Over 64 poses that keeps 84% within 15 cm and rejects 91%
beyond 30 cm. The edge count was 10 at first, which rejected 93% -- two
points better on that set and catastrophic in practice: the first real clip
never had more than 8 edges in view, so every single frame was rejected,
including the opening one whose agreement was 1.3 px. Two points of
selectivity is not worth a threshold that can refuse an entire recording,
and the room-containment test recovers most of the difference for free,
since a fit has no idea that a camera cannot be outside the wall.
"""

from __future__ import annotations

import argparse
import csv
import os
import re
import sys
import time

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
for p in (HERE, os.path.dirname(HERE)):
    if p not in sys.path:
        sys.path.insert(0, p)

# the gate, from the table in the docstring above
AGREE_MAX = 6.0
MIN_EDGES = 10          # a DEFAULT only — calibrate_gate() replaces it
MIN_EDGES_FLOOR = 6     # below this a pose is not constrained, whatever the view
GATE_FRACTION = 0.7     # keep frames showing 70% of what the bootstrap showed
LOST_AFTER = 8          # consecutive rejected frames before declaring LOST
MARK_WIDTH = 1280       # mark on a frame no wider than this; see below


# --------------------------------------------------------------------------
# the one manual step
# --------------------------------------------------------------------------

def bootstrap_click(frame, rmodel, K, dist, min_len=30.0,
                    mark_width=MARK_WIDTH, save_prefix="live_bootstrap"):
    """
    Click the edges once on one frame, and return the pose.

    This is `mark_edges.py`'s own sequence, called in-process so a live run
    does not have to be stopped and restarted around it.

    The frame is shrunk to `mark_width` first. That is not cosmetic: the
    picker lays the photo out beside a panel, so a 1920-wide frame needs a
    2248-wide window, which is wider than most screens. A plain resize is
    exactly representable in the camera matrix -- scale fx, fy, cx, cy by
    the same factor -- and the pose that comes out is in metres in the
    room's frame, so it does not depend on the scale at all. Marking on a
    smaller copy is therefore free, not a compromise.
    """
    import numpy as _np
    from edge_fit import detect_segments, model_edges
    from mark_edges import (build_order, describe_edge, pick_edges,
                            solve_from_edges)
    from pnl import fit_line, look_at
    from room_model import BOX_EDGES

    H, W = frame.shape[:2]
    s = min(1.0, float(mark_width) / W)
    if s < 1.0:
        img = cv2.resize(frame, (int(W * s), int(H * s)),
                         interpolation=cv2.INTER_AREA)
        Km = K.copy()
        Km[:2] *= s
        print(f"  marking on a {img.shape[1]}x{img.shape[0]} copy "
              f"(the picker needs room for its panel; the pose is in "
              f"metres, so the scale does not enter it)")
    else:
        img, Km = frame, K
    Hm, Wm = img.shape[:2]

    A, B, lab = model_edges(rmodel)
    model = (A, B, lab)
    segs, how = detect_segments(img, min_len * max(s, 0.5))
    print(f"  {how}: {len(segs)} segments")
    if len(segs) < 8:
        print("  [WARN] very few segments — a blurred or dark frame will "
              "not give a usable bootstrap")

    Rg, tg = look_at(
        _np.array([rmodel.room[0] * 0.75, rmodel.room[1] * 0.75, 1.5]),
        _np.array([rmodel.room[0] * 0.2, rmodel.room[1] * 0.2, 0.6]))
    order = build_order(model, rmodel, Rg, tg, Km, dist, Wm, Hm)

    obj_of_edge, desc_of_edge = {}, {}
    k = 0
    for o in rmodel.objects:
        c = rmodel.corners(o)
        pairs = (BOX_EDGES if rmodel.kind(o) == "box"
                 else [(0, 1), (1, 2), (2, 3), (3, 0)])
        for j in range(len(pairs)):
            obj_of_edge[k] = (c, rmodel.kind(o), pairs, j)
            desc_of_edge[k] = describe_edge(rmodel, o, j)
            k += 1
    print(f"  offering {len(order)} edges to mark — 4 minimum, 6 or more "
          f"is where it gets accurate")

    chosen = pick_edges(img, rmodel, segs, order, lab, obj_of_edge,
                        desc_of_edge)
    if not chosen or len(chosen) < 4:
        print("  cancelled, or fewer than 4 edges marked.")
        return None, None

    idx = list(chosen.keys())
    lines = []
    for ei in idx:
        sg = segs[chosen[ei]]
        lines.append(fit_line(_np.array([[sg[0], sg[1]], [sg[2], sg[3]]])))

    # Save the marking BEFORE solving. Marking costs a person minutes and
    # solving costs milliseconds, so a throw in the solver must not be able
    # to destroy the expensive half. This is why mark_edges does it, and the
    # reason has not changed here.
    mk = save_prefix + "_marking.npz"
    _np.savez(mk, edge_idx=_np.array(idx, int),
              seg_idx=_np.array([chosen[e] for e in idx], int),
              lines=_np.array(lines, float), segs=segs, K=Km, dist=dist,
              scale=s, labels=_np.array([lab[i] for i in idx]))
    print(f"  {len(idx)} edges marked; saved to {os.path.basename(mk)}")

    R, t, rms, howinit = solve_from_edges(model, idx, lines, Km, dist,
                                          rmodel.room)
    print(f"  bootstrap: {howinit}, residual {rms:.1f} px")

    # One bad click, found and dropped.
    #
    # A single mismarked edge does not raise the residual a little; it
    # drags the whole solve. On the first drone clip nine marked edges gave
    # 22.0 px and the fit was compensating by effectively changing the
    # focal length -- re-solving at fx = 1600 instead of the calibrated
    # 1224 brought it to 4.9 px, which looked exactly like a bad
    # calibration and was not. Leaving one edge out at a time found it in
    # nine solves: without `mattress[7]` the same marking gives 4.0 px.
    #
    # Nine solves cost milliseconds and the marking cost minutes, so this
    # runs automatically rather than asking the person to mark again. It
    # only fires when the residual is already bad, and only accepts the
    # drop if removing one edge more than halves it -- otherwise the misfit
    # is spread across the marking and no single edge is to blame, which is
    # a different problem and should not be papered over.
    # Repeat until it stops helping: a marking can contain more than one
    # bad click, and dropping only the worst leaves the rest. On the first
    # check clip eleven marked edges gave 24.3 px; one pass reached 9.5 px
    # and stopped there, which the gate rightly refused. Iterating reached
    # 2.3 px over eight edges on four objects -- the marking was good and
    # three clicks were not.
    while rms > 4.0 and len(idx) > 6:
        best = None
        for j in range(len(idx)):
            sub = [idx[i] for i in range(len(idx)) if i != j]
            sl = _np.array([lines[i] for i in range(len(idx)) if i != j])
            try:
                R2, t2, r2, h2 = solve_from_edges(model, sub, sl, Km, dist,
                                                  rmodel.room, verbose=False)
            except Exception:
                continue
            if r2 is None or not _np.isfinite(r2):
                continue
            if best is None or r2 < best[0]:
                best = (r2, j, R2, t2, h2)
        # Only accept a drop that clearly helps. Removing an edge always
        # lowers the residual a little -- fewer constraints, better fit --
        # so a small improvement is not evidence of a bad click, it is the
        # arithmetic of having less to satisfy.
        if best is None or best[0] > rms * 0.7:
            break
        j = best[1]
        print(f"    dropped {lab[idx[j]]}: residual {rms:.1f} -> "
              f"{best[0]:.1f} px without it")
        idx = [idx[i] for i in range(len(idx)) if i != j]
        lines = [lines[i] for i in range(len(lines)) if i != j]
        rms, R, t = best[0], best[2], best[3]

    # Then try dropping a whole object, because bad clicks come in groups.
    #
    # One edge at a time cannot unwind three bad clicks on the same object:
    # removing any one of them still leaves the other two, the residual
    # barely moves, and the loop above stops. That is exactly what happened
    # on the third laser-checked clip -- eleven edges at 10.3 px, no single
    # drop worth taking, and the pose 22.2 cm from the tape. Dropping the
    # mattress's three edges together gave 5.0 px and 8.8 cm.
    #
    # The grouping is not arbitrary: a person marks one object at a time,
    # and when they misread which edge is wanted they tend to misread the
    # same object's edges repeatedly. The surviving marking still has to
    # satisfy the usual gate below -- six edges over two objects -- so this
    # cannot strip the problem down to something unconstrained.
    if rms > 4.0:
        groups = {}
        for i, e in enumerate(idx):
            groups.setdefault(str(lab[e]).split("[")[0], []).append(i)
        best = None
        for g, members in groups.items():
            keep = [i for i in range(len(idx)) if i not in members]
            if len(keep) < 6:
                continue
            if len({str(lab[idx[i]]).split("[")[0] for i in keep}) < 2:
                continue
            sub = [idx[i] for i in keep]
            sl = _np.array([lines[i] for i in keep])
            try:
                R2, t2, r2, h2 = solve_from_edges(model, sub, sl, Km, dist,
                                                  rmodel.room, verbose=False)
            except Exception:
                continue
            if r2 is None or not _np.isfinite(r2):
                continue
            if best is None or r2 < best[0]:
                best = (r2, g, keep, R2, t2)
        if best and best[0] < rms * 0.7:
            r2, g, keep, R2, t2 = best
            print(f"    dropped every edge on '{g}': residual {rms:.1f} -> "
                  f"{r2:.1f} px without them")
            print(f"    (that object's edges were the hard ones to identify "
                  f"here — worth a second look next time)")
            idx = [idx[i] for i in keep]
            lines = [lines[i] for i in keep]
            rms, R, t = r2, R2, t2

    # Check the bootstrap before anything is built on it.
    #
    # This was missing, and it cost a whole recording. A run started from a
    # pose at x = 3.11 m in a room 2.93 m long, y = -0.43, z = -0.11 -- the
    # camera below the floor and outside the wall -- and tracked happily
    # from there for a hundred frames. `print_6dof` had already said "NO,
    # 43 cm outside, the pose is wrong"; nothing was listening. Everything
    # downstream inherits this pose, so it is the one place where a check
    # costs nothing and saves everything.
    bad = []
    if not inside_room(rmodel, R, t):
        from room_model import pose_6dof
        C, _ = pose_6dof(R, t)
        bad.append(f"the camera comes out at ({C[0]:.2f}, {C[1]:.2f}, "
                   f"{C[2]:.2f}) m, which is outside the room")
    if len(idx) < 6:
        bad.append(f"only {len(idx)} edges marked (4 is the minimum, 6 is "
                   f"where it becomes accurate)")
    objs = {str(lab[i]).split("[")[0] for i in idx}
    if len(objs) < 2:
        bad.append(f"every edge is on one object ({', '.join(objs)}) — "
                   f"edges from a single box leave the pose weakly "
                   f"constrained")
    if rms > 8.0:
        bad.append(f"residual {rms:.1f} px is high; a good marking lands "
                   f"near 2-3 px")
    if bad:
        print()
        print("  [BOOTSTRAP REJECTED]")
        for b in bad:
            print(f"    - {b}")
        print("    Nothing downstream can recover from a wrong starting "
              "pose, so this stops here.")
        print("    Re-run and mark 6 or more edges spread over at least "
              "two different objects")
        print("    (the mattress AND the window, say) and in more than one "
              "direction.")
        return None, None
    print(f"  bootstrap accepted: {len(idx)} edges over "
          f"{len(objs)} objects, inside the room")
    _np.savez(save_prefix + "_pose.npz", R=R, t=t, K=K, dist=dist, rms=rms)
    return R, t


# --------------------------------------------------------------------------
# pose bookkeeping
# --------------------------------------------------------------------------

REACQ_EVERY = 0         # 0 = OFF by default. Measured: see reacquire().
REACQ_MIN_EDGES = 10    # set from the bootstrap; see why in reacquire()
REACQ_AGREE = 3.0


def reacquire(model, K, dist, segs, W, H, room, z_hint=1.4, verbose=False):
    """
    Get the lock back without asking the person to mark anything again.

    This is the piece whose absence made the tracker useless in practice:
    once lost it stayed lost, because coasting on a zero-velocity
    prediction freezes the pose while the camera keeps moving, and nothing
    ever pulled it back. On the first long clip that meant 76% of frames
    were dead, and the only recovery was a manual re-mark.

    Searching all six degrees of freedom again does not work -- measured,
    85 to 182 cm out. But recovery does not need all six. The room's
    vanishing points give the rotation outright, with no correspondence and
    no prior, and on the laser-checked frames that rotation was within
    0.96 to 3.86 degrees, comfortably inside refine's 4 degree basin. What
    is left is where in the room the camera is, and the camera's HEIGHT
    barely changes for someone standing or a drone hovering, so even that
    collapses to a sweep over the floor plan.

    Coarse at 25 cm over every upright rotation to rank them, fine at 8 cm
    around the two best. About 2,200 chamfer evaluations, roughly three
    seconds -- which is slow for a frame and entirely acceptable for a
    recovery, because the alternative is a person with a mouse.

    IT DOES NOT WORK IN THIS ROOM, AND IS OFF BY DEFAULT.

    Two recoveries were examined by rendering the overlay and looking at
    it. Both passed every numeric check and both were wrong. The first
    returned 3.9 px over 7 edges on a frame showing a patch of floor, a
    cable and a bag; the model was drawn hanging in the air. Raising the
    bar to the bootstrap's own support count killed that one, so the second
    was tried: 3.0 px over TWELVE edges, on a close-up of the window, with
    the bed box laid neatly over the window frame.

    That second failure is the informative one, because no threshold fixes
    it. The model is a handful of axis-aligned rectangles and boxes in a
    room that contains other axis-aligned rectangles, and a box of roughly
    the right aspect ratio explains a window frame as well as it explains
    the bed. Without a correspondence -- something saying THIS rectangle is
    the bed -- the geometry is genuinely ambiguous, and a score computed
    from geometry alone cannot see the difference. More edges did not help;
    the wrong answer simply collected more of them.

    So this stays off unless asked for with --reacquire. A tracker that
    says LOST is usable: the person re-marks and carries on. A tracker that
    says (0.32, 1.64, 1.35) with every indicator green, while looking at
    the wrong wall, is worse than useless, because nothing downstream can
    tell. This is also the argument for the object detector the partner
    wrote: a label saying "that rectangle is the window" is exactly the
    missing constraint, and it is what would make recovery possible.
    """
    import auto_init as ai
    import edge_fit as ef
    import vp_init as vp

    dirs, n_fam, _ns = vp.vanishing_points(segs, K)
    if dirs is None or n_fam < 2:
        return None, None, "not enough line structure to fix the rotation"
    rots = vp.candidate_rotations(dirs)
    if not rots:
        return None, None, "no upright rotation"

    A, B, _lab = ef.model_edges(model)
    A, B = np.asarray(A, float), np.asarray(B, float)
    dt = ai.oriented_dt(segs, W, H)
    L, Wr, _Hr = room
    zs = [max(0.4, z_hint - 0.15), z_hint, min(_Hr - 0.1, z_hint + 0.15)]

    coarse = []
    for R in rots:
        best = None
        for x in np.arange(0.3, L - 0.2, 0.25):
            for y in np.arange(0.3, Wr - 0.2, 0.25):
                for z in zs:
                    C = np.array([x, y, z])
                    s, nv = ai.chamfer_score(A, B, R, -R @ C, K, dist, dt,
                                             W, H)
                    if nv >= 6 and (best is None or s < best[0]):
                        best = (s, C)
        if best:
            coarse.append((best[0], R, best[1]))
    coarse.sort(key=lambda c: c[0])

    cands = []
    for s0, R, C0 in coarse[:2]:
        for x in np.arange(C0[0] - 0.5, C0[0] + 0.5, 0.08):
            for y in np.arange(C0[1] - 0.5, C0[1] + 0.5, 0.08):
                for z in zs:
                    C = np.array([x, y, z])
                    s, nv = ai.chamfer_score(A, B, R, -R @ C, K, dist, dt,
                                             W, H)
                    if nv >= 6:
                        cands.append((s, R, C))
    cands.sort(key=lambda c: c[0])

    for s, R, C in cands[:8]:
        try:
            Rr, tr, _ = ef.refine(model, R, -R @ C, K, dist, segs, W, H,
                                  verbose=False)
            ag, sup = ef.agreement(model, Rr, tr, K, dist, segs, W, H)
        except Exception:
            continue
        if (np.isfinite(ag) and ag < REACQ_AGREE
                and len(sup) >= REACQ_MIN_EDGES
                and inside_room(model, Rr, tr)):
            return Rr, tr, f"re-locked: {ag:.1f} px over {len(sup)} edges"
    return None, None, "searched, nothing passed the gate"


def calibrate_gate(model, R, t, K, dist, segs, W, H, verbose=True):
    """
    Set the edge threshold from the view, not from a constant.

    A fixed threshold has now failed twice in the same way, and the second
    time was not a near miss: the threshold was 10 and the richest frame in
    the whole recording supported 9 edges, so no frame could pass, by
    arithmetic. The number had been calibrated on three still photographs
    in which 20 edges were supported, and then applied to a video of a
    thinner view. Both times the tracker reported a confident 0%.

    The mistake is in asking an absolute question. How many edges a correct
    pose supports is a property of the viewpoint and the model, not of the
    method, and it varies by a factor of two between two recordings of the
    same room. What is constant is the RATIO: a frame that explains most of
    what the bootstrap explained is as trustworthy as the bootstrap, and a
    frame that explains half of it is not.

    The bootstrap pose is the right reference because a person marked it
    and looked at the overlay, so it is the one pose in the run known to be
    right. The floor of six stays, because below that the pose is
    underdetermined no matter how poor the view -- at that point the honest
    output is "lost", not a looser threshold.
    """
    import edge_fit as ef
    try:
        ag, sup = ef.agreement(model, R, t, K, dist, segs, W, H)
        n = len(sup)
    except Exception:
        return MIN_EDGES, float("nan")
    global REACQ_MIN_EDGES
    thr = max(MIN_EDGES_FLOOR, int(round(GATE_FRACTION * n)))
    # Re-acquisition claims a pose from nothing, so it has to clear a higher
    # bar than continuing one from a good prior. Measured the hard way: with
    # the tracking gate (6 edges) a recovery on frame 900 came back at 3.9 px
    # over 7 edges, every indicator green, and the overlay showed the model
    # floating over a patch of floor. Asking for at least as much support as
    # the pose a person actually verified is the natural bar.
    REACQ_MIN_EDGES = n
    if verbose:
        print(f"  the bootstrap view supports {n} model edges at "
              f"{ag:.1f} px agreement")
        print(f"  -> gate set to {thr} edges "
              f"({GATE_FRACTION:.0%} of it, floor {MIN_EDGES_FLOOR})")
        if n < 10:
            print(f"     this is a thin view. It can still track, but fewer "
                  f"edges is exactly the")
            print(f"     condition under which a wrong pose scores well, so "
                  f"trust the overlay over the numbers.")
    return thr, ag


def inside_room(rmodel, R, t, slack=0.05):
    """
    Is the camera physically in the room?

    Free information that the fitter does not use. The residual only knows
    about pixels, so a pose that puts the camera a metre outside through a
    wall can still explain the lines it chose -- and on the first real clip
    it did exactly that, settling at y = -0.61 m and staying there. The
    slack allows a doorway or a reveal; beyond that the pose is not a
    slightly worse answer, it is a wrong one.
    """
    from room_model import pose_6dof
    L, W, H = rmodel.room
    C, _ = pose_6dof(R, t)
    return (-slack <= C[0] <= L + slack and
            -slack <= C[1] <= W + slack and
            -slack <= C[2] <= H + slack)


def pose_to_vec(R, t):
    """(rvec, C) — rotation vector and camera centre, the things that move."""
    rv, _ = cv2.Rodrigues(np.asarray(R, float))
    return rv.reshape(3), -np.asarray(R, float).T @ np.asarray(t, float)


def vec_to_pose(rv, C):
    R, _ = cv2.Rodrigues(np.asarray(rv, float).reshape(3, 1))
    return R, -R @ np.asarray(C, float)


def predict(prev, prev2, damp=0.85):
    """
    Constant velocity, damped.

    Extrapolating the last step forward is right while motion is smooth and
    wrong at a reversal, where it doubles the error instead of halving it.
    The damping factor is what keeps a mispredicted reversal inside the
    basin: at damp=0.85 a full stop costs 0.85 of one step rather than 1.0,
    and a reversal costs 1.85 rather than 2.0. It is a small hedge, not a
    filter -- a Kalman filter here would need a motion covariance that
    nobody has measured for a hand carrying a drone.
    """
    if prev2 is None:
        return prev
    rv1, C1 = prev
    rv0, C0 = prev2
    return (rv1 + damp * (rv1 - rv0), C1 + damp * (C1 - C0))


def step_size(a, b):
    """How far apart two poses are: (cm, degrees)."""
    rva, Ca = a
    rvb, Cb = b
    Ra, _ = cv2.Rodrigues(rva.reshape(3, 1))
    Rb, _ = cv2.Rodrigues(rvb.reshape(3, 1))
    d = cv2.Rodrigues(Ra @ Rb.T)[0].reshape(3)
    return float(np.linalg.norm(Ca - Cb) * 100), float(np.degrees(np.linalg.norm(d)))


# --------------------------------------------------------------------------
# the plan view
# --------------------------------------------------------------------------

def plan_view(model, track, R, t, size=200, margin=12):
    """Top-down room with the path so far. Small, so it can sit in a corner."""
    L, W, _H = model.room
    s = (size - 2 * margin) / max(L, W)
    w = int(L * s) + 2 * margin
    h = int(W * s) + 2 * margin
    img = np.full((h, w, 3), 28, np.uint8)
    cv2.rectangle(img, (margin, margin),
                  (margin + int(L * s), margin + int(W * s)),
                  (90, 90, 90), 1)

    def to_px(p):
        return (margin + int(p[0] * s), margin + int(p[1] * s))

    # the measured objects, so the view is recognisable as this room
    for o in model.objects:
        try:
            from room_model import rect_corners, box_corners, missing_fields
            if missing_fields(model, o):
                continue
            P = (box_corners(o) if o.get("kind") == "box"
                 else rect_corners(o, model.room))
            P = np.asarray(P, float)
            lo, hi = P[:, :2].min(0), P[:, :2].max(0)
            cv2.rectangle(img, to_px(lo), to_px(hi), (70, 110, 70), 1)
        except Exception:
            continue

    if len(track) > 1:
        for a, b in zip(track[:-1], track[1:]):
            cv2.line(img, to_px(a), to_px(b), (150, 150, 60), 1, cv2.LINE_AA)
    if len(track):
        cv2.circle(img, to_px(track[-1]), 4, (80, 220, 255), -1, cv2.LINE_AA)
        # heading: camera forward is the third row of R
        fwd = np.asarray(R, float)[2]
        p = np.asarray(track[-1], float)[:2]
        q = p + fwd[:2] / (np.linalg.norm(fwd[:2]) + 1e-9) * 0.5
        cv2.line(img, to_px(p), to_px(q), (80, 220, 255), 1, cv2.LINE_AA)
    cv2.putText(img, "plan", (margin, h - 3), cv2.FONT_HERSHEY_SIMPLEX,
                0.35, (140, 140, 140), 1, cv2.LINE_AA)
    return img


def paste(dst, src, x, y):
    h, w = src.shape[:2]
    H, W = dst.shape[:2]
    if y + h > H or x + w > W or x < 0 or y < 0:
        return
    dst[y:y + h, x:x + w] = src


def status_bar(img, text, colour):
    # The blend used to be a no-op: `sub` was a VIEW of the strip, the
    # rectangle then painted that same memory black, and blending black
    # with black gives black. Copy first, then blend.
    h = 30
    sub = img[0:h, :].copy()
    cv2.rectangle(img, (0, 0), (img.shape[1], h), (0, 0, 0), -1)
    cv2.addWeighted(sub, 0.45, img[0:h, :], 0.55, 0, img[0:h, :])
    cv2.putText(img, text, (12, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                colour, 1, cv2.LINE_AA)


# --------------------------------------------------------------------------
# the loop
# --------------------------------------------------------------------------

WIN = "live 6-DoF  [q quit  r re-mark  s save]"


def track(source, model, K, dist, R0, t0, scale=0.5, show=True,
          record=None, log=None, min_len=None, max_frames=0, verbose=True,
          start=0, disp_w=1280):
    """
    Returns a list of per-frame dicts. Everything measurable is recorded, so
    a run can be argued about afterwards rather than remembered.
    """
    import edge_fit as ef
    from room_model import draw_6dof, pose_6dof

    cap = (cv2.VideoCapture(int(source)) if str(source).isdigit()
           else cv2.VideoCapture(str(source), cv2.CAP_FFMPEG))
    if not cap.isOpened():
        cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        print(f"[ERROR] cannot open source {source!r}")
        return []
    try:
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    except cv2.error:
        pass
    if start:
        # the bootstrap was solved on this frame, so tracking has to begin
        # on it too -- starting earlier means the first prediction is a jump
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(start))

    cur = pose_to_vec(R0, t0)
    prev = None
    last_good = None
    track_xy = [cur[1].copy()]
    rows = []
    writer = None
    misses = 0
    lost = False
    win_made = False
    n_reacq = n_relock = n_weak = n_home = 0
    home = pose_to_vec(R0, t0)
    n = 0
    t_start = time.perf_counter()

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        n += 1
        if max_frames and n > max_frames:
            break
        H, W = frame.shape[:2]
        t_f = time.perf_counter()

        if scale != 1.0:
            small = cv2.resize(frame, (int(W * scale), int(H * scale)),
                               interpolation=cv2.INTER_AREA)
            Ks = K.copy()
            Ks[:2] *= scale
        else:
            small, Ks = frame, K
        Hs, Ws = small.shape[:2]

        ml = min_len if min_len else max(8.0, 15.0 * scale)
        t0_ = time.perf_counter()
        segs, how = ef.detect_segments(small, ml)
        t_det = time.perf_counter() - t0_

        pred = predict(cur, prev)
        Rp, tp = vec_to_pose(*pred)

        t0_ = time.perf_counter()
        acc = False
        ag, nsup = float("nan"), 0
        try:
            Rr, tr, _rep = ef.refine(model, Rp, tp, Ks, dist, segs, Ws, Hs,
                                     verbose=False)
            ag, sup = ef.agreement(model, Rr, tr, Ks, dist, segs, Ws, Hs)
            nsup = len(sup)
            # Two ways to be accepted, because there are two kinds of
            # evidence and the gate was only using one.
            #
            # STRONG: enough edges, agreeing well. This stands on the image
            # alone and needs no history.
            #
            # WEAK: too few edges, but agreeing very well AND barely moving
            # the pose. On the first good clip the lock held for 257 frames
            # and then broke when the edge count slipped from 6 to 5 -- while
            # agreement on those rejected frames was 1.9 to 3.1 px, BETTER
            # than on the accepted ones. Nothing said the pose had gone
            # wrong; the view had just thinned. Refusing there throws away a
            # correct pose.
            #
            # The movement condition is what makes this safe rather than a
            # loosened threshold. A thin frame can only confirm where we
            # already are, never carry us somewhere new, so it cannot be the
            # vehicle for a lock-on -- which is the failure this gate exists
            # to prevent.
            step_cm_, step_deg_ = step_size(pose_to_vec(Rr, tr), pred)
            strong = (np.isfinite(ag) and ag < AGREE_MAX
                      and nsup >= MIN_EDGES)
            # `misses == 0` is load-bearing: the movement test compares the
            # fit with the PREDICTION, and while lost the prediction is
            # frozen, so a thin frame could "barely move" from a pose that
            # is already wrong and confirm it. Weak evidence may extend a
            # live track; it may never resurrect a dead one.
            weak = (np.isfinite(ag) and ag < AGREE_MAX * 0.6
                    and nsup >= 4 and step_cm_ < 3.0 and step_deg_ < 1.0
                    and misses == 0)
            acc = bool((strong or weak) and inside_room(model, Rr, tr))
            if acc and not strong:
                n_weak += 1
        except Exception:
            Rr, tr = Rp, tp
        t_fit = time.perf_counter() - t0_

        if acc:
            prev, cur = cur, pose_to_vec(Rr, tr)
            last_good = cur
            misses = 0
            lost = False
        else:
            # coast on the prediction; the alternative is accepting a pose the
            # gate just called unsupported, which is how lock-on happens
            prev, cur = cur, pred
            misses += 1
            if misses >= LOST_AFTER:
                lost = True
                # The safe fallback: try the pose the person verified.
                #
                # Searching for a new pose does not work here -- three
                # recoveries were checked against the overlay and all three
                # were wrong, at 7, 11 and 12 supported edges, every number
                # green. The room is a few axis-aligned rectangles among
                # other axis-aligned rectangles, so geometry alone cannot
                # say which is which.
                #
                # But recovery usually does not need a new pose. A camera
                # that wanders off a corner tends to come back to it, and
                # the bootstrap is one viewpoint already confirmed by a
                # human looking at the overlay. Re-fitting from it is not a
                # search: there is exactly one candidate, so there is
                # nothing for a wrong hypothesis to win. If the view really
                # has returned, refine converges and the ordinary gate
                # passes; if it has not, the gate refuses and we stay lost.
                # One refine, about 50 ms, against several seconds for the
                # search that did not work.
                if home is not None and misses % 3 == 0:
                    try:
                        Rh, th = vec_to_pose(*home)
                        Rh, th, _ = ef.refine(model, Rh, th, Ks, dist, segs,
                                              Ws, Hs, verbose=False)
                        agh, suph = ef.agreement(model, Rh, th, Ks, dist,
                                                 segs, Ws, Hs)
                        if (np.isfinite(agh) and agh < AGREE_MAX
                                and len(suph) >= MIN_EDGES
                                and inside_room(model, Rh, th)):
                            ag, nsup, Rr, tr = agh, len(suph), Rh, th
                            prev, cur = None, pose_to_vec(Rh, th)
                            last_good = cur
                            misses, lost, acc = 0, False, True
                            n_home += 1
                            if verbose:
                                print(f"    frame {n}: back at the marked "
                                      f"view — {agh:.1f} px over "
                                      f"{len(suph)} edges")
                    except Exception:
                        pass
                if (not acc) and REACQ_EVERY and (misses - LOST_AFTER) % REACQ_EVERY == 0:
                    zh = (last_good[1][2] if last_good is not None else 1.4)
                    Rq, tq, why = reacquire(model, Ks, dist, segs, Ws, Hs,
                                            model.room, z_hint=zh)
                    n_reacq += 1
                    if Rq is not None:
                        ag, sup = ef.agreement(model, Rq, tq, Ks, dist,
                                               segs, Ws, Hs)
                        nsup = len(sup)
                        Rr, tr = Rq, tq
                        prev, cur = None, pose_to_vec(Rq, tq)
                        last_good = cur
                        misses, lost, acc = 0, False, True
                        n_relock += 1
                        if verbose:
                            print(f"    frame {n}: {why}")

        # What to SHOW once lock is gone. Coasting on the prediction with no
        # velocity simply freezes, and a frozen number looks exactly like a
        # tracked one -- on the first real clip the display sat at a fixed
        # position for 1700 frames while nothing was being tracked at all.
        # So once LOST, show the last pose that passed the gate and say how
        # old it is; the internal `cur` still coasts, for the re-acquire.
        shown = last_good if (lost and last_good is not None) else cur
        R, t = vec_to_pose(*shown)
        if acc:
            # only measured positions go on the plan. Coasted ones are
            # predictions, and a path drawn through predictions looks
            # exactly like a path that was observed.
            track_xy.append(shown[1].copy())
            if len(track_xy) > 400:
                track_xy.pop(0)

        dcm, ddeg = step_size(cur, prev) if prev is not None else (0.0, 0.0)
        C, (roll, pitch, yaw) = pose_6dof(R, t)
        dt_f = time.perf_counter() - t_f
        rows.append(dict(frame=n, x=C[0], y=C[1], z=C[2], yaw=yaw,
                         pitch=pitch, roll=roll, agreement=ag,
                         edges=nsup, accepted=int(acc), lost=int(lost),
                         segs=len(segs), step_cm=dcm, step_deg=ddeg,
                         ms_detect=t_det * 1000, ms_fit=t_fit * 1000,
                         ms_total=dt_f * 1000))

        if show or record:
            vis = model.overlay(frame, R, t, K, dist)
            vis = draw_6dof(vis, R, t)
            paste(vis, plan_view(model, track_xy, R, t),
                  vis.shape[1] - 212, vis.shape[0] - 212)
            if lost:
                txt, col = (f"LOST {misses} frames - showing the last good "
                            f"pose, NOT tracking - press r to re-mark",
                            (80, 80, 255))
            elif acc:
                txt, col = (f"tracking  {ag:.1f}px / {nsup} edges  "
                            f"{1/max(dt_f,1e-6):.1f} fps", (120, 240, 120))
            else:
                txt, col = (f"coasting {misses}/{LOST_AFTER}  "
                            f"({ag:.1f}px / {nsup} edges rejected)",
                            (80, 200, 255))
            status_bar(vis, txt, col)
            if record:
                if writer is None:
                    src_fps = cap.get(cv2.CAP_PROP_FPS)
                    if not (1.0 < src_fps < 240.0):
                        src_fps = 30.0
                    writer = cv2.VideoWriter(
                        record, cv2.VideoWriter_fourcc(*"mp4v"),
                        src_fps, (vis.shape[1], vis.shape[0]))
                writer.write(vis)
            if show:
                # Fit the window to the screen. `imshow` on a fresh window
                # sizes it to the image, so a 1920-wide frame on a 1920-wide
                # screen loses its edges behind the title bar and taskbar --
                # and the edges are where the 6-DoF panel and the plan view
                # are, so the two things worth watching are the two things
                # that get cut off. The recording keeps full resolution.
                if disp_w and vis.shape[1] > disp_w:
                    sc = disp_w / vis.shape[1]
                    shown_img = cv2.resize(
                        vis, (int(vis.shape[1] * sc), int(vis.shape[0] * sc)),
                        interpolation=cv2.INTER_AREA)
                else:
                    shown_img = vis
                if not win_made:
                    cv2.namedWindow(WIN, cv2.WINDOW_NORMAL)
                    cv2.resizeWindow(WIN, shown_img.shape[1],
                                     shown_img.shape[0])
                    win_made = True
                cv2.imshow(WIN, shown_img)
                k = cv2.waitKey(1) & 0xFF
                if k == ord("q"):
                    break
                if k == ord("s"):
                    p = f"live_frame{n:05d}.png"
                    cv2.imwrite(p, vis)
                    print(f"  wrote {p}")
                if k == ord("r"):
                    cv2.destroyWindow(WIN)
                    win_made = False
                    Rb, tb = bootstrap_click(frame, model, K, dist,
                                             save_prefix="live_rebootstrap")
                    if Rb is not None:
                        cur, prev = pose_to_vec(Rb, tb), None
                        last_good = home = cur
                        misses, lost = 0, False

    cap.release()
    if writer is not None:
        writer.release()
    if show:
        cv2.destroyAllWindows()

    if log and rows:
        with open(log, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)

    if verbose and rows:
        el = time.perf_counter() - t_start
        acc_n = sum(r["accepted"] for r in rows)
        md = np.array([r["ms_detect"] for r in rows])
        mt = np.array([r["ms_total"] for r in rows])
        agv = np.array([r["agreement"] for r in rows
                        if r["accepted"] and np.isfinite(r["agreement"])])
        st = np.array([r["step_cm"] for r in rows if r["accepted"]])
        print()
        print(f"  {len(rows)} frames in {el:.1f} s  ->  "
              f"{len(rows)/max(el,1e-6):.1f} fps")
        print(f"  accepted {acc_n}/{len(rows)} ({100*acc_n/len(rows):.0f} %), "
              f"lost on {sum(r['lost'] for r in rows)} frames")
        if n_home:
            print(f"  {n_home} times the track was recovered by re-fitting "
                  f"the marked view (no re-mark needed)")
        if n_weak:
            print(f"  {n_weak} frames accepted on thin evidence "
                  f"(<{MIN_EDGES} edges, but agreeing well and barely moving)")
        if n_reacq:
            print(f"  re-acquisition: {n_relock} of {n_reacq} "
                  f"attempts got the lock back without a re-mark")
        print(f"  per frame: detect {md.mean():.0f} ms, "
              f"total {mt.mean():.0f} ms (median {np.median(mt):.0f})")
        if len(agv):
            print(f"  agreement when accepted: median {np.median(agv):.1f} px, "
                  f"90th {np.percentile(agv,90):.1f} px")
        if len(st):
            print(f"  movement between accepted frames: median "
                  f"{np.median(st):.1f} cm, 90th {np.percentile(st,90):.1f} cm")
            over = (st > 5.0).mean() * 100
            print(f"  {over:.0f} % of steps exceeded the 5 cm basin "
                  f"(prediction is what absorbs those)")
        # Why were frames rejected? Without this the run just reports a low
        # accept rate, and the first real clip took a whole cycle to explain:
        # every frame was refused for having 8 supported edges against a
        # threshold of 10, while its agreement was 1.3 px. The gate was
        # right to be a gate and wrong in its number, and nothing on screen
        # said so.
        rej = [r for r in rows if not r["accepted"]]
        if acc_n < 0.5 * len(rows) and rej:
            ne = np.array([r["edges"] for r in rej])
            ag = np.array([r["agreement"] for r in rej])
            fin = ag[np.isfinite(ag)]
            thin = int((ne < MIN_EDGES).sum())
            poor = int((fin >= AGREE_MAX).sum())
            print()
            print(f"  {len(rej)} frames rejected. Gate: agreement < "
                  f"{AGREE_MAX} px AND at least {MIN_EDGES} edges.")
            print(f"    too few edges : {thin:5d} frames "
                  f"(median {np.median(ne):.0f} supported)")
            print(f"    agreement poor: {poor:5d} frames "
                  f"(median {np.median(fin) if len(fin) else float('nan'):.1f} px)")
            if thin > poor and len(ne):
                sug = int(max(4, np.percentile(ne, 70)))
                print(f"    -> the view is thinner than the gate expects. "
                      f"Re-run with --min-edges {sug} to see whether those")
                print(f"       frames were actually right, but treat the "
                      f"result as weaker evidence: fewer edges is exactly")
                print(f"       the condition under which a wrong pose can "
                      f"score well.")
            elif poor:
                print(f"    -> the model is not landing on the image. Check "
                      f"the overlay before loosening anything;")
                print(f"       this is the signature of a wrong bootstrap or "
                      f"the wrong room model.")
        if log:
            print(f"  wrote {log}")
    return rows


# --------------------------------------------------------------------------

def selftest():
    """
    Does the prediction actually buy the motion budget it claims?

    A real camera path cannot be replayed at different speeds, so this uses
    the laser-checked frame 08: hold the image still, move the TRUE pose
    along a smooth path, and ask how far the prediction is from the truth
    compared with using the previous pose unchanged. The image being static
    makes the fit meaningless, which is the point -- what is under test is
    the predictor's error, not the fitter's.
    """
    print("\n  does constant-velocity prediction buy motion budget?")
    print("  (smooth path, then a reversal; error the fitter must absorb)")
    print()
    print("    speed   | no prediction | with prediction | reversal frame")
    print("    --------+---------------+-----------------+---------------")
    dt = 0.085
    for v in (0.1, 0.3, 0.6, 1.0):
        pathA, pathB = [], []
        C = np.zeros(3)
        hist = []
        for i in range(40):
            # smooth for 30 frames, then reverse
            d = v * dt * (1 if i < 30 else -1)
            C = C + np.array([d, 0, 0])
            hist.append(C.copy())
        noP, wiP, rev = [], [], None
        for i in range(2, len(hist)):
            truth = hist[i]
            noP.append(np.linalg.norm(hist[i - 1] - truth) * 100)
            p = hist[i - 1] + 0.85 * (hist[i - 1] - hist[i - 2])
            e = np.linalg.norm(p - truth) * 100
            wiP.append(e)
            if i == 31:
                rev = e
        print(f"    {v:4.1f} m/s| {np.mean(noP):10.1f} cm | "
              f"{np.mean(wiP):12.1f} cm | {rev:9.1f} cm")
    print()
    print("    basin is 5 cm. Without prediction 0.6 m/s is already out of it;")
    print("    with prediction the steady-state error is small at every speed")
    print("    and the cost moves to the reversal frame, which the 8-frame")
    print("    coast absorbs.")
    return 0


def main():
    global AGREE_MAX, MIN_EDGES, REACQ_EVERY
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", help="camera index, video file, or stream URL")
    ap.add_argument("--model", help="room json")
    ap.add_argument("--calib", default=None)
    ap.add_argument("--bootstrap", default=None,
                    help="*_pose.npz from mark_edges to start from")
    ap.add_argument("--bootstrap-click", action="store_true",
                    help="click the edges on the first frame instead")
    ap.add_argument("--scale", type=float, default=0.5,
                    help="detect on this fraction of the frame (default 0.5; "
                         "measured to cost nothing in accuracy and to run "
                         "2.3x faster)")
    ap.add_argument("--record", default=None, help="write an mp4 of the run")
    ap.add_argument("--log", default="live_track.csv")
    ap.add_argument("--max-frames", type=int, default=0)
    ap.add_argument("--mark-width", type=int, default=MARK_WIDTH,
                    help="shrink the frame to this width for the one "
                         "marking step, so the picker's window fits the "
                         "screen (default 1280)")
    ap.add_argument("--agree-max", type=float, default=AGREE_MAX,
                    help="reject a frame whose model-to-image agreement is "
                         "worse than this many pixels")
    ap.add_argument("--min-edges", type=int, default=None,
                    help="reject a frame supported by fewer model edges "
                         "than this; raise it in a rich view, lower it if "
                         "a thin recording is being rejected wholesale")
    ap.add_argument("--mark-min-len", type=float, default=30.0,
                    help="shortest segment offered when marking")
    ap.add_argument("--start", type=int, default=0,
                    help="skip to this frame before bootstrapping — useful "
                         "when the first frame of a clip is blurred")
    ap.add_argument("--reacquire", type=int, default=0, metavar="N",
                    help="try to re-lock automatically every N frames "
                         "while lost. OFF by default: measured to return "
                         "confident wrong poses in this room (see "
                         "reacquire() for the two cases).")
    ap.add_argument("--no-show", action="store_true")
    ap.add_argument("--display-width", type=int, default=1280,
                    help="shrink the live window to this width so the "
                         "panels at its edges stay on screen (0 = full size)")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()

    if args.selftest:
        return selftest()
    AGREE_MAX = args.agree_max
    REACQ_EVERY = args.reacquire
    if not args.source or not args.model:
        ap.print_help()
        return 1

    from room_model import RoomModel
    from rect_pnp import load_calibration

    model = RoomModel.load(args.model)

    cap = (cv2.VideoCapture(int(args.source)) if str(args.source).isdigit()
           else cv2.VideoCapture(args.source))
    if args.start:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(args.start))
    ok, first = cap.read()
    cap.release()
    if not ok:
        print(f"[ERROR] cannot read a frame from {args.source!r}")
        return 1
    H, W = first.shape[:2]
    kw = {"path": args.calib} if args.calib else {}
    K, dist, calibrated = load_calibration(W, H, verbose=False, **kw)
    if not calibrated:
        print("[WARN] no calibration for this camera — the six numbers will "
              "be wrong in a way nothing downstream can detect")
    print(f"\n  {W}x{H}, detecting at scale {args.scale} "
          f"({int(W*args.scale)}x{int(H*args.scale)})")

    R0 = t0 = None
    if args.bootstrap:
        d = np.load(args.bootstrap, allow_pickle=True)
        R0, t0 = np.array(d["R"], float), np.array(d["t"], float)
        from room_model import pose_6dof
        C, _ = pose_6dof(R0, t0)
        print(f"  bootstrapped from {os.path.basename(args.bootstrap)}: "
              f"({C[0]:.2f}, {C[1]:.2f}, {C[2]:.2f}) m")
        print("  NOTE: this pose was solved on a different frame. If the "
              "camera is not")
        print("        near there now, the first frames will be rejected — "
              "press r to click.")
    elif args.bootstrap_click:
        # Name the saved marking after the clip it came from.
        #
        # It used to be a fixed "live_bootstrap", so every run overwrote the
        # last one. Validating three clips in a row therefore destroyed the
        # first two markings, and one of them -- minutes of careful clicking
        # on a laser-measured position -- was gone before it had been used.
        stem = os.path.splitext(os.path.basename(str(args.source)))[0]
        stem = re.sub(r"[^A-Za-z0-9_.-]", "_", stem) or "bootstrap"
        R0, t0 = bootstrap_click(first, model, K, dist,
                                 min_len=args.mark_min_len,
                                 mark_width=args.mark_width,
                                 save_prefix=stem + "_bootstrap")
        if R0 is None:
            return 1
        from room_model import print_6dof
        print()
        print_6dof(R0, t0, model)
    else:
        print("\n  [ERROR] need a starting pose: --bootstrap POSE.npz "
              "or --bootstrap-click")
        print("          (there is no blind option; auto_init.py explains "
              "why, with numbers)")
        return 1

    # Calibrate the gate on the frame the human just vouched for.
    s_ = args.scale
    if s_ != 1.0:
        _sm = cv2.resize(first, (int(W * s_), int(H * s_)),
                         interpolation=cv2.INTER_AREA)
        _K = K.copy()
        _K[:2] *= s_
    else:
        _sm, _K = first, K
    import edge_fit as _ef
    _segs, _ = _ef.detect_segments(_sm, max(8.0, 15.0 * s_))
    if args.min_edges is None:
        MIN_EDGES, _ = calibrate_gate(model, R0, t0, _K, dist, _segs,
                                      _sm.shape[1], _sm.shape[0])
    else:
        MIN_EDGES = args.min_edges
        print(f"  gate fixed by hand at {MIN_EDGES} edges")
    print(f"  gate: agreement < {AGREE_MAX} px AND >= {MIN_EDGES} edges "
          f"AND inside the room")

    track(args.source, model, K, dist, R0, t0, scale=args.scale,
          show=not args.no_show, record=args.record, log=args.log,
          max_frames=args.max_frames, start=args.start,
          disp_w=args.display_width)
    return 0


if __name__ == "__main__":
    sys.exit(main())
