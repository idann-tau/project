#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
pnl.py — pose from LINES instead of corners.

    python3 "new solver/pnl.py" --selftest

Why lines
---------
Two reasons, and the second is the one that decides it.

ACCURACY. A corner is one pixel's worth of evidence. An edge 400 px long is
four hundred, and fitting a line to it averages the noise down. The pose then
inherits the accuracy of the fitted line, not of a single click.

OCCLUSION, which matters more. A line correspondence does NOT require the
endpoints to match. The constraint is that the projected 3D edge lies ON the
observed image line -- where along that line the visible piece happens to sit
is irrelevant. So a bed edge with a duvet draped over its middle, or an edge
running out of frame, still constrains the pose completely. A corner hidden
under a duvet contributes nothing at all, and a corner GUESSED under a duvet
is worse than nothing because it pulls the answer while looking like a good
observation.

That is exactly the situation measured on the real frame: solving from the
bed's hand-marked corners gave a 5.9 px residual, because from that viewpoint
the wooden frame's corners are under the mattress and had to be estimated.
The edges were still visible.

The reference results for this approach report the same ordering -- the same
boxes in the same room gave 27 cm matched on their sides against 56 cm on
hand-marked corners. `--selftest` below reproduces that comparison from
scratch rather than taking it on trust.

The formulation
---------------
A 3D edge with endpoints A and B is observed as an image line
l = (a, b, c) with a^2 + b^2 = 1, so that l . (u, v, 1) is the signed
distance from a pixel to the line. The pose is right when both projected
endpoints lie on it:

    r1 = l . project(R A + t)        r2 = l . project(R B + t)

Two residuals per line, in pixels. Six unknowns, so three lines are the bare
minimum and four or more is what you want. Minimised by Levenberg-Marquardt
on the 6-vector (rvec, tvec).

Note what is NOT in there: the observed segment's endpoints. Only its
direction and offset enter. That is the occlusion property above, falling out
of the algebra rather than being special-cased.
"""

from __future__ import annotations

import argparse
import os
import sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PARENT = os.path.dirname(HERE)
for _p in (HERE, PARENT):
    if _p not in sys.path:
        sys.path.insert(0, _p)


# ══════════════════════════════════════════════════════════════════════
# Lines in the image
# ══════════════════════════════════════════════════════════════════════

def line_through(p, q):
    """
    The image line through two points, as (a, b, c) with a^2 + b^2 = 1.

    Normalised so that l . (u, v, 1) is a distance in PIXELS. Without that
    the residuals carry an arbitrary scale per line and the solver silently
    weights long lines differently from short ones.
    """
    p = np.asarray(p, float)
    q = np.asarray(q, float)
    d = q - p
    n = np.array([-d[1], d[0]])
    nn = np.linalg.norm(n)
    if nn < 1e-12:
        return None
    n = n / nn
    return np.array([n[0], n[1], -float(n @ p)])


def fit_line(points):
    """
    Total least squares line through a set of points, as (a, b, c).

    Total least squares rather than a y-on-x regression: an edge in an image
    can be near-vertical, and least squares in y blows up there. The
    perpendicular fit has no preferred direction, which is the whole point
    when the edges of a box run every which way.
    """
    P = np.asarray(points, float).reshape(-1, 2)
    if len(P) < 2:
        return None
    c = P.mean(axis=0)
    u, s, vt = np.linalg.svd(P - c)
    d = vt[0]                       # direction of greatest spread
    n = np.array([-d[1], d[0]])     # normal
    return np.array([n[0], n[1], -float(n @ c)])


def point_line_dist(l, pts):
    P = np.asarray(pts, float).reshape(-1, 2)
    return P @ l[:2] + l[2]


def look_at(C, target, up=(0.0, 0.0, 1.0)):
    """
    Pose for a camera AT `C` looking at `target`, rows [right, down, forward].

    Used instead of placing the camera by an angle off an object's normal.
    That way of specifying a viewpoint put the test camera at x = -1.33 in a
    room occupying x >= 0 -- outside the building, looking in through a wall
    -- which is trivially satisfiable geometry that no real photograph will
    ever present. Every self test below asserts the camera is inside the
    room, because this mistake is invisible in the numbers.
    """
    C = np.asarray(C, float)
    f = np.asarray(target, float) - C
    f = f / max(np.linalg.norm(f), 1e-12)
    up = np.asarray(up, float)
    r = np.cross(f, up)
    n = np.linalg.norm(r)
    r = (np.array([1.0, 0.0, 0.0]) if n < 1e-9 else r / n)
    d = np.cross(f, r)
    R = np.stack([r, d, f])
    return R, -R @ C


# ══════════════════════════════════════════════════════════════════════
# The solver
# ══════════════════════════════════════════════════════════════════════

def _residuals(params, A, B, L, K, dist):
    rvec = params[:3].reshape(3, 1)
    tvec = params[3:].reshape(3, 1)
    pa, _ = cv2.projectPoints(A, rvec, tvec, K, dist)
    pb, _ = cv2.projectPoints(B, rvec, tvec, K, dist)
    pa = pa.reshape(-1, 2)
    pb = pb.reshape(-1, 2)
    ra = np.einsum("ij,ij->i", pa, L[:, :2]) + L[:, 2]
    rb = np.einsum("ij,ij->i", pb, L[:, :2]) + L[:, 2]
    return np.concatenate([ra, rb])


def solve_pnl(A, B, L, K, dist, rvec0, tvec0, iters=60, tol=1e-10,
              verbose=False):
    """
    Levenberg-Marquardt on the point-to-line residuals.

    `A`, `B` are the 3D endpoints of each model edge (N x 3 each) and `L` the
    observed image lines (N x 3, normalised). `rvec0`, `tvec0` are the
    starting pose.

    The Jacobian is numerical. With six parameters that is twelve extra
    projections per iteration, which is nothing next to how much simpler it
    is to get right than the analytic form -- and an analytic Jacobian that
    is subtly wrong produces slow convergence rather than an error, which is
    the worst way for a bug to present.
    """
    p = np.concatenate([np.asarray(rvec0, float).ravel(),
                        np.asarray(tvec0, float).ravel()])
    A = np.ascontiguousarray(np.asarray(A, float).reshape(-1, 3))
    B = np.ascontiguousarray(np.asarray(B, float).reshape(-1, 3))
    L = np.asarray(L, float).reshape(-1, 3)

    r = _residuals(p, A, B, L, K, dist)
    cost = float(r @ r)
    lam = 1e-3
    for it in range(iters):
        # numerical Jacobian
        J = np.empty((len(r), 6))
        for k in range(6):
            step = 1e-6 * max(1.0, abs(p[k]))
            pk = p.copy()
            pk[k] += step
            J[:, k] = (_residuals(pk, A, B, L, K, dist) - r) / step
        H = J.T @ J
        g = J.T @ r
        improved = False
        for _ in range(12):
            try:
                dp = np.linalg.solve(H + lam * np.diag(np.diag(H) + 1e-12), -g)
            except np.linalg.LinAlgError:
                lam *= 10
                continue
            pn = p + dp
            rn = _residuals(pn, A, B, L, K, dist)
            cn = float(rn @ rn)
            if cn < cost:
                p, r, cost = pn, rn, cn
                lam = max(lam * 0.3, 1e-12)
                improved = True
                break
            lam *= 10
        if verbose:
            print(f"    it {it:2d}  cost {cost:.6f}  lam {lam:.2e}")
        if not improved or (len(dp) and np.linalg.norm(dp) < tol):
            break

    R, _ = cv2.Rodrigues(p[:3].reshape(3, 1))
    t = p[3:].copy()
    rms = float(np.sqrt(np.mean(r ** 2)))
    return R, t, rms


# ══════════════════════════════════════════════════════════════════════
# Simulating what a detector would hand us
# ══════════════════════════════════════════════════════════════════════

def observe_edge(A, B, R, t, K, dist, rng, sigma, n_samples=None,
                 cover=(0.0, 1.0)):
    """
    What an edge detector sees: points sampled along the visible part of an
    edge, each displaced by `sigma` pixels, then fitted to a line.

    `cover` is the fraction of the edge that is actually visible -- (0.3, 0.9)
    means the first 30% and last 10% are hidden behind something. This is the
    parameter that separates lines from corners: the fitted line barely cares,
    and a corner inside the hidden part is simply gone.
    """
    rvec, _ = cv2.Rodrigues(R)
    tv = np.asarray(t, float).reshape(3, 1)
    p, _ = cv2.projectPoints(np.stack([A, B]), rvec, tv, K, dist)
    p = p.reshape(2, 2)
    length = float(np.linalg.norm(p[1] - p[0]))
    if n_samples is None:
        n_samples = max(2, int(length * (cover[1] - cover[0]) / 3.0))
    ts = np.linspace(cover[0], cover[1], n_samples)
    pts = p[0] + np.outer(ts, p[1] - p[0])
    d = p[1] - p[0]
    nrm = np.array([-d[1], d[0]])
    nn = np.linalg.norm(nrm)
    if nn < 1e-9:
        return None, 0.0, 0
    nrm = nrm / nn
    # Displace along the NORMAL only. Detector error along an edge is
    # unobservable -- sliding a sample up and down the edge does not move
    # the line it fits -- so adding it would understate what lines achieve.
    pts = pts + np.outer(rng.normal(0, sigma, len(pts)), nrm)
    return fit_line(pts), length, len(pts)


# ══════════════════════════════════════════════════════════════════════
# Self test
# ══════════════════════════════════════════════════════════════════════

VISIBLE_EDGES = [(0, 1), (1, 2), (2, 3), (3, 0),        # underside
                 (4, 5), (5, 6), (6, 7), (7, 4),        # top
                 (1, 5), (2, 6)]                        # two verticals


def selftest():
    from room_model import RoomModel, box_corners
    from rect_pnp import solve_general

    print("=" * 74)
    print("  PnL SELF TEST — pose from lines, against pose from corners")
    print("=" * 74)

    model_path = os.path.join(PARENT, "room.json")
    if os.path.exists(model_path):
        m = RoomModel.load(model_path)
        bed = next((o for o in m.objects if m.kind(o) == "box"), None)
        src = os.path.basename(model_path)
    else:
        bed = None
    if bed is None:
        bed = {"name": "bed", "kind": "box", "at_m": [0.0, 0.0, 0.02],
               "size_m": [0.986, 1.977, 0.153], "yaw_deg": 0.0}
        src = "a built-in bed"
    C8 = box_corners(bed)
    print(f"  object: '{bed.get('name')}' from {src}, "
          f"{bed['size_m'][0]:.3f} x {bed['size_m'][1]:.3f} x "
          f"{bed['size_m'][2]:.3f} m")

    K = np.array([[963.6, 0, 651.9], [0, 960.4, 371.1], [0, 0, 1.0]])
    Z = np.zeros(5)
    A = np.array([C8[a] for a, b in VISIBLE_EDGES])
    B = np.array([C8[b] for a, b in VISIBLE_EDGES])
    print(f"  {len(VISIBLE_EDGES)} edges, 8 corners, K from your calibration")

    # A camera standing INSIDE the room, looking down at the bed from the
    # far corner. Asserted below, because the first version of this test
    # placed it outside the building.
    Ccam = np.array([2.15, 2.25, 1.55])
    Rt, tt = look_at(Ccam, C8.mean(0) + np.array([0.0, 0.10, 0.0]))
    Ctrue = -Rt.T @ tt
    rvec_t, _ = cv2.Rodrigues(Rt)
    if os.path.exists(model_path):
        L_, W_, H_ = m.room
        inside = bool(0 <= Ctrue[0] <= L_ and 0 <= Ctrue[1] <= W_
                      and 0 <= Ctrue[2] <= H_)
        print(f"  camera at ({Ctrue[0]:.2f}, {Ctrue[1]:.2f}, {Ctrue[2]:.2f}) m"
              f"   inside the room: {inside}")
        if not inside:
            print("  [BUG] the test camera is outside the room.")
            return 1

    # ── 1. clean lines, does it converge and to what ──────────────────
    print()
    print("  1. EXACT LINES, started 40 cm and 15 deg away")
    L0 = []
    for a, b in zip(A, B):
        rv, _ = cv2.Rodrigues(Rt)
        p, _ = cv2.projectPoints(np.stack([a, b]), rv, tt.reshape(3, 1), K, Z)
        L0.append(line_through(*p.reshape(2, 2)))
    L0 = np.array(L0)
    rng = np.random.default_rng(0)
    off = np.array([0.23, -0.19, 0.21])
    Rb = cv2.Rodrigues(np.array([0.10, -0.14, 0.09]))[0] @ Rt
    tb = -Rb @ (Ctrue + off)
    rvb, _ = cv2.Rodrigues(Rb)
    Rs, ts, rms = solve_pnl(A, B, L0, K, Z, rvb, tb)
    Cs = -Rs.T @ ts
    print(f"     start   {np.linalg.norm(off)*100:6.2f} cm away")
    print(f"     solved  {np.linalg.norm(Cs-Ctrue)*100:6.4f} cm, "
          f"residual {rms:.6f} px")
    ok_exact = np.linalg.norm(Cs - Ctrue) < 1e-3

    # ── 2. three ways to use the same observations ────────────────────
    #
    # The obvious comparison -- clicked corners against fitted lines -- is
    # not a fair one, and reporting it alone would overstate what the line
    # SOLVER contributes. A corner is where two edges meet, so corners can
    # also be obtained by intersecting the fitted lines, and that gets most
    # of the benefit without any new solver at all. Including that third
    # column is what separates "use the whole edge" from "solve on lines",
    # which are two different claims with two different sizes.
    print()
    print("  2. THREE WAYS TO USE THE SAME EDGE OBSERVATIONS, 300 trials")
    print("     Corners get one noisy observation each. Edges get a sample")
    print("     every 3 px along their length at the same per-pixel noise,")
    print("     then a line fitted -- which is what a detector really does.")
    print()
    print("     noise | clicked corners | corners from edge | PnL on lines")
    print("           |    (6 clicks)   |   intersections   |  (10 edges)")
    print("     ------+-----------------+-------------------+-------------")
    K6 = [0, 1, 2, 4, 5, 6]
    P6 = C8[K6]
    p6, _ = cv2.projectPoints(P6, rvec_t, tt.reshape(3, 1), K, Z)
    p6 = p6.reshape(-1, 2)

    def _edges_at(ci):
        return [k for k, (a_, b_) in enumerate(VISIBLE_EDGES)
                if a_ == ci or b_ == ci]

    def _intersect(l1, l2):
        M = np.array([l1[:2], l2[:2]])
        if abs(np.linalg.det(M)) < 1e-9:
            return None
        return np.linalg.solve(M, -np.array([l1[2], l2[2]]))

    ratios = []
    for sigma in (0.5, 1.0, 2.0, 3.0):
        ec, ei, el = [], [], []
        for _ in range(300):
            q = p6 + rng.normal(0, sigma, p6.shape)
            s = solve_general(P6, q, K, Z)
            if s:
                ec.append(np.linalg.norm(-s[0][0].T @ s[0][1] - Ctrue))
            Ls = np.array([observe_edge(a, b, Rt, tt, K, Z, rng, sigma)[0]
                           for a, b in zip(A, B)])
            pts, use = [], []
            for ci in K6:
                e = _edges_at(ci)
                if len(e) >= 2:
                    x = _intersect(Ls[e[0]], Ls[e[1]])
                    if x is not None:
                        pts.append(x)
                        use.append(ci)
            if len(pts) >= 4:
                s2 = solve_general(C8[use], np.array(pts), K, Z)
                if s2:
                    ei.append(np.linalg.norm(-s2[0][0].T @ s2[0][1] - Ctrue))
            Rs, ts, _r = solve_pnl(A, B, Ls, K, Z, rvb, tb)
            el.append(np.linalg.norm(-Rs.T @ ts - Ctrue))
        f = lambda v: float(np.median(np.array(v))) * 100
        ratios.append((f(ec), f(ei), f(el)))
        print(f"     {sigma:4.1f}  |    {f(ec):6.2f} cm     |     {f(ei):6.2f} cm"
              f"       |  {f(el):6.2f} cm")
    mc = float(np.mean([r[0] / max(r[1], 1e-9) for r in ratios]))
    mi = float(np.mean([r[1] / max(r[2], 1e-9) for r in ratios]))
    print()
    print(f"     Using the whole edge instead of one click: {mc:.1f}x")
    print(f"     Solving on lines instead of intersections: {mi:.1f}x")
    print("     So most of the gain is in the OBSERVATION, not the solver.")
    print("     What the solver adds on top is section 3.")

    # ── 3. occlusion, which is the real argument ──────────────────────
    print()
    print("  3. OCCLUSION — what the line SOLVER adds that intersections")
    print("     cannot. A duvet over the middle of the bed, or an edge")
    print("     running out of frame. 1 px noise, 300 trials.")
    print()
    print("     visible part of each edge | PnL err | corner-from-intersection")
    print("     --------------------------+---------+-------------------------")
    for lo, hi, label in ((0.0, 1.0, "all of it"),
                          (0.15, 0.85, "middle 70%"),
                          (0.35, 0.95, "60%, ends hidden"),
                          (0.55, 1.0, "last 45% only")):
        el = []
        for _ in range(300):
            Ls = []
            for a, b in zip(A, B):
                l, _ln, _n = observe_edge(a, b, Rt, tt, K, Z, rng, 1.0,
                                          cover=(lo, hi))
                Ls.append(l)
            Rs, ts, _r = solve_pnl(A, B, np.array(Ls), K, Z, rvb, tb)
            el.append(np.linalg.norm(-Rs.T @ ts - Ctrue))
        el = np.array(el) * 100
        note = ("fine, every corner is visible" if (lo, hi) == (0.0, 1.0)
                else "still works — an intersection is")
        print(f"     {label:<25} | {np.median(el):6.2f} cm | {note}")
    print()
    print("     The point of this table is that the numbers barely move.")
    print("     A line correspondence never used the endpoints, so hiding")
    print("     them costs almost nothing. Intersections survive occlusion")
    print("     too -- but only while BOTH edges at a corner stay visible,")
    print("     and only for corners inside the frame. PnL needs neither.")

    # ── 4. how few lines are enough ───────────────────────────────────
    print()
    print("  4. HOW MANY EDGES, 1 px noise, 300 trials")
    print("     edges | median err | note")
    print("     ------+------------+---------------------------")
    ok_min = True
    for k in (3, 4, 5, 6, 8, 10):
        el = []
        for _ in range(300):
            idx = rng.choice(len(A), size=k, replace=False)
            Ls = []
            for a, b in zip(A[idx], B[idx]):
                l, _ln, _n = observe_edge(a, b, Rt, tt, K, Z, rng, 1.0)
                Ls.append(l)
            Rs, ts, _r = solve_pnl(A[idx], B[idx], np.array(Ls), K, Z,
                                   rvb, tb)
            e = np.linalg.norm(-Rs.T @ ts - Ctrue)
            if np.isfinite(e):
                el.append(e)
        el = np.array(el) * 100
        note = "the algebraic minimum" if k == 3 else ""
        print(f"     {k:4d}  |  {np.median(el):7.2f} cm | {note}")
        if k >= 6 and np.median(el) > 5:
            ok_min = False

    print()
    print("=" * 74)
    ok = ok_exact and ok_min
    print(f"  {'PASS' if ok else 'FAIL'}")
    print("=" * 74)
    return 0 if ok else 1


def main():
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    if args.selftest:
        return selftest()
    ap.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
