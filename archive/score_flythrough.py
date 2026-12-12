#!/usr/bin/env python3
"""
score_flythrough.py — grade a tracker run against known ground truth.

The point of a synthetic flythrough is that the true answer is known for every
frame, so "did it work?" stops being a matter of watching the view and looking
for wobble. This turns a run into numbers, and into a picture of where it went
wrong.

    python3 make_flythrough.py --model room_model.ply --frames 240
    python3 gaussian_tracker.py --model room_model.ply \
        --camera flythrough.mp4 --save-poses est.npz --record replay.mp4
    python3 score_flythrough.py --truth flythrough_truth.npz --est est.npz

What it reports, and why each number is there
---------------------------------------------
SOLVED RATE first, before any error statistic. A tracker that answers 20
frames out of 200 and a tracker that answers all 200 can show the same median
error while being completely different results, and the median is the number
that hides it. HANDOFF.md makes the same point about initialisation: refusing
is recoverable, so a low solve rate is a legitimate outcome -- but it has to
be visible, not averaged away.

POSITION and ROTATION error as medians AND 90th percentiles. Odometry fails by
drifting, so the tail is the interesting part; a median alone describes the
frames that were already fine.

ERROR OVER TIME, drawn rather than tabulated, because drift and jumps look
completely different on a plot and nearly identical in a summary statistic. A
staircase means relocalisation is firing; a ramp means it is not.

Plots are drawn with OpenCV on purpose: matplotlib and scipy are not
dependencies of this project and the deployment environment does not have
them.
"""

from __future__ import annotations

import argparse
import os
import sys

import cv2
import numpy as np


def centres_of(R, t):
    """Camera centres from world-to-camera (R, t): c = -R^T t."""
    out = np.full((len(R), 3), np.nan)
    for i in range(len(R)):
        if np.isfinite(R[i]).all() and np.isfinite(t[i]).all():
            out[i] = -R[i].T @ t[i]
    return out


def rot_err_deg(A, B):
    if not (np.isfinite(A).all() and np.isfinite(B).all()):
        return np.nan
    c = (np.trace(A.T @ B) - 1.0) / 2.0
    return float(np.degrees(np.arccos(np.clip(c, -1.0, 1.0))))


def draw_topdown(path_true, path_est, up, out_png, size=900, margin=60):
    """Top-down view of both trajectories, with error whiskers."""
    # Build a floor basis orthogonal to up so the plot is a real plan view
    # rather than an axis-aligned projection that tilts with the model.
    up = up / max(np.linalg.norm(up), 1e-12)
    a = np.array([1.0, 0, 0])
    if abs(a @ up) > 0.9:
        a = np.array([0, 1.0, 0])
    e0 = a - (a @ up) * up
    e0 /= max(np.linalg.norm(e0), 1e-12)
    e1 = np.cross(up, e0)

    def to2d(P):
        return np.stack([P @ e0, P @ e1], axis=1)

    T2, E2 = to2d(path_true), to2d(path_est)
    fin = np.isfinite(E2[:, 0])
    allpts = np.vstack([T2, E2[fin]]) if fin.any() else T2
    lo, hi = allpts.min(0), allpts.max(0)
    span = max((hi - lo).max(), 1e-6)
    sc = (size - 2 * margin) / span

    img = np.full((size, size, 3), 22, np.uint8)

    def px(p):
        q = (p - lo) * sc
        return int(margin + q[0]), int(size - margin - q[1])

    # 1 m grid
    step = 1.0
    g = lo[0] - (lo[0] % step)
    while g < hi[0] + step:
        x = px(np.array([g, lo[1]]))[0]
        cv2.line(img, (x, margin), (x, size - margin), (40, 40, 40), 1)
        g += step
    g = lo[1] - (lo[1] % step)
    while g < hi[1] + step:
        y = px(np.array([lo[0], g]))[1]
        cv2.line(img, (margin, y), (size - margin, y), (40, 40, 40), 1)
        g += step

    # error whiskers first, so the paths draw on top
    for i in range(len(T2)):
        if fin[i]:
            cv2.line(img, px(T2[i]), px(E2[i]), (60, 60, 110), 1)

    for i in range(len(T2) - 1):
        cv2.line(img, px(T2[i]), px(T2[i + 1]), (0, 220, 0), 2)
    prev = None
    for i in range(len(E2)):
        if not fin[i]:
            prev = None
            continue
        if prev is not None:
            cv2.line(img, px(E2[prev]), px(E2[i]), (230, 80, 230), 2)
        prev = i

    cv2.putText(img, "truth", (margin, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                (0, 220, 0), 2)
    cv2.putText(img, "estimate", (margin + 90, 30), cv2.FONT_HERSHEY_SIMPLEX,
                0.6, (230, 80, 230), 2)
    cv2.putText(img, "grid = 1 m", (size - 170, 30), cv2.FONT_HERSHEY_SIMPLEX,
                0.55, (150, 150, 150), 1)
    cv2.imwrite(out_png, img)


def draw_error_plot(pe, re, out_png, w=1100, h=460, margin=64):
    img = np.full((h, w, 3), 22, np.uint8)
    n = len(pe)
    if n < 2:
        cv2.imwrite(out_png, img)
        return
    pmax = np.nanmax(pe) if np.isfinite(pe).any() else 1.0
    rmax = np.nanmax(re) if np.isfinite(re).any() else 1.0
    pmax = max(pmax, 1e-6); rmax = max(rmax, 1e-6)

    def xy(i, v, vmax):
        x = margin + int((w - 2 * margin) * i / max(n - 1, 1))
        y = h - margin - int((h - 2 * margin) * min(v / vmax, 1.0))
        return x, y

    cv2.line(img, (margin, h - margin), (w - margin, h - margin), (90, 90, 90), 1)
    cv2.line(img, (margin, margin), (margin, h - margin), (90, 90, 90), 1)
    for arr, vmax, col in ((pe, pmax, (120, 200, 255)), (re, rmax, (255, 180, 90))):
        prev = None
        for i in range(n):
            if not np.isfinite(arr[i]):
                prev = None
                continue
            p = xy(i, arr[i], vmax)
            if prev is not None:
                cv2.line(img, prev, p, col, 2)
            prev = p
    cv2.putText(img, f"position error (max {pmax:.2f} m)", (margin, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (120, 200, 255), 2)
    cv2.putText(img, f"rotation error (max {rmax:.1f} deg)", (margin + 330, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 180, 90), 2)
    cv2.putText(img, "frame", (w // 2 - 25, h - 18), cv2.FONT_HERSHEY_SIMPLEX,
                0.55, (150, 150, 150), 1)
    cv2.imwrite(out_png, img)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--truth", default="flythrough_truth.npz")
    ap.add_argument("--est", default="est.npz")
    ap.add_argument("--prefix", default="score",
                    help="output PNGs are <prefix>_topdown.png and "
                         "<prefix>_error.png")
    ap.add_argument("--pos-ok", type=float, default=0.25,
                    help="position error counted as correct, in metres")
    ap.add_argument("--rot-ok", type=float, default=5.0,
                    help="rotation error counted as correct, in degrees")
    args = ap.parse_args()

    for f in (args.truth, args.est):
        if not os.path.exists(f):
            print(f"[ERROR] missing {f}")
            return 1

    T = np.load(args.truth, allow_pickle=False)
    E = np.load(args.est, allow_pickle=True)

    Rt, tt = T["R"], T["t"]
    Re, te = E["R"], E["t"]
    status = [str(x) for x in E["status"]] if "status" in E.files else None

    # Scale sanity. Both sides are metric only if the map was built with the
    # same --room-width; a mismatch makes every error meaningless rather than
    # merely wrong, so say so loudly instead of printing numbers.
    st, se = float(T["scale"]), float(E["scale"])
    if abs(st / se - 1.0) > 0.01:
        print("[ERROR] the flythrough and the run used DIFFERENT map scales")
        print(f"        truth 1 unit = {st:.4f} m, run 1 unit = {se:.4f} m")
        print("        Re-run both with the same --room-width/--room-height.")
        return 1

    n = min(len(Rt), len(Re))
    if len(Rt) != len(Re):
        print(f"[WARN] {len(Rt)} truth frames vs {len(Re)} logged frames — "
              f"comparing the first {n}. (Frames can be lost if the run was "
              f"quit early.)")
    Rt, tt, Re, te = Rt[:n], tt[:n], Re[:n], te[:n]

    ct, ce = centres_of(Rt, tt), centres_of(Re, te)
    pe = np.linalg.norm(ce - ct, axis=1)
    re = np.array([rot_err_deg(Rt[i], Re[i]) for i in range(n)])

    solved = np.isfinite(pe)
    ns = int(solved.sum())

    print("=" * 68)
    print(f"  SCORE — {os.path.basename(args.est)} vs "
          f"{os.path.basename(args.truth)}")
    print("=" * 68)
    print(f"  frames            : {n}")
    print(f"  solved            : {ns}  ({ns/max(n,1)*100:.0f}%)")
    if ns == 0:
        print()
        print("  The tracker never reported a pose. That is a result, not a")
        print("  crash: check the run's console for whether initialisation")
        print("  was refused, and see HANDOFF.md section 6.")
        print("=" * 68)
        return 0

    good = solved & (pe < args.pos_ok) & (re < args.rot_ok)
    print(f"  within {args.pos_ok} m / {args.rot_ok} deg : "
          f"{int(good.sum())}  ({good.sum()/max(n,1)*100:.0f}% of all frames)")
    print()
    print(f"  position error    : median {np.nanmedian(pe):.3f} m   "
          f"p90 {np.nanpercentile(pe,90):.3f} m   "
          f"max {np.nanmax(pe):.3f} m")
    print(f"  rotation error    : median {np.nanmedian(re):.2f} deg  "
          f"p90 {np.nanpercentile(re,90):.2f} deg  "
          f"max {np.nanmax(re):.2f} deg")

    if status:
        print()
        print("  frames by status:")
        for s in sorted(set(status[:n])):
            c = sum(1 for x in status[:n] if x == s)
            sel = np.array([x == s for x in status[:n]]) & solved
            extra = (f"   median err {np.nanmedian(pe[sel]):.3f} m"
                     if sel.any() else "")
            print(f"    {s:<28} {c:>5}{extra}")

    # Drift vs jump: a monotone rise is odometry drifting with nothing pulling
    # it back; steps down mean relocalisation fired and worked.
    fin = np.where(solved)[0]
    if len(fin) > 8:
        half = len(fin) // 2
        e1 = np.nanmedian(pe[fin[:half]])
        e2 = np.nanmedian(pe[fin[half:]])
        print()
        print(f"  first half median : {e1:.3f} m")
        print(f"  second half median: {e2:.3f} m")
        if e2 > max(e1 * 1.5, e1 + 0.05):
            print("  --> error GROWS through the run: odometry drifting with")
            print("      nothing correcting it. Relocalisation is not firing,")
            print("      or is firing and failing.")
        else:
            print("  --> error is not growing; the outside check is holding.")

    td = f"{args.prefix}_topdown.png"
    ep = f"{args.prefix}_error.png"
    up = T["up"] if "up" in T.files else np.array([0, 1.0, 0])
    draw_topdown(ct, ce, np.asarray(up, float), td)
    draw_error_plot(pe, re, ep)
    print()
    print(f"  wrote {td}   (plan view: truth green, estimate magenta)")
    print(f"  wrote {ep}   (error against frame number)")
    print("=" * 68)
    return 0


if __name__ == "__main__":
    sys.exit(main())
