#!/usr/bin/env python3
"""
score_landscape.py — is the information there at all?

    python3 score_landscape.py

The question this project keeps failing to answer
-------------------------------------------------
Every localisation attempt here bottoms out around 20 cm. Two very different
explanations produce that symptom and I have never separated them:

    A. the estimator is bad -- the matching, the descriptors, the PnP, the
       search. The true pose is a sharp, isolated optimum and we simply are
       not finding it.

    B. the objective is flat -- many poses across a 20 cm ball render
       near-identically, because the model is blurry. Then NO method finds
       the true pose better than 20 cm, and every algorithmic change is
       wasted effort.

These are distinguishable without any estimator at all. Take the one pose we
know to be true (gt_capture.npz), walk away from it in each degree of freedom,
and score the render against the real photograph at every step. That traces
the objective directly.

    If the score peaks sharply at zero offset  -> explanation A.
       The signal exists; our estimator is throwing it away, and it is worth
       building a better one.

    If the score is flat, or peaks somewhere else -> explanation B.
       No estimator can beat the width of that plateau on this scan, and the
       honest deliverable is the measurement, not another algorithm.

This is the experiment that should have come first.

Outputs `score_landscape.png` (one curve per degree of freedom) and prints
the peak location and the half-width of the optimum in each.
"""

from __future__ import annotations

import argparse
import os
import sys
import time

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from gaussian_locator import Scene, fill_holes, match_sharpness  # noqa: E402
from render_compare import photo_score, prepare_target, _opponent  # noqa: E402


_SHARPEN = True
_BLUR = 1.5
_RENDERER = "sampled"


def _render(scene, R, t, K, W, H):
    if _RENDERER == "sampled":
        return scene.render(R, t, K, W, H)
    import splat_render as SR
    f32, mask, z = SR.render_ewa(scene.means, scene.cov3, scene.colors,
                                 scene.opacity, R, t, K, W, H)
    if f32 is None:
        return None, None, None
    return (f32 * 255).astype(np.uint8), mask, z


def score_pose(scene, R, t, K, W, H, tgt, tg, w_col=0.30):
    """Photometric agreement between the model rendered at (R, t) and the photo."""
    im, mask, _z = _render(scene, R, t, K, W, H)
    if im is None or mask.mean() < 0.25:
        return np.nan
    f = fill_holes(im, mask)
    if _SHARPEN:
        f = match_sharpness(f)
    lum, c1, c2 = _opponent(f.astype(np.float32))
    r = np.stack([lum / 255.0, c1, c2], 2).astype(np.float32)
    return float(photo_score(r, mask, tgt, tg, w_col=w_col, blur=_BLUR))


def _rot(axis, deg):
    a = np.radians(deg)
    k = np.asarray(axis, float)
    k = k / np.linalg.norm(k)
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(a) * K + (1 - np.cos(a)) * (K @ K)


def half_width(offs, vals, frac=0.5):
    """
    How far you can move before the score falls `frac` of the way from its
    peak to its worst value on this sweep. This is the resolution limit: any
    pose inside it is photometrically indistinguishable from the best one.
    """
    v = np.asarray(vals, float)
    ok = np.isfinite(v)
    if ok.sum() < 3:
        return np.nan
    o, v = np.asarray(offs, float)[ok], v[ok]
    hi, lo = np.nanmax(v), np.nanmin(v)
    if hi - lo < 1e-9:
        return np.inf
    thr = hi - frac * (hi - lo)
    i = int(np.argmax(v))
    left = o[i]
    for j in range(i, -1, -1):
        if v[j] < thr:
            left = o[j]
            break
    right = o[i]
    for j in range(i, len(o)):
        if v[j] < thr:
            right = o[j]
            break
    return float(right - left)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="gs_Idan_room_4.ply")
    ap.add_argument("--gt", default="gt_capture.npz")
    ap.add_argument("--room-width", type=float, default=2.927)
    ap.add_argument("--room-height", type=float, default=2.65)
    ap.add_argument("--span", type=float, default=0.60, help="metres each way")
    ap.add_argument("--steps", type=int, default=25)
    ap.add_argument("--ang-span", type=float, default=20.0, help="degrees each way")
    ap.add_argument("--colour-weight", type=float, default=0.30)
    ap.add_argument("--scale", type=float, default=1.0,
                    help="render resolution multiplier")
    ap.add_argument("--blur", type=float, default=1.5)
    ap.add_argument("--sharpen-match", type=int, default=1,
                    help="0 disables match_sharpness (which blurs the render)")
    ap.add_argument("--renderer", choices=("sampled", "ewa"), default="sampled")
    ap.add_argument("--voxel", type=float, default=0.04,
                    help="0 uses the full model; 0.04 was the silent default "
                         "that every earlier measurement ran on")
    ap.add_argument("--out", default="score_landscape.png")
    a = ap.parse_args()
    global _SHARPEN, _BLUR, _RENDERER
    _SHARPEN, _BLUR, _RENDERER = bool(a.sharpen_match), a.blur, a.renderer

    scene = Scene(a.model, a.room_width, a.room_height, a.voxel, verbose=False)
    d = np.load(a.gt, allow_pickle=False)
    img, R0, t0, K = d["image"], d["R"], d["t"], d["K"]
    W, H = int(d["width"]), int(d["height"])
    d.close()
    if a.scale != 1.0:
        # The intrinsics scale with the image; the pose does not.
        K = K.copy().astype(float)
        K[:2] *= a.scale
        W, H = int(round(W * a.scale)), int(round(H * a.scale))
    tgt, tg = prepare_target(cv2.resize(img, (W, H)), W, H)

    C0 = -R0.T @ t0                      # true camera centre
    right, down, fwd = R0[0], R0[1], R0[2]

    s_true = score_pose(scene, R0, t0, K, W, H, tgt, tg, a.colour_weight)
    print(f"\n  render {W}x{H}, {len(scene.means):,} gaussians, "
          f"{_RENDERER} renderer, voxel {a.voxel}")
    print(f"  score at the TRUE pose: {s_true:+.4f}\n")

    offs = np.linspace(-a.span, a.span, a.steps)
    angs = np.linspace(-a.ang_span, a.ang_span, a.steps)

    sweeps = []
    # translation along the camera's own axes: sideways, vertical, forward.
    for name, axis, xs, unit in (
            ("translate right", right, offs, "m"),
            ("translate down", down, offs, "m"),
            ("translate forward", fwd, offs, "m")):
        vals = []
        t_a = time.perf_counter()
        for o in xs:
            C = C0 + o * axis
            vals.append(score_pose(scene, R0, -R0 @ C, K, W, H, tgt, tg,
                                   a.colour_weight))
        sweeps.append((name, xs, np.array(vals), unit))
        print(f"  {name:20s} done in {time.perf_counter()-t_a:5.1f}s")

    # rotation about the camera's own axes: pitch, yaw, roll.
    for name, axis, xs, unit in (
            ("rotate pitch", right, angs, "deg"),
            ("rotate yaw", down, angs, "deg"),
            ("rotate roll", fwd, angs, "deg")):
        vals = []
        t_a = time.perf_counter()
        for o in xs:
            R = _rot(axis, o) @ R0
            vals.append(score_pose(scene, R, -R @ C0, K, W, H, tgt, tg,
                                   a.colour_weight))
        sweeps.append((name, xs, np.array(vals), unit))
        print(f"  {name:20s} done in {time.perf_counter()-t_a:5.1f}s")

    print(f"\n  {'degree of freedom':20s} | {'peak at':>9s} | {'peak score':>10s} "
          f"| {'half-width':>11s}")
    print("  " + "-" * 60)
    verdict = []
    for name, xs, vals, unit in sweeps:
        if not np.isfinite(vals).any():
            continue
        i = int(np.nanargmax(vals))
        hw = half_width(xs, vals)
        print(f"  {name:20s} | {xs[i]:+8.3f}{unit[:1]} | {vals[i]:+10.4f} "
              f"| {hw:8.3f} {unit}")
        verdict.append((name, xs[i], vals[i], hw, unit))

    _plot(sweeps, s_true, a.out)
    print(f"\n  wrote {a.out}")

    # --- read it out loud ------------------------------------------------
    trans = [v for v in verdict if v[4] == "m"]
    off = max(abs(v[1]) for v in trans) if trans else float("nan")
    print("\n  " + "=" * 60)
    if off <= 0.05:
        print("  The optimum sits ON the true pose in every direction.")
        print("  The signal is there. The estimator is what is losing it.")
    else:
        print(f"  The optimum is {off*100:.0f} cm away from the true pose.")
        print("  A better estimator would find the WRONG answer -- the")
        print("  objective itself does not peak at the truth on this scan.")
    if trans:
        print(f"  Poses within ~{np.nanmedian([v[3] for v in trans])*100:.0f} cm "
              f"are photometrically indistinguishable.")
    print("  " + "=" * 60 + "\n")
    return 0


def _plot(sweeps, s_true, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 3, figsize=(14, 7))
    for ax, (name, xs, vals, unit) in zip(axes.ravel(), sweeps):
        ax.plot(xs, vals, "-o", ms=3, lw=1.4)
        ax.axvline(0, color="k", ls="--", lw=1, label="true pose")
        ax.axhline(s_true, color="g", ls=":", lw=1)
        i = int(np.nanargmax(vals)) if np.isfinite(vals).any() else 0
        ax.plot([xs[i]], [vals[i]], "r*", ms=14, label="best")
        ax.set_title(name)
        ax.set_xlabel(unit)
        ax.set_ylabel("agreement with photo")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7)
    fig.suptitle("Does the photometric objective peak at the true camera pose?")
    fig.tight_layout()
    fig.savefig(out, dpi=110)


if __name__ == "__main__":
    sys.exit(main())
