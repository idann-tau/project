#!/usr/bin/env python3
"""
dominance_exact.py — re-test the premise Danny's method rests on, correctly.

    python3 dominance_exact.py --voxel 0 --scale 2

Why this is being re-run
------------------------
Danny's step 3 asks us to take the peaks of a 2D Gaussian fit to the image
and match them to the model's 3D Gaussians. That presumes an image peak is
largely ONE Gaussian. We measured it and reported it was not -- 36.5
Gaussians per peak, the largest contributing 15.7% -- and rejected the step
on that basis.

Both halves of that measurement were wrong, and in the same direction:

  * It ran on a model we had silently decimated. `Scene.__init__` defaults to
    `voxel=0.04`, which merges gs_Idan_room_4.ply from 1,066,157 Gaussians to
    93,826 -- 8.8% of the model. In a 2.9 m room at 320 px wide, 4 cm is
    about 5 px, so the merge deleted exactly the scale of detail the
    measurement was looking for, and then the measurement reported it
    missing. Every Gaussian left is a blend of the eleven it replaced, so of
    course no single one dominates.

  * It weighted each Gaussian by its raw footprint value w_i, ignoring
    occlusion. In a splat what reaches the pixel is T_i * w_i, with
    T_i = prod_{j<i} (1 - w_j) over everything nearer. Gaussians behind an
    opaque front surface contribute nothing to the image but were counted
    at full strength, inflating the contributor count and deflating every
    share. The old code approximated this with a depth-tolerance cut,
    keeping anything within 6% of the z-buffer, which is not the same thing.

This file computes the exact composited contribution of every Gaussian at
every peak pixel -- the same arithmetic the corrected rasteriser performs --
and reports the share held by the largest.
"""

from __future__ import annotations

# Pin the BLAS thread pools before numpy loads. On Windows this build's
# threaded BLAS has already killed this project once with an access
# violation and no Python traceback; a script that prints nothing at all and
# returns to the prompt is what that looks like.
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import faulthandler
import sys
import traceback

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def dominance(scene, R, t, K, width, height, n_peaks=250, w_cap=0.995):
    """
    Share of each image peak's light supplied by its single largest Gaussian.

    Contribution is T_i * w_i, exactly as composited, so occluded Gaussians
    count for nothing and a peak on an opaque front surface is attributed to
    the Gaussians actually painting it.
    """
    from gaussian_features import project_gaussians
    from image_gaussians import fit_image_gaussians
    import splat_render as SR

    f32, mask, _z = SR.render_ewa(scene.means, scene.cov3, scene.colors,
                                  scene.opacity, R, t, K, width, height)
    if f32 is None:
        return None
    img = (f32 * 255).astype(np.uint8)
    fit = fit_image_gaussians(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY),
                              max_components=n_peaks)
    peaks = fit["uv"]
    if len(peaks) < 20:
        return None

    uv, cov2, depth, vis = project_gaussians(scene.means, scene.cov3,
                                             R, t, K, width, height)
    idx = np.where(vis)[0]
    C = cov2[idx].astype(np.float64)
    a11, a22, a12 = C[:, 0, 0] + 0.3, C[:, 1, 1] + 0.3, C[:, 0, 1]
    det = np.maximum(a11 * a22 - a12 * a12, 1e-12)
    i00, i11, i01 = a22 / det, a11 / det, -a12 / det
    half = 0.5 * (a11 + a22)
    rad = 3.0 * np.sqrt(half + np.sqrt(np.maximum(half * half - det, 0.0)))
    P, dep = uv[idx], depth[idx]
    op = np.clip(scene.opacity.ravel()[idx], 0.0, w_cap)

    shares, counts, eff_counts = [], [], []
    for p in peaks:
        # every Gaussian whose 3-sigma footprint reaches this pixel
        near = np.where((np.abs(P[:, 0] - p[0]) < rad) &
                        (np.abs(P[:, 1] - p[1]) < rad))[0]
        if len(near) < 2:
            continue
        o = near[np.argsort(dep[near])]           # front to back
        dx, dy = p[0] - P[o, 0], p[1] - P[o, 1]
        q = i00[o] * dx * dx + 2 * i01[o] * dx * dy + i11[o] * dy * dy
        w = np.where(q <= 9.0, op[o] * np.exp(-0.5 * np.minimum(q, 60.0)), 0.0)
        T = np.concatenate([[1.0], np.cumprod(1.0 - w)[:-1]])
        c = T * w                                  # what actually reaches it
        s = c.sum()
        if s <= 1e-9:
            continue
        shares.append(c.max() / s)
        counts.append(int((w > 1e-3).sum()))
        # how many Gaussians supply 90% of the pixel
        cs = np.cumsum(np.sort(c)[::-1]) / s
        eff_counts.append(int(np.searchsorted(cs, 0.90) + 1))
    if not shares:
        return None
    return (float(np.median(shares)), float(np.mean(counts)),
            float(np.mean(np.array(shares) > 0.5)), float(np.median(eff_counts)),
            len(shares))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="gs_Idan_room_4.ply")
    ap.add_argument("--gt", default="gt_capture.npz")
    ap.add_argument("--room-width", type=float, default=2.927)
    ap.add_argument("--room-height", type=float, default=2.65)
    ap.add_argument("--voxel", type=float, nargs="+", default=[0.04, 0.0])
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--peaks", type=int, default=250)
    a = ap.parse_args()
    faulthandler.enable()
    print(f"  loading {a.model} ...", flush=True)

    from gaussian_locator import Scene
    d = np.load(a.gt, allow_pickle=False)
    R0, t0, K = d["R"], d["t"], d["K"]
    W, H = int(d["width"]), int(d["height"])
    d.close()
    if a.scale != 1.0:
        K = K.copy().astype(float)
        K[:2] *= a.scale
        W, H = int(W * a.scale), int(H * a.scale)

    print(f"\n  {W}x{H}, {a.peaks} peaks, exact front-to-back contributions\n")
    print(f"  {'model':>26s} | {'largest share':>13s} | {'overlapping':>11s} "
          f"| {'for 90%':>7s} | {'>50%':>5s}")
    print("  " + "-" * 76)
    for vox in a.voxel:
        sc = Scene(a.model, a.room_width, a.room_height, vox, verbose=False)
        r = dominance(sc, R0, t0, K, W, H, a.peaks)
        tag = (f"{len(sc.means):,} (voxel {vox})" if vox
               else f"{len(sc.means):,} (full)")
        if r is None:
            print(f"  {tag:>26s} | (no result)")
            continue
        med, cnt, above, eff, n = r
        print(f"  {tag:>26s} | {med*100:12.1f}% | {cnt:11.1f} | {eff:7.0f} "
              f"| {above*100:4.0f}%")
    print("\n  'largest share'  light at the peak from its biggest Gaussian")
    print("  'overlapping'    Gaussians whose footprint reaches the pixel")
    print("  'for 90%'        how many are needed to make up 90% of the light")
    print("  '>50%'           peaks with a single Gaussian over half\n")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception:
        traceback.print_exc()
        sys.exit(1)
