#!/usr/bin/env python3
"""
simplify_model.py — merge the splat into fewer, larger Gaussians.

Why
---
Danny's instruction is to approximate the camera image with 2D Gaussians,
take the peaks, and compare those peaks to the model's 3D Gaussians. That
presumes a peak IS a Gaussian. Measured on this model, it is not:

    Gaussians contributing to a peak      10.7 on average
    share held by the largest one         17.4%
    peaks with any Gaussian above 50%     19%

which is why every attempt to match peaks to individual Gaussians behaved
like guessing. The cause is scale. Luma fits about a million Gaussians to a
3 m room, so the median one is a few millimetres across and projects to well
under a pixel at working distance. Image structure -- a poster corner, the
edge of a monitor -- is tens of pixels. Danny's correspondence is between two
things that live at different scales, and no matcher can repair that.

So change the scale of the model rather than the matcher. Merging a cluster
of overlapping Gaussians into one is the standard moment-preserving mixture
reduction: keep the total weight, put the new centre at the weighted mean,
and set the new covariance to the weighted spread of the parts PLUS their own
covariances, which is what carries the cluster's extent into the result.

    mu    = sum(w_i mu_i) / sum(w_i)
    Sigma = sum(w_i (Sigma_i + (mu_i-mu)(mu_i-mu)^T)) / sum(w_i)

This is exact for the first two moments, so the merged Gaussian occupies the
same place and spread as the group it replaces.

Weighting is by opacity times footprint, following the importance scores used
by the 3DGS compression literature (LightGaussian and similar): a Gaussian
matters in proportion to how much light it puts on screen, not to how many
neighbours it has.

    python3 simplify_model.py --measure          # does merging help?
    python3 simplify_model.py --voxel 0.04 --out room_merged.npz
"""

from __future__ import annotations

import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def merge(means, cov3, colors, opacity, voxel=0.04, colour_bins=3,
          min_weight=1e-6, verbose=True):
    """
    Group Gaussians by position and rough colour, then merge each group.

    Colour takes part in the key because two surfaces can pass within a few
    centimetres of each other -- a dark monitor against a white wall -- and
    averaging across that boundary would invent a grey Gaussian belonging to
    neither. Splitting the cell by coarse colour keeps the boundary intact.
    """
    means = np.asarray(means, float)
    colors = np.asarray(colors, float)
    op = np.asarray(opacity, float).ravel()

    # Importance: light actually delivered. det(Sigma)^(1/2) is the footprint.
    det = np.maximum(np.linalg.det(cov3), 1e-18)
    w = np.clip(op, 1e-4, 1.0) * np.power(det, 1.0 / 6.0)
    w = np.maximum(w, min_weight)

    key_pos = np.floor(means / voxel).astype(np.int64)
    key_col = np.clip((colors * colour_bins).astype(np.int64), 0,
                      colour_bins - 1)
    key = np.concatenate([key_pos, key_col], axis=1)
    _uniq, inv, counts = np.unique(key, axis=0, return_inverse=True,
                                   return_counts=True)
    n_out = len(counts)

    sw = np.bincount(inv, weights=w, minlength=n_out)
    sw = np.maximum(sw, 1e-12)
    mu = np.stack([np.bincount(inv, weights=w * means[:, d], minlength=n_out)
                   for d in range(3)], axis=1) / sw[:, None]
    col = np.stack([np.bincount(inv, weights=w * colors[:, d], minlength=n_out)
                    for d in range(3)], axis=1) / sw[:, None]

    d = means - mu[inv]
    cov = np.zeros((n_out, 3, 3))
    for a in range(3):
        for b in range(a, 3):
            v = np.bincount(inv, weights=w * (cov3[:, a, b] + d[:, a] * d[:, b]),
                            minlength=n_out) / sw
            cov[:, a, b] = v
            if a != b:
                cov[:, b, a] = v

    # Opacity of the merged Gaussian: the weighted mean of its parts. Summing
    # would make dense clusters opaque far beyond anything they represented.
    new_op = np.bincount(inv, weights=w * op, minlength=n_out) / sw

    # Keep the result numerically safe to invert.
    for i in range(3):
        cov[:, i, i] = np.maximum(cov[:, i, i], (0.25 * voxel) ** 2 * 0.01)

    if verbose:
        print(f"  [merge] voxel {voxel*100:.0f} cm, colour {colour_bins}^3 -> "
              f"{len(means):,} into {n_out:,} "
              f"({n_out/max(len(means),1)*100:.1f}%)")
    return {"means": mu, "cov3": cov, "colors": col,
            "opacity": np.clip(new_op, 0.01, 1.0)}


def peak_dominance(gg, cov3, R, t, K, width, height, n_peaks=250,
                   depth_tol=1.06, sample_radius=6.0):
    """
    At each fitted image peak, what share of the light does the single
    biggest contributing Gaussian supply?

    This is the number Danny's method depends on. Computed exactly: project
    every Gaussian, keep those on the visible surface at that pixel, evaluate
    each one's actual contribution there, and compare the largest against the
    total. Returns (median_share, mean_contributors, fraction_above_half).
    """
    import cv2
    from gaussian_features import project_gaussians
    from image_gaussians import fit_image_gaussians
    import splat_render as SR

    img, mask, z = SR.render_u8(gg["means"], cov3, gg["colors"], gg["opacity"],
                                R, t, K, width, height, gray=False)
    if img is None:
        return None
    f = fit_image_gaussians(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY),
                            max_components=n_peaks)
    uv_pk = f["uv"]
    if len(uv_pk) < 20:
        return None

    uv, cov2, depth, vis = project_gaussians(gg["means"], cov3, R, t, K,
                                             width, height)
    idx = np.where(vis)[0]
    if len(idx) < 50:
        return None
    C = cov2[idx].copy()
    C[:, 0, 0] += 0.3
    C[:, 1, 1] += 0.3
    det = np.maximum(C[:, 0, 0] * C[:, 1, 1] - C[:, 0, 1] ** 2, 1e-12)
    inv00 = C[:, 1, 1] / det
    inv11 = C[:, 0, 0] / det
    inv01 = -C[:, 0, 1] / det
    op = np.clip(gg["opacity"].ravel()[idx], 0.01, 1.0)
    P = uv[idx]
    dep = depth[idx]

    shares, counts = [], []
    for p in uv_pk:
        near = np.where((np.abs(P[:, 0] - p[0]) < sample_radius) &
                        (np.abs(P[:, 1] - p[1]) < sample_radius))[0]
        if len(near) < 2:
            continue
        zz = z[min(int(p[1]), height - 1), min(int(p[0]), width - 1)]
        if zz <= 0:
            continue
        on = near[dep[near] <= zz * depth_tol]      # the visible surface only
        if len(on) < 2:
            continue
        dx = p[0] - P[on, 0]
        dy = p[1] - P[on, 1]
        q = inv00[on] * dx * dx + 2 * inv01[on] * dx * dy + inv11[on] * dy * dy
        c = op[on] * np.exp(-0.5 * q)
        s = c.sum()
        if s <= 1e-9:
            continue
        shares.append(float(c.max() / s))
        counts.append(float((c > 0.01 * c.max()).sum()))
    if not shares:
        return None
    shares = np.array(shares)
    return (float(np.median(shares)), float(np.mean(counts)),
            float((shares > 0.5).mean()), len(shares))


def measure(model="gs_Idan_room_4.ply", room_width=2.927, room_height=2.65,
            scene_cache="scene_cache.npz", voxels=(0.0, 0.02, 0.04, 0.08),
            width=320, height=240):
    """Does merging make a peak correspond to a single Gaussian?"""
    import time
    from gaussian_peak_map import load_scene, _view_list
    from render_compare import pose_looking
    import splat_render as SR

    gg, cov3, up, scale, spots = load_scene(model, room_width, room_height,
                                            scene_cache, verbose=False)
    K = np.array([[0.75 * width, 0, width / 2],
                  [0, 0.75 * width, height / 2], [0, 0, 1.0]])
    R = t = None
    for p, yaw, pit in _view_list(spots, 10, (-30.0, -12.0, 4.0)):
        R0, t0 = pose_looking(np.asarray(p, float), up, yaw, pit)
        c, m, _ = SR.render_u8(gg["means"], cov3, gg["colors"], gg["opacity"],
                               R0, t0, K, width, height, gray=False)
        if c is not None and m.mean() > 0.6:
            R, t = R0, t0
            break
    if R is None:
        print("no usable view")
        return 1

    print("\n  voxel |  Gaussians | render |  top share | contributors | "
          ">50% | cover")
    print("  " + "-" * 74)
    for v in voxels:
        if v <= 0:
            g2, c2 = gg, cov3
            label = "none"
        else:
            m = merge(gg["means"], cov3, gg["colors"], gg["opacity"],
                      voxel=v, verbose=False)
            g2 = {"means": m["means"], "colors": m["colors"],
                  "opacity": m["opacity"]}
            c2 = m["cov3"]
            label = f"{v*100:.0f} cm"
        a = time.perf_counter()
        img, mask, _z = SR.render_u8(g2["means"], c2, g2["colors"],
                                     g2["opacity"], R, t, K, width, height,
                                     gray=False)
        ms = (time.perf_counter() - a) * 1000
        if img is None:
            print(f"  {label:>6} | {len(g2['means']):10,} | render failed")
            continue
        d = peak_dominance(g2, c2, R, t, K, width, height)
        if d is None:
            print(f"  {label:>6} | {len(g2['means']):10,} | {ms:5.0f}ms | "
                  f"(too few peaks)")
            continue
        med, ncon, above, npk = d
        print(f"  {label:>6} | {len(g2['means']):10,} | {ms:5.0f}ms | "
              f"{med*100:8.1f}% | {ncon:12.1f} | {above*100:4.0f}% | "
              f"{mask.mean()*100:3.0f}%")
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="gs_Idan_room_4.ply")
    ap.add_argument("--room-width", type=float, default=2.927)
    ap.add_argument("--room-height", type=float, default=2.65)
    ap.add_argument("--scene-cache", default="scene_cache.npz")
    ap.add_argument("--measure", action="store_true")
    ap.add_argument("--voxel", type=float, default=0.04)
    ap.add_argument("--colour-bins", type=int, default=3)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    if a.measure:
        return measure(a.model, a.room_width, a.room_height, a.scene_cache)

    from gaussian_peak_map import load_scene
    gg, cov3, up, scale, spots = load_scene(a.model, a.room_width,
                                            a.room_height, a.scene_cache,
                                            verbose=True)
    m = merge(gg["means"], cov3, gg["colors"], gg["opacity"], voxel=a.voxel,
              colour_bins=a.colour_bins)
    out = a.out or f"merged_{int(a.voxel*100):02d}cm.npz"
    np.savez(out, means=m["means"], cov3=m["cov3"], colors=m["colors"],
             opacity=m["opacity"], up=up, scale=scale, spots=spots,
             voxel=a.voxel, model=os.path.basename(a.model))
    print(f"  wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
