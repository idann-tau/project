#!/usr/bin/env python3
"""
gaussian_dominance.py — pick landmarks by measuring, not by proxy.

The problem
-----------
Danny's method matches peaks in the camera image to individual 3D Gaussians.
That requires a peak to HAVE a single parent Gaussian. Measured on this model
with a real EWA render, across 403 peaks at 12 poses, it usually does not:

    top-1 Gaussian's share of a peak : median 17.4%
    effective Gaussians per peak     : median 10.7
    peaks with a dominant (>50%) parent : 19%

So for 71% of peaks the correspondence the method needs does not exist. But
19% is not nothing, and those peaks are exactly the ones the method CAN work
on. The task is to find them.

Why this is different from select_landmarks
-------------------------------------------
`gaussian_features.select_landmarks` already tries, using proxies: apparent
size in pixels, isolation from neighbours, opacity, anisotropy. Measured, it
helps -- selected Gaussians own 22.8% of the light at their own centre against
7.7% for the rest, a 2.96x improvement, and 40% of them are dominant against
29%.

But dominance is not a thing that has to be guessed at. It is directly
computable: render the model, and for each Gaussian divide its own peak weight
by the total accumulated weight at its centre pixel. That ratio IS its share.
Averaging over many viewpoints gives a per-Gaussian score, and keeping the top
of that distribution selects for the property the method actually needs
instead of for four things correlated with it.

    python3 gaussian_dominance.py --model <splat>.ply \\
        --room-width 2.927 --room-height 2.65 --out dominance.npz
"""

from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gaussian_features import load_gaussians, covariances, project_gaussians
from gaussian_tracker import GaussianMap
from render_compare import pose_looking
import splat_render as SR


def _own_deposit(uv, cov2, opacity, xi, yi, n_samples=9):
    """
    How much weight a Gaussian puts into its OWN centre pixel.

    Mirrors splat_render exactly: the same sunflower sample pattern, the same
    falloff, the same bilinear split. Only the samples that land in the centre
    pixel count, which is what makes the ratio against the renderer's
    accumulator a true share rather than a number with no ceiling.
    """
    cov = cov2.copy()
    cov[:, 0, 0] += 0.3
    cov[:, 1, 1] += 0.3
    ex, ey, r1, r2 = SR._ellipse_axes(cov)
    r1 = np.clip(r1, 0.35, 24.0)
    r2 = np.clip(r2, 0.35, 24.0)
    off = SR._sample_offsets(n_samples)
    fall = np.exp(-0.5 * (np.linalg.norm(off, axis=1) * 1.4) ** 2)
    own = np.zeros(len(uv))
    for k in range(len(off)):
        ax = ex * r1 * off[k, 0] + (-ey * r2) * off[k, 1]
        ay = ey * r1 * off[k, 0] + (ex * r2) * off[k, 1]
        px = uv[:, 0] + ax
        py = uv[:, 1] + ay
        x0 = np.floor(px).astype(np.int64)
        y0 = np.floor(py).astype(np.int64)
        fx = px - x0
        fy = py - y0
        w = np.clip(opacity, 0.01, 1.0) * fall[k]
        for dx, dy, wg in ((0, 0, (1 - fx) * (1 - fy)), (1, 0, fx * (1 - fy)),
                           (0, 1, (1 - fx) * fy), (1, 1, fx * fy)):
            hit = (x0 + dx == xi) & (y0 + dy == yi)
            own += np.where(hit, w * wg, 0.0)
    return own


def measure(means, cov3, colors, opacity, up, positions, K, width, height,
            yaws=8, pitches=(-20.0, -5.0), depth_tol=1.06, verbose=True):
    """
    Per-Gaussian share of the light at its own projected centre.

    Returns (mean_share, n_observations). A Gaussian never seen from any
    viewpoint gets zero observations and must not be selected -- absence of
    evidence is not a high score.
    """
    n = len(means)
    tot = np.zeros(n)
    cnt = np.zeros(n, np.int32)
    t0 = time.time()
    nv = 0
    for p in positions:
        for yaw in np.linspace(0, 360, yaws, endpoint=False):
            for pit in pitches:
                R, t = pose_looking(p, up, yaw, pit)
                out = SR.render(means, cov3, colors, opacity, R, t, K,
                                width, height, return_weight=True)
                if out[0] is None:
                    continue
                _img, mask, _z, accw, zbuf = out
                uv, c2, depth, vis = project_gaussians(means, cov3, R, t, K,
                                                       width, height)
                xi = np.floor(uv[:, 0]).astype(np.int64)
                yi = np.floor(uv[:, 1]).astype(np.int64)
                ok = vis & (xi >= 0) & (xi < width) & (yi >= 0) & (yi < height)
                if ok.sum() < 32:
                    continue
                j = np.where(ok)[0]
                pix_w = accw[yi[j], xi[j]]
                pix_z = zbuf[yi[j], xi[j]]
                # Only score a Gaussian where it is actually the front
                # surface. One hidden behind a wall contributes nothing to
                # that pixel and would otherwise score a spurious zero.
                front = (depth[j] <= pix_z * depth_tol) & (pix_w > 1e-9)
                j = j[front]
                if not len(j):
                    continue
                # Own contribution, in the SAME units the renderer accumulates.
                #
                # The first version divided raw opacity by the sample-weighted
                # accumulator. Those are different units, and the result was a
                # "share" with a median of 245% and a maximum of 17 million --
                # a ratio that cannot exceed 1 by construction, which is how
                # the mistake announced itself. A Gaussian does not deposit
                # its opacity into one pixel: it spreads a fixed sample budget
                # over its whole footprint, so only the fraction landing in
                # the centre pixel counts.
                own = _own_deposit(uv[j], c2[j], opacity[j], xi[j], yi[j])
                tot[j] += np.clip(own / accw[yi[j], xi[j]], 0.0, 1.0)
                cnt[j] += 1
                nv += 1
                if verbose and nv % 40 == 0:
                    print(f"       {nv} views, {(cnt > 0).sum():,} Gaussians "
                          f"seen, {time.time()-t0:.0f}s", flush=True)
    share = np.where(cnt > 0, tot / np.maximum(cnt, 1), 0.0)
    return share, cnt


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="gs_Idan_room_updated2.ply")
    ap.add_argument("--out", default="dominance.npz")
    ap.add_argument("--room-width", type=float, default=None)
    ap.add_argument("--room-height", type=float, default=2.645)
    ap.add_argument("--width", type=int, default=320)
    ap.add_argument("--height", type=int, default=240)
    ap.add_argument("--positions", type=int, default=25)
    ap.add_argument("--yaws", type=int, default=8)
    ap.add_argument("--keep", type=int, default=20000,
                    help="how many Gaussians to keep, best dominance first")
    ap.add_argument("--min-views", type=int, default=3,
                    help="a Gaussian must be seen this often to be scored")
    ap.add_argument("--sample", type=int, default=0,
                    help="score only a random subset, for a quick look")
    a = ap.parse_args()

    gm = GaussianMap(a.model, verbose=True, room_width=a.room_width,
                     room_height=a.room_height)
    g = load_gaussians(a.model, verbose=False)
    s = gm.scale
    gg = {"means": g["means"] * s, "scales": g["scales"] * s,
          "quats": g["quats"], "opacity": g["opacity"], "colors": g["colors"]}
    c0 = np.median(g["means"], axis=0)
    r = np.linalg.norm(g["means"] - c0, axis=1)
    core = r <= np.percentile(r, 90)
    gg = {k: v[core] for k, v in gg.items()}
    keep_idx = np.arange(len(gg["means"]))
    if a.sample and a.sample < len(keep_idx):
        keep_idx = np.random.default_rng(0).choice(keep_idx, a.sample,
                                                   replace=False)
        gg = {k: v[keep_idx] for k, v in gg.items()}
    cov3 = covariances(gg, None)

    K = np.array([[0.75 * a.width, 0, a.width / 2],
                  [0, 0.75 * a.width, a.height / 2], [0, 0, 1.0]])
    pos = []
    for eye in (1.0, 1.6):
        pos.extend(gm.free_positions(n_pos=a.positions, eye_height=eye))
    print(f"[DOM ] {len(gg['means']):,} Gaussians, {len(pos)} viewpoints "
          f"x {a.yaws} headings x 2 pitches")

    share, cnt = measure(gg["means"], cov3, gg["colors"], gg["opacity"],
                         gm.up, pos, K, a.width, a.height, yaws=a.yaws)

    seen = cnt >= a.min_views
    print(f"\n[DOM ] {seen.sum():,} Gaussians seen at least {a.min_views} times")
    if seen.sum() == 0:
        print("[DOM ] nothing observed — wrong scale, or the room is empty?")
        return 1
    sv = share[seen]
    print(f"       share of own centre: median {np.median(sv)*100:.1f}%  "
          f"p90 {np.percentile(sv,90)*100:.1f}%  max {sv.max()*100:.1f}%")
    for thr in (0.3, 0.5, 0.7):
        print(f"       dominant above {thr*100:.0f}%: "
              f"{(sv > thr).sum():,} Gaussians")

    order = np.argsort(-np.where(seen, share, -1))
    sel = order[:min(a.keep, int(seen.sum()))]
    np.savez_compressed(a.out, index=keep_idx[sel].astype(np.int64),
                        share=share[sel].astype(np.float32),
                        views=cnt[sel].astype(np.int32),
                        model=os.path.basename(a.model), scale=float(s),
                        core_pct=90.0)
    print(f"\n[DOM ] kept {len(sel):,}; their median share is "
          f"{np.median(share[sel])*100:.1f}% "
          f"(against {np.median(sv)*100:.1f}% for all seen)")
    print(f"[DOM ] wrote {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
