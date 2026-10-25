#!/usr/bin/env python3
"""
geometric_locator.py — Danny's method with no appearance matching at all.

Why this exists
---------------
Every previous attempt identified a peak by what it LOOKS like: a colour
patch, or the constellation of Gaussians around it. Measured against a
photograph of the room, matched to a render of the model at the SAME pose,
all of them are at chance:

    7x7 colour patch                1.2% of matches correct
    log-polar constellation         0.6%
    constellation + Gaussian shape  0.6%
    geometry only, no colour        0.6%

That is what Danny predicted. He ruled out SIFT because Gaussian Splatting
smooths the image, and a colour patch is if anything MORE dependent on fine
detail than SIFT is. Appearance is simply not available here.

What IS available is the peaks themselves. Measured on the same photograph
and render, as a function of how many Gaussians the image is fit with:

    peaks   spacing   repeatability   chance   lift
      40     38 px        25.0%        3.5%    7.1x
      80     27 px        27.5%       10.0%    2.8x
     250     15 px        57.2%       28.0%    2.0x
     400     12 px        66.0%       40.7%    1.6x

Sparse peaks recur at seven times chance. Dense ones do not, because fitting
400 Gaussians to a 320-pixel image places one every twelve pixels -- that is
a resampling of the image, not "the peaks". Every earlier version of this
project used 400.

So: use few peaks, and find the correspondence by GEOMETRY.

How
---
A peak gives a bearing, not a position, so one correspondence constrains the
camera to a ray. Three unknowns are removed before the search starts:

  roll     assumed zero. A hand-held camera or a drone is level to within a
           few degrees, and roll is the one rotation nothing else constrains.
  pitch    searched over a handful of values.
  height   searched over a handful of values.

which leaves yaw and floor position -- three numbers. For a hypothesised yaw
and height, a single (peak, landmark) pair fixes the camera centre exactly:
the landmark lies along the bearing, and the height says how far. Each pair
therefore casts one vote for one (x, y) cell, and the true pose accumulates
votes from every peak that is both repeatable and correctly paired, while
wrong pairs scatter.

Only then does PnP run, on the pairs that voted together, using the
||Ax+By+Cz|| reduction. Appearance is never consulted.

    python3 geometric_locator.py --build      # sparse landmarks, ~2 min
    python3 geometric_locator.py --test-gt    # against gt_capture.npz
"""

from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_SPARSE = os.path.join(HERE, "sparse_landmarks.npz")


def image_peaks_sparse(bgr, n_peaks=60):
    """Danny's steps 1 and 2, at a density where the peaks mean something."""
    import cv2
    from image_gaussians import fit_image_gaussians
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY) if bgr.ndim == 3 else bgr
    f = fit_image_gaussians(gray, max_components=n_peaks)
    return f["uv"], f


def build(scene, out=DEFAULT_SPARSE, width=320, height=182, K=None,
          yaws=8, pitches=(-20.0, 4.0), n_peaks=50, voxel=0.06,
          min_views=4, max_landmarks=900, verbose=True):
    """
    Sparse 3D landmarks: places that repeatedly come out as a strong peak.

    `min_views` is the whole point. A place that produced a strong peak from
    several different directions is a real feature of the room; one that
    appeared once is a rendering artefact, and with only ~50 peaks per view
    there is no room to carry passengers.
    """
    import cv2
    from render_compare import pose_looking
    from peak_repeatability import lift_peaks
    from gaussian_locator import fill_holes, match_sharpness

    if K is None:
        K = np.array([[0.74 * width, 0, width / 2],
                      [0, 0.74 * width, height / 2], [0, 0, 1.0]])
    spots = np.asarray(scene.spots, float)
    P, V, vid = [], [], 0
    t0 = time.time()
    print(f"[sparse] {len(spots)} spots x {yaws} yaws x {len(pitches)} pitches")
    for si, p in enumerate(spots):
        for yaw in np.linspace(0, 360, yaws, endpoint=False):
            for pit in pitches:
                vid += 1
                R, t = pose_looking(p, scene.up, float(yaw), float(pit))
                col, mask, z = scene.render(R, t, K, width, height)
                if col is None or mask.mean() < 0.45:
                    continue
                img = match_sharpness(fill_holes(col, mask))
                uv, _f = image_peaks_sparse(img, n_peaks)
                if len(uv) < 10:
                    continue
                p3, ok = lift_peaks(uv, z, mask, K, R, t)
                if ok.sum() < 8:
                    continue
                P.append(p3)
                V.append(np.full(len(p3), vid, np.int32))
        if verbose and (si + 1) % 10 == 0:
            print(f"        {si+1}/{len(spots)} spots, "
                  f"{sum(len(x) for x in P):,} peaks, {time.time()-t0:.0f}s",
                  flush=True)
    if not P:
        print("[sparse] nothing")
        return None
    P = np.vstack(P)
    V = np.concatenate(V)

    key = np.floor(P / voxel).astype(np.int64)
    uniq, inv = np.unique(key, axis=0, return_inverse=True)
    keep_pts, keep_n = [], []
    order = np.argsort(inv, kind="stable")
    inv_s = inv[order]
    bounds = np.searchsorted(inv_s, np.arange(len(uniq) + 1))
    for c in range(len(uniq)):
        rows = order[bounds[c]:bounds[c + 1]]
        nv = len(np.unique(V[rows]))
        if nv < min_views:
            continue
        keep_pts.append(P[rows].mean(0))
        keep_n.append(nv)
    if not keep_pts:
        print("[sparse] no landmark passed min_views")
        return None
    pts = np.asarray(keep_pts, np.float64)
    nseen = np.asarray(keep_n, np.int32)
    if len(pts) > max_landmarks:
        sel = np.argsort(-nseen)[:max_landmarks]
        sel.sort()
        pts, nseen = pts[sel], nseen[sel]
    np.savez(out, points=pts, n_views=nseen, up=scene.up, K=K,
             width=width, height=height, voxel=voxel)
    print(f"[sparse] {len(pts)} landmarks (of {len(uniq):,} voxels), "
          f"{time.time()-t0:.0f}s -> {os.path.basename(out)}")
    return out


class GeometricLocator:
    def __init__(self, path=DEFAULT_SPARSE, scene=None):
        d = np.load(path, allow_pickle=False)
        self.points = np.array(d["points"], float)
        self.n_views = np.array(d["n_views"])
        self.up = np.array(d["up"], float)
        d.close()
        self.scene = scene

    def locate(self, bgr, K, heights=(1.05, 1.30, 1.55),
               pitches=(-18.0, -8.0, 2.0), yaw_step=4.0, n_peaks=60,
               cell=0.10, top_bins=6, min_votes=6, verbose=False):
        """
        Vote for (x, y, yaw), then solve PnP on whatever voted together.
        """
        import cv2
        from render_compare import pose_looking
        from pnp_reduction import solve_pnp_ransac, bearings_from_pixels

        H_img, W_img = bgr.shape[:2]
        uv, _f = image_peaks_sparse(bgr, n_peaks)
        if len(uv) < 8:
            return False, None, None, {"why": "too few peaks"}
        b = bearings_from_pixels(uv, K)                    # (n,3) unit
        P = self.points
        up = self.up / np.linalg.norm(self.up)
        h_land = P @ up

        # floor-plane basis for the vote grid
        seed = np.array([1.0, 0.0, 0.0])
        if abs(seed @ up) > 0.9:
            seed = np.array([0.0, 1.0, 0.0])
        e0 = seed - (seed @ up) * up
        e0 /= np.linalg.norm(e0)
        e1 = np.cross(up, e0)
        floor = float(h_land.min())
        x0 = P @ e0
        y0 = P @ e1
        gx0, gx1 = x0.min() - 0.5, x0.max() + 0.5
        gy0, gy1 = y0.min() - 0.5, y0.max() + 0.5
        nx = max(4, int((gx1 - gx0) / cell))
        ny = max(4, int((gy1 - gy0) / cell))

        yaws = np.arange(0.0, 360.0, yaw_step)
        best = []
        for pit in pitches:
            for yaw in yaws:
                Rr, _tt = pose_looking(np.zeros(3), up, float(yaw), float(pit))
                d_w = b @ Rr                                # world directions
                du = d_w @ up                               # (n,)
                for hcam in heights:
                    cam_h = floor + hcam
                    # landmark height minus camera height, over the bearing's
                    # vertical component, is the distance along the ray
                    with np.errstate(divide="ignore", invalid="ignore"):
                        s = (h_land[None, :] - cam_h) / du[:, None]
                    good = np.isfinite(s) & (s > 0.25) & (s < 4.5)
                    if not good.any():
                        continue
                    Cx = (P[None, :, 0] - s * d_w[:, 0][:, None])
                    Cy = (P[None, :, 1] - s * d_w[:, 1][:, None])
                    Cz = (P[None, :, 2] - s * d_w[:, 2][:, None])
                    gx = (Cx * e0[0] + Cy * e0[1] + Cz * e0[2])
                    gy = (Cx * e1[0] + Cy * e1[1] + Cz * e1[2])
                    ix = ((gx - gx0) / cell).astype(np.int32)
                    iy = ((gy - gy0) / cell).astype(np.int32)
                    ok = good & (ix >= 0) & (ix < nx) & (iy >= 0) & (iy < ny)
                    if ok.sum() < min_votes:
                        continue
                    flat = (iy[ok] * nx + ix[ok]).astype(np.int64)
                    cnt = np.bincount(flat, minlength=nx * ny)
                    bidx = int(np.argmax(cnt))
                    if cnt[bidx] >= min_votes:
                        best.append((int(cnt[bidx]), float(yaw), float(pit),
                                     float(hcam), bidx))
        if not best:
            return False, None, None, {"why": "no vote peak", "peaks": len(uv)}
        best.sort(reverse=True)

        info = {"peaks": len(uv), "votes": best[0][0], "tried": 0}
        for votes, yaw, pit, hcam, bidx in best[:top_bins]:
            info["tried"] += 1
            # recover the pairs that voted for this cell
            Rr, _tt = pose_looking(np.zeros(3), up, yaw, pit)
            d_w = b @ Rr
            du = d_w @ up
            cam_h = floor + hcam
            with np.errstate(divide="ignore", invalid="ignore"):
                s = (h_land[None, :] - cam_h) / du[:, None]
            good = np.isfinite(s) & (s > 0.25) & (s < 4.5)
            C = (P[None, :, :] - s[:, :, None] * d_w[:, None, :])
            gx = C @ e0
            gy = C @ e1
            ix = ((gx - gx0) / cell).astype(np.int32)
            iy = ((gy - gy0) / cell).astype(np.int32)
            sel = good & (iy * nx + ix == bidx)
            pi, li = np.where(sel)
            if len(pi) < 6:
                continue
            okc, rv, tv, inl = cv2.solvePnPRansac(
                P[li].astype(np.float64), uv[pi].astype(np.float64),
                K.astype(np.float64), np.zeros(5),
                flags=cv2.SOLVEPNP_EPNP, iterationsCount=3000,
                reprojectionError=8.0, confidence=0.999)
            if not okc or inl is None or len(inl) < 5:
                continue
            keep = inl.ravel()
            ok2, R, t, inl2 = solve_pnp_ransac(
                P[li][keep], bearings_from_pixels(uv[pi][keep], K),
                iters=1500, thresh_deg=3.0, min_inliers=5, seed=0)
            if not ok2:
                continue
            info["inliers"] = len(inl2)
            if verbose:
                print(f"    bin {votes} votes -> {len(inl2)} inliers")
            return True, R, t, info
        info["why"] = f"{info['tried']} vote peaks, none solved"
        return False, None, None, info


def test_gt(model="gs_Idan_room_4.ply", sparse=DEFAULT_SPARSE,
            gt="gt_capture.npz", room_width=2.927, room_height=2.65):
    """Run against the photograph whose pose we know."""
    import cv2
    from gaussian_locator import Scene
    scene = Scene(model, room_width, room_height, 0.04, verbose=False)
    gl = GeometricLocator(sparse, scene)
    d = np.load(gt, allow_pickle=False)
    img, R0, t0, K = d["image"], d["R"], d["t"], d["K"]
    W, H = int(d["width"]), int(d["height"])
    d.close()
    photo = cv2.resize(img, (W, H))
    print(f"[gt] {len(gl.points)} sparse landmarks")
    a = time.perf_counter()
    ok, R, t, info = gl.locate(photo, K, verbose=True)
    ms = (time.perf_counter() - a) * 1000
    if not ok:
        print(f"  FAILED: {info}  ({ms:.0f} ms)")
        return
    dp = float(np.linalg.norm((-R.T @ t) - (-R0.T @ t0)))
    da = float(np.degrees(np.arccos(
        np.clip((np.trace(R @ R0.T) - 1) / 2, -1, 1))))
    print(f"  position error {dp*100:.1f} cm, angle error {da:.2f} deg, "
          f"{info.get('inliers')} inliers, {ms:.0f} ms")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="gs_Idan_room_4.ply")
    ap.add_argument("--sparse", default=DEFAULT_SPARSE)
    ap.add_argument("--room-width", type=float, default=2.927)
    ap.add_argument("--room-height", type=float, default=2.65)
    ap.add_argument("--voxel", type=float, default=0.04)
    ap.add_argument("--build", action="store_true")
    ap.add_argument("--calibration", default="camera_calibration.npz")
    ap.add_argument("--n-peaks", type=int, default=50)
    ap.add_argument("--min-views", type=int, default=4)
    ap.add_argument("--test-gt", action="store_true")
    a = ap.parse_args()

    if a.build:
        from gaussian_locator import Scene, camera_K
        scene = Scene(a.model, a.room_width, a.room_height, a.voxel)
        K = W = H = None
        if a.calibration and os.path.exists(a.calibration):
            K, W, H = camera_K(a.calibration)
        build(scene, a.sparse, width=W or 320, height=H or 182, K=K,
              n_peaks=a.n_peaks, min_views=a.min_views)
        return 0
    if a.test_gt:
        test_gt(a.model, a.sparse, room_width=a.room_width,
                room_height=a.room_height)
        return 0
    ap.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
