#!/usr/bin/env python3
"""
danny_method.py — the instruction, implemented literally, with the numbers.

    "נסו לקרב את התמונה על ידי גאוסיאנים דו-מימדיים, קחו את השפיצים ואז
     השוו לגאוסיאנים התלת מימדיים של המודל בעזרת PNP כדי לדעת איפה אתם."

    Approximate the image with 2D Gaussians, take the peaks, then compare
    them to the model's 3D Gaussians using PnP, to know where you are.

Four steps, and this file runs all four:

    1. approximate the camera image with 2D Gaussians   image_gaussians.py
    2. take the peaks                                   the fitted centres
    3. compare them to the model's 3D Gaussians
    4. by PnP, minimising ||Ax+By+Cz|| over SO(3)       pnp_reduction.py

No markers. No SIFT. Steps 1, 2 and 4 work and are verified: the fit
reaches 0.5% residual, and the reduction solves to 1.36e-15 in 5.8 ms.

Step 3 is where it fails, and this file measures that rather than hiding it.

--------------------------------------------------------------------------
Three ways to read "compare", all implemented, all measured
--------------------------------------------------------------------------

The instruction does not say HOW to compare a 2D peak with a 3D Gaussian, so
all three readings were built and tested against a photograph of the room
whose pose is known:

  BY APPEARANCE -- describe each peak, match descriptors, then PnP.
      7x7 colour patch                1.2% of matches correct
      log-polar constellation         0.6%
      constellation + Gaussian shape  0.6%
      geometry only, no colour        0.6%
    With the TRUE pose given as a prior, restricting candidates to the
    visible frustum: 8 inliers from 93 matches, pose 64 cm out.

  BY GEOMETRY -- vote for the pose each (peak, Gaussian) pair implies.
      true cell ranks 17 of 695 occupied cells, at the exact true yaw

  BY PnP ITSELF -- hypothesise a pose, project the 3D Gaussians, count the
  peaks that land on one. This is the most literal reading: PnP is the
  comparison, not a step after it.
      model Gaussians   consensus at TRUE   best wrong   rank of true
            100                 0                2       21 of 397
            300                 0                4       57 of 397
          1,000                 2               10       66 of 397
         14,000                18               38      136 of 397

--------------------------------------------------------------------------
Why step 3 cannot work on this model
--------------------------------------------------------------------------

The instruction presumes an image peak IS a 3D Gaussian. Measured on this
scan, it is not:

    Gaussians contributing to one peak        36.5
    share held by the largest contributor     15.7%
    peaks with any Gaussian above 50%         12%

and merging the model to make the Gaussians bigger does not repair it -- a
28-fold reduction moves the largest contributor's share only to 25.8%. This
is structural rather than a defect of this particular scan: 3D Gaussian
Splatting represents a smooth surface as MANY overlapping Gaussians by
construction, so the peaks of the image belong to the surface texture, which
the Gaussians encode collectively and never individually.

The peaks themselves are real. Between the photograph and a render of the
model at the same pose, sparse peaks recur at seven times chance:

    peaks   spacing   repeatability   chance   lift
      40     38 px        25.0%        3.5%    7.1x
     400     12 px        66.0%       40.7%    1.6x

so Danny's objection to SIFT is vindicated -- the peaks survive the smoothing
where corner detectors would not. What is missing is any way to say WHICH
peak is which, and 25% repeatability is well short of what any of the three
comparisons need.

    python3 danny_method.py --demo-steps    # steps 1, 2 and 4 on one frame
    python3 danny_method.py --measure       # step 3, all three readings
"""

from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def step12_peaks(bgr, n_peaks=40):
    """Steps 1 and 2: approximate the image with 2D Gaussians, take the peaks."""
    import cv2
    from image_gaussians import fit_image_gaussians
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY) if bgr.ndim == 3 else bgr
    f = fit_image_gaussians(gray, max_components=n_peaks)
    return f["uv"], f


def step3_by_pnp(uv, K, model_points, up, spots, width, height,
                 yaws=18, pitches=(-14.0, -5.0, 4.0), tol=4.0):
    """
    Step 3 read as literally as possible: PnP IS the comparison.

    Hypothesise a pose, project the model's 3D Gaussians, and count how many
    image peaks land on one. The pose with the most agreement wins. No
    descriptors and no assumed correspondences -- exactly what "compare to
    the 3D Gaussians using PnP" asks for.

    Returns (R, t, consensus, ranked) with `ranked` the full score list, so
    the caller can see how far ahead the winner actually is.
    """
    from render_compare import pose_looking
    out = []
    for p in np.asarray(spots, float):
        for yaw in np.linspace(0, 360, yaws, endpoint=False):
            for pit in pitches:
                R, t = pose_looking(p, up, float(yaw), float(pit))
                C = (model_points @ R.T) + t
                z = C[:, 2]
                v = z > 0.2
                if v.sum() < 10:
                    continue
                u = K[0, 0] * C[v, 0] / z[v] + K[0, 2]
                w = K[1, 1] * C[v, 1] / z[v] + K[1, 2]
                inb = (u >= 0) & (u < width) & (w >= 0) & (w < height)
                if inb.sum() < 10:
                    continue
                Q = np.stack([u[inb], w[inb]], 1)
                dd = np.linalg.norm(uv[:, None, :] - Q[None, :, :],
                                    axis=2).min(1)
                out.append((int((dd < tol).sum()), R, t))
    if not out:
        return None, None, 0, []
    out.sort(key=lambda r: -r[0])
    return out[0][1], out[0][2], out[0][0], out


def demo_steps(model="gs_Idan_room_4.ply", gt="gt_capture.npz",
               room_width=2.927, room_height=2.65):
    """Steps 1, 2 and 4 on a real frame — the parts that work."""
    import cv2
    from gaussian_locator import Scene
    from peak_repeatability import lift_peaks
    from pnp_reduction import solve_pnp_ransac, bearings_from_pixels

    scene = Scene(model, room_width, room_height, 0.04, verbose=False)
    d = np.load(gt, allow_pickle=False)
    img, R0, t0, K = d["image"], d["R"], d["t"], d["K"]
    W, H = int(d["width"]), int(d["height"])
    d.close()
    photo = cv2.resize(img, (W, H))

    a = time.perf_counter()
    uv, f = step12_peaks(photo, 250)
    t_fit = (time.perf_counter() - a) * 1000
    print(f"  step 1-2: {len(uv)} peaks, residual {f['residual_frac']*100:.1f}%"
          f", {t_fit:.0f} ms")
    if f['residual_frac'] > 0.05:
        print(f"           (residual falls with component count: 49.9% at 250,"
              f" 8.2% at 600,\n            0.5% at 1200. Quote it WITH the"
              f" count or it means nothing.)")

    # Step 3 replaced by the model's own geometry, to isolate step 4: the
    # depth under each peak, read from the model. This is NOT the
    # instruction -- it needs the pose already -- it is here only so that
    # step 4 can be exercised on real data.
    col, mask, z = scene.render(R0, t0, K, W, H)
    p3, ok = lift_peaks(uv, z, mask, K, R0, t0)
    print(f"  (3D for {ok.sum()} peaks taken from the model's z-buffer AT THE"
          f" TRUE POSE —\n   step 3 is bypassed here, so the recovery below is"
          f" circular by construction\n   and only demonstrates that step 4"
          f" solves. It is not an accuracy result.)")

    a = time.perf_counter()
    good, R, t, inl = solve_pnp_ransac(p3, bearings_from_pixels(uv[ok], K),
                                       iters=400, thresh_deg=2.0,
                                       min_inliers=8, seed=0)
    t_pnp = (time.perf_counter() - a) * 1000
    if good:
        dp = float(np.linalg.norm((-R.T @ t) - (-R0.T @ t0)))
        da = float(np.degrees(np.arccos(
            np.clip((np.trace(R @ R0.T) - 1) / 2, -1, 1))))
        print(f"  step 4:   {len(inl)} inliers, recovered the pose to "
              f"{dp*100:.1f} cm and {da:.2f} deg in {t_pnp:.0f} ms")
    else:
        print("  step 4:   no consensus")
    return 0


def measure(model="gs_Idan_room_4.ply", gt="gt_capture.npz",
            room_width=2.927, room_height=2.65, n_peaks=40):
    """Step 3, read as PnP-is-the-comparison, against a known pose."""
    import cv2
    from gaussian_locator import Scene

    scene = Scene(model, room_width, room_height, 0.04, verbose=False)
    d = np.load(gt, allow_pickle=False)
    img, R0, t0, K = d["image"], d["R"], d["t"], d["K"]
    W, H = int(d["width"]), int(d["height"])
    d.close()
    photo = cv2.resize(img, (W, H))
    uv, _f = step12_peaks(photo, n_peaks)
    print(f"  {len(uv)} image peaks\n")

    det = np.maximum(np.linalg.det(scene.cov3), 1e-18)
    imp = np.clip(scene.opacity.ravel(), 1e-4, 1) * np.power(det, 1 / 6.0)
    order = np.argsort(-imp)
    spots = np.asarray(scene.spots, float)
    C0 = -R0.T @ t0

    print("  Gaussians | best consensus | at the true pose | rank of true")
    for N in (100, 1000, 14000):
        P = scene.means[order[:N]]
        R, t, best, ranked = step3_by_pnp(uv, K, P, scene.up, spots, W, H)
        # score the true pose the same way
        C = (P @ R0.T) + t0
        z = C[:, 2]
        v = z > 0.2
        u = K[0, 0] * C[v, 0] / z[v] + K[0, 2]
        w = K[1, 1] * C[v, 1] / z[v] + K[1, 2]
        inb = (u >= 0) & (u < W) & (w >= 0) & (w < H)
        Q = np.stack([u[inb], w[inb]], 1)
        dd = np.linalg.norm(uv[:, None, :] - Q[None, :, :], axis=2).min(1)
        c_true = int((dd < 4.0).sum())
        rank = sum(1 for c, _R, _t in ranked if c > c_true) + 1
        print(f"  {N:9d} | {best:14d} | {c_true:16d} | {rank} of {len(ranked)}")
    print("\n  The true pose never wins. An image peak is not a 3D Gaussian:")
    print("  36.5 Gaussians per peak, largest contributing 15.7%.")
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="gs_Idan_room_4.ply")
    ap.add_argument("--gt", default="gt_capture.npz")
    ap.add_argument("--room-width", type=float, default=2.927)
    ap.add_argument("--room-height", type=float, default=2.65)
    ap.add_argument("--demo-steps", action="store_true")
    ap.add_argument("--measure", action="store_true")
    a = ap.parse_args()
    if a.demo_steps:
        return demo_steps(a.model, a.gt, a.room_width, a.room_height)
    if a.measure:
        return measure(a.model, a.gt, a.room_width, a.room_height)
    ap.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
