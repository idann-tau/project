#!/usr/bin/env python3
"""
build_splat_map.py — a feature map built from the Gaussian splat itself.

No mesh, no ArUco, no Open3D. The only input is the .ply that Luma exports as
a Gaussian Splat, with its covariances, opacities and spherical-harmonic
colour intact.

Why this is different from build_feature_map.py
-----------------------------------------------
`build_feature_map.py` needs a MESH export and ray-casts it. A Luma mesh
export keeps vertices, faces and baked colour and throws away the per-Gaussian
covariance, opacity and SH terms -- so a map built that way is not built from
a Gaussian Splatting model at all. It is classical mesh localisation, and the
Gaussians, which are the whole point of the project, are gone.

This builds the same kind of map directly from the splat, by rendering it
properly (splat_render.py) and reading each keypoint's depth straight out of
the render's own z-buffer.

On the SIFT question
--------------------
Danny's objection was that Gaussian Splatting smooths the image, so corner
detectors would have nothing reliable to grip. That was a prediction, and
until now it was untestable here: our renderer drew each Gaussian as one pixel
and produced images that were 97% empty, where SIFT found ten keypoints. With
a real splat render it finds around 1400. Whether those keypoints are stable
enough to localise against is exactly what this script and its --selftest
measure, so the question can be settled with a number instead of an
assumption.

    python3 build_splat_map.py --model gs_Idan_room_updated2.ply \
        --room-width 2.927 --room-height 2.65
    python3 build_splat_map.py --selftest      # held-out accuracy
"""

from __future__ import annotations

import argparse
import os
import sys
import time

import cv2

_RETIRED = (
    "build_splat_map uses SIFT, the technique Danny ruled out, and has been retired.\n"
    "The current system is live_demo.py: 2D Gaussian fit -> peaks -> PnP by\n"
    "the ||Ax+By+Cz|| reduction, with LoFTR for correspondence.\n"
    "Kept only so the earlier measurements can be reproduced.")
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gaussian_features import load_gaussians, covariances
from gaussian_tracker import GaussianMap
from render_compare import pose_looking
import splat_render as SR

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_OUT = os.path.join(HERE, "splat_feature_map.npz")


def load_scene(model, room_width=None, room_height=2.645, verbose=True):
    """The splat, in metres, with everything the rasteriser needs."""
    gm = GaussianMap(model, verbose=verbose,
                     room_width=room_width, room_height=room_height)
    g = load_gaussians(model, verbose=False)
    s = gm.scale

    # Apply the SAME shell cull GaussianMap does internally.
    #
    # Without this the full model is rendered, environment shell included.
    # Luma wraps every capture in a sphere tens of metres out; at this
    # model's scale that lands at 25 m, and it showed up as 40% of the
    # finished map's 3D points sitting on a shell at 25.4-26.2 m while the
    # room itself is inside 1.4 m. Those features cannot help localisation
    # and they crowd out the ones that can. GaussianMap culled it and then
    # this function loaded the file again from scratch, undoing that.
    c0 = np.median(g["means"], axis=0)
    r = np.linalg.norm(g["means"] - c0, axis=1)
    core = r <= np.percentile(r, 90.0)
    g = {k: v[core] for k, v in g.items()}
    if verbose:
        print(f"  [scene] shell cull: kept {core.sum():,} of {len(core):,}")

    gg = {"means": g["means"] * s, "scales": g["scales"] * s,
          "quats": g["quats"], "opacity": g["opacity"], "colors": g["colors"]}
    cov3 = covariances(gg, None)
    return gm, gg, cov3


def keypoints_3d(img, zbuf, mask, K, R, t, sift, min_kp=10):
    """SIFT on the render; 3D for each keypoint from the render's z-buffer."""
    kps = sift.detect(img, None)
    if not kps or len(kps) < min_kp:
        return None, None
    kps, des = sift.compute(img, kps)
    if des is None:
        return None, None
    uv = np.array([k.pt for k in kps], np.float64)
    xi = np.clip(uv[:, 0].astype(int), 0, img.shape[1] - 1)
    yi = np.clip(uv[:, 1].astype(int), 0, img.shape[0] - 1)
    z = zbuf[yi, xi]
    ok = mask[yi, xi] & (z > 0.2) & np.isfinite(z)
    if ok.sum() < min_kp:
        return None, None
    uv, z, des = uv[ok], z[ok], des[ok]
    cam = np.stack([(uv[:, 0] - K[0, 2]) / K[0, 0] * z,
                    (uv[:, 1] - K[1, 2]) / K[1, 1] * z, z], 1)
    return (cam - t) @ R, des          # R^T (p_cam - t): world frame


def build(model, out=DEFAULT_OUT, width=320, height=240, fov=0.75,
          n_pos=25, yaws=12, pitches=(-35.0, -20.0, -8.0, 4.0), features=1500,
          room_width=None, room_height=2.645, verbose=True,
          heights=(1.0, 1.6)):
    """
    Render the room from a grid of viewpoints and keep the SIFT features.

    The pitch and height defaults matter more than they look. The first map
    rendered every view from exactly 1.50 m with pitches of only -12 and +4
    degrees. From 1.5 m looking down 12 degrees, the line of sight at 2 m is
    still 1.08 m off the floor -- so the map never looked at anything below
    waist height. Measured against the model it was built from:

        height above floor   map features   model Gaussians
             0.0 - 0.4 m          2.0%          29.4%
             0.4 - 0.8 m          6.2%          21.8%
             1.2 - 1.6 m         30.4%          14.4%

    Half the model lives below 0.8 m -- the desk, the bed, the guitar -- and
    the map had 8% of its features there. That is why tracking locked on
    posters and lost everything else: not bare walls, an unmapped lower room.
    """
    gm, gg, cov3 = load_scene(model, room_width, room_height, verbose)
    K = np.array([[fov * width, 0, width / 2],
                  [0, fov * width, height / 2], [0, 0, 1.0]])
    raise SystemExit(_RETIRED)
    sift = cv2.SIFT_create(nfeatures=features)
    spots = []
    for eye in heights:
        for p in gm.free_positions(n_pos=n_pos, eye_height=eye):
            spots.append(p)
    print(f"[MAP ] {len(spots)} viewpoints ({len(heights)} heights) x "
          f"{yaws} headings x {len(pitches)} pitches "
          f"= {len(spots)*yaws*len(pitches)} views")

    P, D, nv, tried, t0 = [], [], 0, 0, time.time()
    for p in spots:
        for yaw in np.linspace(0, 360, yaws, endpoint=False):
            for pit in pitches:
                tried += 1
                R, t = pose_looking(p, gm.up, yaw, pit)
                img, mask, z = SR.render_u8(gg["means"], cov3, gg["colors"],
                                            gg["opacity"], R, t, K,
                                            width, height)
                if img is None or mask.mean() < 0.25:
                    continue
                p3, des = keypoints_3d(img, z, mask, K, R, t, sift)
                if p3 is None:
                    continue
                P.append(p3)
                D.append(des)
                nv += 1
                if verbose and nv % 20 == 0:
                    print(f"       {nv}/{tried} views, "
                          f"{sum(len(x) for x in P):,} features, "
                          f"{time.time()-t0:.0f}s", flush=True)
    if not P:
        print("[MAP ] nothing usable — is the model a Gaussian splat export?")
        return None
    P = np.vstack(P).astype(np.float32)
    D = np.vstack(D).astype(np.float32)
    np.savez_compressed(out, points=P, descriptors=D, K=K,
                        width=width, height=height, model=os.path.basename(model),
                        n_views=nv, scale=gm.scale, up=gm.up)
    print(f"[MAP ] {nv}/{tried} views, {len(P):,} features -> "
          f"{os.path.basename(out)}  ({time.time()-t0:.0f}s)")
    return out


def selftest(model, mapfile=DEFAULT_OUT, trials=8, room_width=None,
             room_height=2.645, seed=3):
    """
    Localise renders from viewpoints that are NOT in the map.

    Held out on purpose: scoring against a view the map was built from would
    measure nothing except that the descriptor survived being written to disk.
    """
    from markerless_tracker import FeatureMap
    from pnp_reduction import solve_pnp_ransac, bearings_from_pixels

    gm, gg, cov3 = load_scene(model, room_width, room_height, verbose=False)
    d = np.load(mapfile, allow_pickle=False)
    K = d["K"]
    W, H = int(d["width"]), int(d["height"])
    fmap = FeatureMap(mapfile)
    raise SystemExit(_RETIRED)
    sift = cv2.SIFT_create(nfeatures=1500)
    spots = gm.free_positions(n_pos=25)
    rng = np.random.default_rng(seed)

    print("\n trial | position err | angle err | inliers/matches | ms")
    rows = []
    for k in range(trials):
        p = spots[rng.integers(len(spots))] + rng.normal(0, 0.12, 3)
        yaw = float(rng.uniform(0, 360))
        pit = float(rng.uniform(-14, 2))
        R0, t0 = pose_looking(p, gm.up, yaw, pit)
        img, mask, z = SR.render_u8(gg["means"], cov3, gg["colors"],
                                    gg["opacity"], R0, t0, K, W, H)
        if img is None:
            continue
        kps, des = sift.detectAndCompute(img, None)
        if des is None or len(kps) < 10:
            continue
        qi, ti = fmap.match(des, 0.8, 6, 0.25)
        if len(qi) < 8:
            print(f"   {k:2d}  | only {len(qi)} matches")
            continue
        uv = np.array([kps[i].pt for i in qi], np.float64)
        tt = time.perf_counter()
        ok, R, t, inl = solve_pnp_ransac(fmap.points[ti],
                                         bearings_from_pixels(uv, K),
                                         iters=200, thresh_deg=1.5,
                                         min_inliers=12, seed=0)
        ms = (time.perf_counter() - tt) * 1000
        if not ok:
            print(f"   {k:2d}  | PnP failed on {len(qi)} matches")
            continue
        dp = np.linalg.norm((-R.T @ t) - (-R0.T @ t0))
        da = np.degrees(np.arccos(np.clip((np.trace(R @ R0.T) - 1) / 2, -1, 1)))
        rows.append((dp, da))
        print(f"   {k:2d}  |   {dp*100:7.2f} cm |  {da:6.2f}d | "
              f"{len(inl):4d}/{len(qi):<5d}     | {ms:6.0f}", flush=True)
    if rows:
        a = np.array(rows)
        print(f"\n placed {len(rows)}/{trials};  median "
              f"{np.median(a[:,0])*100:.2f} cm, {np.median(a[:,1]):.3f} deg")
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="gs_Idan_room_updated2.ply")
    ap.add_argument("--out", default=DEFAULT_OUT)
    ap.add_argument("--width", type=int, default=320)
    ap.add_argument("--height", type=int, default=240)
    ap.add_argument("--positions", type=int, default=25)
    ap.add_argument("--yaws", type=int, default=12)
    ap.add_argument("--pitches", type=float, nargs="+",
                    default=[-35.0, -20.0, -8.0, 4.0],
                    help="camera tilts in degrees. Steep downward angles are "
                         "what put the desk, bed and floor into the map")
    ap.add_argument("--heights", type=float, nargs="+", default=[1.0, 1.6],
                    help="camera heights above the floor, in metres")
    ap.add_argument("--features", type=int, default=1500)
    ap.add_argument("--room-width", type=float, default=None)
    ap.add_argument("--room-height", type=float, default=2.645)
    ap.add_argument("--selftest", action="store_true",
                    help="localise held-out viewpoints against an existing map")
    ap.add_argument("--trials", type=int, default=8)
    a = ap.parse_args()

    if a.selftest:
        selftest(a.model, a.out, a.trials, a.room_width, a.room_height)
        return 0
    build(a.model, a.out, a.width, a.height, 0.75, a.positions, a.yaws,
          tuple(a.pitches), a.features, a.room_width, a.room_height,
          heights=tuple(a.heights))
    return 0


if __name__ == "__main__":
    sys.exit(main())
