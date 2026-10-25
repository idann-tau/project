#!/usr/bin/env python3
"""
make_flythrough.py — build a synthetic camera walk from the model itself.

Why this exists
---------------
Live tracking needs a camera standing inside the room the model was scanned
from. When that room is not reachable -- someone else's scan, a room you no
longer have access to, a scan that came out too distorted to use -- the whole
system becomes untestable, and progress stops for a reason that has nothing to
do with the algorithm.

It does not have to. The model is a renderer as well as a map. Render a camera
path through it, save the frames as a video and the poses as ground truth, and
you have an input the tracker can consume through the ordinary `--camera` path
(which accepts a file since the phone patch) and an answer key to score it
against. Exactly known poses, repeatable to the frame, available at a desk.

What this is good for, and what it is NOT
-----------------------------------------
GOOD: regression testing, measuring relocalisation and keyframe behaviour,
demonstrating the pipeline end to end, debugging coordinate conventions, and
producing quantitative error numbers for a presentation.

NOT a substitute for a live run, and the numbers it produces are OPTIMISTIC.
Rendered splat imagery has no motion blur, no rolling shutter, no exposure or
white-balance drift, no sensor noise, and no autofocus breathing -- every one
of which the real camera path has to survive. Treat a good score here as
necessary, not sufficient: if the tracker cannot solve its own renders, it
certainly cannot solve a phone; if it can, that is the beginning of the
argument rather than the end of it.

Usage
-----
    python3 make_flythrough.py --model room_model.ply
    python3 make_flythrough.py --model room_model.ply --frames 300 --path orbit

    # then feed it to the tracker like any camera:
    python3 gaussian_tracker.py --model room_model.ply --camera flythrough.mp4

    # and score the result:
    python3 score_flythrough.py            (written separately)
"""

from __future__ import annotations

import argparse
import os
import pickle
import sys
import time

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def smoothstep(x):
    """Ease in and out, so the path has no velocity discontinuities."""
    return x * x * (3.0 - 2.0 * x)


def build_path(gmap, n, kind="walk", radius_frac=0.30, height=1.5,
               look_ahead=0.25):
    """
    A camera path in world coordinates, as (centres, targets).

    The path stays in the middle of the room rather than hugging the walls.
    That is not laziness: a Gaussian splat is thin and unreliable exactly at
    the boundary of what the capture saw, and a camera pressed against a wall
    renders mostly the inside of a surface. The middle is where the model is
    actually dense.

    'walk'  — an ellipse travelled tangentially, i.e. looking where you are
              going. This is the realistic case and the one with useful
              parallax: the scene slides sideways, which is what optical flow
              is built to measure.
    'orbit' — the same ellipse but always looking at the centre. Rotation
              dominates and translation is nearly degenerate, which is a
              deliberately HARDER case for PnP; useful as a stress test, not
              as a demo.
    """
    c = gmap.room_centre(height)
    e0, e1 = gmap.e0, gmap.e1

    # Size the ellipse from the model's own floor plan.
    rel = gmap.all_means - c
    a = float(np.percentile(rel @ e0, 97) - np.percentile(rel @ e0, 3))
    b = float(np.percentile(rel @ e1, 97) - np.percentile(rel @ e1, 3))
    ra, rb = a * radius_frac, b * radius_frac

    ts = np.linspace(0.0, 1.0, n, endpoint=False)
    ang = 2 * np.pi * smoothstep(ts) if False else 2 * np.pi * ts

    centres, targets = [], []
    for i, th in enumerate(ang):
        p = c + ra * np.cos(th) * e0 + rb * np.sin(th) * e1
        if kind == "orbit":
            tgt = c
        else:
            th2 = th + look_ahead
            tgt = c + ra * np.cos(th2) * e0 + rb * np.sin(th2) * e1
            # Aim along the path and no further. An earlier version pushed the
            # target outward to "see more wall"; measured, that put 24 of 60
            # frames outside the captured volume and rendered them black. The
            # splat only exists where the scan looked, so the safe aim is one
            # that stays inside it.
        centres.append(p)
        targets.append(tgt)
    return np.array(centres), np.array(targets)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", default="flythrough.mp4")
    ap.add_argument("--truth", default="flythrough_truth.npz")
    ap.add_argument("--frames", type=int, default=240)
    ap.add_argument("--fps", type=float, default=30.0)
    ap.add_argument("--width", type=int, default=800)
    ap.add_argument("--height", type=int, default=600)
    ap.add_argument("--path", choices=["walk", "orbit"], default="walk")
    ap.add_argument("--radius-frac", type=float, default=0.30,
                    help="ellipse size as a fraction of the room's floor plan")
    ap.add_argument("--eye-height", type=float, default=1.5,
                    help="camera height above the floor, in METRES if the map "
                         "is scaled")
    ap.add_argument("--room-width", type=float, default=None,
                    help="hand-measured floor width; sets metric scale. "
                         "Without it the map keeps its default height-based "
                         "scale and every distance is a guess.")
    ap.add_argument("--room-height", type=float, default=None)
    ap.add_argument("--ewa", action="store_true",
                    help="render with the real EWA splat rasteriser "
                         "(splat_render.py) instead of the point renderer. "
                         "Uses each Gaussian's covariance and opacity, so the "
                         "frames look like the model rather than like "
                         "confetti -- 3.2%% pixel coverage and 10 SIFT "
                         "keypoints for the point renderer against 88%% and "
                         "~1400 for this one. Slower, and the honest choice "
                         "for a ground-truth benchmark")
    ap.add_argument("--splat", type=int, default=4,
                    help="half-size of each point's square in pixels. The "
                         "renderer draws points, not surfaces, so this is what "
                         "decides whether a frame looks like an image or like "
                         "confetti. Measured on this model: splat 2 with the "
                         "default 350k points fills 51%% of pixels; splat 4 "
                         "with 1M points fills 89%%.")
    ap.add_argument("--max-points", type=int, default=1200000,
                    help="points fed to the renderer. Its own default is "
                         "350000, which is why untouched renders look sparse.")
    ap.add_argument("--preview", type=int, default=3,
                    help="also write this many PNG stills for eyeballing")
    ap.add_argument("--use-calibration", default=None, nargs="?",
                    const="camera_calibration.npz",
                    help="render with a REAL camera's intrinsics from a "
                         "calibration .npz instead of the renderer's invented "
                         "ones. Without this the flythrough uses fx = 0.9*width, "
                         "which is nobody's actual lens, so a run on it does not "
                         "represent the camera you will really use. Sets the "
                         "render resolution to the calibration's to avoid "
                         "changing aspect ratio (a different aspect is a "
                         "different sensor crop, not a stretch).")
    ap.add_argument("--cache", default=None,
                    help="pickle of a prebuilt GaussianMap, to skip the ~30 s "
                         "load while iterating")
    args = ap.parse_args()

    from o3d_camera import PointSplatRenderer
    from build_feature_map import look_at_extrinsic

    t0 = time.time()
    if args.cache and os.path.exists(args.cache):
        with open(args.cache, "rb") as f:
            gmap = pickle.load(f)
        print(f"[map] loaded from cache {args.cache}")
    else:
        from gaussian_tracker import GaussianMap
        kw = {}
        if args.room_width:
            kw["room_width"] = args.room_width
        if args.room_height:
            kw["room_height"] = args.room_height
        gmap = GaussianMap(args.model, **kw)
        if args.cache:
            with open(args.cache, "wb") as f:
                pickle.dump(gmap, f, protocol=4)
    print(f"[map] {len(gmap.means):,} landmarks, 1 unit = {gmap.scale:.4f} m "
          f"({time.time()-t0:.1f}s)")

    if args.use_calibration:
        if not os.path.exists(args.use_calibration):
            print(f"[ERROR] no calibration at {args.use_calibration}")
            return 1
        d = np.load(args.use_calibration)
        Kc = d["K"].astype(float)
        if "width" in d:
            args.width, args.height = int(d["width"]), int(d["height"])
        print(f"[cal] using {os.path.basename(args.use_calibration)}: "
              f"{args.width}x{args.height}, fx={Kc[0,0]:.1f} fy={Kc[1,1]:.1f}")

    ewa = None
    if args.ewa:
        # The point renderer draws each Gaussian as a square blob of fixed
        # size, which is not what the model says it is. For a benchmark that
        # is meant to stand in for a camera, render what the covariances
        # actually describe.
        import splat_render as SR
        from gaussian_features import load_gaussians, covariances
        g = load_gaussians(args.model, verbose=False)
        sc = gmap.scale
        gg = {"means": g["means"] * sc, "scales": g["scales"] * sc,
              "quats": g["quats"], "opacity": g["opacity"],
              "colors": g["colors"]}
        ewa = (SR, gg, covariances(gg, None))
        K = Kc if args.use_calibration else np.array(
            [[0.75 * args.width, 0, args.width / 2],
             [0, 0.75 * args.width, args.height / 2], [0, 0, 1.0]])
        rend = None
        print(f"[rend] EWA splat rasteriser, {len(gg['means']):,} Gaussians")
    else:
        rend = PointSplatRenderer(gmap.all_means, gmap.all_colors,
                                  args.width, args.height,
                                  max_points=args.max_points, splat=args.splat,
                                  verbose=False)
        if args.use_calibration:
            # render() reads self.K, so overriding it is enough to make the
            # synthetic camera match the real one.
            rend.K = Kc
        K = rend.K
    print(f"[rend] {args.width}x{args.height}  fx={K[0,0]:.1f} fy={K[1,1]:.1f}")

    centres, targets = build_path(gmap, args.frames, args.path,
                                  args.radius_frac, args.eye_height)

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    vw = cv2.VideoWriter(args.out, fourcc, args.fps,
                         (args.width, args.height))
    if not vw.isOpened():
        print(f"[ERROR] could not open {args.out} for writing")
        return 1

    Rs, ts_, dark, fills = [], [], 0, []
    t1 = time.time()
    for i, (c, tgt) in enumerate(zip(centres, targets)):
        T = look_at_extrinsic(c, tgt, gmap.up)
        if ewa is not None:
            SR, gg, cov3 = ewa
            img = SR.render_u8(gg["means"], cov3, gg["colors"], gg["opacity"],
                               T[:3, :3], T[:3, 3], K, args.width, args.height,
                               gray=False)[0]
            if img is None:
                img = np.zeros((args.height, args.width, 3), np.uint8)
        else:
            img = rend.render(T)[0]
        if img.dtype != np.uint8:
            img = np.clip(img, 0, 255).astype(np.uint8)
        if img.ndim == 2:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        if img.mean() < 8:
            dark += 1
        fills.append(float((img.sum(2) > 0).mean()))
        vw.write(img)
        Rs.append(T[:3, :3].copy())
        ts_.append(T[:3, 3].copy())
        if args.preview and i < args.preview:
            cv2.imwrite(f"flythrough_preview_{i:02d}.png", img)
        if (i + 1) % 40 == 0:
            el = time.time() - t1
            print(f"  {i+1}/{args.frames} frames  ({el/(i+1)*1000:.0f} ms/frame)")
    vw.release()
    fill = float(np.mean(fills)) if fills else 0.0

    np.savez_compressed(args.truth,
                        R=np.array(Rs), t=np.array(ts_), K=K,
                        centres=centres,
                        scale=gmap.scale,
                        up=gmap.up,
                        model=os.path.basename(args.model),
                        fps=args.fps, path=args.path)

    print()
    print(f"[out] {args.out}          {args.frames} frames @ {args.fps:g} fps")
    print(f"[out] {args.truth}   ground-truth R,t,K for every frame")
    if dark:
        print(f"[WARN] {dark} of {args.frames} frames were nearly black. The "
              f"path may be leaving the captured volume — try a smaller "
              f"--radius-frac.")
    print(f"[rend] point fill: {fill*100:.0f}% of pixels carried a point "
          f"(higher is more image-like; raise --splat / --max-points if low)")
    d = np.linalg.norm(np.diff(centres, axis=0), axis=1)
    print(f"[path] step between frames: median {np.median(d)*gmap.scale:.3f} m"
          f"  (total {d.sum()*gmap.scale:.1f} m travelled)")
    print()
    print("Next:")
    print(f"  python3 gaussian_tracker.py --model {os.path.basename(args.model)} "
          f"--camera {args.out}")
    print(f"  python3 score_flythrough.py --truth {args.truth} --est <poses>.npz")
    return 0


if __name__ == "__main__":
    sys.exit(main())
