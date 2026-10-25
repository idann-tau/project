#!/usr/bin/env python3
"""
demo.py — live 6-DoF against the Gaussian Splatting model, anchored by the
model's own geometry.

    python3 demo.py --camera 0 --record demo.mp4

What it does
------------
Danny's chain, every frame:

    fit the camera image with 2D Gaussians  ->  take the peaks
    -> 3D from the MODEL  ->  PnP by minimising ||Ax+By+Cz|| over SO(3)

No markers. No SIFT. The 3D points come from the Gaussian Splatting model's
own z-buffer, so the pose is measured against the model rather than
accumulated from frame to frame.

Why the 3D comes from the z-buffer and not from matching
--------------------------------------------------------
Identifying a peak by appearance does not work against this scan. Measured
on a photograph whose pose is known, matched against a render of the model at
that SAME pose:

    7x7 colour patch                1.2% of matches correct
    log-polar constellation         0.6%
    geometry only, no colour        0.6%

and with the true pose handed to the matcher as a prior, restricting
candidates to the visible frustum, it still returns 8 inliers from 93 matches
and a pose 64 cm out. The reason is upstream: sparse peaks recur between
photo and render only 25% of the time, which is seven times chance but far
below what a matcher needs.

None of that matters if the pose is already known, because then a peak's 3D
position can simply be LOOKED UP: render the model from the current pose,
read the depth under the peak, back-project. No correspondence search, no
descriptors, no ambiguity. Correspondence is established by geometry, which
is exactly what is reliable here.

So the camera starts from a known pose -- lined up against a rendered view,
the same way `capture_gt.py` works, and the same assumption a drone makes
when it knows where it took off. From there the peaks are tracked by optical
flow, PnP is re-solved every frame against model 3D points, and the point set
is replenished from the model as the view changes.

Honest limitation: because the replenishment uses the current pose, error can
accumulate over a long run. The model view drawn beside the camera is there
so that drift is visible rather than hidden -- if the two stop agreeing, the
number on screen has stopped being right.
"""

from __future__ import annotations

import argparse
import os
import sys
import time

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from gaussian_locator import (Scene, Locator, fill_holes,          # noqa: E402
                              match_sharpness, DEFAULT_MAP)
from geometric_locator import image_peaks_sparse                   # noqa: E402
from peak_repeatability import lift_peaks                          # noqa: E402
from render_compare import pose_looking                            # noqa: E402
from pnp_reduction import solve_pnp_ransac, bearings_from_pixels   # noqa: E402
from run_locator import room_frame, draw_panel                     # noqa: E402

LK = dict(winSize=(21, 21), maxLevel=3,
          criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01))


def anchor(scene, frame, K, R, t, W, H, n_peaks=250):
    """
    3D for the camera's peaks, read out of the model at a known pose.

    This is the step that replaces descriptor matching. Danny's peaks are
    taken from the CAMERA image; their depth is taken from the MODEL. Nothing
    is matched, so nothing can be mismatched.
    """
    col, mask, z = scene.render(R, t, K, W, H)
    if col is None:
        return None, None
    small = cv2.resize(frame, (W, H))
    uv, _f = image_peaks_sparse(small, n_peaks)
    if len(uv) < 12:
        return None, None
    p3, ok = lift_peaks(uv, z, mask, K, R, t)
    if ok.sum() < 12:
        return None, None
    return p3, uv[ok].astype(np.float32).reshape(-1, 1, 2)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="gs_Idan_room_4.ply")
    ap.add_argument("--map", default=DEFAULT_MAP)
    ap.add_argument("--camera", default="0")
    ap.add_argument("--room-width", type=float, default=2.927)
    ap.add_argument("--room-height", type=float, default=2.65)
    ap.add_argument("--voxel", type=float, default=0.04)
    ap.add_argument("--peaks", type=int, default=250)
    ap.add_argument("--min-track", type=int, default=25)
    ap.add_argument("--reseed-every", type=int, default=12,
                    help="replenish points from the model every N frames")
    ap.add_argument("--yaws", type=int, default=12)
    ap.add_argument("--pitch", type=float, default=-5.0)
    ap.add_argument("--panel", type=int, default=620)
    ap.add_argument("--record", default=None)
    ap.add_argument("--csv", default=None)
    ap.add_argument("--headless", action="store_true")
    ap.add_argument("--max-frames", type=int, default=0)
    a = ap.parse_args()

    scene = Scene(a.model, a.room_width, a.room_height, a.voxel, verbose=True)
    loc = Locator(a.map, scene)
    K, W, H = loc.K, loc.width, loc.height
    floor0 = float(np.min(scene.means @ scene.up))
    spots = np.asarray(scene.spots, float)

    cands = []
    for si in range(len(spots)):
        for yaw in np.linspace(0, 360, a.yaws, endpoint=False):
            R, t = pose_looking(spots[si], scene.up, float(yaw), a.pitch)
            img, mask, _z = scene.render(R, t, K, W, H)
            if img is None or mask.mean() < 0.55:
                continue
            g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            cands.append((float(cv2.Laplacian(g, cv2.CV_32F).var()),
                          si, float(yaw)))
    cands.sort(reverse=True)
    print(f"[demo] {len(cands)} start viewpoints")

    src = int(a.camera) if str(a.camera).isdigit() else a.camera
    cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        print(f"[ERROR] could not open camera {a.camera}")
        return 1

    PW = a.panel
    WIN = "Gaussian Splatting 6-DoF"
    cv2.namedWindow(WIN, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WIN, 2 * PW, int(PW * H / W) + 44)

    idx, started = 0, False
    R_cur = t_cur = xyz = uvp = prev_gray = None
    writer, rows, i = None, [], -1
    print("\n  ALIGN: N/P change view, SPACE to start tracking, Q quit\n")
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            i += 1
            if a.max_frames and i >= a.max_frames:
                break
            small = cv2.resize(frame, (W, H))
            gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
            t0 = time.perf_counter()
            state = "ALIGN"

            if not started:
                _s, si, yaw = cands[idx % len(cands)]
                R_show, t_show = pose_looking(spots[si], scene.up, yaw,
                                              a.pitch)
                img, mask, _z = scene.render(R_show, t_show, K, W, H)
                side = match_sharpness(fill_holes(img, mask))
            else:
                if (i % a.reseed_every == 0) or xyz is None or \
                        len(xyz) < a.min_track:
                    p3, uv2 = anchor(scene, frame, K, R_cur, t_cur, W, H,
                                     a.peaks)
                    if p3 is not None:
                        xyz, uvp, prev_gray = p3, uv2, gray
                if xyz is not None and prev_gray is not None:
                    nxt, st, _e = cv2.calcOpticalFlowPyrLK(prev_gray, gray,
                                                           uvp, None, **LK)
                    back, st2, _e2 = cv2.calcOpticalFlowPyrLK(gray, prev_gray,
                                                              nxt, None, **LK)
                    good = (st.ravel() == 1) & (st2.ravel() == 1) & \
                           (np.linalg.norm(back - uvp, axis=2).ravel() < 1.5)
                    if good.sum() >= 8:
                        u2 = nxt[good].reshape(-1, 2)
                        p3 = xyz[good.ravel()]
                        okp, R, t, inl = solve_pnp_ransac(
                            p3, bearings_from_pixels(u2, K), iters=300,
                            thresh_deg=2.5, min_inliers=8, seed=0)
                        if okp:
                            R_cur, t_cur = R, t
                            xyz = p3[inl]
                            uvp = u2[inl].reshape(-1, 1, 2).astype(np.float32)
                            prev_gray = gray
                            state = "TRACKING"
                img2, mask2, _z2 = scene.render(R_cur, t_cur, K, W, H)
                side = (match_sharpness(fill_holes(img2, mask2))
                        if img2 is not None else np.zeros((H, W, 3), np.uint8))

            ms = (time.perf_counter() - t0) * 1000
            C = rpy = None
            hgt = 0.0
            if R_cur is not None and started:
                C = -R_cur.T @ t_cur
                rpy = room_frame(R_cur, scene.up)
                hgt = float(C @ scene.up) - floor0
                rows.append([i, C[0], C[1], C[2], rpy[0], rpy[1], rpy[2],
                             1 if state == "TRACKING" else 0])

            ph = int(round(PW * H / float(W)))
            live = cv2.resize(frame, (PW, ph))
            sid = cv2.resize(side, (PW, ph), interpolation=cv2.INTER_CUBIC)
            lab = cv2.cvtColor(sid, cv2.COLOR_BGR2LAB)
            lab[:, :, 0] = cv2.createCLAHE(3.0, (8, 8)).apply(lab[:, :, 0])
            sid = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
            draw_panel(live, C, rpy if rpy else (0, 0, 0), state,
                       0 if xyz is None else len(xyz), ms, hgt,
                       "" if started else "line up, then press SPACE")
            cv2.putText(sid, "MODEL" if started else
                        f"TARGET {idx % len(cands)}", (12, 28),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 220, 255), 2,
                        cv2.LINE_AA)
            view = np.hstack([live, sid])
            bar = np.zeros((44, view.shape[1], 3), np.uint8)
            msg = ("TRACKING   |   R re-anchor   Q quit" if started else
                   "match the TARGET, then SPACE   |   N next   P prev   Q quit")
            cv2.putText(bar, msg, (12, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.62,
                        (255, 255, 255), 1, cv2.LINE_AA)
            view = np.vstack([view, bar])

            if not a.headless:
                cv2.imshow(WIN, view)
            if a.record:
                if writer is None:
                    writer = cv2.VideoWriter(
                        a.record, cv2.VideoWriter_fourcc(*"mp4v"), 20.0,
                        (view.shape[1], view.shape[0]))
                writer.write(view)

            k = cv2.waitKey(1) & 0xFF
            if k == ord("q"):
                break
            if not started:
                if k == ord("n"):
                    idx += 1
                if k == ord("p"):
                    idx -= 1
                if k == ord(" "):
                    _s, si, yaw = cands[idx % len(cands)]
                    R_cur, t_cur = pose_looking(spots[si], scene.up, yaw,
                                                a.pitch)
                    p3, uv2 = anchor(scene, frame, K, R_cur, t_cur, W, H,
                                     a.peaks)
                    if p3 is None:
                        print("[demo] could not anchor here — try another view")
                    else:
                        xyz, uvp, prev_gray = p3, uv2, gray
                        started = True
                        print(f"[demo] anchored on {len(xyz)} model points "
                              f"at spot {si}, yaw {yaw:.0f}")
            elif k == ord("r"):
                started, xyz, R_cur = False, None, None
    except KeyboardInterrupt:
        print("\n[demo] interrupted — finalising")
    finally:
        cap.release()
        if writer is not None:
            writer.release()
        cv2.destroyAllWindows()
    if a.csv and rows:
        np.savetxt(a.csv, np.array(rows), delimiter=",",
                   header="frame,x,y,z,roll,pitch,yaw,tracking", comments="")
        print(f"[demo] {len(rows)} poses -> {a.csv}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
