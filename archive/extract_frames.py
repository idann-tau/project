#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
extract_frames.py — pull the SHARPEST frames out of a drone video.

    python3 extract_frames.py flight.mp4 --n 6
    python3 extract_frames.py flight.mp4 --n 6 --out frames/

Why not just take every Nth frame
---------------------------------
A drone video is mostly motion blur. The aircraft is never still, and a
blurred edge is not a slightly worse edge for this method -- it is a missing
one. LSD finds segments from gradient coherence, and blur is precisely the
destruction of that, so a blurred frame yields few short segments and the
pose solved from it is poor or absent.

Sharpness per frame is cheap to measure: the variance of the Laplacian over
a downscaled grey copy. It is not an absolute scale, only a ranking within
one video, which is all that is needed to pick the good frames out of the
bad ones.

Why the frames are also spread out
----------------------------------
The sharpest N frames in a video are usually the sharpest N frames of one
hover, a tenth of a second apart, which is one viewpoint photographed six
times. For checking repeatability or for covering a room, viewpoints have to
differ. So the clip is divided into N windows and the sharpest frame of each
window is taken -- sharp AND spread, rather than sharp alone.

The report also prints how many line segments each chosen frame yields,
because that, not sharpness, is the number that decides whether the frame is
usable.
"""

from __future__ import annotations

import argparse
import os
import sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
for p in (HERE, os.path.join(HERE, "new solver")):
    if p not in sys.path:
        sys.path.insert(0, p)


def sharpness(frame, width=480):
    """Variance of the Laplacian. Higher is sharper, within one video."""
    g = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
    h, w = g.shape[:2]
    if w > width:
        g = cv2.resize(g, (width, int(h * width / w)),
                       interpolation=cv2.INTER_AREA)
    return float(cv2.Laplacian(g, cv2.CV_64F).var())


def main():
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("video")
    ap.add_argument("--n", type=int, default=6, help="how many frames")
    ap.add_argument("--out", default=None,
                    help="folder for the frames (default: beside the video)")
    ap.add_argument("--skip-start", type=float, default=1.0,
                    help="seconds to ignore at the start — take-off is the "
                         "blurriest part of any flight")
    ap.add_argument("--skip-end", type=float, default=1.0)
    args = ap.parse_args()

    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        print(f"[ERROR] cannot open {args.video}")
        return 1
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"\n  {os.path.basename(args.video)}  {W}x{H}  "
          f"{total} frames @ {fps:.1f} fps  ({total/max(fps,1):.1f} s)")

    lo = int(args.skip_start * fps)
    hi = max(lo + 1, total - int(args.skip_end * fps))
    scores = []
    i = 0
    while True:
        ok, f = cap.read()
        if not ok:
            break
        if lo <= i < hi:
            scores.append((i, sharpness(f)))
        i += 1
    cap.release()
    if not scores:
        print("[ERROR] no usable frames")
        return 1

    s = np.array([v for _, v in scores])
    print(f"  sharpness over {len(scores)} frames: "
          f"min {s.min():.0f}  median {np.median(s):.0f}  max {s.max():.0f}")

    # one window per wanted frame, best of each
    edges = np.linspace(0, len(scores), args.n + 1).astype(int)
    picks = []
    for a, b in zip(edges[:-1], edges[1:]):
        if b <= a:
            continue
        chunk = scores[a:b]
        picks.append(max(chunk, key=lambda kv: kv[1]))

    out = args.out or os.path.dirname(os.path.abspath(args.video))
    os.makedirs(out, exist_ok=True)
    base = os.path.splitext(os.path.basename(args.video))[0]

    from edge_fit import detect_segments
    cap = cv2.VideoCapture(args.video)
    print()
    print("   frame    time   sharpness   segments>15px   >80px   verdict")
    print("   ------   -----  ---------   -------------   -----   -------")
    written = []
    for idx, sc in picks:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, f = cap.read()
        if not ok:
            continue
        segs, _how = detect_segments(f, 15.0)
        n80 = 0
        if len(segs):
            L = np.hypot(segs[:, 2] - segs[:, 0], segs[:, 3] - segs[:, 1])
            n80 = int((L > 80).sum())
        verdict = ("good" if n80 >= 25 else
                   "usable" if n80 >= 10 else "too blurred")
        p = os.path.join(out, f"{base}_f{idx:05d}.png")
        cv2.imwrite(p, f)
        written.append(p)
        print(f"   {idx:6d}  {idx/max(fps,1):5.1f}s  {sc:9.0f}   "
              f"{len(segs):13d}   {n80:5d}   {verdict}")
    cap.release()

    print()
    print(f"  wrote {len(written)} frames to {out}")
    print()
    print("  the segment count is what matters, not the sharpness number.")
    print("  For reference, a hand-held phone photo of a room gave 339")
    print("  segments with 43 over 80 px. Anything far below that will")
    print("  struggle, and raising the recording quality is the fix.")
    print()
    print("  then, per frame:")
    print('    python3 "new solver/mark_edges.py" --image FRAME '
          '--model room.json --calib camera_calibration_neo.npz')
    return 0


if __name__ == "__main__":
    sys.exit(main())
