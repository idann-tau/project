#!/usr/bin/env python3
"""
capture_gt.py — capture one photo with a KNOWN pose.

Why this exists
---------------
Everything in this project passes on rendered views and fails on the camera,
and the two possible explanations look identical from outside:

  A. the correct landmarks are in the map, but the matcher cannot find them
     among 54,000 candidates -- fixable
  B. the correct landmark's descriptor does not resemble the photo at all,
     because the model's rendered appearance is too far from the room --
     not fixable in software

Telling them apart needs one photograph whose true pose is known. Then the
correct landmarks can be looked up by projection rather than by matching, and
the question becomes a measurement instead of a hypothesis.

How to use it
-------------
The model is rendered from a series of viewpoints. For each one, the render
is shown beside the live camera. Move until the live view LOOKS LIKE the
render -- same wall, same things at the same places, roughly the same size --
then press SPACE. Press N to skip to another viewpoint, Q to quit.

Lining up by eye is good to perhaps 10-20 cm and 10 degrees, which is far
more than enough: the test only needs to know which landmarks were actually
in front of the camera.

    python3 capture_gt.py
"""

from __future__ import annotations

import argparse
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from gaussian_locator import (Scene, Locator, fill_holes,        # noqa: E402
                              match_sharpness, DEFAULT_MAP)
from render_compare import pose_looking                          # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="gs_Idan_room_4.ply")
    ap.add_argument("--map", default=DEFAULT_MAP)
    ap.add_argument("--camera", default="0")
    ap.add_argument("--room-width", type=float, default=2.927)
    ap.add_argument("--room-height", type=float, default=2.65)
    ap.add_argument("--voxel", type=float, default=0.04)
    ap.add_argument("--out", default="gt_capture.npz")
    ap.add_argument("--yaws", type=int, default=12)
    ap.add_argument("--pitch", type=float, default=-5.0)
    ap.add_argument("--panel", type=int, default=620,
                    help="width of each half of the window")
    a = ap.parse_args()

    scene = Scene(a.model, a.room_width, a.room_height, a.voxel, verbose=True)
    loc = Locator(a.map, scene)
    K, W, H = loc.K, loc.width, loc.height

    # Candidate viewpoints, best-covered first, so the easiest targets to
    # stand at come up before the ones facing a bare wall.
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
    if not cands:
        print("no usable viewpoints")
        return 1
    print(f"[gt] {len(cands)} candidate viewpoints, most detailed first")

    src = int(a.camera) if str(a.camera).isdigit() else a.camera
    cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        print(f"[ERROR] could not open camera {a.camera}")
        return 1

    PANEL_W = a.panel
    WIN = "line the camera up with the model"
    cv2.namedWindow(WIN, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WIN, 2 * PANEL_W, int(PANEL_W * H / W) + 44)
    idx = 0
    print("\n  SPACE capture   N next viewpoint   P previous   Q quit\n")
    try:
        while True:
            _s, si, yaw = cands[idx % len(cands)]
            R, t = pose_looking(spots[si], scene.up, yaw, a.pitch)
            img, mask, _z = scene.render(R, t, K, W, H)
            target = match_sharpness(fill_holes(img, mask))

            ok, frame = cap.read()
            if not ok:
                break

            # Both panels the same size, and the whole thing sized to fit an
            # ordinary screen. At 3x the render width the composite came out
            # 1920 px wide and the target half was simply clipped off.
            ph = int(round(PANEL_W * H / float(W)))
            live = cv2.resize(frame, (PANEL_W, ph))
            tgt = cv2.resize(target, (PANEL_W, ph),
                             interpolation=cv2.INTER_CUBIC)

            # Display-only contrast boost. The render is washed out compared
            # with a photograph, which is precisely the problem being
            # investigated -- but it also makes the target hard to recognise
            # by eye, and this panel exists to be recognised. The pose and
            # the descriptors are untouched by this.
            lab = cv2.cvtColor(tgt, cv2.COLOR_BGR2LAB)
            lab[:, :, 0] = cv2.createCLAHE(3.0, (8, 8)).apply(lab[:, :, 0])
            tgt = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)

            for im, txt, col in ((live, "LIVE CAMERA", (0, 220, 255)),
                                 (tgt, f"TARGET  view {idx % len(cands)}"
                                       f"  of {len(cands)}", (0, 220, 255))):
                cv2.rectangle(im, (0, 0), (im.shape[1] - 1, im.shape[0] - 1),
                              col, 2)
                cv2.putText(im, txt, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.75,
                            col, 2, cv2.LINE_AA)
            view = np.hstack([live, tgt])
            bar = np.zeros((44, view.shape[1], 3), np.uint8)
            cv2.putText(bar, "move until LIVE looks like TARGET   |   "
                             "SPACE capture   N next   P prev   Q quit",
                        (12, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.62,
                        (255, 255, 255), 1, cv2.LINE_AA)
            view = np.vstack([view, bar])
            cv2.imshow(WIN, view)
            k = cv2.waitKey(1) & 0xFF
            if k == ord("q"):
                break
            if k == ord("n"):
                idx += 1
            if k == ord("p"):
                idx -= 1
            if k == ord(" "):
                np.savez(a.out, image=frame, R=R, t=t, K=K,
                         width=W, height=H, spot=spots[si], yaw=yaw,
                         pitch=a.pitch, model=os.path.basename(a.model))
                cv2.imwrite("gt_capture.png", frame)
                cv2.imwrite("gt_target.png", target)
                print(f"[gt] captured at viewpoint {idx % len(cands)} "
                      f"(spot {si}, yaw {yaw:.0f}) -> {a.out}")
                print("[gt] also wrote gt_capture.png and gt_target.png")
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    sys.exit(main())
