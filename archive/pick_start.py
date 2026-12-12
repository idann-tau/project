#!/usr/bin/env python3
"""
pick_start.py — choose a starting pose by looking at the room, not by guessing
coordinates.

Why this exists
---------------
The blind search cannot start the tracker on this scan. Measured on test13,
the best rendered candidate scored +0.343 against the frame while a different
place in the room scored +0.321 -- the two are indistinguishable, so locking
on either would be a coin flip. Danny's peak method fixes precisely that kind
of ambiguity, but it needs a rough pose first, and the blind search was the
only thing that could have supplied one.

A known starting pose breaks the loop. It is also the normal situation for a
drone, which knows where it took off, and it uses no markers -- so it stays
inside Danny's constraints.

The problem is practical: `--start X Y Z YAW` is in the model's coordinate
frame, and nobody knows those numbers by eye. So this renders the room from a
grid of candidate poses, tiles them into a numbered contact sheet, and you
pick the picture that looks like where you are standing.

    python3 pick_start.py --model gs_Idan_room_4.ply --room-width 2.927
    (open start_options_00.png, find the view that matches, note its number)
    python3 pick_start.py --show 37

The second command prints the exact --start line to paste.
"""

from __future__ import annotations

import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

HERE = os.path.dirname(os.path.abspath(__file__))
POSES = os.path.join(HERE, "start_options.npz")


def build(model, room_width, room_height, eye=1.4, n_pos=9, yaws=12,
          pitch=-8.0, width=240, height=180, per_sheet=24, scene_cache=None):
    import cv2
    from gaussian_peak_map import load_scene
    from gaussian_tracker import GaussianMap
    from render_compare import pose_looking
    import splat_render as SR

    gg, cov3, up, scale, spots = load_scene(model, room_width, room_height,
                                            scene_cache, verbose=True)
    if spots is None:
        gm = GaussianMap(model, verbose=False, room_width=room_width,
                         room_height=room_height)
        spots = np.array(gm.free_positions(n_pos=n_pos, eye_height=eye))
    else:
        spots = np.asarray(spots)
    if len(spots) > n_pos:
        # spread them out rather than taking the first few
        keep = np.linspace(0, len(spots) - 1, n_pos).astype(int)
        spots = spots[keep]

    K = np.array([[0.75 * width, 0, width / 2],
                  [0, 0.75 * width, height / 2], [0, 0, 1.0]])
    entries, tiles = [], []
    print(f"[pick] rendering {len(spots)} spots x {yaws} headings ...")
    for p in spots:
        for yaw in np.linspace(0, 360, yaws, endpoint=False):
            R, t = pose_looking(np.asarray(p, float), up, float(yaw), pitch)
            img, mask, _z = SR.render_u8(gg["means"], cov3, gg["colors"],
                                         gg["opacity"], R, t, K,
                                         width, height, gray=False)
            if img is None or mask.mean() < 0.25:
                continue
            entries.append((np.asarray(p, float), float(yaw)))
            tiles.append(img)
    if not tiles:
        print("[pick] nothing rendered — is the model a Gaussian splat?")
        return 1

    np.savez(POSES,
             positions=np.array([e[0] for e in entries]),
             yaws=np.array([e[1] for e in entries]),
             up=up, pitch=pitch, model=os.path.basename(model))

    cols = 6
    n_sheets = 0
    for start in range(0, len(tiles), per_sheet):
        chunk = tiles[start:start + per_sheet]
        rows = int(np.ceil(len(chunk) / cols))
        sheet = np.zeros((rows * (height + 22), cols * width, 3), np.uint8)
        for i, im in enumerate(chunk):
            r, c = divmod(i, cols)
            y0 = r * (height + 22)
            sheet[y0 + 22:y0 + 22 + height, c * width:(c + 1) * width] = im
            cv2.putText(sheet, f"{start + i}", (c * width + 6, y0 + 16),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 1,
                        cv2.LINE_AA)
        out = os.path.join(HERE, f"start_options_{n_sheets:02d}.png")
        cv2.imwrite(out, sheet)
        print(f"[pick] {os.path.basename(out)}")
        n_sheets += 1
    print(f"\n  {len(tiles)} options. Open the sheets, find the view that "
          f"matches where you will stand,\n  then:  python3 pick_start.py "
          f"--show <number>")
    return 0


def show(idx):
    if not os.path.exists(POSES):
        print("[pick] no options yet — run pick_start.py without --show first")
        return 1
    d = np.load(POSES, allow_pickle=False)
    pos, yaws = d["positions"], d["yaws"]
    if idx < 0 or idx >= len(pos):
        print(f"[pick] pick a number between 0 and {len(pos)-1}")
        return 1
    p, y = pos[idx], yaws[idx]
    print(f"\n  option {idx}:  position {np.round(p, 3)}  heading {y:.0f} deg\n")
    print("  Stand there, point the camera that way, and run:\n")
    print(f"    python3 gaussian_tracker.py --model {str(d['model'])} "
          f"--camera 0 --room-width 2.927 --room-height 2.65 "
          f"--start {p[0]:.3f} {p[1]:.3f} {p[2]:.3f} {y:.1f}\n")
    print("  The start only has to be roughly right — the peak localiser "
          "tolerates\n  being 40 cm and 15 degrees off and corrects it.\n")
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="gs_Idan_room_4.ply")
    ap.add_argument("--room-width", type=float, default=2.927)
    ap.add_argument("--room-height", type=float, default=2.65)
    ap.add_argument("--eye", type=float, default=1.4)
    ap.add_argument("--positions", type=int, default=9)
    ap.add_argument("--yaws", type=int, default=12)
    ap.add_argument("--pitch", type=float, default=-8.0)
    ap.add_argument("--scene-cache", default=None)
    ap.add_argument("--show", type=int, default=None)
    a = ap.parse_args()
    if a.show is not None:
        return show(a.show)
    return build(a.model, a.room_width, a.room_height, a.eye, a.positions,
                 a.yaws, a.pitch, scene_cache=a.scene_cache)


if __name__ == "__main__":
    sys.exit(main())
