#!/usr/bin/env python3
"""
tiny_replay.py - position from a detections csv the way the MISSION gets it:
the gyro knows the heading, so a window can be named without seeing the bed.

yolo_pose.py --detections names a window only when the bed is under it or a
last position exists. The tiny model has no 'bed' class, so on its own it can
never start. In flight that is not a problem: the mission starts facing the
window above the bed, and the visual gyro carries the heading after that. This
replay does the same - heading hint 180 (facing the window above the bed) at
the start, and after a gap the last known heading - and then compares with
the line tracker, for the tiny model and for YOLOE side by side.

    python3 code/tiny_replay.py --detections results/yolo/tiny_neo_20261014_000855.csv \
        --calib results/live/neo_20261014_000855_calib.npz --compare results/ref_000855.csv
"""
from __future__ import annotations
import argparse, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import yolo_pose as YP  # noqa: E402


def replay(path, calib, model, forget=90, start_yaw=180.0, edge=None):
    if edge is not None:
        YP.EDGE = edge
    z = np.load(calib)
    K, dist = np.array(z["K"], float), np.array(z["dist"], float).ravel()
    W, H = int(z["width"]), int(z["height"])
    cat, room = YP.load_room(model)
    dets_by = YP.read_detections(path)
    rows, last_C, last_R, last_n, last_yaw = [], None, None, -10 ** 9, start_yaw
    for fr in sorted(dets_by):
        if fr - last_n > forget:
            last_C = last_R = None
        hint = last_yaw if last_C is None else None     # the gyro's heading when there is no position
        s = YP.frame_pose(dets_by[fr], K, dist, cat, room, W, H, last_C, last_R, yaw_hint=hint)
        if s is not None:
            last_C, last_R, last_n, last_yaw = s["C"], s["R"], fr, s["yaw"]
            rows.append([fr, s["obj"], *np.round(s["C"], 3), round(s["yaw"], 1), round(s["pitch"], 1),
                         round(s["px"], 2), int(s.get("partial", False))])
    return rows, len(dets_by)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--detections", required=True, nargs="+")
    ap.add_argument("--calib", required=True)
    ap.add_argument("--model", default=os.path.join(ROOT, "models", "elhar_room", "room.json"))
    ap.add_argument("--compare", required=True)
    ap.add_argument("--edge", type=int, default=None, help="px; negative trusts corners that far outside the frame")
    a = ap.parse_args()
    for d in a.detections:
        rows, n = replay(d, a.calib, a.model, edge=a.edge)
        print(f"\n== {os.path.basename(d)}: {len(rows)} of {n} frames with a position")
        YP.compare(rows, a.compare)


if __name__ == "__main__":
    main()
