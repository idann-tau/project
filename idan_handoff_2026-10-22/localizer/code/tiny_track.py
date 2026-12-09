#!/usr/bin/env python3
"""
tiny_track.py - run the network only when needed; between, follow the corners.

pico + corner sharpening gives ~10 cm on neo_20261014_000855, but pico costs
0.83 s per frame on the Pi Zero (femto, 0.46 s, does not give usable corners).
Most frames do not need the network: the window is where it was a moment ago.
So: once a frame gives a position, the next frame sharpens the LAST corners
against the new picture (only image edges - cheap) and solves again. The
network runs again only when that fails (lost, jumped, or not refreshed for
--max-track frames).

This replays that on a recording with the network's detections taken from a
tiny_detect.py csv (= "running the network" on that frame), and reports how
often the network was needed and how good the positions are.

    python3 code/tiny_track.py --source <video> --detections tiny_<rec>.csv \
        --calib <calib.npz> --compare <line tracker csv>
"""
from __future__ import annotations
import argparse, io, contextlib, os, sys
import numpy as np, cv2
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import yolo_pose as YP  # noqa: E402
import corner_refine as CR  # noqa: E402


def run(source, det_csv, calib, model, every=10, max_track=15, jump=0.4, start_yaw=180.0):
    z = np.load(calib)
    K, dist = np.array(z["K"], float), np.array(z["dist"], float).ravel()
    W, H = int(z["width"]), int(z["height"])
    cat, room = YP.load_room(model)
    nn = YP.read_detections(det_csv)
    cap = cv2.VideoCapture(source)
    rows, n, n_nn, n_track, n_seen = [], 0, 0, 0, 0
    last_C = last_R = None; last_dets = None; last_yaw = start_yaw; tracked = 0; last_n = -10 ** 9
    while True:
        ok, f = cap.read()
        if not ok:
            break
        n += 1
        if (n - 1) % every:
            continue
        n_seen += 1
        if n - last_n > 90:
            last_C = last_R = None; last_dets = None
        s = None
        # 1. follow: sharpen last frame's corners against this picture
        if last_dets is not None and tracked < max_track:
            dets = [(w, cf, x1, y1, x2, y2, CR.refine(f, YP.order_image(q)) if q is not None else None)
                    for (w, cf, x1, y1, x2, y2, q) in last_dets]
            s = YP.frame_pose(dets, K, dist, cat, room, W, H, last_C, last_R)
            if s is not None and np.linalg.norm(s["C"] - last_C) > jump:
                s = None
            if s is not None:
                n_track += 1; tracked += 1; last_dets = dets
        # 2. the network
        if s is None:
            n_nn += 1; tracked = 0
            dets = [(w, cf, x1, y1, x2, y2, CR.refine(f, YP.order_image(q)) if q is not None else None)
                    for (w, cf, x1, y1, x2, y2, q) in nn.get(n, [])]
            hint = last_yaw if last_C is None else None
            s = YP.frame_pose(dets, K, dist, cat, room, W, H, last_C, last_R, yaw_hint=hint)
            last_dets = dets if s is not None else None
        if s is not None:
            last_C, last_R, last_n, last_yaw = s["C"], s["R"], n, s["yaw"]
            rows.append([n, s["obj"], *np.round(s["C"], 3), round(s["yaw"], 1), round(s["pitch"], 1),
                         round(s["px"], 2), int(s.get("partial", False))])
    return rows, n_seen, n_nn, n_track


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", required=True); ap.add_argument("--detections", required=True)
    ap.add_argument("--calib", required=True); ap.add_argument("--compare", required=True)
    ap.add_argument("--model", default=os.path.join(ROOT, "models", "elhar_room", "room.json"))
    ap.add_argument("--every", type=int, default=10); ap.add_argument("--max-track", type=int, default=15)
    a = ap.parse_args()
    rows, seen, n_nn, n_tr = run(a.source, a.detections, a.calib, a.model, a.every, a.max_track)
    print(f"  {seen} frames: network ran on {n_nn} ({100 * n_nn / seen:.0f}%), followed {n_tr}, "
          f"{len(rows)} positions")
    YP.compare(rows, a.compare)


if __name__ == "__main__":
    main()
