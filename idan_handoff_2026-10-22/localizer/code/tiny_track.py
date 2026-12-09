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


def run(source, det_csv, calib, model, every=10, max_track=15, jump=0.4, start_yaw=180.0, gyro=None,
        whole_only=False, video_out=None):
    """gyro: {frame: yaw} standing in for the mission's visual gyro (e.g. the line
    tracker's yaw). Without it, the last known yaw is used - a gyro that never turns."""
    z = np.load(calib)
    K, dist = np.array(z["K"], float), np.array(z["dist"], float).ravel()
    W, H = int(z["width"]), int(z["height"])
    cat, room = YP.load_room(model)
    nn = YP.read_detections(det_csv)
    cap = cv2.VideoCapture(source)
    vw = None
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
            if gyro:
                k = min(gyro, key=lambda g: abs(g - n))
                hint = gyro[k] if abs(k - n) <= 30 else (last_yaw if last_C is None else None)
            else:
                hint = last_yaw if last_C is None else None
            s = YP.frame_pose(dets, K, dist, cat, room, W, H, last_C, last_R, yaw_hint=hint)
            last_dets = dets if s is not None else None
        if s is not None and whole_only and s.get("partial"):
            s = None                     # a window cut by the frame edge: 40-110 cm with the tiny model
            last_dets = None
        if video_out is not None:
            if vw is None:
                vw = cv2.VideoWriter(video_out, cv2.VideoWriter_fourcc(*"mp4v"), 30 / every, (f.shape[1], f.shape[0]))
            followed = s is not None and tracked > 0
            vis = f.copy()
            for d in (last_dets or []):
                if d[6] is not None:
                    cv2.polylines(vis, [YP.order_image(d[6]).astype(np.int32)], True,
                                  (0, 255, 255) if followed else (0, 255, 0), 3)
            txt = (f"{'FOLLOW ' if followed else 'NETWORK'}  x {s['C'][0]:.2f}  y {s['C'][1]:.2f}  z {s['C'][2]:.2f}"
                   f"  yaw {s['yaw']:.0f}  ({s['obj']})" if s is not None else "no position")
            H_ = vis.shape[0]
            cv2.rectangle(vis, (0, H_ - 40), (vis.shape[1], H_), (0, 0, 0), -1)
            cv2.putText(vis, txt, (10, H_ - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
            cv2.putText(vis, "green: network   yellow: followed, no network", (10, 25),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            vw.write(vis)
        if s is not None:
            last_C, last_R, last_n, last_yaw = s["C"], s["R"], n, s["yaw"]
            rows.append([n, s["obj"], *np.round(s["C"], 3), round(s["yaw"], 1), round(s["pitch"], 1),
                         round(s["px"], 2), int(s.get("partial", False))])
    if vw is not None:
        vw.release()
    return rows, n_seen, n_nn, n_track


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", required=True); ap.add_argument("--detections", required=True)
    ap.add_argument("--calib", required=True); ap.add_argument("--compare", required=True)
    ap.add_argument("--model", default=os.path.join(ROOT, "models", "elhar_room", "room.json"))
    ap.add_argument("--every", type=int, default=10); ap.add_argument("--max-track", type=int, default=15)
    ap.add_argument("--gyro-from", help="a line tracker csv whose yaw stands in for the visual gyro")
    ap.add_argument("--whole-only", action="store_true", help="ignore positions from a window cut by the frame edge")
    ap.add_argument("--video-out", help="write an annotated video here")
    a = ap.parse_args()
    gyro = None
    if a.gyro_from:
        import csv
        gyro = {int(r["frame"]): float(r["yaw"]) for r in csv.DictReader(open(a.gyro_from)) if r.get("yaw")}
    rows, seen, n_nn, n_tr = run(a.source, a.detections, a.calib, a.model, a.every, a.max_track, gyro=gyro,
                                 whole_only=a.whole_only, video_out=a.video_out)
    print(f"  {seen} frames: network ran on {n_nn} ({100 * n_nn / seen:.0f}%), followed {n_tr}, "
          f"{len(rows)} positions")
    YP.compare(rows, a.compare)


if __name__ == "__main__":
    main()
