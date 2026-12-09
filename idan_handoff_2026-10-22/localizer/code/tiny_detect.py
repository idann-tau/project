#!/usr/bin/env python3
"""
tiny_detect.py - the trained tiny model (pi_zero/) as a drop-in for YOLOE.

Two uses:

1. On a recording -> a detections csv in the SAME format yolo_room.py writes,
   so the existing, verified PnP runs on it unchanged:

       python3 code/tiny_detect.py --model pi_zero/models/pico_pose_trained_160x96.onnx \
           --source results/live/neo_20261014_000855.mp4
       python3 code/yolo_pose.py --detections results/yolo/tiny_neo_20261014_000855.csv \
           --calib results/live/neo_20261014_000855_calib.npz --compare results/ref_000855.csv

2. Live: TinyModel(path).detect(frame) gives yolo_pose.frame_pose()'s detection
   tuples (word, conf, x1, y1, x2, y2, corners). yolo_live.Runner uses it when
   the model has .detect (see yolo_room.load_model for *_pose_*.onnx files).

numpy + OpenCV only (the decode is pi_zero/pi_infer.py), so it runs on the Pi.

Corners: the model gives them in screen order (top-left, top-right,
bottom-right, bottom-left). yolo_pose.order_image() re-orders them anyway and
pairs them with the room model the same way as YOLOE's mask corners - valid
while the drone flies near level, which is how it flies.
"""
from __future__ import annotations
import argparse, csv, os, sys, time
import numpy as np, cv2

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "pi_zero"))
import pi_infer as PI  # noqa: E402
import corner_refine as CR  # noqa: E402

NAMES = ["window", "wardrobe", "door", "television", "bed"]   # class ids 0-4 (pico has 0-3 only)
BOX_ONLY = {"bed"}        # trained with invisible corners (v=0): a box, never a PnP input -
                          # yolo_pose uses it to tell the window above the bed from the other one


class TinyModel:
    """The tiny pose model with the interface the live code needs."""

    DARK_INSIDE = set()   # {"window", "television"} keeps only outer-frame edges: more poses, but
                          # median 27 vs 20 cm on two recordings (band 0.15), so off by default

    def __init__(self, path, conf=0.5, drop=(), refine=False):
        self.net, self.wh = PI.load(path)
        self.conf, self.drop = conf, set(drop)
        self.path = path
        self.refine = refine
        self.names = {i: n for i, n in enumerate(NAMES)}
        self.ms = []

    def detect(self, frame):
        t = time.time()
        out = []
        for d in PI.infer(self.net, frame, self.wh, conf=self.conf):
            w = self.names.get(d["cls"], str(d["cls"]))
            if w in self.drop:
                continue
            x1, y1, x2, y2 = (float(v) for v in d["box"])
            q = np.asarray(d["corners"], float)
            if w in BOX_ONLY:
                out.append((w, float(d["score"]), x1, y1, x2, y2, None))
                continue
            if self.refine:
                q = CR.refine(frame, q, dark_inside=w in self.DARK_INSIDE)
            out.append((w, float(d["score"]), x1, y1, x2, y2, q))
        self.ms.append((time.time() - t) * 1000)
        return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="the trained ONNX - no default on purpose")
    ap.add_argument("--source", required=True, help="a recording")
    ap.add_argument("--every", type=int, default=10, help="every Nth frame (yolo_room.py uses 10)")
    ap.add_argument("--conf", type=float, default=0.5, help="0.5+: an invented object is a FALSE match for PnP")
    ap.add_argument("--drop", default="wardrobe,door",
                    help="words to ignore (femto: wardrobe recall 0, door is noise - Idan 7.12)")
    ap.add_argument("--refine", action="store_true", help="sharpen the corners on image edges (corner_refine.py)")
    ap.add_argument("--out", help="default: results/yolo/tiny_<recording>.csv (tinyref_ with --refine)")
    a = ap.parse_args()

    m = TinyModel(a.model, a.conf, [w for w in a.drop.split(",") if w], refine=a.refine)
    cap = cv2.VideoCapture(a.source)
    name = os.path.splitext(os.path.basename(a.source))[0]
    out = a.out or os.path.join(ROOT, "results", "yolo", f"{'tinyref' if a.refine else 'tiny'}_{name}.csv")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    n = seen = rows = 0
    with open(out, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["frame", "word", "conf", "x1", "y1", "x2", "y2", "corners"])
        while True:
            ok, f = cap.read()
            if not ok:
                break
            n += 1
            if (n - 1) % a.every:
                continue
            seen += 1
            for d in m.detect(f):
                q = "" if d[6] is None else " ".join(f"{v:.1f}" for v in d[6].ravel())
                w.writerow([n, d[0], f"{d[1]:.3f}", *(f"{v:.0f}" for v in d[2:6]), q])
                rows += 1
    print(f"  {seen} frames, {rows} detections, median {np.median(m.ms):.1f} ms/frame here   -> {out}")


if __name__ == "__main__":
    main()
