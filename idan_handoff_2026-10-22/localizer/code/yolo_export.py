#!/usr/bin/env python3
"""
yolo_export.py - make a faster copy of yoloe_room.pt for a Raspberry Pi (or
any plain CPU). The room's words stay built in.

    python code/yolo_export.py                       # NCNN, 416  (best on a Pi)
    python code/yolo_export.py --format onnx --imgsz 544

Writes next to this script, e.g. code/yoloe_room_416_ncnn_model/ , then:

    python code/yolo_mission.py --repo ../DJI-Neo-to-PC-main --no-show \\
        --yolo yoloe_room_416_ncnn_model --imgsz 416

The exported model only runs at the size it was exported for (--imgsz must
match). Smaller = faster but misses more (cloud test, 48 room frames, 2 CPU
cores: 640 -> 246 ms, window in 23 frames; 544 -> 146 ms, 21; 416 -> 83 ms, 18).
NCNN is the format Ultralytics recommends for a Raspberry Pi.
Then it checks the copy against the original on a few frames of a recording.
"""
from __future__ import annotations
import argparse, glob, os, shutil, sys, time
import numpy as np, cv2

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--format", default="ncnn", choices=["ncnn", "onnx", "openvino"])
    ap.add_argument("--imgsz", type=int, default=416)
    ap.add_argument("--check", default=None, help="a recording to compare on (default: the newest in results)")
    a = ap.parse_args()
    from ultralytics import YOLOE, YOLO
    src = os.path.join(HERE, "yoloe_room.pt")
    work = os.path.join(HERE, f"_export_{a.imgsz}")
    os.makedirs(work, exist_ok=True)
    tmp = os.path.join(work, "yoloe_room.pt")
    shutil.copy(src, tmp)
    m = YOLOE(tmp)
    print(f"  exporting {a.format} at {a.imgsz}...")
    out = m.export(format=a.format, imgsz=a.imgsz)
    suffix = {"ncnn": "_ncnn_model", "onnx": ".onnx", "openvino": "_openvino_model"}[a.format]
    dest = os.path.join(HERE, f"yoloe_room_{a.imgsz}{suffix}")
    if os.path.exists(dest):
        shutil.rmtree(dest) if os.path.isdir(dest) else os.remove(dest)
    shutil.move(str(out), dest)
    shutil.rmtree(work, ignore_errors=True)
    print(f"  saved {dest}")

    # does the copy see what the original sees?
    vids = [a.check] if a.check else sorted(glob.glob(os.path.join(ROOT, "results", "**", "*.mp4"), recursive=True),
                                           key=os.path.getmtime)[-1:]
    if not vids or not vids[0]:
        return
    cap = cv2.VideoCapture(vids[0]); n = int(cap.get(7)); frames = []
    for i in np.linspace(0, n - 1, 12).astype(int):
        cap.set(1, i); ok, f = cap.read()
        if ok:
            frames.append(f)
    ref, new = YOLOE(src), YOLO(dest, task="segment")
    agree = tot = 0
    t_ref = t_new = 0.0
    for f in frames:
        t = time.time(); r0 = ref.predict(f, imgsz=a.imgsz, conf=0.15, verbose=False)[0]; t_ref += time.time() - t
        t = time.time(); r1 = new.predict(f, imgsz=a.imgsz, conf=0.15, verbose=False)[0]; t_new += time.time() - t
        w0 = sorted(r0.names[int(c)] for c in r0.boxes.cls); w1 = sorted(r1.names[int(c)] for c in r1.boxes.cls)
        agree += int(w0 == w1); tot += 1
    print(f"  check on {os.path.basename(vids[0])}: same objects in {agree}/{tot} frames; "
          f"{t_ref / tot * 1000:.0f} ms (pt) vs {t_new / tot * 1000:.0f} ms ({a.format}) per frame")


if __name__ == "__main__":
    main()
