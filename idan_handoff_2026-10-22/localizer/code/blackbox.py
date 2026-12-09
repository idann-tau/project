#!/usr/bin/env python3
"""
blackbox.py - what the Pi saw and decided, kept for afterwards (no screen on the Pi).

For every detector answer: one csv row (time, how the answer was made -
network / followed corners / re-found by the gyro - what was detected with its
confidence, the position and heading or why there was none, ms), and a small
annotated JPEG (at most 2 a second). Copy the folder to the PC after the flight:

    scp -r elhar@<pi>:~/pi_fly/localizer/results/yolo/fly_<time>_box .
"""
from __future__ import annotations
import csv, os, threading, time
import numpy as np, cv2

COL = {"network": (0, 255, 0), "follow": (0, 255, 255), "gyro": (255, 0, 255), "yoloe": (0, 255, 0)}


class BlackBox:
    def __init__(self, folder, max_jpg_per_s=2.0):
        self.dir = folder
        os.makedirs(os.path.join(folder, "frames"), exist_ok=True)
        self.f = open(os.path.join(folder, "answers.csv"), "w", newline="")
        self.w = csv.writer(self.f)
        self.w.writerow(["time", "frame", "mode", "ms", "detected", "x", "y", "z", "yaw", "pitch", "px",
                         "object", "cut", "jpg"])
        self.t0, self.t_jpg, self.gap = time.time(), 0.0, 1.0 / max_jpg_per_s
        self.lock = threading.Lock()
        self.n = 0
        print(f"  black box: {folder}")

    def answer(self, n, frame, dets, s, mode, ms):
        now = time.time()
        det_txt = " ".join(f"{d[0].replace(' ', '_')}:{d[1]:.2f}" for d in dets)
        jpg = ""
        if frame is not None and now - self.t_jpg >= self.gap:
            self.t_jpg = now
            v = frame.copy()
            for d in dets:
                if d[6] is not None:
                    cv2.polylines(v, [np.asarray(d[6], np.int32).reshape(-1, 1, 2)], True, COL.get(mode, (0, 255, 0)), 2)
            txt = (f"{now - self.t0:6.1f}s {mode:7s} " + (f"x {s['C'][0]:.2f} y {s['C'][1]:.2f} z {s['C'][2]:.2f} "
                                                          f"yaw {s['yaw']:.0f} ({s['obj']})" if s is not None else "no position"))
            cv2.putText(v, txt, (4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(v, txt, (4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1, cv2.LINE_AA)
            jpg = f"{n:06d}.jpg"
            cv2.imwrite(os.path.join(self.dir, "frames", jpg), v, [cv2.IMWRITE_JPEG_QUALITY, 60])
        row = [round(now - self.t0, 2), n, mode, round(ms), det_txt]
        if s is not None:
            row += [*np.round(s["C"], 3), round(s["yaw"], 1), round(s["pitch"], 1), round(s["px"], 2),
                    s["obj"], int(bool(s.get("partial")))]
        else:
            row += [""] * 8
        row.append(jpg)
        with self.lock:
            self.w.writerow(row)
            self.n += 1
            if self.n % 10 == 0:
                self.f.flush()

    def close(self):
        with self.lock:
            self.f.flush(); self.f.close()
