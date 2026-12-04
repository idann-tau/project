#!/usr/bin/env python3
"""
pi_bench.py - how fast is THIS computer for our YOLO room model?

Needs only numpy + OpenCV (apt: python3-numpy python3-opencv). No PyTorch,
no Ultralytics, so it runs on a Raspberry Pi Zero (ARMv6) too.

    python3 pi_bench.py              # all models in models/, 5 frames each
    python3 pi_bench.py --quick      # only the smallest model, 2 frames
    python3 pi_bench.py --frames 10

Prints, per model size: seconds per frame, frames per second, and which
room objects it found in each frame (to check it still sees the room).
Also: how fast this computer decodes the 720p video clip (the live stream
from the phone is video like this). Saves everything to bench_<host>.txt.
"""
from __future__ import annotations
import argparse, glob, os, platform, resource, socket, sys, time
import numpy as np
import cv2

HERE = os.path.dirname(os.path.abspath(__file__))
NAMES = ["window", "picture frame", "wardrobe", "door", "bed", "headboard", "television", "nightstand"]
LOG = []


def say(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    LOG.append(s)


def machine():
    model = "?"
    try:
        model = open("/proc/device-tree/model").read().strip("\x00\n ")
    except OSError:
        model = platform.processor() or platform.machine()
    mem = "?"
    try:
        for line in open("/proc/meminfo"):
            if line.startswith("MemTotal"):
                mem = f"{int(line.split()[1]) // 1024} MB"
    except OSError:
        pass
    return model, mem


def letterbox(img, size):
    h, w = img.shape[:2]
    r = min(size / h, size / w)
    nw, nh = int(round(w * r)), int(round(h * r))
    out = np.full((size, size, 3), 114, np.uint8)
    top, left = (size - nh) // 2, (size - nw) // 2
    out[top:top + nh, left:left + nw] = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    return out, r, left, top


def detect(net, img, size, conf=0.25):
    """YOLOE-seg ONNX -> list of (word, score, box in image pixels). Masks are not decoded here."""
    lb, r, left, top = letterbox(img, size)
    blob = cv2.dnn.blobFromImage(lb, 1 / 255.0, (size, size), swapRB=True)
    net.setInput(blob)
    outs = net.forward(net.getUnconnectedOutLayersNames())
    pred = next(o for o in outs if o.ndim == 3)[0]          # (4 + 8 + 32, N)
    boxes, scores = pred[:4].T, pred[4:4 + len(NAMES)].T
    cls, best = scores.argmax(1), scores.max(1)
    keep = best > conf
    if not keep.any():
        return []
    b, s, c = boxes[keep], best[keep], cls[keep]
    xywh = np.c_[b[:, 0] - b[:, 2] / 2, b[:, 1] - b[:, 3] / 2, b[:, 2], b[:, 3]]
    idx = cv2.dnn.NMSBoxesBatched(xywh.tolist(), s.tolist(), c.tolist(), conf, 0.6)
    res = []
    for i in np.array(idx).reshape(-1):
        x, y, w, h = xywh[i]
        res.append((NAMES[c[i]], float(s[i]),
                    ((x - left) / r, (y - top) / r, (x + w - left) / r, (y + h - top) / r)))
    return res


def bench_model(path, frames):
    size = int(os.path.basename(path).split("_")[-1].split(".")[0])
    t = time.time()
    net = cv2.dnn.readNetFromONNX(path)
    load = time.time() - t
    detect(net, frames[0], size)                               # warm-up
    times, found = [], []
    for f in frames:
        t = time.time()
        d = detect(net, f, size)
        times.append(time.time() - t)
        found.append(sorted({w for w, _, _ in d}))
        say(f"    {times[-1]:6.2f} s   {', '.join(found[-1]) or '(nothing)'}")
    med = float(np.median(times))
    say(f"  {os.path.basename(path)}: load {load:.1f} s, median {med:.2f} s/frame = {1 / med:.2f} frames/s")
    return size, med


def bench_decode(clip, seconds=15):
    cap = cv2.VideoCapture(clip)
    if not cap.isOpened():
        say("  decode: OpenCV cannot open the clip (no FFmpeg in this OpenCV?)")
        return None
    n, t0 = 0, time.time()
    while time.time() - t0 < seconds:
        ok, _ = cap.read()
        if not ok:
            break
        n += 1
    fps = n / (time.time() - t0)
    say(f"  decode 720p clip: {n} frames, {fps:.1f} frames/s  (the clip is 30 frames/s)")
    return fps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", type=int, default=5)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--threads", type=int, default=0, help="OpenCV threads (0 = default)")
    a = ap.parse_args()
    if a.threads:
        cv2.setNumThreads(a.threads)
    model, mem = machine()
    say(f"machine : {model}   RAM {mem}   cores {os.cpu_count()}   {platform.machine()}")
    say(f"python  : {platform.python_version()}   numpy {np.__version__}   OpenCV {cv2.__version__}")
    frames = [cv2.imread(p) for p in sorted(glob.glob(os.path.join(HERE, "frames", "*.jpg")))]
    frames = frames[3:5] if a.quick else frames[:a.frames]   # quick: two frames that show the room
    models = sorted(glob.glob(os.path.join(HERE, "models", "yoloe_room_*.onnx")),
                    key=lambda p: int(p.rsplit("_", 1)[1].split(".")[0]))
    if a.quick:
        models = models[:1]
    say("\n[1] video decode")
    bench_decode(os.path.join(HERE, "clip_720p.mp4"))
    say(f"\n[2] YOLO room model, {len(frames)} frames per size (smallest first)")
    summary = []
    for m in models:
        say(f"\n  -- {os.path.basename(m)}")
        try:
            summary.append(bench_model(m, frames))
        except cv2.error as e:
            say(f"  FAILED: {str(e).splitlines()[-1] if str(e) else e}")
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // 1024
    say(f"\nsummary ({model}, peak memory {peak} MB):")
    for size, med in summary:
        verdict = "OK to fly" if med <= 0.5 else ("slow" if med <= 2 else "too slow to fly")
        say(f"  {size:4d} px : {med:6.2f} s/frame  ({1 / med:.2f}/s)  -> {verdict}")
    out = os.path.join(HERE, f"bench_{socket.gethostname()}.txt")
    open(out, "w").write("\n".join(LOG) + "\n")
    say(f"\nsaved {out}")


if __name__ == "__main__":
    main()
