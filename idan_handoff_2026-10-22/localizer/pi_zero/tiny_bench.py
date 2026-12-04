#!/usr/bin/env python3
"""
tiny_bench.py - SPEED ONLY of small YOLO designs on this computer (e.g. Pi Zero).

The models in models/ are NOT trained yet: they find nothing. Speed does not
depend on training, so this tells which size is fast enough BEFORE we spend
time training it.   Needs only numpy + OpenCV.

    python3 tiny_bench.py
Saves tiny_<host>.txt
"""
import glob, os, platform, socket, time
import numpy as np, cv2

HERE = os.path.dirname(os.path.abspath(__file__))
LOG = []
def say(s=""):
    print(s, flush=True); LOG.append(s)

def model_name():
    try:
        return open("/proc/device-tree/model").read().strip("\x00\n ")
    except OSError:
        return platform.machine()

def main():
    say(f"machine: {model_name()}   cores {os.cpu_count()}   OpenCV {cv2.__version__}")
    say("\n[1] video decode (frames per second; the phone sends 30)")
    for clip in sorted(glob.glob(os.path.join(HERE, "clip_*.mp4")), reverse=True):
        cap = cv2.VideoCapture(clip); n = 0; t0 = time.time()
        while time.time() - t0 < 10:
            ok, _ = cap.read()
            if not ok:
                break
            n += 1
        say(f"  {os.path.basename(clip):14s} {n / (time.time() - t0):5.1f} frames/s")
    frames = [cv2.imread(p) for p in sorted(glob.glob(os.path.join(HERE, "frames", "*.jpg")))]
    say("\n[2] model speed (resize + network), 5 frames each, median")
    rows = []
    models = sorted(glob.glob(os.path.join(HERE, "models", "*.onnx")), key=os.path.getsize)
    for m in models:
        name = os.path.basename(m)[:-5]
        w, h = map(int, name.rsplit("_", 1)[1].split("x"))
        net = cv2.dnn.readNetFromONNX(m)
        def run(f):
            net.setInput(cv2.dnn.blobFromImage(cv2.resize(f, (w, h)), 1 / 255.0, (w, h), swapRB=True))
            return net.forward()
        run(frames[0])
        ts = []
        for f in frames:
            t = time.time(); run(f); ts.append(time.time() - t)
        med = float(np.median(ts)); rows.append((name, med))
        say(f"  {name:22s} {med:7.3f} s/frame   ({1 / med:4.1f} per s)")
    say("\nsummary (fastest first):")
    for name, med in sorted(rows, key=lambda r: r[1]):
        v = "good" if med <= 0.5 else ("usable at ~1 position/s" if med <= 1.0 else "too slow")
        say(f"  {name:22s} {med:7.3f} s  -> {v}")
    out = os.path.join(HERE, f"tiny_{socket.gethostname()}.txt")
    open(out, "w").write("\n".join(LOG) + "\n"); say(f"\nsaved {out}")

if __name__ == "__main__":
    main()
