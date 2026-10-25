#!/usr/bin/env python3
"""
calibrate_chain.py - calibrate the WHOLE pipe, not the lens.

The picture that reaches the detector has been through the Neo's lens, the
drone's encoder, the radio, DJI Fly's renderer, the phone's screen, screenrecord
re-encoding it and ffmpeg carrying it.  Each step can scale or crop.  A focal
length worked out from the lens spec describes none of that, which is why
neo_camera.json is marked as an estimate.

So calibrate through the pipe you will actually use: hold the board in front of
the drone and capture through `neo_stream.py --phone`.  Whatever the chain does
is then baked into K and you never have to model it.

    python neo_stream.py --phone --probe          (leave it serving)
    python calibrate_chain.py --grab --source tcp://127.0.0.1:5000
    python calibrate_chain.py --frames calib/ --square 20.0

HOW IT JUDGES ITSELF, AND WHY NOT BY RMS

Reprojection RMS is the number everyone quotes and it is not trustworthy on
its own.  On this project a calibration reporting RMS 1.03 px gave 33.6 cm of
real error while one reporting 1.66 px gave 11.4 cm - judged on RMS you would
have kept the worse one.  RMS says how well the model fits the points it was
fitted to, which rewards a flexible distortion model for absorbing noise.

So this reports three independent things as well:

  principal point offset   where the optical axis lands versus the image
                           centre. A real camera is within a few px. Tens of px
                           means the fit wandered.
  distortion sanity        |k1|,|k2| above ~1 are not physical. Phone and drone
                           pipelines often correct distortion already, leaving
                           nothing to fit - so the model fits noise instead.
  zero-distortion rerun    the same data with distortion forced to zero. If
                           that is not much worse, take it: fewer parameters,
                           no runaway at the frame edge.
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import sys
import time

import numpy as np

os.environ.setdefault("OPENCV_FFMPEG_LOGLEVEL", "-8")
os.environ.setdefault("OPENCV_LOG_LEVEL", "SILENT")
import cv2

try:
    from video_region import find_region, crop as crop_box
except ImportError:
    find_region = None
    def crop_box(f, b): return f


CAPWIN = "calibration capture  -  click here, then q to stop"

FLAGS_SUB = (cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE |
             cv2.CALIB_CB_FAST_CHECK)
CRIT = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 40, 1e-4)


def find_board(gray, cols, rows, detect_width=720):
    """Search small, refine large.

    findChessboardCorners on a 1080x2340 frame takes hundreds of ms to seconds,
    which is why the live window froze.  Searching a downscaled copy is ~10x
    faster, and costs nothing in accuracy because the corners are then scaled
    back up and refined with cornerSubPix on the FULL resolution image - the
    subpixel fit is what sets the precision, not the search.
    """
    H, W = gray.shape[:2]
    small, sc = gray, 1.0
    if detect_width and W > detect_width:
        sc = detect_width / float(W)
        small = cv2.resize(gray, (int(W * sc), int(H * sc)),
                           interpolation=cv2.INTER_AREA)
    ok, c = cv2.findChessboardCorners(small, (cols, rows), FLAGS_SUB)
    if not ok:
        return None
    c = (c / sc).astype(np.float32)
    cv2.cornerSubPix(gray, c, (11, 11), (-1, -1), CRIT)
    return c


def coverage_cell(c, W, H, n=4):
    """Which cell of an n x n grid the board's centre falls in."""
    m = c.reshape(-1, 2).mean(axis=0)
    return (min(n - 1, int(m[0] * n / W)), min(n - 1, int(m[1] * n / H)))


def grab(args):
    """Collect board views live, keeping only ones that add new coverage.

    Coverage is the thing that matters and the thing people get wrong: twenty
    shots of the board in the middle of the frame constrain the centre and say
    nothing about the edges, which is exactly where distortion lives.
    """
    os.makedirs(args.frames, exist_ok=True)
    existing = sorted(glob.glob(os.path.join(args.frames, "cal_*.png")))
    base = len(existing)
    if base:
        print(f"{base} frames already in {args.frames}/ - adding to them. "
              f"Delete the folder to start over.")
    is_file = os.path.exists(args.source)
    cap = cv2.VideoCapture(args.source if is_file else args.source,
                           cv2.CAP_FFMPEG)
    t0 = time.time()
    while not is_file and not cap.isOpened() and time.time() - t0 < 25:
        cap.release(); time.sleep(0.5)
        cap = cv2.VideoCapture(args.source, cv2.CAP_FFMPEG)
    if not cap.isOpened():
        sys.exit(f"cannot open {args.source!r} - is neo_stream.py serving?")

    headless = args.no_window
    import threading

    class Latest:
        """Newest frame only, and RECONNECT when the stream drops.

        Android caps one screenrecord at 180 s, so neo_stream restarts it - and
        the ffmpeg listener behind it is new, so the old connection dies.
        Without reconnecting here, every capture session ends after three
        minutes, which is what cut the last run down to two frames.
        """
        def __init__(self, cap, source, reconnect=True):
            self.cap, self.source = cap, source
            self.reconnect = reconnect
            self.f, self.alive = None, True
            self.drops = 0
            self.lock = threading.Lock()
            threading.Thread(target=self._run, daemon=True).start()

        def _reopen(self):
            t0 = time.time()
            while self.alive and time.time() - t0 < 40:
                try:
                    self.cap.release()
                except Exception:
                    pass
                time.sleep(0.4)
                c = cv2.VideoCapture(self.source, cv2.CAP_FFMPEG)
                if c.isOpened():
                    self.cap = c
                    self.drops += 1
                    print(f"  stream reconnected (drop #{self.drops})")
                    return True
                c.release()
            return False

        def _run(self):
            while self.alive:
                ok, f = self.cap.read()
                if not ok:
                    if not self.reconnect or not self._reopen():
                        self.alive = False
                        return
                    continue
                with self.lock:
                    self.f = f

        def read(self):
            for _ in range(4000):
                with self.lock:
                    if self.f is not None:
                        f, self.f = self.f, None
                        return True, f
                if not self.alive:
                    return False, None
                time.sleep(0.002)
            return False, None

        def release(self):
            self.alive = False
            self.cap.release()

    if not is_file:
        cap = Latest(cap, args.source)

    class Finder:
        """Look for the board on a worker thread.

        Measured: with NO board in view, findChessboardCorners takes 5.1 s on a
        full 1080x2340 frame and 0.87 s even at 720 px wide - it searches
        hardest when there is nothing to find.  Calling it from the display
        loop is what froze the window.  So the loop only ever hands the worker
        the current frame and draws immediately; the result arrives whenever it
        arrives.
        """
        def __init__(self, cols, rows, width):
            self.cols, self.rows, self.width = cols, rows, width
            self.inp = None
            self.out = None
            self.busy = False
            self.lock = threading.Lock()
            self.alive = True
            threading.Thread(target=self._run, daemon=True).start()

        def submit(self, gray):
            with self.lock:
                if self.busy:
                    return
                self.inp = gray
                self.busy = True

        def result(self):
            with self.lock:
                r, self.out = self.out, None
                return r

        def _run(self):
            while self.alive:
                with self.lock:
                    g = self.inp
                    self.inp = None
                if g is None:
                    time.sleep(0.005)
                    continue
                c = find_board(g, self.cols, self.rows, self.width)
                with self.lock:
                    self.out = (g, c)
                    self.busy = False

        def stop(self):
            self.alive = False

    box = None
    if args.autocrop and find_region is not None:
        print("finding the live video inside the screen capture "
              "(hold still for ~3 s) ...")
        box = find_region(cap.read, seconds=args.autocrop_secs)
        if box is None:
            print("  carrying on with the whole screen")

    finder = Finder(args.cols, args.rows, args.detect_width)
    seen, kept, n = {}, 0, args.grid
    print(f"looking for a {args.cols}x{args.rows} board.\n"
          f"Fill every cell of the {n}x{n} grid, especially the CORNERS, and "
          f"tilt the board both ways.\nq to stop.\n")
    last = 0.0
    while True:
        ok, f = cap.read()
        if not ok:
            break
        f = crop_box(f, box)
        g = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)
        H, W = g.shape
        if headless:
            c = find_board(g, args.cols, args.rows, args.detect_width)
        else:
            finder.submit(g)
            r = finder.result()
            c, g = (r[1], r[0]) if r else (None, g)
        if headless:
            if c is not None:
                cell = coverage_cell(c, W, H, n)
                if seen.get(cell, 0) < args.per_cell:
                    seen[cell] = seen.get(cell, 0) + 1
                    kept += 1
                    cv2.imwrite(os.path.join(args.frames,
                                             f"cal_{base+kept:03d}.png"), f)
                    print(f"  kept {kept:3d}  cell {cell}  "
                          f"cells {len(seen)}/{n*n}")
            continue
        vis = f.copy()
        for gy in range(n):
            for gx in range(n):
                x0, y0 = int(gx * W / n), int(gy * H / n)
                x1, y1 = int((gx + 1) * W / n), int((gy + 1) * H / n)
                hit = seen.get((gx, gy), 0)
                col = (60, 200, 60) if hit >= args.per_cell else (
                    (60, 190, 230) if hit else (90, 90, 90))
                cv2.rectangle(vis, (x0 + 2, y0 + 2), (x1 - 2, y1 - 2), col, 2)
                cv2.putText(vis, str(hit), (x0 + 10, y0 + 28),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, col, 2)
        if c is not None:
            cv2.drawChessboardCorners(vis, (args.cols, args.rows), c, True)
            cell = coverage_cell(c, W, H, n)
            if seen.get(cell, 0) < args.per_cell:
                seen[cell] = seen.get(cell, 0) + 1
                kept += 1
                cv2.imwrite(os.path.join(args.frames,
                                         f"cal_{base+kept:03d}.png"), f)
                print(f"  kept {kept:3d}  cell {cell}  "
                      f"cells filled {len(seen)}/{n*n}")
        done = sum(1 for v in seen.values() if v >= args.per_cell)
        cv2.putText(vis, f"kept {kept}   cells {done}/{n*n} full",
                    (12, H - 18), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 5)
        cv2.putText(vis, f"kept {kept}   cells {done}/{n*n} full",
                    (12, H - 18), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 1)
        if vis.shape[0] > args.view_height:
            r = args.view_height / float(vis.shape[0])
            vis = cv2.resize(vis, (int(vis.shape[1] * r), args.view_height))
        cv2.imshow(CAPWIN, vis)
        k = cv2.waitKey(1) & 0xFF
        if k in (27, ord("q"), ord("Q")):
            break
        try:
            if cv2.getWindowProperty(CAPWIN, cv2.WND_PROP_VISIBLE) < 1:
                break
        except cv2.error:
            break
    try:
        finder.stop()
    except Exception:
        pass
    cap.release()
    if not headless:
        cv2.destroyAllWindows()
    total = base + kept
    full = sum(1 for v in seen.values() if v >= args.per_cell)
    print(f"\n{kept} new frames, {total} in {args.frames}/ "
          f"({full}/{n*n} grid cells filled this session)")
    if total < 12:
        print("  Fewer than 12 views. Run the same command again to add more - "
              "it keeps what is already there.")
    return total


def calibrate(obj, img, size, fix_dist=False):
    flags = 0
    if fix_dist:
        flags = (cv2.CALIB_ZERO_TANGENT_DIST | cv2.CALIB_FIX_K1 |
                 cv2.CALIB_FIX_K2 | cv2.CALIB_FIX_K3)
    K0 = cv2.initCameraMatrix2D(obj, img, size) if len(obj) >= 3 else None
    d0 = np.zeros(5)
    rms, K, d, rv, tv = cv2.calibrateCamera(
        obj, img, size, K0, d0, flags=flags | (cv2.CALIB_USE_INTRINSIC_GUESS
                                               if K0 is not None else 0))
    per = []
    for i in range(len(obj)):
        p, _ = cv2.projectPoints(obj[i], rv[i], tv[i], K, d)
        per.append(float(np.sqrt(np.mean(
            np.sum((p.reshape(-1, 2) - img[i].reshape(-1, 2)) ** 2, axis=1)))))
    return rms, K, d.ravel(), np.array(per)


def report(tag, rms, K, d, per, size):
    W, H = size
    off = math.hypot(K[0, 2] - W / 2.0, K[1, 2] - H / 2.0)
    print(f"\n  {tag}")
    print(f"    fx {K[0,0]:8.2f}   fy {K[1,1]:8.2f}   "
          f"fy/fx {K[1,1]/K[0,0]:.4f}")
    print(f"    cx {K[0,2]:8.2f}   cy {K[1,2]:8.2f}   "
          f"offset from centre {off:6.2f} px")
    print(f"    dist  " + "  ".join(f"{q:+.4f}" for q in d))
    print(f"    RMS {rms:.3f} px      worst view {per.max():.3f} px")
    return off


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--frames", default="calib")
    ap.add_argument("--source", default="tcp://127.0.0.1:5000")
    ap.add_argument("--grab", action="store_true")
    ap.add_argument("--cols", type=int, default=9, help="inner corners across")
    ap.add_argument("--rows", type=int, default=6, help="inner corners down")
    ap.add_argument("--square", type=float, default=20.0,
                    help="MEASURED square size in mm, not the one you asked "
                         "the printer for")
    ap.add_argument("--grid", type=int, default=4)
    ap.add_argument("--per-cell", type=int, default=2)
    ap.add_argument("-o", "--out", default="neo_camera.json")
    ap.add_argument("--autocrop", action="store_true", default=True,
                    help="find the live video inside the screen capture and "
                         "use only that (default on)")
    ap.add_argument("--no-autocrop", dest="autocrop", action="store_false")
    ap.add_argument("--autocrop-secs", type=float, default=3.0)
    ap.add_argument("--detect-width", type=int, default=480,
                    help="search for the board at this width, then refine at "
                         "full resolution. Lower is faster.")
    ap.add_argument("--view-height", type=int, default=820,
                    help="shrink the preview to fit a laptop screen")
    ap.add_argument("--no-window", action="store_true",
                    help="no preview. Use with --source FILE.mp4 to pull "
                         "calibration views out of a recording, so you do not "
                         "have to watch a screen while waving the board.")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()

    if args.selftest:
        return selftest()
    if args.grab:
        if grab(args) < 8:
            sys.exit("not enough views to calibrate")

    files = sorted(glob.glob(os.path.join(args.frames, "*.png")) +
                   glob.glob(os.path.join(args.frames, "*.jpg")))
    if not files:
        sys.exit(f"no images in {args.frames}/")

    sq = args.square / 1000.0
    grid = np.zeros((args.rows * args.cols, 3), np.float32)
    grid[:, :2] = np.mgrid[0:args.cols, 0:args.rows].T.reshape(-1, 2) * sq

    obj, img, size, used = [], [], None, []
    for f in files:
        im = cv2.imread(f)
        if im is None:
            continue
        g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
        if size is None:
            size = (g.shape[1], g.shape[0])
        elif (g.shape[1], g.shape[0]) != size:
            print(f"  skipping {os.path.basename(f)}: "
                  f"{g.shape[1]}x{g.shape[0]} but others are {size[0]}x{size[1]}")
            continue
        c = find_board(g, args.cols, args.rows, args.detect_width)
        if c is None:
            continue
        obj.append(grid.copy()); img.append(c); used.append(f)
    print(f"\n{len(used)} of {len(files)} images have a usable board, "
          f"at {size[0]}x{size[1]}")
    if len(used) < 8:
        sys.exit("need at least 8")

    rms_f, K_f, d_f, per_f = calibrate(obj, img, size, fix_dist=False)
    rms_z, K_z, d_z, per_z = calibrate(obj, img, size, fix_dist=True)
    off_f = report("with distortion", rms_f, K_f, d_f, per_f, size)
    off_z = report("distortion forced to zero", rms_z, K_z, d_z, per_z, size)

    wild = float(np.max(np.abs(d_f[:3])))
    edge = None
    r = math.hypot(size[0] / 2.0, size[1] / 2.0) / K_f[0, 0]
    edge = abs(d_f[0] * r**2 + d_f[1] * r**4 + d_f[4] * r**6) * K_f[0, 0] * r

    print("\n  judgement")
    print(f"    largest |k| {wild:.3f}" +
          ("   NOT PHYSICAL - the model is fitting noise" if wild > 1.0
           else "   plausible"))
    print(f"    the distortion model moves a frame-corner point by "
          f"{edge:.1f} px")
    print(f"    RMS says distortion is {'better' if rms_f < rms_z else 'worse'}"
          f" ({rms_f:.3f} vs {rms_z:.3f}) - but RMS is not the judge")
    print(f"    principal point: {off_f:.1f} px with distortion, "
          f"{off_z:.1f} px without")

    take_zero = (wild > 1.0) or (edge > 30.0) or (off_z + 2.0 < off_f)
    K, d, rms, why = ((K_z, d_z, rms_z,
                       "distortion zeroed: it was unphysical or it dragged the "
                       "principal point off centre")
                      if take_zero else
                      (K_f, d_f, rms_f, "distortion kept: physical and it did "
                                        "not move the principal point"))
    print(f"\n  TAKING: {why}")

    cfg = {
        "_what": "calibration of the WHOLE capture chain (Neo lens -> encoder "
                 "-> DJI Fly -> phone screen -> screenrecord -> ffmpeg), not "
                 "of the lens alone. Only valid for this exact pipe and this "
                 "video mode.",
        "model": "DJI Neo via phone screen capture",
        "size": [int(size[0]), int(size[1])],
        "K": [[float(K[0, 0]), 0.0, float(K[0, 2])],
              [0.0, float(K[1, 1]), float(K[1, 2])],
              [0.0, 0.0, 1.0]],
        "dist": [float(q) for q in d],
        "calibrated": True,
        "source": f"calibrate_chain.py, {len(used)} views, "
                  f"{args.cols}x{args.rows} board, {args.square:g} mm squares",
        "rms_px": float(rms),
        "principal_point_offset_px": float(
            math.hypot(K[0, 2] - size[0] / 2.0, K[1, 2] - size[1] / 2.0)),
        "decision": why,
        "_warning": "RMS is NOT the measure of a good calibration here. Judge "
                    "it on real distances.",
    }
    with open(args.out, "w") as f:
        json.dump(cfg, f, indent=2)
    print(f"\nwrote {args.out}")


def selftest():
    """Render a board with a KNOWN camera, calibrate, and check recovery."""
    print("selftest: synthesise views from a known camera and recover it\n")
    W, H = 1080, 2340
    K_true = np.array([[1402.0, 0, 538.0], [0, 1402.0, 1166.0], [0, 0, 1.]])
    d_true = np.array([-0.21, 0.07, 0.0, 0.0, -0.01])
    cols, rows, sq = 9, 6, 0.020
    grid = np.zeros((rows * cols, 3), np.float32)
    grid[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2) * sq

    rng = np.random.default_rng(4)
    obj, img = [], []
    for _ in range(26):
        rv = rng.normal(0, 0.30, 3) + np.array([math.pi, 0, 0])
        tv = np.array([rng.uniform(-.09, .09), rng.uniform(-.18, .18),
                       rng.uniform(.38, .75)])
        p, _ = cv2.projectPoints(grid, rv, tv, K_true, d_true)
        p = p.reshape(-1, 2)
        if p[:, 0].min() < 6 or p[:, 0].max() > W - 6: continue
        if p[:, 1].min() < 6 or p[:, 1].max() > H - 6: continue
        obj.append(grid.copy())
        img.append((p + rng.normal(0, 0.12, p.shape)).astype(np.float32
                                                             ).reshape(-1, 1, 2))
    print(f"  {len(obj)} synthetic views")
    rms, K, d, per = calibrate(obj, img, (W, H))
    report("recovered", rms, K, d, per, (W, H))
    ef = abs(K[0, 0] - K_true[0, 0]) / K_true[0, 0] * 100
    ec = math.hypot(K[0, 2] - K_true[0, 2], K[1, 2] - K_true[1, 2])
    print(f"\n  truth  fx {K_true[0,0]:.1f}  cx {K_true[0,2]:.1f} "
          f"cy {K_true[1,2]:.1f}  k1 {d_true[0]:+.3f}")
    print(f"  fx error {ef:.2f}%   principal point error {ec:.2f} px   "
          f"k1 error {abs(d[0]-d_true[0]):.4f}")
    ok = ef < 1.0 and ec < 12.0 and abs(d[0] - d_true[0]) < 0.03
    print(f"\n  {'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main() or 0)
