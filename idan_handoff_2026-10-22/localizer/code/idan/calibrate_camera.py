#!/usr/bin/env python3
"""
calibrate_camera.py — measure the camera instead of guessing it.

Every tracker in this project currently runs on a GUESSED intrinsic matrix,
fx = fy = 0.9 * frame_width, which is why they print UNCALIBRATED. If the real
focal length differs from that guess by twenty percent, every pose is wrong by
a systematic factor: distances stretch or shrink and rotations get compressed.
No accuracy number means anything until this is fixed.

    python calibrate_camera.py                 # live, auto-captures views
    python calibrate_camera.py --from images/  # from a folder of stills

Writes camera_calibration.npz with K, dist, width, height. Every tracker picks
it up automatically and the UNCALIBRATED warning disappears.

WHAT YOU NEED
-------------
A chessboard. Print one, or open one full-screen on a second monitor or a
tablet — a screen works fine as long as it is flat and not reflecting a lamp
straight back at the lens.

The default expects the standard 9x6 INNER-corner board (a 10x7 grid of
squares). Count corners where four squares meet, not the squares themselves;
getting this wrong is the single most common reason detection never fires.

HOW TO MOVE THE BOARD
---------------------
The intrinsics are recovered from how the board's apparent shape changes with
viewpoint, so variety is what matters, not neatness:

  * tilt it substantially — 30 to 45 degrees, not just square-on
  * put it in the corners of the frame, not only the middle
  * vary the distance, near and far
  * fill a good part of the frame; a distant small board carries little
  * keep it rigid and flat, and keep the camera still while it is captured

Twenty views spread like that beat a hundred taken square-on from one spot.

READING THE RESULT
------------------
RMS reprojection error is reported in pixels. Below ~0.5 is good, above ~1.0
usually means blurry frames or a board that was not flat. The horizontal field
of view is also printed: compare it against your camera's spec sheet, because
a number far from the specification means something is wrong regardless of
what the RMS says.
"""

from __future__ import annotations

import argparse
import glob
import os
import sys
import time

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "camera_calibration.npz")

FLAGS = (cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE |
         cv2.CALIB_CB_FAST_CHECK)
CRIT = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)


def board_points(cols, rows, square):
    """3D coordinates of the inner corners, board lying in z=0."""
    p = np.zeros((cols * rows, 3), np.float32)
    p[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2)
    return p * float(square)


DETECT_WIDTH = 800          # corner search runs at this width, not full res


def _detect_at(gray, cols, rows, thorough):
    """One detection pass on whatever resolution it is handed."""
    try:
        flags = cv2.CALIB_CB_ACCURACY
        if thorough:
            flags |= cv2.CALIB_CB_EXHAUSTIVE
        ok, corners = cv2.findChessboardCornersSB(gray, (cols, rows), flags=flags)
        if ok:
            return True, corners.astype(np.float32)
    except (AttributeError, cv2.error):
        pass
    if not thorough:
        return False, None
    ok, corners = cv2.findChessboardCorners(gray, (cols, rows), flags=FLAGS)
    if not ok:
        # Retry without FAST_CHECK, which bails early on low-contrast frames.
        ok, corners = cv2.findChessboardCorners(
            gray, (cols, rows),
            flags=cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE)
    return (True, corners.astype(np.float32)) if ok else (False, None)


def find_board(gray, cols, rows, thorough=True, detect_width=DETECT_WIDTH):
    """
    Locate the inner corners: search small, refine full size.

    Corner SEARCH costs about 2.7 seconds on a 1920x1200 frame and scales with
    pixel count, which made both the probe and the capture loop unusable. It
    does not need that resolution -- a 800 px wide copy finds the same board
    an order of magnitude faster. Sub-pixel REFINEMENT is then done on the
    full-resolution image, so calibration accuracy is unaffected: the coarse
    pass only has to say roughly where each corner is.

    findChessboardCornersSB runs first. It is markedly better on a board shown
    on a SCREEN, where the classic detector often fails: limited contrast, no
    white margin, and moire against the pixel grid. The classic detector stays
    as a fallback for printed boards in poor light.
    """
    H, W = gray.shape[:2]
    scale = 1.0
    small = gray
    if detect_width and W > detect_width:
        scale = detect_width / W
        small = cv2.resize(gray, (int(W * scale), int(H * scale)),
                           interpolation=cv2.INTER_AREA)

    ok, corners = _detect_at(small, cols, rows, thorough)
    if not ok:
        return False, None

    if scale != 1.0:
        corners = corners / scale
    # Refine on the full-resolution image -- this is where the accuracy is.
    win = max(5, int(round(6 / max(scale, 1e-6) / 2)) | 1)
    win = min(win, 21)
    corners = cv2.cornerSubPix(gray, corners.astype(np.float32),
                               (win, win), (-1, -1), CRIT)
    return True, corners


def make_board(cols, rows, square_px=110, margin_px=140, path=None):
    """
    Write a chessboard image with a proper white quiet zone.

    cols/rows are INNER corners, so the image gets (cols+1) x (rows+1)
    squares. The white margin matters: the classic detector needs the board
    to be surrounded by background, and a board shown edge-to-edge on a
    screen frequently fails for that reason alone.
    """
    nx, ny = cols + 1, rows + 1
    w = nx * square_px + 2 * margin_px
    h = ny * square_px + 2 * margin_px
    img = np.full((h, w), 255, np.uint8)
    for j in range(ny):
        for i in range(nx):
            if (i + j) % 2 == 0:
                continue
            y0 = margin_px + j * square_px
            x0 = margin_px + i * square_px
            img[y0:y0 + square_px, x0:x0 + square_px] = 0
    if path is None:
        path = os.path.join(HERE, f"chessboard_{cols}x{rows}.png")
    cv2.imwrite(path, img)
    return path, (w, h)


COMMON_BOARDS = [(9, 6), (7, 7), (8, 6), (7, 6), (6, 9), (7, 9),
                 (5, 4), (6, 4), (4, 3), (11, 8), (9, 7), (8, 5)]


def probe_sizes(gray, sizes=None, thorough=False):
    """
    Which board size is actually in view? Removes the guesswork.

    Deliberately not thorough: this only has to identify the size, and a
    cheap pass over twelve candidates beats an exhaustive pass over one.
    """
    hits = []
    for (c, r) in (sizes or COMMON_BOARDS):
        ok, _ = find_board(gray, c, r, thorough=thorough)
        if ok:
            hits.append((c, r))
    return hits


def coverage_score(corners, w, h):
    """Where in the frame this view sits, as a coarse 3x3 cell index set."""
    pts = corners.reshape(-1, 2)
    cx, cy = pts[:, 0].mean(), pts[:, 1].mean()
    return (int(3 * cx / w), int(3 * cy / h))


def view_descriptor(corners, cols, rows, w, h):
    """
    A compact description of how the board is presented to the camera.

    Position in the frame is only part of what makes a view useful. What
    actually constrains the intrinsics is variety in POSE: tilt, distance and
    rotation. A board tilted differently at the same spot is a genuinely new
    view, so the descriptor covers all of it — centre, apparent size, in-plane
    rotation, and the two foreshortening ratios that reveal out-of-plane tilt.
    """
    p = corners.reshape(-1, 2)
    tl, tr = p[0], p[cols - 1]
    bl, br = p[(rows - 1) * cols], p[rows * cols - 1]
    cx, cy = p[:, 0].mean(), p[:, 1].mean()

    top = np.linalg.norm(tr - tl)
    bot = np.linalg.norm(br - bl)
    left = np.linalg.norm(bl - tl)
    right = np.linalg.norm(br - tr)
    scale = np.sqrt(max(top * left, 1e-6)) / w
    ang = np.arctan2(*(tr - tl)[::-1])

    # >1 means one edge is nearer the camera than the other: that IS the tilt.
    fore_h = max(top, bot) / max(min(top, bot), 1e-6)
    fore_v = max(left, right) / max(min(left, right), 1e-6)

    return np.array([cx / w, cy / h, scale,
                     np.cos(ang) * 0.5, np.sin(ang) * 0.5,
                     np.log(fore_h), np.log(fore_v)])


def view_novelty(desc, accepted):
    """
    Distance to the most similar view already accepted.

    The foreshortening terms carry the heaviest weight because out-of-plane
    tilt is what actually pins down the focal length; two views differing
    only in where they sit in the frame add far less. Weights and threshold
    were chosen by sweeping them against synthetic views: accepting more
    views consistently improved the recovered focal length.
    """
    if not accepted:
        return np.inf
    W = np.array([1.2, 1.2, 1.5, 0.6, 0.6, 3.0, 3.0])
    return float(min(np.linalg.norm((desc - a) * W) for a in accepted))


def calibrate(objpoints, imgpoints, size, verbose=True, simple_distortion=None,
              n_regions=None):
    """
    Solve for the intrinsics.

    `simple_distortion` fixes k3 (and the tangential terms) at zero. That is
    the right choice when the board never reached the edges of the frame:
    the distortion model is only constrained where you actually put data, and
    with everything clustered centrally the three radial terms start fitting
    noise instead of the lens. The tell is coefficients that are large and
    alternate in sign — a real webcam has modest, well-behaved distortion.

    Left as None it decides for itself from how much of the frame was covered.
    """
    if simple_distortion is None:
        simple_distortion = (n_regions is not None and n_regions < 5)

    flags = 0
    if simple_distortion:
        flags |= cv2.CALIB_FIX_K3 | cv2.CALIB_ZERO_TANGENT_DIST

    rms, K, dist, rvecs, tvecs = cv2.calibrateCamera(
        objpoints, imgpoints, size, None, None, flags=flags)

    W, H = size
    fovx = 2 * np.degrees(np.arctan(W / (2 * K[0, 0])))
    fovy = 2 * np.degrees(np.arctan(H / (2 * K[1, 1])))

    # Per-view error, so a single bad frame can be spotted rather than
    # silently inflating the average.
    per_view = []
    for i in range(len(objpoints)):
        proj, _ = cv2.projectPoints(objpoints[i], rvecs[i], tvecs[i], K, dist)
        # Reshape both sides explicitly: the two detectors return corners in
        # different layouts ((N,1,2) vs (N,2)), and cv2.norm refuses to
        # compare a 1-channel array against a 2-channel one.
        a = np.asarray(imgpoints[i], dtype=np.float64).reshape(-1, 2)
        b = np.asarray(proj, dtype=np.float64).reshape(-1, 2)
        per_view.append(float(np.sqrt(np.mean(np.sum((a - b) ** 2, axis=1)))))
    per_view = np.array(per_view)

    if verbose:
        print()
        print("=" * 68)
        print("  CALIBRATION RESULT")
        print("=" * 68)
        print(f"  views used        : {len(objpoints)}")
        print(f"  RMS reproj error  : {rms:.4f} px"
              + ("   good" if rms < 0.5 else
                 "   acceptable" if rms < 1.0 else "   POOR — see below"))
        print(f"  worst single view : {per_view.max():.4f} px")
        print()
        print(f"  fx, fy            : {K[0,0]:.1f}, {K[1,1]:.1f}")
        print(f"  cx, cy            : {K[0,2]:.1f}, {K[1,2]:.1f}")
        print(f"  image size        : {W} x {H}")
        print(f"  field of view     : {fovx:.1f} deg horizontal, "
              f"{fovy:.1f} deg vertical")
        print(f"  distortion        : {np.round(dist.ravel(), 4)}")
        if simple_distortion:
            print("                      (k3 and tangential fixed at zero — the")
            print("                       board did not reach enough of the frame")
            print("                       to constrain the full model)")
        else:
            d = dist.ravel()
            if len(d) >= 5 and (abs(d[1]) > 0.6 or abs(d[4]) > 1.0):
                print("  [WARN] these coefficients are large and alternate in")
                print("         sign, which usually means the distortion model")
                print("         is fitting noise rather than the lens. Recapture")
                print("         with the board in the frame CORNERS, or re-run")
                print("         with --simple-distortion.")
        print()
        guess = 0.9 * W
        off = 100.0 * (K[0, 0] - guess) / guess
        print(f"  the guess in use so far was fx = {guess:.0f}")
        print(f"  the real value is {off:+.1f}% away from it")
        if abs(off) > 10:
            print("  -> that is large enough to have been distorting every pose")
        if rms >= 1.0:
            print()
            print("  A high RMS usually means motion blur, a board that was not")
            print("  flat, or views that were all square-on. Recapture with more")
            print("  tilt and hold still for each view.")
        print("=" * 68)

    return K, dist, rms, per_view


def save(K, dist, W, H, rms, path=OUT):
    np.savez(path, K=K, dist=dist, width=W, height=H, rms=rms)
    return path


# ══════════════════════════════════════════════════════════════════════
# Live capture
# ══════════════════════════════════════════════════════════════════════

def live(cols, rows, square, want, camera, min_gap=1.0,
         simple_distortion=None, out=OUT):
    from main_tracker import open_camera, _frame_is_live

    cap, idx = open_camera(camera)
    if cap is None:
        print("[ERROR] no working camera found.")
        return 1
    ok, frame = cap.read()
    if not ok:
        cap.release()
        return 1
    live_ok, std, _m = _frame_is_live(cap)
    if not live_ok:
        print(f"[ERROR] camera image is blank (contrast {std:.1f}).")
        cap.release()
        return 1

    H, W = frame.shape[:2]
    print(f"[INIT] camera {idx}, {W}x{H}")
    print(f"[INIT] looking for a {cols}x{rows} inner-corner chessboard")
    print()
    print("  Tilt the board, move it into the corners, vary the distance.")
    print("  Views are captured automatically when the board is found and")
    print("  the pose has changed enough.")
    print("  SPACE force-capture | c calibrate now | u undo | q quit")
    print()

    objp = board_points(cols, rows, square)
    objpoints, imgpoints, cells = [], [], set()
    descs = []
    last = 0.0
    novelty_min = 0.10          # relaxed automatically if progress stalls
    stall_since = time.time()
    WIN = "calibration"
    cv2.namedWindow(WIN, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WIN, min(1400, W), int(min(1400, W) * H / W))

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        view = frame.copy()
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        found, corners = find_board(gray, cols, rows)

        if found:
            cv2.drawChessboardCorners(view, (cols, rows), corners, True)

        key = cv2.waitKey(1) & 0xFF

        # If nothing has been accepted for a while, the threshold is the thing
        # standing in the way, not the user. Ease it rather than stall at 5/20.
        if time.time() - stall_since > 6.0 and novelty_min > 0.04:
            novelty_min *= 0.75
            stall_since = time.time()
            print(f"  (no new views for a while — relaxing the variety "
                  f"threshold to {novelty_min:.2f})")

        nov = 0.0
        if found:
            desc = view_descriptor(corners, cols, rows, W, H)
            nov = view_novelty(desc, descs)

        take = found and (key == ord(" ") or
                          (time.time() - last > min_gap and nov > novelty_min))
        if take:
            objpoints.append(objp.copy())
            imgpoints.append(corners)
            descs.append(view_descriptor(corners, cols, rows, W, H))
            cells.add(coverage_score(corners, W, H))
            last = time.time()
            stall_since = time.time()
            print(f"  captured {len(objpoints)}/{want}   "
                  f"novelty {nov:.2f}   frame regions {len(cells)}/9")
            view[:] = np.minimum(view.astype(int) + 60, 255).astype(np.uint8)

        colour = (0, 220, 0) if found else (0, 0, 220)
        cv2.putText(view, f"{len(objpoints)}/{want} views", (16, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, colour, 2)
        cv2.putText(view, "board found" if found else "no board",
                    (16, 76), cv2.FONT_HERSHEY_SIMPLEX, 0.7, colour, 2)

        # Say WHY a found board is not being taken, and what would fix it.
        if found and not take:
            bar = int(220 * min(nov / max(novelty_min, 1e-6), 1.0))
            cv2.rectangle(view, (16, 92), (16 + 220, 108), (70, 70, 70), 1)
            cv2.rectangle(view, (17, 93), (17 + bar, 107), (0, 180, 220), -1)
            cv2.putText(view, "too similar to a view you already have -- "
                              "tilt it, or move nearer/further",
                        (16, 130), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                        (0, 180, 220), 2)
        cv2.putText(view, f"frame regions {len(cells)}/9   "
                          f"SPACE force capture | c calibrate | u undo | q quit",
                    (16, H - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                    (220, 220, 220), 1)
        cv2.imshow(WIN, view)

        if key == ord("q"):
            cap.release(); cv2.destroyAllWindows(); return 1
        if key == ord("u") and objpoints:
            objpoints.pop(); imgpoints.pop()
            print(f"  undone, {len(objpoints)} left")
        if key == ord("c") or len(objpoints) >= want:
            break

    cap.release()
    cv2.destroyAllWindows()

    if len(objpoints) < 6:
        print(f"[ERROR] only {len(objpoints)} views — need at least 6.")
        return 1
    if len(cells) < 4:
        print(f"[WARN] the board only appeared in {len(cells)} of 9 frame")
        print("       regions. Intrinsics from views clustered in one place")
        print("       are poorly constrained, especially the principal point.")

    K, dist, rms, _pv = calibrate(objpoints, imgpoints, (W, H),
                                  simple_distortion=simple_distortion,
                                  n_regions=len(cells))
    p = save(K, dist, W, H, rms, out)
    print(f"\n  wrote {p}")
    print("  every tracker will pick this up automatically from now on.")
    return 0


# ══════════════════════════════════════════════════════════════════════
# From a folder of stills
# ══════════════════════════════════════════════════════════════════════

def from_images(folder, cols, rows, square, simple_distortion=None,
                out=OUT):
    files = sorted(sum([glob.glob(os.path.join(folder, e))
                        for e in ("*.jpg", "*.jpeg", "*.png", "*.bmp")], []))
    if not files:
        print(f"[ERROR] no images in {folder}")
        return 1
    print(f"  {len(files)} images")
    objp = board_points(cols, rows, square)
    objpoints, imgpoints, size = [], [], None
    for f in files:
        img = cv2.imread(f)
        if img is None:
            continue
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        size = (gray.shape[1], gray.shape[0])
        found, corners = find_board(gray, cols, rows)
        print(f"    {os.path.basename(f):<28} {'ok' if found else 'no board'}")
        if found:
            objpoints.append(objp.copy())
            imgpoints.append(corners)
    if len(objpoints) < 6:
        print(f"[ERROR] board found in only {len(objpoints)} images.")
        print("        Check that --cols/--rows match the INNER corner count.")
        return 1
    K, dist, rms, _pv = calibrate(objpoints, imgpoints, size,
                                  simple_distortion=simple_distortion)
    p = save(K, dist, size[0], size[1], rms, out)
    print(f"\n  wrote {p}")
    return 0


# ══════════════════════════════════════════════════════════════════════

def selftest():
    """Recover a known intrinsic matrix from synthetic board views."""
    print("=" * 68)
    print("  SELF TEST — recover a known K from synthetic views")
    print("=" * 68)
    cols, rows, square = 9, 6, 0.025
    W, H = 1920, 1200
    K_true = np.array([[1500.0, 0, 955.0], [0, 1495.0, 610.0], [0, 0, 1.0]])
    dist_true = np.array([[0.08, -0.12, 0.001, -0.0005, 0.03]])
    objp = board_points(cols, rows, square)

    rng = np.random.default_rng(0)
    objpoints, imgpoints = [], []
    for i in range(18):
        rvec = rng.normal(0, 0.35, 3).reshape(3, 1)
        tvec = np.array([[rng.uniform(-0.09, 0.09)],
                         [rng.uniform(-0.06, 0.06)],
                         [rng.uniform(0.35, 0.75)]])
        proj, _ = cv2.projectPoints(objp, rvec, tvec, K_true, dist_true)
        if proj[:, 0, 0].min() < 0 or proj[:, 0, 0].max() > W:
            continue
        if proj[:, 0, 1].min() < 0 or proj[:, 0, 1].max() > H:
            continue
        proj += rng.normal(0, 0.05, proj.shape)     # sub-pixel detector noise
        objpoints.append(objp.copy())
        imgpoints.append(proj.astype(np.float32))

    print(f"  usable synthetic views: {len(objpoints)}")
    if len(objpoints) < 6:
        print("  FAIL — could not synthesise enough views")
        return False
    K, dist, rms, _pv = calibrate(objpoints, imgpoints, (W, H), verbose=False)
    ef = abs(K[0, 0] - K_true[0, 0]) / K_true[0, 0] * 100
    ec = np.hypot(K[0, 2] - K_true[0, 2], K[1, 2] - K_true[1, 2])
    print(f"  fx true {K_true[0,0]:.1f}  recovered {K[0,0]:.1f}   error {ef:.3f}%")
    print(f"  cx,cy true ({K_true[0,2]:.0f},{K_true[1,2]:.0f})  "
          f"recovered ({K[0,2]:.1f},{K[1,2]:.1f})   error {ec:.2f} px")
    print(f"  RMS {rms:.4f} px")
    ok = ef < 1.0 and ec < 10.0
    print("=" * 68)
    print(f"  {'PASS' if ok else 'FAIL'}")
    print("=" * 68)
    return ok


def main():
    from main_tracker import camera_source
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cols", type=int, default=9,
                    help="INNER corners across (default 9)")
    ap.add_argument("--rows", type=int, default=6,
                    help="INNER corners down (default 6)")
    ap.add_argument("--square", type=float, default=0.025,
                    help="square size in metres; affects nothing in K, only "
                         "the reported board distances")
    ap.add_argument("--views", type=int, default=20)
    ap.add_argument("--camera", type=camera_source, default=None,
                    help="camera device index, or a stream URL for a phone. Calibrate through the SAME source and resolution you will track with.")
    ap.add_argument("--from", dest="folder", default=None,
                    help="calibrate from a folder of stills instead")
    ap.add_argument("--list-cameras", action="store_true")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--make-board", action="store_true",
                    help="write a chessboard PNG with a proper white margin, "
                         "then open it full screen")
    ap.add_argument("--simple-distortion", action="store_true",
                    help="fix k3 and the tangential terms at zero; more stable "
                         "when the board stayed near the centre of the frame")
    ap.add_argument("--out", default=OUT,
                    help="where to write the calibration. Use a separate "
                         "file per CAMERA: a drone and a phone have "
                         "different intrinsics, and overwriting one with "
                         "the other silently invalidates every result "
                         "measured with it.")
    ap.add_argument("--probe", action="store_true",
                    help="report which board size the camera can actually see")
    args = ap.parse_args()

    if args.selftest:
        return 0 if selftest() else 1

    if args.make_board:
        p, (w, h) = make_board(args.cols, args.rows)
        print(f"  wrote {p}  ({w}x{h} px)")
        print(f"  {args.cols}x{args.rows} inner corners, "
              f"{args.cols+1}x{args.rows+1} squares, white margin included")
        print()
        print("  Open it full screen (press F11 in an image viewer or browser)")
        print("  and make sure the whole board plus its white border is visible")
        print("  to the camera. Then run:")
        print(f"      python3 calibrate_camera.py --cols {args.cols} "
              f"--rows {args.rows}")
        return 0

    if args.probe:
        from main_tracker import open_camera
        cap, idx = open_camera(args.camera)
        if cap is None:
            print("[ERROR] no working camera.")
            return 1
        print("  Hold the board in view. Probing common sizes ...")
        print("  (press q to stop)")
        WIN = "probe"
        cv2.namedWindow(WIN, cv2.WINDOW_NORMAL)
        seen = {}
        rr = 0
        PER_FRAME = 3          # keeps the preview responsive
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            batch = [COMMON_BOARDS[(rr + i) % len(COMMON_BOARDS)]
                     for i in range(PER_FRAME)]
            rr = (rr + PER_FRAME) % len(COMMON_BOARDS)
            hits = probe_sizes(gray, sizes=batch)
            for hcr in hits:
                seen[hcr] = seen.get(hcr, 0) + 1
            txt = ("DETECTED " + ", ".join(f"{c}x{r}" for c, r in hits)) \
                if hits else ("checking " + ", ".join(f"{c}x{r}" for c, r in batch))
            cv2.putText(frame, txt, (16, 44), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                        (0, 220, 0) if hits else (0, 0, 220), 2)
            cv2.putText(frame, f"contrast {gray.std():.0f}   q to stop",
                        (16, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (220, 220, 220), 1)
            if hits:
                ok2, cor = find_board(gray, *hits[0])
                if ok2:
                    cv2.drawChessboardCorners(frame, hits[0], cor, True)
            cv2.imshow(WIN, frame)
            if (cv2.waitKey(1) & 0xFF) == ord("q"):
                break
        cap.release()
        cv2.destroyAllWindows()
        print()
        if seen:
            best = max(seen.items(), key=lambda kv: kv[1])
            for (c, r), n in sorted(seen.items(), key=lambda kv: -kv[1]):
                print(f"    {c}x{r} inner corners — seen in {n} frames")
            print()
            print(f"  Use:  python3 calibrate_camera.py --cols {best[0][0]} "
                  f"--rows {best[0][1]}")
        else:
            print("  Nothing detected at any common size. Most likely causes:")
            print("    - the board has no white margin around it")
            print("    - glare from the screen, or the screen is too bright")
            print("    - the board is cut off at the edge of the frame")
            print("  Generate a known-good board with:")
            print("      python3 calibrate_camera.py --make-board")
        return 0
    if args.list_cameras:
        from main_tracker import list_cameras
        list_cameras()
        return 0
    simple = True if args.simple_distortion else None
    if args.folder:
        return from_images(args.folder, args.cols, args.rows, args.square,
                           simple_distortion=simple, out=args.out)
    return live(args.cols, args.rows, args.square, args.views, args.camera,
                simple_distortion=simple, out=args.out)


if __name__ == "__main__":
    sys.exit(main())
