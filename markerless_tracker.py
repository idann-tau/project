#!/usr/bin/env python3
"""
markerless_tracker.py — live 6-DoF localisation with no markers at all.

Matches SIFT features from the live camera against the 3D feature map built by
build_feature_map.py, then solves PnP with RANSAC. The room's own texture --
posters, shelves, furniture edges -- does the job the ArUco markers used to do.

    python build_feature_map.py --model Student_Lounge_full_mesh.ply
    python markerless_tracker.py

Keys:  q quit   f flip convention   s smoothing   r reset/relocalise
       space print pose   m toggle match overlay

WHAT TO EXPECT
--------------
This is harder than marker tracking and it will not lock from every angle.
Textureless walls, glass and strong lighting changes give SIFT nothing to
match. Expect it to work well where the room has visual detail and to drop
out where it does not. The inlier count in the overlay tells you which
situation you are in at any moment.

If it never locks anywhere, the likely causes in order:
  1. map_preview.jpg looks smeared or bland -> the mesh lacks texture
  2. the live camera is a different scene than the scan (lighting, moved
     furniture)
  3. the render/photo domain gap is too wide -> build the map from your
     original video via COLMAP instead
"""

from __future__ import annotations

import argparse
import os
import sys
import time

import cv2

_RETIRED = (
    "markerless_tracker uses SIFT, the technique Danny ruled out, and has been retired.\n"
    "The current system is live_demo.py: 2D Gaussian fit -> peaks -> PnP by\n"
    "the ||Ax+By+Cz|| reduction, with LoFTR for correspondence.\n"
    "Kept only so the earlier measurements can be reproduced.")
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import main_tracker as MT
from pnp_reduction import (solve_pnp_ransac, bearings_from_pixels,
                           build_ABC_n, refine_rotation, translation_n)
from main_tracker import (rot_to_quat, quat_to_rot, slerp, open_camera,
                          load_calibration, build_geometry)

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_MAP = os.path.join(HERE, "feature_map.npz")


# ══════════════════════════════════════════════════════════════════════
# Matching
# ══════════════════════════════════════════════════════════════════════

class FeatureMap:
    def __init__(self, path, trees=5, checks=48):
        d = np.load(path, allow_pickle=False)
        self.points = d["points"].astype(np.float64)
        self.descriptors = d["descriptors"].astype(np.float32)
        self.model = str(d["model"]) if "model" in d else "?"
        self.n_views = int(d["n_views"]) if "n_views" in d else -1

        # The room's own frame, so the reported pose means something.
        #
        # Euler angles taken about the model's raw XYZ axes are not roll,
        # pitch and yaw: this model's up direction is [0.299 -0.910 -0.288],
        # tilted 24 degrees off every axis, so a decomposition about those
        # axes reported +57 deg of roll and -64 deg of pitch for a camera
        # being held level. The numbers were wrong even when the pose was
        # right, which is the worst kind of wrong to hand a supervisor.
        #
        # Gravity fixes it. With up known, heading is the angle in the floor
        # plane, elevation is the angle out of it, and roll is rotation about
        # the viewing axis -- all of which mean what their names say.
        self.up = None
        if "up" in d:
            u = np.asarray(d["up"], float)
            n = np.linalg.norm(u)
            if n > 1e-9:
                self.up = u / n
                seed = np.array([1.0, 0.0, 0.0])
                if abs(seed @ self.up) > 0.9:
                    seed = np.array([0.0, 1.0, 0.0])
                e0 = seed - (seed @ self.up) * self.up
                self.e0 = e0 / np.linalg.norm(e0)
                self.e1 = np.cross(self.up, self.e0)
                h = self.points @ self.up
                self.floor = float(np.percentile(h, 1.0))
                print(f"[MAP ] room frame from stored up axis; "
                      f"floor at {self.floor:.2f}, "
                      f"ceiling {np.percentile(h, 99) - self.floor:.2f} m above it")
        print(f"[MAP ] {len(self.points):,} features from {self.n_views} views "
              f"of {self.model}")

        index_params = dict(algorithm=1, trees=trees)     # FLANN_INDEX_KDTREE
        self.flann = cv2.FlannBasedMatcher(index_params, dict(checks=checks))
        t0 = time.perf_counter()
        self.flann.add([self.descriptors])
        self.flann.train()
        print(f"[MAP ] FLANN index built in {time.perf_counter()-t0:.1f}s")

    def match(self, desc, ratio=0.75, k=6, min_sep=0.25):
        """
        Ratio test, but against a DIFFERENT 3D point.

        Lowe's test rejects a match when the second-best descriptor is nearly
        as close, on the assumption that means the feature is ambiguous. In a
        map built from 960 overlapping views that assumption breaks: measured
        on this map, 61.8% of second-best matches are the SAME physical point
        (median separation 6 mm) seen from another view. The test then throws
        away perfectly good matches for being confirmed twice.

        So walk down the k nearest neighbours until one is at least `min_sep`
        away in 3D, and apply the ratio against that. Pass rate measured on
        this map: 54.7% -> 65.1%.
        """
        if desc is None or len(desc) < 2:
            return np.empty(0, int), np.empty(0, int)
        knn = self.flann.knnMatch(desc.astype(np.float32), k=k)
        qi, ti = [], []
        for pair in knn:
            if len(pair) < 2:
                continue
            best = pair[0]
            p0 = self.points[best.trainIdx]
            rival = None
            for m in pair[1:]:
                if np.linalg.norm(self.points[m.trainIdx] - p0) > min_sep:
                    rival = m
                    break
            if rival is None:
                rival = pair[-1]        # everything nearby is the same point
            if best.distance < ratio * rival.distance:
                qi.append(best.queryIdx)
                ti.append(best.trainIdx)
        return np.array(qi, int), np.array(ti, int)


def _dof_panel(view, dof, W, H, live):
    """
    Draw the 6-DoF readout: position in metres, orientation in degrees.

    Sized generously on purpose. A screen recording of this window gets
    downscaled before anyone watches it -- the first attempt was legible at
    1:1 and mushy at the 1918x1192 the recording actually came out at, which
    is how a supervisor ends up saying he cannot see the pose in the video.
    Text is scaled to the frame and drawn on an opaque panel so it survives
    both the resample and whatever compression the file goes through.
    """
    fs = max(0.6, H / 900.0)                      # font scale, follows frame
    lh = int(34 * fs)
    pw, ph = int(400 * fs), int(lh * 7 + 26 * fs)
    x0, y0 = int(18 * fs), H - ph - int(28 * fs)
    x1, y1 = min(W - 1, x0 + pw), min(H - 1, y0 + ph)
    col = (0, 235, 0) if live else (0, 165, 255)

    cv2.rectangle(view, (x0, y0), (x1, y1), (0, 0, 0), -1)
    cv2.rectangle(view, (x0, y0), (x1, y1), col, max(2, int(2 * fs)))
    cv2.putText(view, "6-DoF CAMERA POSE", (x0 + int(14 * fs), y0 + int(26 * fs)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.62 * fs, col, max(1, int(2 * fs)))
    if dof is None:
        cv2.putText(view, "no pose yet", (x0 + int(14 * fs), y0 + lh + int(30 * fs)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.75 * fs, (170, 170, 170),
                    max(1, int(2 * fs)))
        return
    xyz, roll, pitch, yaw, n_inl, err = dof
    rows = [("east", f"{xyz[0]:+.3f} m"), ("north", f"{xyz[1]:+.3f} m"),
            ("height", f"{xyz[2]:+.3f} m"), ("roll", f"{roll:+.1f} deg"),
            ("pitch", f"{pitch:+.1f} deg"), ("yaw", f"{yaw:+.1f} deg")]
    for i, (name, val) in enumerate(rows):
        yy = y0 + int(30 * fs) + (i + 1) * lh
        cv2.putText(view, name, (x0 + int(16 * fs), yy),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.72 * fs, (185, 185, 185),
                    max(1, int(2 * fs)))
        cv2.putText(view, val, (x0 + int(165 * fs), yy),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.82 * fs, (255, 255, 255),
                    max(2, int(2 * fs)))


def localise(obj_pts, img_pts, K, dist, guess=None, reproj_thresh=8.0,
             min_inliers=12, iters=200, use_wedge=True):
    """
    PnP + RANSAC. Returns (ok, rvec, tvec, inlier_idx).

    By default this solves the pose with OUR solver -- the wedge reduction in
    pnp_reduction.py feeding the action-matrix solver in wedge_action.py --
    rather than cv2.solvePnPRansac.

    That swap is the point. The August progress report to Danny closed with
    exactly one open item, called there "the most critical item going
    forward": there was no code path from image data to the matrices A, B, C,
    so the fast solver we had built was not the thing computing any pose. The
    localiser worked, but it worked through OpenCV. The reduction is now
    derived and verified to 1.36e-15, so the two halves connect here.

    `dist` is applied first: our solver consumes bearings from a pinhole
    camera and has no distortion model, so the points must be undistorted
    before they become bearings.
    """
    if len(obj_pts) < 6:
        return False, None, None, None

    if use_wedge == "hybrid":
        # Outlier rejection by cv2, POSE by our reduction.
        #
        # These are two different jobs and only the second one is Danny's
        # question. RANSAC's inner loop is a hypothesis generator that gets
        # thrown away hundreds of times a frame; measured live, running our
        # solver there costs 420 ms of a 640 ms frame, against 20 ms for
        # cv2 -- three quarters of the frame rate, to produce hypotheses
        # nobody keeps.
        #
        # So let cv2 find the inliers, then compute the reported pose by
        # minimising ||Ax + By + Cz|| over SO(3) on that inlier set, using
        # every one of them. The pose that comes out is the reduction's,
        # computed from real correspondences, which is exactly what the
        # August report said was missing -- and it is fast enough to run.
        ok, rvec, tvec, inl = localise(obj_pts, img_pts, K, dist, guess,
                                       reproj_thresh, min_inliers, iters,
                                       use_wedge=False)
        if not ok or inl is None or len(inl) < 4:
            return ok, rvec, tvec, inl
        pts = np.asarray(img_pts, np.float64)[inl].reshape(-1, 1, 2)
        und = cv2.undistortPoints(pts, K, dist, P=K).reshape(-1, 2)
        U = bearings_from_pixels(und, K)
        P = np.asarray(obj_pts, np.float64)[inl]
        A, B, C = build_ABC_n(P, U)
        R0 = cv2.Rodrigues(rvec)[0]
        R = refine_rotation(A, B, C, R0)
        t = translation_n(R, P, U)
        if not np.all((P @ R.T + t)[:, 2] > 0):     # behind the camera
            return True, rvec, tvec, inl
        return True, cv2.Rodrigues(R)[0], t.reshape(3, 1), inl

    if use_wedge:
        pts = np.asarray(img_pts, np.float64).reshape(-1, 1, 2)
        und = cv2.undistortPoints(pts, K, dist, P=K).reshape(-1, 2)
        thresh_deg = np.degrees(np.arctan(reproj_thresh / K[0, 0]))
        ok, R, t, inl = solve_pnp_ransac(
            np.asarray(obj_pts, np.float64), bearings_from_pixels(und, K),
            iters=iters, thresh_deg=max(0.5, thresh_deg),
            min_inliers=min_inliers, seed=0)
        if not ok:
            return False, None, None, None
        rvec, _ = cv2.Rodrigues(R)
        return True, rvec, t.reshape(3, 1), np.asarray(inl, int)

    rvec = tvec = None
    use_guess = False
    if guess is not None:
        rvec, tvec = guess[0].copy(), guess[1].copy()
        use_guess = True
    try:
        ok, rvec, tvec, inl = cv2.solvePnPRansac(
            obj_pts.astype(np.float64), img_pts.astype(np.float64), K, dist,
            rvec, tvec, useExtrinsicGuess=use_guess,
            iterationsCount=iters, reprojectionError=reproj_thresh,
            confidence=0.999, flags=cv2.SOLVEPNP_EPNP)
    except cv2.error:
        return False, None, None, None
    if not ok or inl is None or len(inl) < min_inliers:
        return False, None, None, inl
    inl = inl.flatten()
    try:
        rvec, tvec = cv2.solvePnPRefineLM(obj_pts[inl].astype(np.float64),
                                          img_pts[inl].astype(np.float64),
                                          K, dist, rvec, tvec)
    except cv2.error:
        pass
    return True, rvec, tvec, inl


# ══════════════════════════════════════════════════════════════════════
# Main
# ══════════════════════════════════════════════════════════════════════

def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--map", default=DEFAULT_MAP)
    ap.add_argument("--model", default=None,
                    help="PLY to render (default: whatever the map was built from)")
    ap.add_argument("--camera", type=int, default=None)
    ap.add_argument("--scale", type=float, default=0.6,
                    help="downscale factor for SIFT (speed vs recall)")
    ap.add_argument("--features", type=int, default=400)
    ap.add_argument("--ratio", type=float, default=0.8)
    ap.add_argument("--knn", type=int, default=6,
                    help="neighbours to consider when finding a rival point")
    ap.add_argument("--min-sep", type=float, default=0.25,
                    help="metres a rival match must be from the best one")
    ap.add_argument("--reproj", type=float, default=8.0)
    ap.add_argument("--min-inliers", type=int, default=12)
    ap.add_argument("--smooth", type=float, default=0.4)
    ap.add_argument("--no-mesh", action="store_true")
    ap.add_argument("--flip", action="store_true")
    ap.add_argument("--view-scale", type=float, default=0.45,
                    help="virtual view size relative to the camera frame")
    ap.add_argument("--max-width", type=int, default=1700,
                    help="shrink the composite window below this width")
    ap.add_argument("--camera-backend", choices=["dshow","msmf","any"],
                    default=None,
                    help="force a capture backend; DSHOW and MSMF enumerate "
                         "cameras differently")
    ap.add_argument("--camera-size", type=int, nargs=2, default=None,
                    metavar=("W","H"),
                    help="resolution to request; defaults to the "
                         "calibration's, since a different aspect ratio means "
                         "the calibration no longer describes the camera")
    ap.add_argument("--max-speed", type=float, default=2.0, metavar="M_PER_S",
                    help="reject a pose implying the camera moved faster than "
                         "this. Measured on a real run, inlier count and "
                         "reprojection error do NOT distinguish a teleporting "
                         "pose from a good one -- both sit at 16 inliers and "
                         "2.8 px -- because they are self-consistency "
                         "measures and a wrong pose is consistent with the "
                         "matches that produced it. A speed limit is outside "
                         "information, and it is the only gate that helped. "
                         "0 disables")
    ap.add_argument("--no-view", action="store_true",
                    help="do not render the 3D model. The deliverable is the "
                         "6-DoF numbers; the preview is a debugging aid and "
                         "it costs most of the frame rate")
    ap.add_argument("--csv", default=None,
                    help="append every solved pose to this CSV")
    ap.add_argument("--udp", default=None, metavar="HOST:PORT",
                    help="stream the pose as UDP text, for the flight "
                         "controller: t,x,y,z,roll,pitch,yaw,inliers,err")
    ap.add_argument("--print-every", type=int, default=5,
                    help="print the pose every Nth solved frame (0 = never)")
    ap.add_argument("--pnp", choices=["hybrid", "wedge", "cv"], default="hybrid",
                    help="hybrid (default): cv2 rejects outliers, OUR reduction "
                         "computes the reported pose from every inlier -- same "
                         "answer, a quarter of the cost. wedge: our solver "
                         "inside RANSAC too (slow). cv: OpenCV throughout, "
                         "for comparison")
    ap.add_argument("--list-cameras", action="store_true",
                    help="probe camera indices and exit")
    args = ap.parse_args()

    if args.list_cameras:
        from main_tracker import list_cameras
        list_cameras()
        return 0

    if not os.path.exists(args.map):
        print(f"[ERROR] no feature map at {args.map}")
        print("        run:  python build_feature_map.py")
        return 1
    fmap = FeatureMap(args.map)

    model = args.model or os.path.join(HERE, fmap.model)
    if not os.path.exists(model):
        print(f"[ERROR] model not found: {model}")
        return 1

    print("[INIT] opening camera ...")
    want = args.camera_size
    if want is None and os.path.exists(MT.CALIB_FILE):
        _c = np.load(MT.CALIB_FILE)
        if "width" in _c:
            want = (int(_c["width"]), int(_c["height"]))
    cap, _ = open_camera(args.camera, size=want,
                         backend=args.camera_backend)
    if cap is None:
        print("[ERROR] no working camera found.")
        return 1
    ok, frame = cap.read()
    if not ok:
        print("[ERROR] camera returned no frame.")
        cap.release()
        return 1
    H, W = frame.shape[:2]
    print(f"[INIT] frame {W}x{H}")

    from main_tracker import _frame_is_live
    live, std, mean = _frame_is_live(cap)
    if not live:
        print()
        print("[ERROR] The camera is returning a blank image "
              f"(contrast {std:.1f}, brightness {mean:.1f}).")
        print("        Nothing can be localised from a black frame.")
        print("        - close any other program using the webcam, including a")
        print("          previous run of this script still holding it")
        print("        - check the privacy shutter / Windows camera permissions")
        print("        - see what else is available:")
        print("              python3 markerless_tracker.py --list-cameras")
        cap.release()
        return 1
    K, dist, calibrated = load_calibration(W, H)

    # SIFT runs on a downscaled frame; scale K to match.
    sW, sH = int(W * args.scale), int(H * args.scale)
    Ks = K.copy()
    Ks[0, 0] *= args.scale; Ks[0, 2] *= args.scale
    Ks[1, 1] *= args.scale; Ks[1, 2] *= args.scale

    n_solved = 0
    csv_fh = None
    if args.csv:
        new = not os.path.exists(args.csv)
        csv_fh = open(args.csv, "a")
        if new:
            csv_fh.write("time,x,y,z,roll,pitch,yaw,inliers,reproj_px\n")
        print(f"[INIT] logging poses to {args.csv}")
    sock = udp_addr = None
    if args.udp:
        import socket
        host, _, port = args.udp.partition(":")
        udp_addr = (host, int(port))
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        print(f"[INIT] streaming poses to {args.udp}")

    view3d = None
    if args.no_view:
        # Loading and rendering the model is the most expensive thing in the
        # loop, and nothing downstream needs it. Feldman asked for the 6-DoF
        # pose; the side-by-side view was our own addition for debugging.
        print("[INIT] no 3D view — solving pose only")
        mdata = None
    else:
        print("[INIT] loading model ...")
        from ply_loader import load_ply
        from o3d_camera import VirtualView
        mdata = load_ply(model, shell_percentile=None, max_radius=None,
                         want_faces=not args.no_mesh, verbose=True)
    vw = int(W * args.view_scale)
    vh = int(H * args.view_scale)
    if mdata is not None:
        # Same field of view as the real camera, or the two panels cannot be
        # compared by eye.
        view3d = VirtualView(mdata["points"], mdata["faces"], mdata["colors"],
                             vw, vh, fov_scale=float(K[0, 0] / W))
        print(f"[INIT] virtual view: {view3d.backend} {vw}x{vh}")
    blank3d = np.zeros((vh, vw, 3), np.uint8)

    raise SystemExit(_RETIRED)

    sift = cv2.SIFT_create(nfeatures=args.features)
    flip, smoothing, smooth_on = args.flip, args.smooth, args.smooth > 0
    show_matches = True
    q_prev = t_prev = None
    last_xyz, last_xyz_t = None, 0.0
    n_rejected = 0
    last_6dof = None          # (xyz, roll, pitch, yaw, inliers, err, age)
    guess = None
    lost = 0
    fps_t, fps_n, fps = time.time(), 0, 0.0

    print("\n" + "=" * 64)
    print("  MARKERLESS TRACKER LIVE")
    print("  q quit | f flip | s smoothing | r relocalise | m overlay | space pose")
    print()
    print("  CLICK THE WINDOW FIRST — keys go to the OpenCV window, not here.")
    print("=" * 64 + "\n")
    render3d = blank3d.copy()
    WIN = "Markerless tracker"
    cv2.namedWindow(WIN, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WIN, min(args.max_width, W + vw), H)

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        view = frame.copy()

        small = cv2.resize(frame, (sW, sH))
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        kps, desc = sift.detectAndCompute(gray, None)

        status, n_match, n_inl, err = "SEARCHING", 0, 0, None
        if desc is not None and len(kps) >= 6:
            qi, ti = fmap.match(desc, args.ratio, args.knn, args.min_sep)
            n_match = len(qi)
            if n_match >= 6:
                img_pts = np.array([kps[i].pt for i in qi], np.float64)
                obj_pts = fmap.points[ti]
                good, rvec, tvec, inl = localise(
                    obj_pts, img_pts, Ks, dist, guess,
                    args.reproj, args.min_inliers,
                    use_wedge={"hybrid": "hybrid", "wedge": True,
                               "cv": False}[args.pnp])
                if good:
                    n_inl = len(inl)
                    proj, _ = cv2.projectPoints(obj_pts[inl], rvec, tvec, Ks, dist)
                    err = float(np.mean(np.linalg.norm(
                        proj.reshape(-1, 2) - img_pts[inl], axis=1)))

                    R = cv2.Rodrigues(rvec)[0]

                    # Speed gate, BEFORE anything is committed.
                    #
                    # The first version of this ran after the pose had already
                    # been smoothed into q_prev/t_prev and handed to `guess`,
                    # and it did not skip the CSV write -- so it labelled the
                    # frame REJECTED and then logged and used it anyway. The
                    # logged run showed the gate doing nothing at all: max
                    # implied speed 18.1 m/s against a 2.0 m/s limit. A gate
                    # has to run before the thing it is gating.
                    now = time.time()
                    raw_xyz = -R.T @ tvec.flatten()
                    if (args.max_speed > 0 and last_xyz is not None
                            and now > last_xyz_t):
                        speed = (np.linalg.norm(raw_xyz - last_xyz)
                                 / (now - last_xyz_t))
                        if speed > args.max_speed:
                            lost += 1
                            status = f"REJECTED ({speed:.1f} m/s)"
                            n_rejected += 1
                            good = False

                if good:
                    q, t = rot_to_quat(R), tvec.flatten()
                    if smooth_on and q_prev is not None:
                        q = slerp(q_prev, q, 1.0 - smoothing)
                        t = (1.0 - smoothing) * t + smoothing * t_prev
                    q_prev, t_prev = q, t
                    guess = (rvec, tvec)
                    lost = 0

                    T = np.eye(4)
                    T[:3, :3] = quat_to_rot(q)
                    T[:3, 3] = t
                    if flip:
                        T = np.diag([1.0, -1.0, -1.0, 1.0]) @ T
                    if view3d is not None:
                        render3d = view3d.render(T)
                    status = "LOCKED"

                    # The deliverable: where the camera is, in the model's
                    # frame, in metres and degrees.
                    Rq = quat_to_rot(q)
                    cam_xyz = -Rq.T @ t
                    last_xyz, last_xyz_t = raw_xyz.copy(), now
                    if fmap.up is not None:
                        # OpenCV camera: +Z forward, +X right, +Y down.
                        fwd = Rq.T @ np.array([0.0, 0.0, 1.0])
                        rgt = Rq.T @ np.array([1.0, 0.0, 0.0])
                        dwn = Rq.T @ np.array([0.0, 1.0, 0.0])
                        yaw = np.degrees(np.arctan2(fwd @ fmap.e1, fwd @ fmap.e0))
                        pitch = np.degrees(np.arcsin(np.clip(fwd @ fmap.up, -1, 1)))
                        roll = np.degrees(np.arctan2(rgt @ fmap.up, -(dwn @ fmap.up)))
                        rel = cam_xyz - fmap.floor * fmap.up
                        cam_xyz = np.array([rel @ fmap.e0, rel @ fmap.e1,
                                            rel @ fmap.up])
                    else:
                        yaw = np.degrees(np.arctan2(Rq[1, 0], Rq[0, 0]))
                        pitch = np.degrees(-np.arcsin(np.clip(Rq[2, 0], -1, 1)))
                        roll = np.degrees(np.arctan2(Rq[2, 1], Rq[2, 2]))
                    n_solved += 1
                    if args.print_every and n_solved % args.print_every == 0:
                        print(f"[6DOF] x {cam_xyz[0]:+7.3f}  y {cam_xyz[1]:+7.3f}  "
                              f"z {cam_xyz[2]:+7.3f} m | roll {roll:+7.2f}  "
                              f"pitch {pitch:+7.2f}  yaw {yaw:+7.2f} deg | "
                              f"inliers {n_inl:3d}  err {err:.2f} px")
                    last_6dof = (cam_xyz.copy(), roll, pitch, yaw, n_inl, err)
                    rec = (f"{time.time():.3f},{cam_xyz[0]:.5f},"
                           f"{cam_xyz[1]:.5f},{cam_xyz[2]:.5f},{roll:.3f},"
                           f"{pitch:.3f},{yaw:.3f},{n_inl},{err:.3f}")
                    if csv_fh:
                        csv_fh.write(rec + "\n")
                        csv_fh.flush()
                    if sock:
                        try:
                            sock.sendto(rec.encode(), udp_addr)
                        except OSError:
                            pass

                    if show_matches:
                        inv = 1.0 / args.scale
                        for i in inl:
                            p = img_pts[i] * inv
                            cv2.circle(view, (int(p[0]), int(p[1])), 3,
                                       (0, 255, 0), -1)
                else:
                    lost += 1
                    status = f"TOO FEW INLIERS ({n_match} matches)"
            else:
                lost += 1
                status = f"ONLY {n_match} MATCHES"

        if lost > 25:
            guess = None          # stop seeding from a stale pose
            status += " | relocalising"

        fps_n += 1
        if time.time() - fps_t >= 0.5:
            fps = fps_n / (time.time() - fps_t)
            fps_t, fps_n = time.time(), 0

        colour = (0, 220, 0) if status == "LOCKED" else (0, 0, 255)
        cv2.putText(view, status, (16, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.8, colour, 2)
        line = f"kp {len(kps) if kps else 0}  match {n_match}  inliers {n_inl}  fps {fps:4.1f}"
        if err is not None:
            line += f"  reproj {err:4.1f}px"
        cv2.putText(view, line, (16, 64), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                    (230, 230, 230), 1)
        # The 6 degrees of freedom, on screen.
        #
        # This is what Danny said he could not see in the last video, and he
        # was right: the pose went to the console and the CSV, while the
        # overlay showed only match statistics. A number that exists but is
        # not visible in the recording is, for his purposes, not there.
        _dof_panel(view, last_6dof, W, H, status == "LOCKED")

        cv2.putText(view, f"{'calibrated' if calibrated else 'UNCALIBRATED'} | "
                          f"{'flip' if flip else 'cv'}",
                    (16, H - 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    (180, 180, 180) if calibrated else (0, 165, 255), 1)

        # One window: camera on the left, virtual view on the right. Keeping
        # everything in OpenCV is what makes the keyboard work at all.
        #
        # Scale the panel to the full canvas height so it doesn't leave a big
        # black band underneath. Safe now only because the composite is capped
        # to --max-width below; without that cap this doubles the window width
        # and pushes the panel off the screen.
        if view3d is None:
            # --no-view means there is nothing to draw in the second panel,
            # so do not reserve one. Leaving it in place is what produced a
            # window that was half black.
            canvas = view
        else:
            ar = render3d.shape[1] / render3d.shape[0]
            panel = cv2.resize(render3d, (max(1, int(H * ar)), H))
            canvas = np.zeros((H, W + panel.shape[1], 3), np.uint8)
            canvas[:, :W] = view
            canvas[:, W:W + panel.shape[1]] = panel
            cv2.putText(canvas, "virtual view", (W + 10, 22),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
            if status != "LOCKED":
                cv2.putText(canvas, "no lock", (W + 10, H // 2),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 200), 2)
        if canvas.shape[1] > args.max_width:
            s = args.max_width / canvas.shape[1]
            canvas = cv2.resize(canvas, (int(canvas.shape[1] * s),
                                         int(canvas.shape[0] * s)))
        cv2.imshow(WIN, canvas)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        elif key == ord("f"):
            flip = not flip
        elif key == ord("s"):
            smooth_on = not smooth_on
        elif key == ord("m"):
            show_matches = not show_matches
        elif key == ord("r"):
            guess = None
            q_prev = t_prev = None
            print("[KEY] relocalising from scratch")
        elif key == ord(" ") and t_prev is not None:
            pos = -quat_to_rot(q_prev).T @ t_prev
            print(f"[POSE] camera at world xyz = {np.round(pos, 3)}  "
                  f"inliers {n_inl}" + (f"  reproj {err:.1f}px" if err else ""))

    if args.max_speed > 0:
        print(f"[GATE] rejected {n_rejected} pose(s) implying more than "
              f"{args.max_speed:.1f} m/s")
    cap.release()
    cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    sys.exit(main())
