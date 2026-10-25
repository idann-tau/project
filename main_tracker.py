#!/usr/bin/env python3
"""
main_tracker.py — live 6-DoF camera localisation inside the scanned room.

Detects the four ArUco markers, solves for the camera pose against their
known 3D coordinates, and drives a virtual camera through the Luma model so
the Open3D view matches what the real camera sees.

WHAT WAS WRONG BEFORE (and is fixed here)
-----------------------------------------
1. WINDOW / INTRINSIC MISMATCH  <-- this is why the model "froze"
   The Open3D window was created at 800x600 but the intrinsics were then
   set from the camera frame size (typically 640x480 or 1280x720).
   convert_from_pinhole_camera_parameters() silently refuses the update
   when the intrinsic resolution does not match the render surface, so the
   view never moved. The window is now created at exactly the frame size.

2. PRINCIPAL POINT CONVENTION
   Open3D wants cx = (W-1)/2, cy = (H-1)/2, not W/2, H/2.

3. HARD-CODED K FOR THE WRONG RESOLUTION
   K was fixed at fx=fy=800, cx=320, cy=240 -- correct only for a 640x480
   camera. At 1280x720 the principal point was off by 320 px, which bends
   the pose badly. Now loaded from calibration, or derived from the actual
   frame size with a loud warning.

4. NO COLOUR ON THE RAW SPLAT
   room_model.ply has no red/green/blue properties; its colour lives in
   the spherical-harmonic DC terms f_dc_0..2. The old check
   `if 'red' in plydata['vertex']` was always False, so the room rendered
   untextured. ply_loader.py decodes the SH term.

5. BACKGROUND SHELL
   room_model.ply spans +-100 units because of Luma's environment shell,
   while the room itself is ~10 m. That shell is what produced the
   "giant spheres" and swallowed the view. Now radius-culled.

6. TRACKING DIED IF ANY MARKER LEFT FRAME
   Required all four every frame. Now: 4 markers -> EPnP + LM refinement,
   3 markers -> P3P disambiguated against the previous pose, fewer -> hold
   the last good pose briefly before declaring loss.

7. NO SMOOTHING, NO QUALITY READOUT
   Added quaternion slerp smoothing and a live reprojection-error display,
   so you can see immediately whether a pose is trustworthy.

MODEL / MARKER PAIRING WARNING
------------------------------
The marker coordinates below were picked in room_model.ply and land exactly
on vertices there (nearest-vertex distance 0.0000).

Student_Lounge_point_cloud.ply and Student_Lounge_full_mesh.ply are a scan
of a DIFFERENT ROOM, so these coordinates are meaningless in them -- they
happen to fall 0.8-2.1 m from the nearest vertex, which is just where those
numbers land in an unrelated room. Marker coordinates are only ever valid
for the scan they were picked in. Switch scans, re-run setup.py, and write
the new coordinates to markers.json.

(The two Student_Lounge files ARE mutually consistent -- same scan, same
frame -- so the point cloud and the mesh can be used interchangeably.)

Keys:  q quit   f flip camera convention   s toggle smoothing
       r reset smoothing   space print current pose
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import cv2
import cv2.aruco as aruco
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ply_loader import load_ply

HERE = os.path.dirname(os.path.abspath(__file__))

DEFAULT_MODEL = os.path.join(HERE, "room_model.ply")
MARKERS_FILE = os.path.join(HERE, "markers.json")
CALIB_FILE = os.path.join(HERE, "camera_calibration.npz")

# Picked from room_model.ply with setup.py. Index == ArUco marker ID.
DEFAULT_MARKERS = np.array([
    [-1.3061, -0.3199, -3.0110],   # ID 0
    [3.3516, -1.5883, 3.4194],     # ID 1
    [5.6422, 2.4616, -0.0119],     # ID 2
    [-2.4943, 2.5714, 1.8464],     # ID 3
], dtype=np.float64)

MODEL_MAX_RADIUS = 12.0     # metres; culls the Luma environment shell
HOLD_FRAMES = 15            # keep last pose this long when detection drops


# ══════════════════════════════════════════════════════════════════════
# Small maths helpers
# ══════════════════════════════════════════════════════════════════════

def rot_to_quat(R):
    t = np.trace(R)
    if t > 0:
        s = np.sqrt(t + 1.0) * 2
        w, x, y, z = 0.25 * s, (R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2
        w, x, y, z = (R[2, 1] - R[1, 2]) / s, 0.25 * s, (R[0, 1] + R[1, 0]) / s, (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2
        w, x, y, z = (R[0, 2] - R[2, 0]) / s, (R[0, 1] + R[1, 0]) / s, 0.25 * s, (R[1, 2] + R[2, 1]) / s
    else:
        s = np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2
        w, x, y, z = (R[1, 0] - R[0, 1]) / s, (R[0, 2] + R[2, 0]) / s, (R[1, 2] + R[2, 1]) / s, 0.25 * s
    q = np.array([w, x, y, z])
    return q / np.linalg.norm(q)


def quat_to_rot(q):
    w, x, y, z = q / np.linalg.norm(q)
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ])


def slerp(q0, q1, t):
    q0 = q0 / np.linalg.norm(q0)
    q1 = q1 / np.linalg.norm(q1)
    d = float(np.dot(q0, q1))
    if d < 0.0:            # take the short way round
        q1, d = -q1, -d
    if d > 0.9995:
        return (q0 + t * (q1 - q0)) / np.linalg.norm(q0 + t * (q1 - q0))
    th0 = np.arccos(np.clip(d, -1.0, 1.0))
    th = th0 * t
    q2 = q1 - q0 * d
    q2 /= np.linalg.norm(q2)
    return q0 * np.cos(th) + q2 * np.sin(th)


def reprojection_error(obj_pts, img_pts, rvec, tvec, K, dist):
    proj, _ = cv2.projectPoints(obj_pts, rvec, tvec, K, dist)
    return float(np.mean(np.linalg.norm(proj.reshape(-1, 2) - img_pts, axis=1)))


# ══════════════════════════════════════════════════════════════════════
# Setup helpers
# ══════════════════════════════════════════════════════════════════════

def load_markers(path=MARKERS_FILE):
    """
    Marker coordinates from markers.json if present, else the built-in table.

    Accepts both the flat form {"0": [...], ...} and the richer form written
    by setup.py, which records which scan the points were picked in.
    Returns (points, source_model_name_or_None).
    """
    if not os.path.exists(path):
        return DEFAULT_MARKERS.copy(), "room_model.ply"

    with open(path) as f:
        data = json.load(f)

    src = None
    if "points" in data:
        src = data.get("model")
        pts_map = data["points"]
        if data.get("scale_applied", 1.0) != 1.0:
            print(f"[INIT] markers.json has scale {data['scale_applied']} applied")
    else:
        pts_map = data

    n = len(pts_map)
    pts = np.array([pts_map[str(i)] for i in range(n)], dtype=np.float64)
    print(f"[INIT] {n} markers loaded from {os.path.basename(path)}"
          + (f" (picked in {src})" if src else ""))
    return pts, src


def _same_scan(name_a, name_b):
    """
    Rough guess at whether two PLY filenames are exports of the same scan.

    'Student_Lounge_point_cloud.ply' and 'Student_Lounge_full_mesh.ply' are
    the same scan; 'room_model.ply' is not. Returns True / False / None
    (unknown) — only False triggers a warning, so a wrong guess is quiet.
    """
    if name_a == name_b:
        return True
    strip = ("_point_cloud", "_full_mesh", "_mesh", "_pointcloud", ".ply")
    def stem(n):
        n = n.lower()
        for s in strip:
            n = n.replace(s, "")
        return n.strip("_")
    sa, sb = stem(name_a), stem(name_b)
    if sa == sb:
        return True
    return False


def _frame_is_live(cap, n=6):
    """
    Is this stream actually showing something?

    A device can open, report success and hand back solid black -- a busy
    webcam, a disabled privacy shutter, or a virtual camera with no source.
    That looks identical to a working camera until you notice the feature
    detector returns nothing. Grab a few frames and check for real variation.
    """
    best_std, best_mean = 0.0, 0.0
    for _ in range(n):
        ok, f = cap.read()
        if not ok or f is None:
            continue
        g = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)
        best_std = max(best_std, float(g.std()))
        best_mean = max(best_mean, float(g.mean()))
    return best_std > 3.0, best_std, best_mean


def _request_size(cap, size, verbose=True):
    """
    Ask the camera for a resolution, and say what it actually gave.

    A USB webcam typically advertises 640x480 uncompressed and its higher
    modes only under MJPG. OpenCV picks the default, so a camera perfectly
    capable of 1280x720 quietly hands back 640x480 -- a different ASPECT
    RATIO, which means a different crop of the sensor, which means the
    calibration no longer describes the camera. Setting the codec first is
    what unlocks the mode; setting the size alone usually does nothing.
    """
    if not size:
        return
    w, h = int(size[0]), int(size[1])
    try:
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    except Exception:
        pass
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, w)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, h)
    got_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    got_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    if verbose and (got_w, got_h) != (w, h):
        print(f"[WARN] asked the camera for {w}x{h}, it gave {got_w}x{got_h}")


def camera_source(value):
    """
    argparse type for --camera: a device index, or a URL for a phone.

    A local webcam is an integer index into an OS device list. A phone is not
    in that list at all -- it arrives as an HTTP MJPEG stream -- so --camera
    has to accept both. Anything that parses as an integer stays an integer
    and takes the existing index path; anything else is treated as a stream
    URL. This keeps `--camera 1` behaving exactly as before.
    """
    s = str(value).strip()
    try:
        return int(s)
    except ValueError:
        return s


def _open_stream(url, require_live=True, verbose=True):
    """
    Open a network camera (MJPEG, RTSP or RTMP URL) instead of a device index.

    This is the phone path, and also the DRONE path. The DJI Neo is not on
    DJI's Mobile SDK supported-aircraft list, so there is no programmatic
    access to its feed at all; what there is instead is the Fly app's custom
    RTMP streaming, which pushes the camera over the network to any server
    you point it at. An rtmp:// URL arrives here and FFMPEG decodes it with
    no change to anything downstream.

    None of the index/backend machinery below applies: there is no index to
    guess wrong and no DirectShow/MediaFoundation choice to make.

    The buffer is forced to one frame. A network stream will happily queue
    frames when the consumer is slower than the source, and a queued frame is
    a frame from the past. For odometry that is not merely late -- it is
    WRONG, because the pose computed from it is reported as the pose now, and
    every later frame inherits the error. Dropping stale frames is preferable
    to smooth video here.
    """
    cap = cv2.VideoCapture(url, cv2.CAP_FFMPEG)
    if not cap.isOpened():
        cap.release()
        cap = cv2.VideoCapture(url)
    if not cap.isOpened():
        if verbose:
            print(f"[ERROR] could not open camera stream: {url}")
            print("[ERROR] Check that the phone app is streaming, and that the")
            print("[ERROR] stream opens in a browser on this PC. Over USB you")
            print("[ERROR] need the port forward running first:")
            print("[ERROR]     adb forward tcp:8080 tcp:8080")
        return None, None
    try:
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    except Exception:
        pass
    ok, _ = cap.read()
    if not ok:
        if verbose:
            print(f"[ERROR] stream {url} opened but returned no frame.")
        cap.release()
        return None, None
    live, std, mean = _frame_is_live(cap)

    # A FILE is not a stream: the liveness probe above consumed real frames,
    # and for a recording those frames are the beginning of the take. Rewind.
    # (Measured: without this, replaying a 90-frame clip yielded 83 frames --
    # the first 7 silently eaten by the probe. On a live camera there is
    # nothing to rewind to and the seek simply fails, which is fine.)
    is_file = os.path.exists(str(url))
    if is_file:
        try:
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        except Exception:
            pass

    if not live and require_live:
        if verbose:
            src = "recording" if is_file else "stream"
            print(f"[WARN] {src} image looks blank (std {std:.1f}, "
                  f"mean {mean:.1f}) — is the phone showing the camera?")
    if verbose:
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        if is_file:
            n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
            print(f"[INIT] REPLAYING RECORDING: {os.path.basename(str(url))}  "
                  f"({w}x{h}, {n} frames @ {fps:.1f} fps"
                  + (f", {n/fps:.1f}s" if fps > 0 else "") + ")")
            print("[INIT] Replay is not live: frames arrive as fast as they "
                  "decode, so timing-dependent behaviour will differ.")
        else:
            print(f"[INIT] camera stream opened: {url}  ({w}x{h}, "
                  f"contrast {std:.1f})")
    return cap, url


def open_camera(preferred=None, require_live=True, verbose=True, size=None,
                strict=True, backend=None):
    """
    Open a camera. Returns (cap, index).

    When an index is given it is honoured and nothing else is tried. Silently
    falling through to another camera is worse than failing: on a laptop the
    next index is the built-in webcam, which opens happily, looks like a
    working camera, and points at your face instead of the room.
    """
    # A phone is a URL, not an index. Hand it straight to the stream opener --
    # the index/backend search below is meaningless for it.
    if isinstance(preferred, str):
        return _open_stream(preferred, require_live=require_live,
                            verbose=verbose)

    if preferred is not None and strict:
        order = [preferred]
    else:
        order = ([preferred] if preferred is not None else []) + [0, 1, 2, 3]
    named = {"dshow": cv2.CAP_DSHOW, "msmf": cv2.CAP_MSMF, "any": cv2.CAP_ANY}
    if backend:
        backends = [named[str(backend).lower()]]
    elif sys.platform.startswith("win"):
        backends = [cv2.CAP_DSHOW, cv2.CAP_MSMF, cv2.CAP_ANY]
    else:
        backends = [cv2.CAP_ANY]

    fallback = None
    for idx in order:
        if idx is None:
            continue
        for be in backends:
            cap = cv2.VideoCapture(idx, be)
            if not cap.isOpened():
                cap.release()
                continue
            _request_size(cap, size, verbose=verbose)
            ok, _ = cap.read()
            if not ok:
                cap.release()
                continue
            live, std, mean = _frame_is_live(cap)
            if live or not require_live:
                if verbose:
                    print(f"[INIT] camera index {idx} opened "
                          f"(contrast {std:.1f})")
                return cap, idx
            if verbose:
                print(f"[WARN] camera {idx} opens but the image is blank "
                      f"(std {std:.1f}, mean {mean:.1f}) — skipping")
            if fallback is None:
                fallback = (cap, idx)
            else:
                cap.release()

    if fallback is not None:
        cap, idx = fallback
        if verbose:
            print(f"[WARN] falling back to camera {idx} even though it looks "
                  f"blank.")
            print("[WARN] Close any other program using the webcam (including a")
            print("[WARN] previous run of this script), then try --camera 0/1/2.")
        return cap, idx
    if verbose and preferred is not None and strict:
        print(f"[ERROR] camera {preferred} gave no usable image, and I will "
              f"not silently use a different one.")
        print("[ERROR] Run  python3 gaussian_tracker.py --list-cameras  to see "
              "which index is your external camera.")
    return None, None


def camera_names():
    """
    Device names from Windows, as a hint for which index is which.

    OpenCV exposes cameras as bare integers with no name attached, which is
    useless when a laptop reports several and one of them is the built-in
    webcam you specifically do not want. Windows knows the names, so ask it.
    The order is not guaranteed to match OpenCV's indices, so this is a hint
    for the human, never something the code decides on.
    """
    if not sys.platform.startswith("win"):
        return []
    import subprocess
    try:
        out = subprocess.run(
            ["powershell", "-NoProfile", "-Command",
             "Get-CimInstance Win32_PnPEntity | "
             "Where-Object { $_.PNPClass -eq 'Camera' -or "
             "$_.PNPClass -eq 'Image' } | "
             "Select-Object -ExpandProperty Name"],
            capture_output=True, text=True, timeout=15)
        return [l.strip() for l in out.stdout.splitlines() if l.strip()]
    except Exception:
        return []


def list_cameras(max_index=9):
    """
    Probe every index under every backend and report what each one gives.

    Backends are listed SEPARATELY and on purpose. DirectShow and Media
    Foundation enumerate cameras differently, so the same integer can be a
    different physical device under each -- which is exactly how asking for
    index 0 and index 1 can both land on the built-in webcam while the
    external camera sits somewhere neither of them looked.
    """
    names = camera_names()
    if names:
        print("  Windows reports these camera devices:")
        for n in names:
            print(f"    - {n}")
        print("  (name order does not necessarily match the indices below)\n")

    if sys.platform.startswith("win"):
        backends = [("DSHOW", cv2.CAP_DSHOW), ("MSMF", cv2.CAP_MSMF)]
    else:
        backends = [("ANY", cv2.CAP_ANY)]

    for name, be in backends:
        print(f"  --- {name} " + "-" * 46)
        print("   idx  default     best        contrast  verdict")
        found = 0
        for idx in range(max_index + 1):
            cap = cv2.VideoCapture(idx, be)
            if not cap.isOpened():
                cap.release()
                continue
            ok, f = cap.read()
            if not ok or f is None:
                cap.release()
                continue
            h, w = f.shape[:2]
            _request_size(cap, (1280, 720), verbose=False)
            ok2, f2 = cap.read()
            bh, bw = f2.shape[:2] if (ok2 and f2 is not None) else (h, w)
            live, std, mean = _frame_is_live(cap)
            print(f"   {idx:>3}  {w}x{h:<7}  {bw}x{bh:<7}  {std:7.1f}  "
                  f"{'OK' if live else 'BLANK (busy or disabled?)'}")
            found += 1
            cap.release()
        if not found:
            print("   nothing opened under this backend")
        print()
    print("  Pick the index that shows YOUR camera, then run with")
    print("    --camera <idx> --camera-backend <dshow|msmf>")


def load_calibration(frame_w, frame_h, path=CALIB_FILE):
    """Real calibration if available, otherwise a rough guess plus a warning."""
    if os.path.exists(path):
        d = np.load(path)
        K = d["K"].astype(np.float64)
        dist = d["dist"].astype(np.float64)
        cw, ch = (int(d["width"]), int(d["height"])) if "width" in d else (frame_w, frame_h)
        if (cw, ch) != (frame_w, frame_h):
            sx, sy = frame_w / cw, frame_h / ch
            # Rescaling fx and fy by different factors is only correct if the
            # image was literally stretched. A change of ASPECT means a
            # different crop or a different lens mode, and scaling anyway
            # invents an anisotropic camera that never existed. Calibrating
            # landscape 1280x720 and then running a portrait 1080x1920 feed
            # would give fx 810 against fy 2555 -- a 3:1 distortion that
            # corrupts every bearing and lands PnP metres from the truth,
            # which is exactly the "jumped 4-6 m" signature we logged.
            if abs(sx / sy - 1.0) > 0.02:
                print(f"[WARN] calibration is {cw}x{ch} but the camera is "
                      f"{frame_w}x{frame_h} — a DIFFERENT ASPECT RATIO "
                      f"({cw/ch:.2f} vs {frame_w/frame_h:.2f}).")
                print("[WARN] Refusing to stretch fx and fy independently; "
                      "scaling both by width instead. This is a guess.")
                print("[WARN] Recalibrate at the resolution you actually run "
                      "at:  python3 main.py calib")
                sy = sx
            K = K.copy()
            K[0, 0] *= sx; K[0, 2] *= sx
            K[1, 1] *= sy; K[1, 2] *= sy
            print(f"[INIT] calibration rescaled {cw}x{ch} -> {frame_w}x{frame_h}")
        print(f"[INIT] calibration loaded from {os.path.basename(path)}")
        return K, dist, True

    f = 0.9 * frame_w  # ~55 deg horizontal FoV, a typical webcam
    K = np.array([[f, 0.0, (frame_w - 1) / 2.0],
                  [0.0, f, (frame_h - 1) / 2.0],
                  [0.0, 0.0, 1.0]], dtype=np.float64)
    print("[WARN] no camera_calibration.npz found — using a GUESSED intrinsic")
    print("[WARN] matrix (fx=fy=%.0f). Pose accuracy will suffer; calibrate" % f)
    print("[WARN] with a chessboard and save K/dist to camera_calibration.npz.")
    return K, np.zeros((5, 1)), False


def build_geometry(model_path, use_mesh=True, verbose=True):
    """Load the PLY and hand back an Open3D geometry."""
    import open3d as o3d
    data = load_ply(model_path, shell_percentile=None,
                    max_radius=MODEL_MAX_RADIUS, want_faces=use_mesh,
                    verbose=verbose)
    if data["faces"] is not None and use_mesh:
        mesh = o3d.geometry.TriangleMesh()
        mesh.vertices = o3d.utility.Vector3dVector(data["points"])
        mesh.triangles = o3d.utility.Vector3iVector(data["faces"])
        if data["colors"] is not None:
            mesh.vertex_colors = o3d.utility.Vector3dVector(data["colors"])
        mesh.compute_vertex_normals()
        return mesh, "mesh"
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(data["points"])
    if data["colors"] is not None:
        pcd.colors = o3d.utility.Vector3dVector(data["colors"])
    return pcd, "pointcloud"


def check_markers(markers):
    """Print the marker geometry so scale errors are obvious."""
    print("\n[CHECK] pairwise distances between marker coordinates (metres):")
    n = len(markers)
    for i in range(n):
        for j in range(i + 1, n):
            d = float(np.linalg.norm(markers[i] - markers[j]))
            print(f"          ID {i} <-> ID {j} : {d:6.3f} m")
    print("[CHECK] Measure these in the real room. If they disagree, the model")
    print("        scale is wrong and every pose will be wrong with it.\n")


# ══════════════════════════════════════════════════════════════════════
# Pose estimation
# ══════════════════════════════════════════════════════════════════════

def estimate_pose(obj_pts, img_pts, K, dist, prev_rvec=None, prev_tvec=None):
    """
    Returns (ok, rvec, tvec, method). Handles 4+ points via EPnP + LM, and
    exactly 3 via P3P disambiguated against the previous pose.
    """
    n = len(obj_pts)
    if n >= 4:
        ok, rvec, tvec = cv2.solvePnP(obj_pts, img_pts, K, dist,
                                      flags=cv2.SOLVEPNP_EPNP)
        if not ok:
            return False, None, None, "epnp-failed"
        try:
            rvec, tvec = cv2.solvePnPRefineLM(obj_pts, img_pts, K, dist, rvec, tvec)
        except cv2.error:
            pass
        return True, rvec, tvec, f"EPnP+LM({n})"

    if n == 3 and prev_rvec is not None:
        try:
            cnt, rvecs, tvecs = cv2.solveP3P(obj_pts, img_pts, K, dist,
                                             flags=cv2.SOLVEPNP_P3P)
        except cv2.error:
            return False, None, None, "p3p-error"
        if not cnt:
            return False, None, None, "p3p-none"
        prev_R = cv2.Rodrigues(prev_rvec)[0]
        best, best_score = None, np.inf
        for rv, tv in zip(rvecs, tvecs):
            R = cv2.Rodrigues(rv)[0]
            ang = np.arccos(np.clip((np.trace(prev_R.T @ R) - 1) / 2, -1, 1))
            shift = np.linalg.norm(tv.flatten() - prev_tvec.flatten())
            score = ang + 0.1 * shift
            if score < best_score:
                best, best_score = (rv, tv), score
        return True, best[0], best[1], "P3P(3)"

    return False, None, None, f"need>=4 pts (have {n})"


# ══════════════════════════════════════════════════════════════════════
# Main
# ══════════════════════════════════════════════════════════════════════

def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--camera", type=int, default=None)
    ap.add_argument("--no-mesh", action="store_true",
                    help="render as a point cloud even if faces exist")
    ap.add_argument("--width", type=int, default=None, help="request capture width")
    ap.add_argument("--height", type=int, default=None)
    ap.add_argument("--smooth", type=float, default=0.35,
                    help="0 = no smoothing, 1 = freeze (default 0.35)")
    ap.add_argument("--flip", action="store_true",
                    help="start with the flipped camera convention")
    ap.add_argument("--check-markers", action="store_true")
    args = ap.parse_args()

    markers, marker_src = load_markers()
    if args.check_markers:
        check_markers(markers)

    # Marker coordinates only mean anything in the scan they were picked in.
    model_name = os.path.basename(args.model)
    if marker_src and _same_scan(marker_src, model_name) is False:
        print()
        print("[WARN] " + "=" * 60)
        print(f"[WARN] Markers were picked in : {marker_src}")
        print(f"[WARN] You are rendering      : {model_name}")
        print("[WARN] If these are different SCANS, every pose will be wrong.")
        print("[WARN] Re-pick with:  python setup.py --model " + model_name)
        print("[WARN] (Point cloud and mesh exports of the SAME scan are fine.)")
        print("[WARN] " + "=" * 60)
        print()

    # ---- camera ------------------------------------------------------
    print("[INIT] opening camera ...")
    cap, cam_idx = open_camera(args.camera)
    if cap is None:
        print("[ERROR] no working camera found (tried 0-3).")
        return 1
    if args.width:
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    if args.height:
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)

    ok, frame = cap.read()
    if not ok:
        print("[ERROR] camera opened but returned no frame.")
        cap.release()
        return 1
    H, W = frame.shape[:2]
    print(f"[INIT] frame size {W}x{H}")

    K, dist, calibrated = load_calibration(W, H)

    # ---- model -------------------------------------------------------
    print("[INIT] loading model ...")
    try:
        import open3d as o3d
    except ImportError:
        print("[ERROR] open3d is not installed.")
        cap.release()
        return 1
    try:
        geom, geom_kind = build_geometry(args.model, use_mesh=not args.no_mesh)
    except Exception as exc:
        print(f"[ERROR] could not load {args.model}: {exc}")
        cap.release()
        return 1

    # The Open3D intrinsic MUST match the real framebuffer, or camera updates
    # are silently discarded. This was the original freeze bug, and display
    # scaling can break it even when the requested size looks right — so ask
    # the framebuffer how big it actually is.
    from o3d_camera import make_visualizer, intrinsic_from_K, set_camera
    vis, vW, vH = make_visualizer(geom, W, H, "Virtual view",
                                  background=(0.05, 0.05, 0.08), point_size=2.0)
    if (vW, vH) != (W, H):
        sx, sy = vW / W, vH / H
        K_view = K.copy()
        K_view[0, 0] *= sx; K_view[1, 1] *= sy
    else:
        K_view = K
    intrinsic = intrinsic_from_K(K_view, vW, vH)
    pose_rejected = 0

    # ---- aruco -------------------------------------------------------
    adict = aruco.getPredefinedDictionary(aruco.DICT_4X4_50)
    params = aruco.DetectorParameters()
    params.cornerRefinementMethod = aruco.CORNER_REFINE_SUBPIX
    try:
        detector = aruco.ArucoDetector(adict, params)
        detect = lambda g: detector.detectMarkers(g)
    except AttributeError:
        detect = lambda g: aruco.detectMarkers(g, adict, parameters=params)

    flip = args.flip
    smoothing = args.smooth
    smooth_on = smoothing > 0
    q_prev = t_prev = None
    prev_rvec = prev_tvec = None
    hold = 0
    fps_t, fps_n, fps = time.time(), 0, 0.0

    print("\n" + "=" * 62)
    print("  TRACKER LIVE — point the camera at markers 0-3")
    print("  q quit | f flip convention | s smoothing | r reset | space pose")
    print("=" * 62 + "\n")

    while True:
        ok, frame = cap.read()
        if not ok:
            print("[WARN] dropped frame")
            break
        view = frame.copy()
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        corners, ids, _ = detect(gray)

        obj_pts, img_pts, seen = [], [], []
        if ids is not None and len(ids):
            aruco.drawDetectedMarkers(view, corners, ids)
            flat = ids.flatten()
            for mid in range(len(markers)):
                where = np.where(flat == mid)[0]
                if where.size:
                    c = corners[where[0]][0].mean(axis=0)
                    obj_pts.append(markers[mid])
                    img_pts.append(c)
                    seen.append(mid)
                    cv2.circle(view, (int(c[0]), int(c[1])), 5, (255, 0, 0), -1)

        status, err = "SEARCHING", None
        if len(obj_pts) >= 3:
            o = np.array(obj_pts, dtype=np.float64)
            p = np.array(img_pts, dtype=np.float64)
            good, rvec, tvec, method = estimate_pose(o, p, K, dist,
                                                     prev_rvec, prev_tvec)
            if good:
                err = reprojection_error(o, p, rvec, tvec, K, dist)
                R = cv2.Rodrigues(rvec)[0]
                q = rot_to_quat(R)
                t = tvec.flatten()

                if smooth_on and q_prev is not None:
                    q = slerp(q_prev, q, 1.0 - smoothing)
                    t = (1.0 - smoothing) * t + smoothing * t_prev
                q_prev, t_prev = q, t
                prev_rvec, prev_tvec = rvec, tvec
                hold = HOLD_FRAMES

                T = np.eye(4)
                T[:3, :3] = quat_to_rot(q)
                T[:3, 3] = t
                if flip:
                    T = np.diag([1.0, -1.0, -1.0, 1.0]) @ T

                if not set_camera(vis, intrinsic, T):
                    pose_rejected += 1
                    if pose_rejected == 20:
                        print("[ERROR] Open3D keeps rejecting the camera pose —")
                        print("        the virtual view will not move.")
                        print("        Diagnose with: python o3d_camera.py")
                status = f"LOCKED {method}"
            else:
                status = method
        elif hold > 0:
            hold -= 1
            status = f"HOLD {hold}"

        fps_n += 1
        if time.time() - fps_t >= 0.5:
            fps = fps_n / (time.time() - fps_t)
            fps_t, fps_n = time.time(), 0

        colour = (0, 220, 0) if status.startswith("LOCKED") else \
                 (0, 200, 220) if status.startswith("HOLD") else (0, 0, 255)
        cv2.putText(view, status, (16, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.8, colour, 2)
        line2 = f"markers {sorted(seen)}  fps {fps:4.1f}"
        if err is not None:
            line2 += f"  reproj {err:5.2f}px"
        cv2.putText(view, line2, (16, 64), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                    (230, 230, 230), 1)
        cv2.putText(view, f"{'calibrated' if calibrated else 'UNCALIBRATED'}"
                          f" | {'flip' if flip else 'cv'} | "
                          f"smooth {'on' if smooth_on else 'off'}",
                    (16, H - 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    (180, 180, 180) if calibrated else (0, 165, 255), 1)

        cv2.imshow("Camera", view)
        vis.poll_events()
        vis.update_renderer()

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        elif key == ord("f"):
            flip = not flip
            print(f"[KEY] camera convention -> {'flipped' if flip else 'opencv'}")
        elif key == ord("s"):
            smooth_on = not smooth_on
            print(f"[KEY] smoothing {'on' if smooth_on else 'off'}")
        elif key == ord("r"):
            q_prev = t_prev = prev_rvec = prev_tvec = None
            print("[KEY] smoothing reset")
        elif key == ord(" ") and t_prev is not None:
            cam_pos = -quat_to_rot(q_prev).T @ t_prev
            msg = f"[POSE] camera at world xyz = {np.round(cam_pos, 3)}"
            if err is not None:
                msg += f"   reproj = {err:.2f} px"
            print(msg)

    vis.destroy_window()
    cap.release()
    cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    sys.exit(main())
