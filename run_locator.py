#!/usr/bin/env python3
"""
run_locator.py — live 6-DoF against a Gaussian Splatting model.

    python3 run_locator.py --camera 0
    python3 run_locator.py --camera clip.mp4 --headless --csv poses.csv

How it runs
-----------
Two states, and the whole point is that only one of them is expensive.

LOCATING (about a second, no prior, no start pose)
    fit the frame with 2D Gaussians, take the peaks, describe each one,
    match against the map's landmarks, and solve PnP by minimising
    ||Ax+By+Cz|| over SO(3). That is Danny's chain end to end.

TRACKING (a few milliseconds a frame)
    the correspondences that survived RANSAC are kept and followed with
    optical flow. Every frame re-solves the SAME PnP on the SAME 3D
    landmarks, so the pose is still produced by the reduction -- flow only
    maintains where each landmark now sits on screen, which is far cheaper
    than finding it again.

It drops back to LOCATING when too few points survive, or when the pose
implies a physically impossible jump, so a lost track recovers by itself
instead of drifting quietly.

No markers. No SIFT. The detector is the 2D Gaussian fit Danny prescribed.
"""

from __future__ import annotations

import argparse
import os
import sys
import time

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from gaussian_locator import Scene, Locator, DEFAULT_MAP          # noqa: E402
from pnp_reduction import solve_pnp_ransac, bearings_from_pixels  # noqa: E402

LK = dict(winSize=(21, 21), maxLevel=3,
          criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01))


def room_frame(R, up):
    """Roll, pitch and yaw measured against the room, not the model's axes."""
    up = np.asarray(up, float)
    up = up / np.linalg.norm(up)
    seed = np.array([1.0, 0.0, 0.0])
    if abs(seed @ up) > 0.9:
        seed = np.array([0.0, 1.0, 0.0])
    e0 = seed - (seed @ up) * up
    e0 /= np.linalg.norm(e0)
    e1 = np.cross(up, e0)
    fwd = R.T @ np.array([0.0, 0.0, 1.0])
    rgt = R.T @ np.array([1.0, 0.0, 0.0])
    dwn = R.T @ np.array([0.0, 1.0, 0.0])
    yaw = np.degrees(np.arctan2(fwd @ e1, fwd @ e0))
    pitch = np.degrees(np.arcsin(np.clip(fwd @ up, -1, 1)))
    roll = np.degrees(np.arctan2(rgt @ up, -(dwn @ up)))
    return roll, pitch, yaw


def draw_panel(img, C, rpy, state, n, ms, floor, note=""):
    h, w = img.shape[:2]
    bw, bh = 300, 206
    x0, y0 = 12, h - bh - 12
    cv2.rectangle(img, (x0, y0), (x0 + bw, y0 + bh), (0, 0, 0), -1)
    cv2.rectangle(img, (x0, y0), (x0 + bw, y0 + bh), (0, 200, 255), 2)
    F = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(img, "6-DoF CAMERA POSE", (x0 + 10, y0 + 24), F, 0.52,
                (0, 200, 255), 1, cv2.LINE_AA)
    if C is None:
        rows = [("east", "--"), ("north", "--"), ("height", "--"),
                ("roll", "--"), ("pitch", "--"), ("yaw", "--")]
    else:
        rows = [("east", f"{C[0]:+.3f} m"), ("north", f"{C[1]:+.3f} m"),
                ("height", f"{floor:+.3f} m"), ("roll", f"{rpy[0]:+.1f} deg"),
                ("pitch", f"{rpy[1]:+.1f} deg"), ("yaw", f"{rpy[2]:+.1f} deg")]
    for i, (k, v) in enumerate(rows):
        y = y0 + 48 + i * 20
        cv2.putText(img, k, (x0 + 12, y), F, 0.46, (200, 200, 200), 1,
                    cv2.LINE_AA)
        cv2.putText(img, v, (x0 + 140, y), F, 0.5, (255, 255, 255), 1,
                    cv2.LINE_AA)
    col = (0, 255, 0) if state == "TRACKING" else (0, 165, 255)
    cv2.putText(img, f"{state}  {n} pts  {ms:.0f} ms", (x0 + 12, y0 + bh - 32),
                F, 0.44, col, 1, cv2.LINE_AA)
    if note:
        cv2.putText(img, note[:38], (x0 + 12, y0 + bh - 12), F, 0.4,
                    (160, 160, 160), 1, cv2.LINE_AA)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="gs_Idan_room_4.ply")
    ap.add_argument("--map", default=DEFAULT_MAP)
    ap.add_argument("--camera", default="0")
    ap.add_argument("--room-width", type=float, default=2.927)
    ap.add_argument("--room-height", type=float, default=2.65)
    ap.add_argument("--voxel", type=float, default=0.04)
    ap.add_argument("--calibration", default="camera_calibration.npz")
    ap.add_argument("--width", type=int, default=320)
    ap.add_argument("--min-track", type=int, default=10,
                    help="re-locate when fewer than this many points survive")
    ap.add_argument("--max-speed", type=float, default=3.0,
                    help="m/s; a bigger implied jump is refused as impossible")
    ap.add_argument("--relocate-every", type=int, default=25,
                    help="re-anchor every N frames. Flow alone drifts -- on a "
                         "58 cm walk the error grew to 25 cm without this, "
                         "and re-anchoring holds it at 3-5 cm. 0 disables it, "
                         "which is odometry only")
    ap.add_argument("--locate-every", type=int, default=6,
                    help="while lost, only attempt a full localisation every "
                         "N frames. Each attempt takes about a second and "
                         "blocks the loop, so trying on every frame freezes "
                         "the window and shows nothing")
    ap.add_argument("--no-model-view", action="store_true",
                    help="do not draw the model beside the camera")
    ap.add_argument("--trust", type=float, default=0.35,
                    help="metres; a scheduled re-anchor further than this "
                         "from the tracked pose is refused as the less "
                         "reliable of the two")
    ap.add_argument("--headless", action="store_true")
    ap.add_argument("--max-frames", type=int, default=0)
    ap.add_argument("--csv", default=None)
    ap.add_argument("--record", default=None)
    a = ap.parse_args()

    scene = Scene(a.model, a.room_width, a.room_height, a.voxel, verbose=True)
    loc = Locator(a.map, scene)
    print(f"[map] {len(loc.points):,} rows")

    src = int(a.camera) if str(a.camera).isdigit() else a.camera
    cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        print(f"[ERROR] could not open {a.camera}")
        return 1
    ok, frame = cap.read()
    if not ok:
        print("[ERROR] no frames")
        return 1
    fh, fw = frame.shape[:2]

    K = None
    if a.calibration and os.path.exists(a.calibration):
        d = np.load(a.calibration, allow_pickle=False)
        Kc = np.array(d["K"] if "K" in d.files else d[d.files[0]], float)
        cw, ch = float(Kc[0, 2]) * 2.0, float(Kc[1, 2]) * 2.0
        d.close()
        K = Kc.copy()
        K[0, :] *= fw / cw
        K[1, :] *= fh / ch
        print(f"[cal] {cw:.0f}x{ch:.0f} -> {fw}x{fh}")
    if K is None:
        K = np.array([[0.74 * fw, 0, fw / 2],
                      [0, 0.74 * fw, fh / 2], [0, 0, 1.0]])
        print("[cal] no calibration found — assuming a 0.74 field-of-view "
              "factor. Run: python3 main.py calib")

    W = a.width
    H = int(round(fh * W / float(fw)))
    Ks = K.copy()
    Ks[0, :] *= W / float(fw)
    Ks[1, :] *= H / float(fh)

    floor0 = float(np.min(scene.means @ scene.up))
    writer, rows = None, []
    xyz = uvp = prev_gray = None
    R_cur = t_cur = None
    last_C, last_t = None, None
    last_try = -10 ** 9
    last_note = "looking for the room..."
    model_img = None
    i = -1
    print("\n  q quit | r re-locate\n")
    try:
        while True:
          ok, frame = cap.read()
          if not ok:
              break
          i += 1
          if a.max_frames and i >= a.max_frames:
              break
          small = cv2.resize(frame, (W, H))
          gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
          t0 = time.perf_counter()
          state = "LOCATING"

          need = (xyz is None or len(xyz) < a.min_track or
                  (a.relocate_every and i % a.relocate_every == 0))
          if not need:
              nxt, st, _e = cv2.calcOpticalFlowPyrLK(prev_gray, gray, uvp,
                                                     None, **LK)
              back, st2, _e2 = cv2.calcOpticalFlowPyrLK(gray, prev_gray, nxt,
                                                        None, **LK)
              good = (st.ravel() == 1) & (st2.ravel() == 1) & \
                     (np.linalg.norm(back - uvp, axis=2).ravel() < 1.5)
              if good.sum() >= a.min_track:
                  uv2 = nxt[good]
                  p3 = xyz[good.ravel()]
                  okp, R, t, inl = solve_pnp_ransac(
                      p3, bearings_from_pixels(uv2.reshape(-1, 2), Ks),
                      iters=200, thresh_deg=2.0, min_inliers=8, seed=0)
                  if okp:
                      C = -R.T @ t
                      jump_ok = True
                      if last_C is not None:
                          dt = max(time.time() - last_t, 1e-3)
                          jump_ok = np.linalg.norm(C - last_C) / dt < a.max_speed
                      if jump_ok:
                          R_cur, t_cur = R, t
                          xyz = p3[inl]
                          uvp = uv2.reshape(-1, 2)[inl].reshape(-1, 1, 2)
                          prev_gray = gray
                          state = "TRACKING"
                          last_C, last_t = C, time.time()
          note, last_info = "", None
          if state != "TRACKING" and (i - last_try) < a.locate_every:
              # Not due for another attempt: keep the video moving.
              okl, info = False, {}
          elif state != "TRACKING":
              last_try = i
              okl, R, t, info = loc.locate(small, Ks)
              last_info = info
              # A scheduled re-anchor is only worth taking if it agrees with the
              # pose we already have. Localising is independent of the track, so
              # it corrects drift -- but it carries its own error (12.5 cm on
              # the first frame of the flythrough), and swallowing that whole
              # made the result worse than a longer interval. When we are
              # genuinely lost there is nothing to disagree with, so it is
              # accepted unconditionally.
              if okl and R_cur is not None and xyz is not None and \
                      len(xyz) >= a.min_track:
                  if np.linalg.norm((-R.T @ t) - (-R_cur.T @ t_cur)) > a.trust:
                      okl = False
                      state = "TRACKING"
              if okl and info.get("uv") is not None and len(info["uv"]) >= 6:
                  R_cur, t_cur = R, t
                  xyz = np.asarray(info["xyz"], np.float64)
                  uvp = np.asarray(info["uv"], np.float32).reshape(-1, 1, 2)
                  prev_gray = gray
                  state = "TRACKING"
                  last_C, last_t = -R.T @ t, time.time()
                  print(f"[LOC ] frame {i}: {info['inliers']}/{info['matches']}"
                        f" inliers, {len(xyz)} points carried forward")
              else:
                  xyz = None
          ms = (time.perf_counter() - t0) * 1000

          if R_cur is not None:
              C = -R_cur.T @ t_cur
              rpy = room_frame(R_cur, scene.up)
              height = float(C @ scene.up) - floor0
              rows.append([i, C[0], C[1], C[2], rpy[0], rpy[1], rpy[2],
                           1 if state == "TRACKING" else 0])
          else:
              C, rpy, height = None, (0, 0, 0), 0.0

          # Keep the LAST REAL RESULT on screen. Overwriting it with a
          # countdown on every skipped frame meant the panel only ever showed
          # "next attempt in N frames", so a failure never explained itself.
          if last_info is not None and not okl:
              m = int(last_info.get("matches", 0))
              inl = int(last_info.get("inliers", 0))
              if m < 15:
                  last_note = f"{m} matches - aim at a well-scanned wall"
              elif inl < 10:
                  last_note = f"{m} matches but no geometry - weak model here"
              else:
                  last_note = f"{m} matches: {last_info.get('why','')}"
          if state != "TRACKING":
              note = last_note

          if not a.headless:
              draw_panel(frame, C, rpy, state,
                         0 if xyz is None else len(xyz), ms, height, note)
              view = frame
              if not a.no_model_view:
                  # The model as the current pose sees it, beside the camera.
                  # When there is no pose yet this stays black with a label,
                  # which is itself the useful signal: nothing has been found.
                  if R_cur is not None and (i % 5 == 0 or model_img is None):
                      mw = 320
                      mh = int(round(loc.height * mw / float(loc.width)))
                      Km = loc.K.copy()
                      Km[0, :] *= mw / float(loc.width)
                      Km[1, :] *= mh / float(loc.height)
                      mi, mmask, _mz = scene.render(R_cur, t_cur, Km, mw, mh)
                      if mi is not None:
                          model_img = mi
                  if model_img is None:
                      panel = np.zeros((frame.shape[0], frame.shape[1] // 2, 3),
                                       np.uint8)
                      cv2.putText(panel, "model: no pose yet",
                                  (14, panel.shape[0] // 2),
                                  cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                                  (90, 90, 90), 1, cv2.LINE_AA)
                  else:
                      ph = frame.shape[0]
                      pw = int(round(model_img.shape[1] * ph /
                                     float(model_img.shape[0])))
                      panel = cv2.resize(model_img, (pw, ph))
                      cv2.putText(panel, "model from this pose", (12, 24),
                                  cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                                  (0, 200, 255), 1, cv2.LINE_AA)
                  view = np.hstack([frame, panel])
              cv2.imshow("Gaussian Splatting 6-DoF", view)
              k = cv2.waitKey(1) & 0xFF
              if k == ord("q"):
                  break
              if k == ord("r"):
                  xyz, R_cur, model_img = None, None, None
          elif R_cur is None and i % 30 == 0:
              print(f"  frame {i}: {last_note}")

          if a.record:
              if writer is None:
                  writer = cv2.VideoWriter(
                      a.record, cv2.VideoWriter_fourcc(*"mp4v"), 20.0,
                      (frame.shape[1], frame.shape[0]))
              writer.write(frame)

    except KeyboardInterrupt:
        # An mp4 only becomes readable when its index is written on close.
        # Killing the process left a file that no player or decoder can open,
        # which is a miserable way to lose a recording.
        print("\n[stop] interrupted — finalising the recording")
    finally:
        cap.release()
        if writer is not None:
            writer.release()
    if not a.headless:
        cv2.destroyAllWindows()
    if a.csv and rows:
        np.savetxt(a.csv, np.array(rows), delimiter=",",
                   header="frame,x,y,z,roll,pitch,yaw,tracking", comments="")
        print(f"[out ] {len(rows)} poses -> {a.csv}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
