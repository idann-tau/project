#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
localize.py — one command, from the project root.

    python3 localize.py real_flight.MP4
    python3 localize.py real_flight.MP4 --video-out run.mp4
    python3 localize.py full_room_test.MP4 --every 4
    python3 localize.py check3.MP4 --truth 1.556 1.534 0.584
    python3 localize.py real_flight.MP4 --no-show --log out.csv

`--video-out` shows the live window as usual and then writes the annotated
file once the run finishes. Press q in the window to stop early; whatever ran
is still written.

Why this file exists
--------------------
The localiser lives in the handoff folder and expects to be run from inside
it, with the video sitting in `videos/idan/` and a config file naming the
model, the calibration and the solver. That is four things to get right
before anything runs, and getting any one of them wrong fails in a way that
looks like a result: the wrong calibration does not raise, it just returns
confident wrong numbers.

So this wrapper takes the one thing that actually varies -- which video --
and fills in the rest from the project root. Any flag it does not recognise
is handed straight to the real program, so `--every`, `--no-show`, `--log`,
`--truth`, `--start`, `--max-frames` all work exactly as before.

It copies nothing and moves nothing. The config it writes names absolute
paths, so the video can sit anywhere.
"""

from __future__ import annotations

import glob
import json
import os
import re
import subprocess
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))

# Which camera recorded what. Getting this wrong is silent, so it is a table
# rather than a default: the phone and the drone have different intrinsics
# and nothing downstream can tell that the wrong one was used.
CALIBS = {
    "neo": "calib/neo_onboard_idan.npz",      # the drone's own recordings
    "phone": None,                            # resolved against the root
}


def find_localizer():
    """The handoff folder, whatever it is called this week."""
    for p in sorted(glob.glob(os.path.join(ROOT, "*", "localizer")), reverse=True):
        if os.path.isfile(os.path.join(p, "code", "run.py")):
            return p
    for p in sorted(glob.glob(os.path.join(ROOT, "**", "localizer"),
                              recursive=True), reverse=True):
        if os.path.isfile(os.path.join(p, "code", "run.py")):
            return p
    return None


def find_video(name):
    if os.path.isfile(name):
        return os.path.abspath(name)
    cand = os.path.join(ROOT, name)
    if os.path.isfile(cand):
        return cand
    hits = glob.glob(os.path.join(ROOT, "**", name), recursive=True)
    return os.path.abspath(hits[0]) if hits else None


def main():
    argv = sys.argv[1:]
    if not argv or argv[0] in ("-h", "--help"):
        print(__doc__)
        print("  videos in the project root:")
        for f in sorted(glob.glob(os.path.join(ROOT, "*.MP4")) +
                        glob.glob(os.path.join(ROOT, "*.mp4")) +
                        glob.glob(os.path.join(ROOT, "*.MOV"))):
            print(f"    {os.path.basename(f)}")
        return 0

    video, passthrough = argv[0], argv[1:]

    loc = find_localizer()
    if loc is None:
        print("[ERROR] could not find the localiser (a folder with "
              "code/run.py under a 'localizer' directory).")
        return 1

    src = find_video(video)
    if src is None:
        print(f"[ERROR] cannot find {video!r} in {ROOT} or below it.")
        return 1

    model = os.path.join(ROOT, "room.json")
    if not os.path.isfile(model):
        model = os.path.join(loc, "models", "idan_room", "room.json")
    calib = os.path.join(ROOT, "camera_calibration_neo.npz")
    if not os.path.isfile(calib):
        calib = os.path.join(loc, "calib", "neo_onboard_idan.npz")

    cfg = {
        "title": f"{os.path.basename(src)}  |  {os.path.basename(model)}",
        "video": src,
        "model": model,
        "calib": calib,
        "solver": os.path.join(loc, "code", "idan"),
        # The bed and the mattress are covered by a duvet and the desk and
        # nightstand are buried under things, so their edges are not lines in
        # the picture. They stay in the model -- they are drawn, and they are
        # real -- but they neither name a rectangle nor pull on the fit.
        "detector_skip": ["bed", "mattress", "desk", "nightstand"],
        "edge_skip": ["bed", "mattress"],
        "options": {},
    }
    out = os.path.join(loc, "configs", "_from_root.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2, ensure_ascii=False)

    # --video-out is ours, not the localiser's: pull it out before passing on
    vout = None
    if "--video-out" in passthrough:
        i = passthrough.index("--video-out")
        vout = passthrough[i + 1] if i + 1 < len(passthrough) else "run.mp4"
        passthrough = passthrough[:i] + passthrough[i + 2:]

    logpath = None
    if "--log" in passthrough:
        logpath = passthrough[passthrough.index("--log") + 1]
    elif vout:
        # Watch it live AND get the video. The window is the point of
        # watching, so --video-out does not silence it; the file is written
        # from the log once the run ends, in a second pass over the clip.
        # One log per video. A single shared name meant the drawing step
        # could read the log of a DIFFERENT clip: the poses were valid, just
        # from somewhere else, so the live run looked right and the exported
        # file had the model scattered across the picture.
        stem = re.sub(r"[^A-Za-z0-9_.-]", "_",
                      os.path.splitext(os.path.basename(src))[0])
        logpath = os.path.join("results", f"_{stem}.csv")
        passthrough += ["--log", logpath]

    print(f"  video : {os.path.relpath(src, ROOT)}")
    print(f"  model : {os.path.relpath(model, ROOT)}")
    print(f"  calib : {os.path.relpath(calib, ROOT)}")
    print()
    cmd = [sys.executable, os.path.join("code", "run.py"),
           os.path.join("configs", "_from_root.json")] + passthrough
    rc = subprocess.call(cmd, cwd=loc)
    if vout:
        full = logpath if os.path.isabs(logpath) else os.path.join(loc, logpath)
        # Draw at the same spacing the run used, so the file shows exactly
        # the frames that were actually solved -- a denser video would be
        # padding with frames nobody looked at.
        ev = 1
        if "--every" in passthrough:
            try:
                ev = max(1, int(passthrough[passthrough.index("--every") + 1]))
            except (ValueError, IndexError):
                ev = 1
        render_video(src, full, os.path.join(ROOT, vout), model, calib, every=ev)
    return rc


def R_from_ypr(yaw, pitch, roll):
    """
    Rebuild the rotation matrix from the three angles in the log.

    `roll` in this project is asin of the vertical component of the camera's
    RIGHT axis, which is not the same as the angle you would rotate by about
    the viewing axis: the two are related by sin(roll) = sin(theta)*cos(pitch).
    Reconstructing naively ignores the cos(pitch) and the error grows with
    pitch -- it was 80 degrees in the worst case before this was fixed. With
    the factor in place the round trip through `pose_6dof` is exact.
    """
    import math
    import numpy as np
    y, p, r = map(math.radians, (yaw, pitch, roll))
    cy, sy, cp, sp = math.cos(y), math.sin(y), math.cos(p), math.sin(p)
    fwd = np.array([cp * cy, cp * sy, sp])
    h = np.array([-sy, cy, 0.0])
    u = np.array([-sp * cy, -sp * sy, cp])
    th = math.asin(max(-1.0, min(1.0, math.sin(r) / max(cp, 1e-9))))
    # TWO rotations give the same yaw, pitch and roll.
    #
    # `pose_6dof` takes pitch and roll through asin, which cannot tell an
    # angle from 180 minus it, so the three logged numbers do not determine
    # the matrix: the two candidates differ by a half turn and BOTH read back
    # as the same triple. Picking blindly is a coin flip, and the wrong side
    # reprojects the model into nonsense while every number on screen still
    # looks right -- which is exactly how the first exported video came out.
    #
    # The physical test settles it: the camera's own "down" axis has to point
    # downwards in the room. A camera for which it points at the ceiling is
    # upside down, which a hand-held phone or a flying drone is not.
    best = None
    for sgn in (1.0, -1.0):
        right = sgn * math.cos(th) * h + math.sin(th) * u
        down = np.cross(fwd, right)
        if best is None or down[2] < best[0]:
            best = (down[2], np.stack([right, down, fwd]))
    return best[1]


def render_video(src, logpath, out, model_path, calib_path, every=4):
    """
    Draw the model over the clip, using the pose the run logged per frame.

    The localiser's own --snap only writes a frame when it has a canvas, so
    assembling those gives a video with holes in it. Reading the log and
    drawing here covers every frame, including the ones with no pose -- and
    those are the interesting ones.
    """
    import csv
    import cv2
    import numpy as np
    sys.path.insert(0, os.path.join(ROOT, "new solver"))
    sys.path.insert(0, ROOT)
    from room_model import RoomModel, draw_6dof
    import live_track as lt

    if not os.path.isfile(logpath):
        print(f"[WARN] no log at {logpath}; cannot draw the video")
        return
    m = RoomModel.load(model_path)
    cal = np.load(calib_path)
    K = np.array(cal["K"], float)
    dist = np.array(cal["dist"], float).ravel()
    rows = {int(r["frame"]): r for r in csv.DictReader(open(logpath))}
    cap = cv2.VideoCapture(src)
    # Does this log actually belong to this clip? A pose log from another
    # video reprojects to nonsense, and nonsense that looks deliberate.
    nvid = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
    if rows and nvid and max(rows) > nvid + 2:
        print(f"[ERROR] {os.path.basename(logpath)} mentions frame "
              f"{max(rows)} but {os.path.basename(src)} has {nvid}. "
              f"That log is from a different video — not drawing.")
        cap.release()
        return
    # ...and the other direction, which is NOT a different video but is just
    # as wrong. A LIVE log counts the frames the loop managed to PROCESS, not
    # the frames of the recording: 647 rows against a 3367-frame file means it
    # kept roughly one in five. Lining those numbers up with video frames
    # draws every overlay on the wrong picture, and the result looks
    # deliberate. There is no safe way to guess the mapping, so refuse.
    if rows and nvid and max(rows) < nvid * 0.9:
        print(f"[ERROR] {os.path.basename(logpath)} only goes up to frame "
              f"{max(rows)} but {os.path.basename(src)} has {nvid}. That log "
              f"counts PROCESSED frames, not video frames, so the two cannot "
              f"be lined up — not drawing.\n"
              f"        Re-run the localizer over the recording instead:\n"
              f"        python code/run.py <config> --source <mp4> --calib <npz> "
              f"--video-out out.mp4")
        cap.release()
        return
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
    vw = None
    n = drawn = 0
    track = []
    print(f"  drawing the video ({total // max(every,1)} frames) — "
          f"do not interrupt, the file is only playable once it is closed")
    try:
      while True:
          ok, f = cap.read()
          if not ok:
              break
          n += 1
          if (n - 1) % every:
              continue
          r = rows.get(n)
          vis, mode = f, "no pose"
          if r and r.get("x") not in ("", "nan", None):
              C = np.array([float(r["x"]), float(r["y"]), float(r["z"])])
              R = R_from_ypr(float(r["yaw"]), float(r["pitch"]), float(r["roll"]))
              t = -R @ C
              mode = r.get("mode", "")
              if mode.startswith("TRACK") or mode in ("SEARCH", "FOUND AGAIN"):
                  vis = m.overlay(f, R, t, K, dist)
                  track.append(C[:2])
                  drawn += 1
              vis = draw_6dof(vis, R, t)
              if track:
                  pv = lt.plan_view(m, track, R, t, size=230)
                  lt.paste(vis, pv, vis.shape[1] - pv.shape[1] - 12,
                           vis.shape[0] - pv.shape[0] - 12)
          col = ((120, 240, 120) if mode.startswith("TRACK") else
                 (80, 200, 255) if mode == "MOTION ONLY" else (80, 80, 255))
          lt.status_bar(vis, f"frame {n}   {mode}   "
                             f"{r.get('edges','') if r else ''} edges", col)
          s = 1280 / vis.shape[1]
          small = cv2.resize(vis, (1280, int(vis.shape[0] * s) // 2 * 2),
                             interpolation=cv2.INTER_AREA)
          if vw is None:
              fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
              vw = cv2.VideoWriter(out, cv2.VideoWriter_fourcc(*"mp4v"),
                                   max(2.0, fps / every),
                                   (small.shape[1], small.shape[0]))
          vw.write(small)
    except KeyboardInterrupt:
        print("\n  interrupted — closing the file so what was drawn is playable")
    finally:
        cap.release()
        if vw is not None:
            vw.release()
    print(f"\n  wrote {os.path.relpath(out, ROOT)} — "
          f"{n // every} frames, the model drawn on {drawn} of them")


if __name__ == "__main__":
    sys.exit(main())
