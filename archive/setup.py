#!/usr/bin/env python3
"""
setup.py — pick the 3D coordinates of the ArUco markers inside a scan.

Writes markers.json, which main_tracker.py reads automatically. No more
copy-pasting arrays between files.

WORKFLOW
--------
1. Hang the four printed markers (aruco_marker_0..3.png) in the room.
   Put each one somewhere you can identify UNAMBIGUOUSLY in the scan --
   a poster corner, a shelf edge, a light switch. Blank wall is useless:
   you will not be able to tell where you hung it.

2. Run this script against the scan of THAT room:
       python setup.py --model Student_Lounge_point_cloud.ply

3. Shift + left click the four points, IN MARKER ID ORDER (0, 1, 2, 3).
   Click the CENTRE of each marker, since main_tracker.py uses marker
   centres. Close the window when done.

4. Check the printed distances against a tape measure. See SCALE below.

IMPORTANT
---------
Marker coordinates are only valid for the scan they were picked in.
A different scan of a different room has entirely unrelated coordinates.
markers.json records which model it came from, and main_tracker.py warns
if you point it at a different one.

The scan was made before you hung the markers, so the markers are not in
it. You are picking where the marker centre now sits. Your accuracy here
is a hard ceiling on pose accuracy -- a 5 cm error in a marker coordinate
is a 5 cm error the solver can never recover from.

SCALE
-----
Luma reconstructions come out in arbitrary units unless you set a
reference. If the printed distances disagree with a tape measure by a
constant factor, pass --scale to rescale the coordinates into metres,
or your camera positions will be systematically wrong -- which matters
if you are feeding them to a flight controller.
"""

from __future__ import annotations

import argparse
import datetime
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ply_loader import load_ply

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_MODEL = os.path.join(HERE, "Student_Lounge_point_cloud.ply")
MARKERS_FILE = os.path.join(HERE, "markers.json")


def pick_points(model_path, n_expected=4, max_radius=None, point_size=2.0):
    """Open the picking window and return the picked coordinates."""
    import open3d as o3d

    data = load_ply(model_path, shell_percentile=None, max_radius=max_radius,
                    want_faces=False, verbose=True)

    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(data["points"])
    if data["colors"] is not None:
        pcd.colors = o3d.utility.Vector3dVector(data["colors"])
    else:
        print("[WARN] this model has no colour — picking will be much harder")

    print()
    print("=" * 68)
    print("  3D POINT PICKER")
    print("=" * 68)
    print("  Mouse            rotate / pan / zoom")
    print("  SHIFT + L-CLICK  pick a point")
    print("  SHIFT + R-CLICK  undo the last pick")
    print(f"  Pick {n_expected} points IN MARKER ID ORDER: 0, 1, 2, 3")
    print("  Click the CENTRE of each marker.")
    print("  Close the window (X) when finished.")
    print("=" * 68)
    print()

    vis = o3d.visualization.VisualizerWithEditing()
    vis.create_window(window_name=f"Pick {n_expected} points — "
                                  f"{os.path.basename(model_path)}",
                      width=1280, height=800)
    vis.add_geometry(pcd)
    try:
        vis.get_render_option().point_size = point_size
    except Exception:
        pass
    vis.run()
    vis.destroy_window()

    idx = vis.get_picked_points()
    pts = np.asarray(pcd.points)
    return np.array([pts[i] for i in idx], dtype=float)


def report(points):
    """Print coordinates and pairwise distances."""
    print()
    print("  picked coordinates:")
    for i, p in enumerate(points):
        print(f"    ID {i}:  [{p[0]:9.4f}, {p[1]:9.4f}, {p[2]:9.4f}]")

    n = len(points)
    if n >= 2:
        print()
        print("  pairwise distances (model units):")
        for i in range(n):
            for j in range(i + 1, n):
                d = float(np.linalg.norm(points[i] - points[j]))
                print(f"    ID {i} <-> ID {j} : {d:7.3f}")
        print()
        print("  Measure one of these in the real room. If the model is not")
        print("  metric, re-run with --scale <real/model> to correct it.")


def save(points, model_path, path=MARKERS_FILE, scale=1.0):
    payload = {
        "model": os.path.basename(model_path),
        "picked_utc": datetime.datetime.now(datetime.timezone.utc)
                              .strftime("%Y-%m-%dT%H:%M:%SZ"),
        "scale_applied": scale,
        "units": "metres" if scale != 1.0 else "model units (unverified)",
        "points": {str(i): [float(v) for v in p] for i, p in enumerate(points)},
    }
    with open(path, "w") as f:
        json.dump(payload, f, indent=2)
    return path


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default=DEFAULT_MODEL,
                    help="PLY to pick in (default: %(default)s)")
    ap.add_argument("--n", type=int, default=4, help="how many markers")
    ap.add_argument("--out", default=MARKERS_FILE)
    ap.add_argument("--scale", type=float, default=1.0,
                    help="multiply coordinates by this (real/model ratio)")
    ap.add_argument("--max-radius", type=float, default=None,
                    help="cull points beyond this radius (use ~12 for raw splats)")
    ap.add_argument("--point-size", type=float, default=2.0)
    args = ap.parse_args()

    if not os.path.exists(args.model):
        print(f"[ERROR] model not found: {args.model}")
        avail = [f for f in os.listdir(HERE) if f.endswith(".ply")]
        if avail:
            print("        available .ply files here:")
            for a in avail:
                print(f"          {a}")
        return 1

    try:
        points = pick_points(args.model, args.n, args.max_radius, args.point_size)
    except ImportError:
        print("[ERROR] open3d is not installed.")
        return 1

    if len(points) == 0:
        print("[ERROR] no points were picked — nothing written.")
        return 1

    if args.scale != 1.0:
        print(f"\n[INFO] applying scale factor {args.scale}")
        points = points * args.scale

    report(points)

    if len(points) != args.n:
        print()
        print(f"[WARN] expected {args.n} points but got {len(points)}.")
        print("[WARN] main_tracker.py maps index -> ArUco ID, so a wrong count")
        print("[WARN] or wrong order silently produces garbage poses.")
        ans = input("       Save anyway? [y/N] ").strip().lower()
        if ans != "y":
            print("       Not saved. Re-run and pick in ID order 0,1,2,3.")
            return 1

    out = save(points, args.model, args.out, args.scale)
    print()
    print(f"[OK] wrote {out}")
    print(f"     main_tracker.py will use these automatically.")
    print()
    print("     Next:")
    print(f"       python main_tracker.py --model {os.path.basename(args.model)} --check-markers")
    print("     or, for the occlusion-correct view, point it at the mesh export")
    print("     of the SAME scan.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
