#!/usr/bin/env python3
"""
check_scan.py — qualify a new room scan before you trust it.

Why this exists
---------------
A new Luma export is not a drop-in replacement for the old one. Photogrammetry
recovers a scene only up to scale, and every export gets a different one: two
scans of the SAME room in this project came out 3.46 and 8.20 units tall, a
factor of 2.4 apart. Nothing in the file says which is right. If you point the
tracker at a new model with the old flags, every distance it reports is wrong
by a factor nobody measured, and it will not look wrong -- it will look like
tracking that drifts.

So before a new scan is used, four things have to be established, and all four
are measurements rather than opinions:

  1. Which way is up. Luma orients an export by the capture pose, so the
     vertical is typically 13-32 degrees off the nearest coordinate axis.
  2. What one unit is worth in metres. This needs one hand-measured
     wall-to-wall distance -- there is no way to get it from the file.
  3. Whether the scan agrees with the room you measured, on the axis you did
     NOT use to set the scale. This is the only independent check available,
     and it is what catches a wrong `up` or a badly cropped scan.
  4. How much of the room's height was actually captured. The previous scan
     reached 1.86 m of a 2.65 m room; the missing top 30% is why looking up
     lost tracking (2% usable views at +45 deg pitch).

This script reports all four and prints the exact command line to use.

Usage
-----
    # If you have not measured the room yet -- raw geometry and ratios only.
    python3 check_scan.py --model my_room.ply

    # Proper check. --room-width is a HAND MEASUREMENT, wall to wall, of the
    # longer horizontal dimension of the room you scanned.
    python3 check_scan.py --model my_room.ply \
        --room-width 2.927 --room-height 2.65

    # If you measured both floor dimensions, pass the second one too and the
    # script will check the model against it independently.
    python3 check_scan.py --model my_room.ply \
        --room-width 2.927 --room-length 2.696 --room-height 2.65
"""

from __future__ import annotations

import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from ply_loader import load_ply, read_header
from build_feature_map import estimate_up, basis_from_up

# Benchmarks from the previous scan (gs_Idan_room_updated2.ply), recorded in
# HANDOFF.md. Printed alongside the new numbers so "did the rescan help?" is
# answerable rather than a matter of impression.
OLD = {
    "name": "previous scan",
    "reach_m": 1.86,
    "room_h": 2.65,
    "coverage": 0.702,
    "plan": (2.65, 2.93),
    "measured_plan": (2.696, 2.927),
}


def _room_top(h, bins=60):
    """
    Where the room ends, and whether a ceiling was actually captured.

    Mirrors `_room_top` in gaussian_tracker.py deliberately -- this script
    must report the SAME number the tracker will act on, so the logic is
    duplicated rather than imported (importing gaussian_tracker would drag in
    the whole tracking stack, including open3d).

    The 99th percentile is the obvious choice and the wrong one when the
    ceiling is missing: with nothing up there the top of the histogram is a
    thin tail of stragglers, not a surface.
    """
    top = float(np.percentile(h, 99.9))
    if top <= 0:
        return 1.0, False
    edges = np.linspace(0.0, top, bins + 1)
    dens = np.histogram(h, edges)[0] / max(len(h), 1)
    mid = dens[(edges[:-1] > 0.15 * top) & (edges[:-1] < 0.75 * top)]
    if not len(mid) or np.median(mid) <= 0:
        return top, False
    idx = np.where(dens >= 0.25 * np.median(mid))[0]
    end = float(edges[idx[-1] + 1]) if len(idx) else top
    slab = 0.06 * top
    ceiling = float(((h > end - slab) & (h < end + slab)).mean())
    floor = float((h < slab).mean())
    return end, ceiling > 0.4 * floor


def rule(title=""):
    print("\n" + "=" * 72)
    if title:
        print(f" {title}")
        print("=" * 72)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="the new .ply")
    ap.add_argument("--room-width", type=float, default=None,
                    help="HAND-MEASURED longer floor dimension, in metres. "
                         "This sets the scale; without it nothing metric can "
                         "be reported.")
    ap.add_argument("--room-length", type=float, default=None,
                    help="hand-measured SHORTER floor dimension, in metres. "
                         "Optional, and the single most useful check there "
                         "is: the model must reproduce it independently.")
    ap.add_argument("--room-height", type=float, default=None,
                    help="hand-measured floor-to-ceiling height, in metres.")
    ap.add_argument("--max-points", type=int, default=400000,
                    help="subsample for speed; the statistics used here are "
                         "percentiles and are stable under subsampling.")
    args = ap.parse_args()

    if not os.path.exists(args.model):
        print(f"[ERROR] no such file: {args.model}")
        return 1

    # ---- what kind of file is this ----------------------------------------
    rule(f"SCAN REPORT — {os.path.basename(args.model)}")
    elements, _off, fmt = read_header(args.model)
    for el in elements:
        pn = [p["name"] for p in el["props"]]
        shown = ", ".join(pn[:8]) + (f", ... (+{len(pn)-8} more)" if len(pn) > 8 else "")
        print(f"  element {el['name']:<8} {el['count']:>10,}   [{shown}]")
    print(f"  format: {fmt}")
    print(f"  size:   {os.path.getsize(args.model)/1e6:.1f} MB")

    g = load_ply(args.model, max_points=args.max_points, verbose=False)
    P = np.asarray(g["points"], float)
    print(f"  kind:   {g['kind']}   points used: {len(P):,}"
          + (f"   (dropped {g['n_dropped']:,} as background shell)"
             if g.get("n_dropped") else ""))

    # ---- 1. which way is up ------------------------------------------------
    rule("1. UP AXIS")
    est = estimate_up(P, verbose=False)
    up = est["up"]
    ax = int(np.argmax(np.abs(up)))
    sign = "+" if up[ax] > 0 else "-"
    tilt = np.degrees(np.arccos(np.clip(abs(up[ax]), -1, 1)))
    print(f"  estimated up   : {np.round(up, 4)}")
    print(f"  nearest axis   : {sign}{'XYZ'[ax]}   (tilted {tilt:.1f} deg off it)")
    if tilt > 35:
        print("  [WARN] That is a large tilt. estimate_up finds the direction of")
        print("         SMALLEST extent, which is 'up' only for a room that is")
        print("         wider than it is tall. If the scan is a narrow corridor,")
        print("         or mostly one wall, this can pick a horizontal direction.")
        print("         Check the view looks upright; if not, pass --up explicitly.")
    else:
        print("  Looks plausible. estimate_up is used automatically; --up is only")
        print("  needed if the virtual view comes out rotated.")

    # ---- 2/3. scale and the independent cross-check ------------------------
    e0, e1, _ = basis_from_up(up)
    rel = P - est["floor_point"]
    ea = float(np.percentile(rel @ e0, 99) - np.percentile(rel @ e0, 1))
    eb = float(np.percentile(rel @ e1, 99) - np.percentile(rel @ e1, 1))
    span, short = max(ea, eb), min(ea, eb)
    h = rel @ up
    h = h - np.percentile(h, 1)
    top, ceiling_present = _room_top(h)

    rule("2. RAW GEOMETRY (model units — meaningless until scaled)")
    print(f"  floor plan     : {short:.3f} x {span:.3f} units  "
          f"(ratio {span/max(short,1e-9):.3f})")
    print(f"  height to top  : {top:.3f} units")
    print(f"  ceiling slab   : {'PRESENT' if ceiling_present else 'ABSENT'}")
    if not ceiling_present:
        print("  [WARN] No dense slab at the top. Height is therefore a WEAK")
        print("         scale reference — do not scale by height. Measure a")
        print("         wall-to-wall distance and use --room-width.")

    if args.room_width is None:
        rule("VERDICT")
        print("  Cannot go further without a hand measurement.")
        print()
        print("  Measure the LONGER floor dimension of the room, wall to wall,")
        print("  with a tape measure, then run:")
        print()
        print(f"    python3 check_scan.py --model {os.path.basename(args.model)} \\")
        print("        --room-width <metres> --room-length <metres> "
              "--room-height <metres>")
        print()
        print("  There is no way to recover absolute scale from the file alone.")
        return 0

    scale = args.room_width / span
    rule("3. SCALED, AND CROSS-CHECKED")
    print(f"  1 unit         = {scale:.4f} m   (from --room-width "
          f"{args.room_width:.3f})")
    plan_short = short * scale
    print(f"  floor plan     : {plan_short:.3f} x {args.room_width:.3f} m")

    ok_plan = None
    if args.room_length:
        err = abs(plan_short - args.room_length) / args.room_length
        ok_plan = err < 0.05
        print(f"  you measured   : {args.room_length:.3f} m on that axis")
        print(f"  disagreement   : {err*100:.1f}%   "
              f"{'OK' if ok_plan else '<-- PROBLEM'}")
        if not ok_plan:
            print("  [WARN] The model does not reproduce your own measurement on")
            print("         the axis that did NOT set the scale. Something is")
            print("         wrong: most likely the up axis, or the scan is")
            print("         cropped, or the two measurements are of different")
            print("         axes. Do not track with this until it resolves.")
    else:
        print("  (pass --room-length to check this axis independently — it is")
        print("   the only cross-check available and worth the tape measure)")

    reach = top * scale
    rule("4. HEIGHT COVERAGE")
    print(f"  scan reaches   : {reach:.2f} m")
    if args.room_height:
        cov = reach / args.room_height
        miss = max(0.0, args.room_height - reach)
        print(f"  your room is   : {args.room_height:.2f} m")
        print(f"  captured       : {cov*100:.0f}%   (missing the top "
              f"{miss:.2f} m)")
        if reach > args.room_height * 1.05:
            print("  [WARN] The model is TALLER than the room you measured.")
            print("         Either --room-width is wrong or the up axis is.")
        print()
        print(f"  {OLD['name']}: reached {OLD['reach_m']:.2f} m of "
              f"{OLD['room_h']:.2f} m = {OLD['coverage']*100:.0f}%")
        if cov > OLD["coverage"] + 0.03:
            print(f"  --> BETTER than the previous scan by "
                  f"{(cov-OLD['coverage'])*100:.0f} points. Looking up should")
            print("      cost you less tracking than it used to.")
        elif cov < OLD["coverage"] - 0.03:
            print(f"  --> WORSE than the previous scan by "
                  f"{(OLD['coverage']-cov)*100:.0f} points.")
            print("      Consider rescanning with the phone held higher and")
            print("      angled up; the ceiling is what is missing.")
        else:
            print("  --> About the same as the previous scan.")
        if cov < 0.85:
            print()
            print("  Practical consequence, measured on the previous scan:")
            print("    pitch   0 deg -> 77% of views usable")
            print("    pitch +30 deg -> 33%")
            print("    pitch +45 deg ->  2%")
            print("  Keep the camera level or angled slightly down.")

    # ---- what to run -------------------------------------------------------
    rule("WHAT TO RUN")
    m = os.path.basename(args.model)
    hh = args.room_height if args.room_height else 2.65
    print("  1. This scan replaces the old one, so the keyframe store built")
    print("     against the old model is invalid. Retire it:")
    print()
    print("       mv keyframes.npz keyframes.old.npz")
    print()
    print("  2. First session on a new model must align by hand:")
    print()
    print(f"     python3 gaussian_tracker.py \\")
    print(f"         --model {m} \\")
    print(f"         --camera <index or http://127.0.0.1:8080/video> \\")
    print(f"         --align --room-width {args.room_width:g} --room-height {hh:g}")
    print()
    print("     Walk the whole room, look in every direction, quit with 'q'")
    print("     (NOT the window X) so the store is written.")
    print()
    print("  3. Later sessions can drop --align, but keep --room-width and")
    print("     --room-height: they are not stored in the model and the scale")
    print("     is recomputed from them every run.")

    bad = (ok_plan is False)
    rule("BOTTOM LINE")
    if bad:
        print("  NOT READY. The cross-check failed — see section 3.")
    else:
        print("  Geometry looks self-consistent. Proceed, but treat the first")
        print("  live session as a measurement: watch whether the reported")
        print("  position matches where you are actually standing.")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
