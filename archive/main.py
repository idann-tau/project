#!/usr/bin/env python3
"""
main.py — one entry point for the whole project.

Give it a scan and it will validate the model, check the renderer, build the
localisation map and start tracking, in order, stopping at the first thing
that actually fails.

    python main.py all --model Student_Lounge_full_mesh.ply

Individual stages:

    python main.py info    --model X.ply    what is in this file
    python main.py check   --model X.ply    can the renderer aim a camera
    python main.py map     --model X.ply    build the feature map (~5 min)
    python main.py track                    live markerless tracking
    python main.py verify                   solver + reduction self-tests
    python main.py markers --model X.ply    the ArUco route instead

Each stage prints the underlying command it runs, so anything can also be run
by hand.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
PY = sys.executable

DEFAULT_MODEL = os.path.join(HERE, "Student_Lounge_full_mesh.ply")
FEATURE_MAP = os.path.join(HERE, "feature_map.npz")


# ══════════════════════════════════════════════════════════════════════
# helpers
# ══════════════════════════════════════════════════════════════════════

def hdr(title):
    print()
    print("=" * 72)
    print(f"  {title}")
    print("=" * 72)


def run(cmd, why=None):
    """Run a stage as a subprocess so each one stays independently runnable."""
    if why:
        print(f"  {why}")
    print(f"  $ {' '.join(os.path.basename(c) if c == PY else c for c in cmd)}")
    print()
    t0 = time.perf_counter()
    rc = subprocess.call(cmd, cwd=HERE)
    dt = time.perf_counter() - t0
    print()
    if rc == 0:
        print(f"  [ok] finished in {dt:.1f}s")
    else:
        print(f"  [FAILED] exit code {rc} after {dt:.1f}s")
    return rc == 0


def need_model(path):
    if os.path.exists(path):
        return True
    print(f"  [ERROR] model not found: {path}")
    plys = sorted(f for f in os.listdir(HERE) if f.lower().endswith(".ply"))
    if plys:
        print("  .ply files in this folder:")
        for p in plys:
            mb = os.path.getsize(os.path.join(HERE, p)) / 1e6
            print(f"      {p}  ({mb:.0f} MB)")
    return False


# ══════════════════════════════════════════════════════════════════════
# stages
# ══════════════════════════════════════════════════════════════════════

def stage_env():
    """Report the interpreter and the packages that matter."""
    hdr("ENVIRONMENT")
    print(f"  python     : {sys.version.split()[0]}")
    print(f"  executable : {sys.executable}")
    in_venv = "venv" in sys.executable.lower() or hasattr(sys, "real_prefix") \
        or (hasattr(sys, "base_prefix") and sys.base_prefix != sys.prefix)
    print(f"  virtualenv : {'yes' if in_venv else 'NO — see the warning below'}")

    ok = True
    for mod in ("numpy", "cv2", "open3d", "sympy"):
        try:
            m = __import__(mod)
            print(f"  {mod:<10} : {getattr(m, '__version__', '?')}")
        except ImportError:
            print(f"  {mod:<10} : MISSING")
            if mod in ("numpy", "cv2"):
                ok = False

    if not in_venv:
        print()
        print("  [WARN] This does not look like the project venv. On Windows,")
        print("         'python3' often resolves to a different install than")
        print("         the one you activated. Prefer:")
        print("             .\\venv\\Scripts\\Activate.ps1")
        print("             python main.py ...")
    return ok


def stage_info(model):
    hdr("MODEL")
    if not need_model(model):
        return False
    sys.path.insert(0, HERE)
    from ply_loader import load_ply
    import numpy as np

    d = load_ply(model, shell_percentile=None, want_faces=True, verbose=True)
    P = d["points"]
    # Which export is this? The distinction matters and is invisible in a
    # viewer: a Gaussian Splat export carries scale/rotation/opacity per
    # Gaussian, a Scene/PLY export has baked those away into plain geometry.
    from ply_loader import read_header
    els, _off, _fmt = read_header(model)
    vprops = {p["name"] for p in next(e for e in els if e["name"] == "vertex")["props"]
              if not p["list"]}
    is_splat = all(any(p.startswith(k) for p in vprops)
                   for k in ("scale", "rot", "opacity", "f_dc"))

    print()
    print(f"  kind        : {d['kind']}")
    print(f"  faces       : {'yes' if d['faces'] is not None else 'NO'}")
    print(f"  colour      : {'yes' if d['colors'] is not None else 'NO'}")
    print(f"  export type : {'RAW GAUSSIAN SPLAT' if is_splat else 'Scene/PLY (geometry only)'}")
    print(f"  usable for  : "
          + ("mapping, tracking, and the Gaussian pipeline" if is_splat
             else ("mapping and tracking (NOT the Gaussian pipeline)"
                   if d["faces"] is not None else "picking ArUco markers only")))
    if not is_splat:
        missing = [k for k in ("scale", "rot", "opacity", "f_dc")
                   if not any(p.startswith(k) for p in vprops)]
        print(f"                (missing {', '.join(missing)} — download the")
        print("                 'Gaussian Splat' export instead)")

    from build_feature_map import detect_up_axis
    # A raw splat still carries Luma's environment shell out at a huge radius.
    # Measuring the room with that included reports a 100-metre ceiling and
    # picks the wrong up axis, so cull to the core first.
    if is_splat:
        c0 = np.median(P, axis=0)
        r = np.linalg.norm(P - c0, axis=1)
        keep = r <= np.percentile(r, 90)
        print(f"  shell cull  : kept {keep.sum():,} of {len(P):,} "
              f"(radius <= {np.percentile(r, 90):.1f})")
        P = P[keep]
    ax, floor, ceil = detect_up_axis(P)
    print(f"  up axis     : {'XYZ'[ax]}")
    print(f"  floor/ceil  : {floor:.2f} / {ceil:.2f}  (height {ceil-floor:.2f})")
    plan = [a for a in range(3) if a != ax]
    span = [float(np.percentile(P[:, a], 97) - np.percentile(P[:, a], 3))
            for a in plan]
    print(f"  floor area  : {span[0]:.1f} x {span[1]:.1f}")

    print()
    if d["faces"] is None:
        print("  [WARN] no faces. Ray casting needs a mesh — use the *_full_mesh")
        print("         export for mapping and tracking. A point cloud is only")
        print("         needed for picking ArUco markers.")
        return False
    if d["colors"] is None:
        print("  [WARN] no colour. Feature matching will be much weaker.")
    if ceil - floor > 5.0:
        print("  [WARN] the model looks unusually tall. If this is a raw")
        print("         Gaussian Splatting export it still carries the")
        print("         background shell; prefer a cleaned Scene/PLY export.")
    return True


def stage_check(model):
    hdr("RENDERER SANITY CHECK")
    if not need_model(model):
        return False
    return run([PY, "o3d_camera.py", "--model", model],
               "Confirms the renderer actually aims the camera where told.")


def stage_map(model, force=False, extra=None):
    hdr("BUILDING THE FEATURE MAP")
    if not need_model(model):
        return False
    if os.path.exists(FEATURE_MAP) and not force:
        mb = os.path.getsize(FEATURE_MAP) / 1e6
        age = (time.time() - os.path.getmtime(FEATURE_MAP)) / 3600
        print(f"  a map already exists ({mb:.0f} MB, {age:.1f} h old)")
        print("  skipping — pass --force to rebuild")
        return True
    cmd = [PY, "build_feature_map.py", "--model", model]
    if extra:
        cmd += extra
    return run(cmd, "Renders the model from ~960 viewpoints. Takes a few minutes.")


def stage_track(extra=None):
    hdr("LIVE TRACKING")
    if not os.path.exists(FEATURE_MAP):
        print("  [ERROR] no feature map. Run:  python main.py map --model X.ply")
        return False
    cmd = [PY, "markerless_tracker.py"]
    if extra:
        cmd += extra
    print("  Click the window before using keys.")
    print("  q quit | f flip convention | r relocalise | space print pose")
    return run(cmd)


def stage_markers(model):
    hdr("ARUCO ROUTE")
    if not need_model(model):
        return False
    print("  Note: markers are a fallback. The markerless route is preferred.")
    print()
    ok = run([PY, "qr.py"], "Generates the four marker images to print.")
    if not ok:
        return False
    ok = run([PY, "setup.py", "--model", model],
             "Pick the marker centres, in ID order 0,1,2,3.")
    if not ok:
        return False
    return run([PY, "main_tracker.py", "--model", model, "--check-markers"])


def stage_gauss(model):
    """The Gaussian-native route: no SIFT, no rendered images at run time."""
    hdr("GAUSSIAN FEATURE PIPELINE")
    if not need_model(model):
        return False
    print("  Needs a RAW Gaussian Splat export — the one carrying scale,")
    print("  rotation and opacity. A Scene/PLY mesh export will not work.")
    return run([PY, "gaussian_features.py", "--selftest", "--model", model])


def stage_calib(extra=None):
    """Measure the camera. Everything downstream depends on this."""
    hdr("CAMERA CALIBRATION")
    cmd = [PY, "calibrate_camera.py"]
    if extra:
        cmd += extra
    print("  Hold a chessboard at varied angles, distances and screen")
    print("  positions. Views are captured automatically.")
    return run(cmd)


def stage_gtrack(model, extra=None):
    """Live tracking with no markers, no SIFT, no rendered images."""
    hdr("GAUSSIAN TRACKER (no markers, no SIFT)")
    if not need_model(model):
        return False
    cmd = [PY, "gaussian_tracker.py", "--model", model]
    if extra:
        cmd += extra
    print("  Pass --start X Y Z YAW if you know roughly where the camera")
    print("  begins; blind global search is the weak part of this pipeline.")
    return run(cmd)


def stage_verify():
    hdr("SOLVER VERIFICATION")
    all_ok = True
    all_ok &= run([PY, "wedge_fast.py", "--selftest"],
                  "Stage 1: the fast coefficient template matches sympy exactly.")
    all_ok &= run([PY, "wedge_action.py", "--selftest"],
                  "Stage 2: the action-matrix solver against known ground truth.")
    all_ok &= run([PY, "pnp_reduction.py", "--selftest"],
                  "The PnP -> ||Ax+By+Cz|| reduction, end to end.")
    return all_ok


# ══════════════════════════════════════════════════════════════════════
# main
# ══════════════════════════════════════════════════════════════════════

def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage",
                    choices=["all", "info", "check", "map", "track",
                             "markers", "verify", "env", "gauss", "gtrack", "calib"],
                    help="which stage to run")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--force", action="store_true",
                    help="rebuild the feature map even if one exists")
    ap.add_argument("--no-track", action="store_true",
                    help="in 'all', stop before live tracking")
    # Unknown flags are forwarded to the underlying script. argparse.REMAINDER
    # would swallow --model itself, so use parse_known_args instead.
    args, extra = ap.parse_known_args()
    extra = [a for a in extra if a != "--"]
    model = args.model if os.path.isabs(args.model) \
        else os.path.join(HERE, args.model)

    print()
    print("#" * 72)
    print("#  DRONE SWARM — 3D localisation pipeline")
    print("#" * 72)
    print(f"  stage : {args.stage}")
    print(f"  model : {os.path.basename(model)}")

    if args.stage == "env":
        return 0 if stage_env() else 1
    if args.stage == "info":
        return 0 if stage_info(model) else 1
    if args.stage == "check":
        return 0 if stage_check(model) else 1
    if args.stage == "map":
        return 0 if stage_map(model, args.force, extra) else 1
    if args.stage == "track":
        return 0 if stage_track(extra) else 1
    if args.stage == "markers":
        return 0 if stage_markers(model) else 1
    if args.stage == "calib":
        return 0 if stage_calib(extra) else 1
    if args.stage == "gtrack":
        return 0 if stage_gtrack(model, extra) else 1
    if args.stage == "gauss":
        return 0 if stage_gauss(model) else 1
    if args.stage == "verify":
        return 0 if stage_verify() else 1

    # ---- all ---------------------------------------------------------
    t0 = time.perf_counter()
    if not stage_env():
        print("\n  Stopping: the environment is missing something essential.")
        return 1
    if not stage_info(model):
        print("\n  Stopping: this model cannot be used as-is (see above).")
        return 1
    if not stage_check(model):
        print("\n  Stopping: the renderer is not aiming the camera correctly.")
        print("  Nothing downstream can work until that is fixed.")
        return 1
    if not stage_map(model, args.force, extra):
        print("\n  Stopping: the feature map was not built.")
        return 1

    hdr("READY")
    print(f"  pipeline completed in {(time.perf_counter()-t0)/60:.1f} min")
    print()
    print("  Before trusting the map, open map_preview.jpg. If those renders")
    print("  look smeared or textureless, matching will be weak no matter")
    print("  what the tracker does.")
    if args.no_track:
        print()
        print("  Start tracking with:  python main.py track")
        return 0
    return 0 if stage_track(extra) else 1


if __name__ == "__main__":
    sys.exit(main())
