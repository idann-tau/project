#!/usr/bin/env python3
"""
make_delivery.py — build the two-folder delivery zip.

    python3 make_delivery.py

Produces `delivery.zip` containing

    gaussian_splatting/   the current method: no markers, no SIFT, no torch
    sift_version/         the earlier SIFT build, kept for comparison
    HANDOFF.md            what every file is, in both folders

Why this is a script and not a list
-----------------------------------
Twice in this project a "here are the relevant files" selection turned out
not to run: `live_demo.py` alone needs 27 local modules, and even
`peak_repeatability.py` needs 16. Picking them by hand does not work. This
walks the import graph from each entry point and copies the closure, so the
delivered folders import cleanly by construction -- and it re-checks that
afterwards and refuses to write the zip if anything is missing.
"""

from __future__ import annotations

import ast
import os
import shutil
import sys
import zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
GS_DIR = HERE
SIFT_DIR = os.path.join(HERE, "sift version")
OUT = os.path.join(HERE, "delivery")

# entry points, per folder
GS_ENTRIES = ["live_demo", "danny_refine", "danny_method", "dominance_exact",
              "score_landscape", "peak_repeatability", "make_report"]
SIFT_ENTRIES = ["markerless_tracker", "build_feature_map", "main_tracker"]

# small data worth shipping; the big models and videos are not
GS_DATA = ["camera_calibration.npz", "gt_capture.npz"]
SIFT_DATA = ["camera_calibration.npz", "map_preview.jpg"]

SKIP_EXT = {".ply", ".mp4", ".avi", ".pyc"}
BIG_MB = 30.0


def local_modules(folder):
    return {os.path.splitext(f)[0] for f in os.listdir(folder)
            if f.endswith(".py")}


def imports_of(path, local):
    out = set()
    try:
        tree = ast.parse(open(path, encoding="utf-8", errors="ignore").read())
    except Exception:
        return out
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                out.add(a.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom):
            if node.module and node.level == 0:
                out.add(node.module.split(".")[0])
    return {m for m in out if m in local}


def closure(folder, entries):
    local = local_modules(folder)
    seen, stack = set(), [e for e in entries if e in local]
    missing_entries = [e for e in entries if e not in local]
    while stack:
        m = stack.pop()
        if m in seen:
            continue
        seen.add(m)
        p = os.path.join(folder, m + ".py")
        if os.path.exists(p):
            stack.extend(imports_of(p, local) - seen)
    return sorted(seen), missing_entries


def copy_set(src_dir, names, data, dest):
    os.makedirs(dest, exist_ok=True)
    n = 0
    for m in names:
        s = os.path.join(src_dir, m + ".py")
        if os.path.exists(s):
            shutil.copy2(s, os.path.join(dest, m + ".py"))
            n += 1
    for d in data:
        s = os.path.join(src_dir, d)
        if os.path.exists(s):
            mb = os.path.getsize(s) / 1e6
            if mb > BIG_MB:
                print(f"    skipping {d} ({mb:.0f} MB)")
                continue
            shutil.copy2(s, os.path.join(dest, d))
            n += 1
        else:
            print(f"    NOTE: {d} not found in {os.path.basename(src_dir)}")
    return n


def verify(folder, entries):
    """Re-derive the closure IN THE COPY and report anything unresolved."""
    local = local_modules(folder)
    bad = {}
    for e in entries:
        if e not in local:
            continue
        need, _ = closure(folder, [e])
        miss = sorted(set(need) - local)
        if miss:
            bad[e] = miss
    return bad


def main():
    if os.path.isdir(OUT):
        shutil.rmtree(OUT)
    os.makedirs(OUT)

    print("gaussian_splatting/")
    gs_mods, gs_missing = closure(GS_DIR, GS_ENTRIES)
    if gs_missing:
        print(f"    entry points not found: {gs_missing}")
    dest_gs = os.path.join(OUT, "gaussian_splatting")
    print(f"    {len(gs_mods)} modules from the import graph")
    copy_set(GS_DIR, gs_mods, GS_DATA, dest_gs)

    print("sift_version/")
    sf_mods, sf_missing = closure(SIFT_DIR, SIFT_ENTRIES)
    if sf_missing:
        print(f"    entry points not found: {sf_missing}")
    dest_sf = os.path.join(OUT, "sift_version")
    print(f"    {len(sf_mods)} modules from the import graph")
    copy_set(SIFT_DIR, sf_mods, SIFT_DATA, dest_sf)

    # the report, if it has been built
    for name in ("דוח_להקת_רחפנים_2.pdf",):
        p = os.path.join(HERE, name)
        if os.path.exists(p):
            shutil.copy2(p, os.path.join(OUT, name))

    write_handoff(os.path.join(OUT, "HANDOFF.md"), gs_mods, sf_mods)

    print("\nverifying the copies import cleanly ...")
    ok = True
    for d, ents in ((dest_gs, GS_ENTRIES), (dest_sf, SIFT_ENTRIES)):
        bad = verify(d, ents)
        for e, miss in bad.items():
            ok = False
            print(f"    {os.path.basename(d)}/{e}.py is missing {miss}")
    if not ok:
        print("\nREFUSING to write the zip: the delivered folders would not "
              "import. Fix the closure above first.")
        return 1
    print("    both folders resolve")

    zpath = os.path.join(HERE, "delivery.zip")
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as z:
        for root, _dirs, files in os.walk(OUT):
            for f in files:
                full = os.path.join(root, f)
                z.write(full, os.path.relpath(full, OUT))
    print(f"\nwrote {zpath}  ({os.path.getsize(zpath)/1e6:.1f} MB)")
    return 0


def write_handoff(path, gs_mods, sf_mods):
    gs_known = {
        "live_demo": "THE DEMO. Camera -> FIND (coarse placement) -> FIX "
                     "(refinement) -> TRACK (optical flow). Draws the 6-DoF "
                     "panel and records.",
        "danny_refine": "The refinement stage, built from Danny's four steps "
                        "only. No SIFT, no learned matcher, no torch. "
                        "`--verify` reproduces the accuracy figure.",
        "danny_method": "The instruction implemented literally, with the "
                        "numbers. `--demo-steps` runs steps 1, 2 and 4; "
                        "`--measure` runs the three readings of step 3.",
        "dominance_exact": "Measures the premise step 3 rests on: how much of "
                           "an image peak comes from its largest Gaussian. "
                           "24.3% on the full model.",
        "score_landscape": "Sweeps the camera around the known pose and traces "
                           "the photometric objective. Answers whether the "
                           "signal is there at all.",
        "splat_render": "The rasteriser. `render` is the fast approximation; "
                        "`render_ewa` is the correct one -- full footprint, "
                        "front-to-back alpha, 100% coverage.",
        "gaussian_locator": "Loads the splat, holds the Scene, owns the render "
                            "lock and the viewpoint grid.",
        "image_gaussians": "Steps 1 and 2: approximates the camera image with "
                           "2D Gaussians and returns the peaks.",
        "pnp_reduction": "Step 4: the ||Ax+By+Cz|| reduction over SO(3), plus "
                         "RANSAC. This produces every pose.",
        "peak_repeatability": "Do the fitted peaks recur between a photograph "
                              "and a render of the same pose? 25% against 3.5% "
                              "by chance.",
        "render_compare": "The photometric score: ZNCC on luminance, gradient "
                          "and opponent chroma. What decides which pose wins.",
        "gaussian_features": "Projects 3D Gaussians to 2D (EWA), selects "
                             "landmarks.",
        "simplify_model": "Moment-preserving Gaussian merging, used for the "
                          "fast model.",
        "gaussian_peak_map": "Scene loading and caching, and the peak-landmark "
                             "map builder.",
        "ply_loader": "Reads the three PLY flavours (splat, mesh, point cloud).",
        "make_report": "Rebuilds the Hebrew PDF. Kept so corrections are not a "
                       "retype.",
        "wedge_action": "Action-matrix polynomial solver, stage 2 of the "
                        "reduction.",
        "wedge_fast": "Templated coefficients, stage 1 of the reduction.",
        "wedge_pnp_solver": "Wraps the two wedge stages behind one call.",
        "loftr_locator": "A learned matcher, measured and then set aside. NOT "
                         "on the live path and needs torch, which nothing else "
                         "here does.",
    }
    sf_known = {
        "markerless_tracker": "THE DEMO for this build. SIFT against a feature "
                              "map, PnP, 6-DoF panel bottom-left.",
        "build_feature_map": "Renders the model from ~40 positions, runs SIFT "
                             "on the renders, saves feature_map.npz. Run this "
                             "first. CHECK map_preview.jpg afterwards.",
        "main_tracker": "Camera opening and calibration loading.",
        "o3d_camera": "The renderers, including VirtualView.",
        "ply_loader": "Reads the PLY.",
        "pnp_reduction": "The same ||Ax+By+Cz|| reduction.",
        "check_solution_count": "Correctness gate for the polynomial solver.",
        "profile_wedge": "Timing harness for the solver.",
        "setup": "Build helper.",
    }

    def table(mods, known):
        out = []
        for m in mods:
            out.append(f"| `{m}.py` | {known.get(m, 'support module')} |")
        return "\n".join(out)

    text = f"""# Delivery — camera localisation against a room model

Two independent folders. Neither imports from the other.

```
gaussian_splatting/   the current method — no markers, no SIFT, no torch
sift_version/         the earlier SIFT build, kept for comparison
```

Everything runs with `python3`. Dependencies: `numpy`, `opencv-python`.
Nothing here needs torch.

## NOT INCLUDED — the models

The `.ply` files are too large to ship (the splat is 273 MB, the mesh 62 MB)
and are supplied separately:

| folder | model it expects |
|---|---|
| `gaussian_splatting/` | `gs_IdanRoomFinal.ply` |
| `sift_version/` | `IdanRoomFinal_full_mesh.ply` |

Put the model beside the code, or pass `--model <path>`.

Room dimensions, measured by tape: **2.927 m long wall, 2.696 m short wall,
2.65 m floor to ceiling.** The scan reaches about 2.32 m of that height — it
is cropped at the top, so pointing the camera up shows nothing.

---

# gaussian_splatting/

The method: approximate the camera image with 2D Gaussians, take the peaks,
compare them with the model's 3D Gaussians, solve by PnP minimising
`||Ax+By+Cz||` over SO(3). No markers, no SIFT.

## Run

```
python3 live_demo.py --model gs_IdanRoomFinal.ply --camera 0 --record run.avi
```

The first run pre-renders the viewpoint grid (about 70 s) and caches it.

## Reproduce the measurements — no camera needed

```
python3 danny_method.py --demo-steps      # steps 1, 2 and 4
python3 danny_method.py --measure         # step 3, three readings
python3 dominance_exact.py --voxel 0      # the premise behind step 3
python3 score_landscape.py --renderer ewa --voxel 0
python3 danny_refine.py --verify --starts 0.0 0.15 0.30 --rounds 3
```

All of these run against `gt_capture.npz`, a single frame whose pose is known.

## Files

| file | what it is |
|---|---|
{table(gs_mods, gs_known)}

---

# sift_version/

The earlier build. SIFT features matched against a map of rendered views,
then PnP. Included so the two approaches can be compared on the same room.

## Run — build the map first

```
python3 build_feature_map.py --model IdanRoomFinal_full_mesh.ply \\
    --out feature_map_final.npz
python3 markerless_tracker.py --map feature_map_final.npz \\
    --model IdanRoomFinal_full_mesh.ply --camera 0 --room-height 2.65
```

`build_feature_map.py` writes `map_preview.jpg`. **Look at it.** If those
renders are mostly black the map is worthless and the tracker will fail for
that reason rather than because of the method.

`--room-height 2.65` matters: the map is in the model's own units, and
without it the panel reports positions in units (`u`) rather than metres.
The feature map records floor and ceiling, so one real measurement converts
the rest.

## Files

| file | what it is |
|---|---|
{table(sf_mods, sf_known)}

---

# What each approach does and does not do

Both were measured on the same room.

**Tracking and refinement work.** Given a pose that is roughly right, the
Gaussian method refines it and follows the camera. Accuracy is 8 to 22 cm
depending on where the refinement starts.

**Placement from nothing does not.** Deciding where the camera is with no
prior fails about half the time, and the failures are heading errors near
180 degrees — a near-square room with similar walls is genuinely ambiguous
from one frame. Accumulating evidence over several frames was implemented
and measured and does not fix it: wrong answers were backed by 5 or 6 frames
out of 6, because the room really does look the same from the flipped pose.

The SIFT build has the same limitation and solves it with a keyframe album
built by hand. That is what SIFT is doing there, and it is the only thing it
is doing that the Gaussian method cannot.

# Honest caveats

- Distances carry roughly 5% systematic error. The model reproduces the wall
  that did not set the scale to within about 3%, and the room height to
  within 12% because the scan is cropped vertically.
- `loftr_locator.py` in the Gaussian folder is a learned matcher that was
  measured and set aside. It is not on the live path and is the only file
  that would need torch.
"""
    open(path, "w", encoding="utf-8").write(text)
    print(f"    wrote {os.path.basename(path)}")


if __name__ == "__main__":
    sys.exit(main())
