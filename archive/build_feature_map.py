#!/usr/bin/env python3
"""
build_feature_map.py — turn the Luma scan into a localisation map.

Renders the mesh from a few hundred viewpoints inside the room, extracts SIFT
features from each render, and back-projects every keypoint through the depth
buffer to get its 3D position in the model frame. The result is a database of
(3D point, descriptor) pairs that markerless_tracker.py matches live camera
frames against.

No markers, no printing. The room itself is the marker.

    python build_feature_map.py --model Student_Lounge_full_mesh.ply

Outputs
    feature_map.npz      3D points + SIFT descriptors + provenance
    map_preview.jpg      contact sheet of the renders -- LOOK AT THIS. If the
                         renders are smeared or textureless, matching will
                         fail and no amount of tuning saves it.

Why renders and not the original video: Luma exports geometry only (Object /
Scene / 360), with no camera poses for the input footage. Render poses are
known exactly by construction and land directly in the model frame, so there
is no coordinate alignment step to get wrong.

The tradeoff is a domain gap -- SIFT matching a render against a real photo is
weaker than real-against-real. If recall turns out too low, the upgrade path
is running COLMAP on your video and aligning its frame to the model, which is
strictly more work and more failure modes. Start here.
"""

from __future__ import annotations

import argparse
import os
import sys
import time

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ply_loader import load_ply

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_MODEL = os.path.join(HERE, "Student_Lounge_full_mesh.ply")
DEFAULT_OUT = os.path.join(HERE, "feature_map.npz")


# ══════════════════════════════════════════════════════════════════════
# Room geometry — pure numpy, unit-testable
# ══════════════════════════════════════════════════════════════════════

def detect_up(points, lo_pct=1.0, hi_pct=99.0):
    """
    Which axis is vertical, AND which way along it is up.

    The axis is the easy half: a room is wide in plan and short vertically,
    so it is the axis with the smallest robust extent. Percentiles rather
    than min/max, because scan outliers wreck the bounding box.

    The SIGN is the half that used to be missing, and getting it wrong is
    quietly catastrophic. Luma does not orient its exports consistently --
    measured across three of our scans, all three had up along the NEGATIVE
    axis. Assuming positive builds every camera pose upside down, so the
    projected Gaussians land inverted with respect to the image and matching
    by proximity becomes close to random.

    The floor is identified by shape, not by density: it is the end of the
    vertical range whose points cover the widest area in plan. A floor is one
    broad continuous plane; a ceiling in these scans is patchy, and clutter
    piles up near the floor without covering it evenly.

    Returns dict with axis, sign, up (unit vector), floor, ceiling.
    """
    points = np.asarray(points)
    spans = []
    for ax in range(3):
        lo = np.percentile(points[:, ax], lo_pct)
        hi = np.percentile(points[:, ax], hi_pct)
        spans.append((hi - lo, ax, lo, hi))
    spans.sort()
    _span, ax, lo, hi = spans[0]

    plan = [a for a in range(3) if a != ax]
    h = points[:, ax]
    span = max(hi - lo, 1e-9)

    def plan_area(mask):
        q = points[mask]
        if len(q) < 200:
            return 0
        cells = np.unique(np.round(q[:, plan] / 0.10).astype(np.int64), axis=0)
        return len(cells)

    area_lo = plan_area(h < lo + 0.12 * span)
    area_hi = plan_area(h > hi - 0.12 * span)

    # The floor is the broad end; up points away from it.
    if area_lo >= area_hi:
        sign, floor, ceiling = +1, float(lo), float(hi)
    else:
        sign, floor, ceiling = -1, float(hi), float(lo)

    up = np.zeros(3)
    up[ax] = float(sign)
    return {"axis": ax, "sign": sign, "up": up,
            "floor": floor, "ceiling": ceiling}


def estimate_up(points, n_dir=1500, seed=0, sample=40000, verbose=False):
    """
    Find which way is up, without assuming an axis.

    Two earlier attempts failed in instructive ways.

    Snapping to one of the six signed coordinate axes cannot work: Luma
    orients an export by the capture, so holding the phone at an angle tilts
    the whole model. Measured here, the true vertical sits 5 to 27 degrees
    off the nearest axis — enough that the closest axis still leaves the room
    visibly diagonal.

    Fitting the largest plane and calling it the floor does not work either.
    The test "almost the whole room is on one side" is satisfied perfectly by
    any BOUNDARY plane, and a wall at the edge of the scan is exactly that.
    On this model it selected a wall, 38 degrees away from the real floor.

    What does work is the room's own shape: a room is thinner vertically than
    horizontally, so up is the direction of SMALLEST extent — searched over
    the whole sphere rather than restricted to axes. That direction is then
    refined by fitting a plane to the points near the floor end, which
    recovers the last degree or two.

    Returns dict with up, floor_point, height, tilt_deg, source.
    """
    P = np.asarray(points, float)
    if len(P) > sample:
        P = P[np.linspace(0, len(P) - 1, sample).astype(np.int64)]

    # ---- coarse: the thinnest direction on the sphere -----------------
    rng = np.random.default_rng(seed)
    v = rng.normal(size=(n_dir, 3))
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    v[v[:, 0] < 0] *= -1                       # one hemisphere is enough
    ext = np.empty(n_dir)
    for i in range(0, n_dir, 150):             # chunked: the full product is large
        pr = P @ v[i:i + 150].T
        ext[i:i + 150] = (np.percentile(pr, 98, axis=0)
                          - np.percentile(pr, 2, axis=0))
    up = v[int(np.argmin(ext))]
    thickness = float(ext.min())

    # ---- orient: the floor end covers more area in plan ---------------
    e0, e1, _ = basis_from_up(up)
    h = P @ up
    lo, hi = np.percentile(h, [2, 98])

    def plan_area(mask):
        q = P[mask]
        if len(q) < 300:
            return 0
        cells = np.stack([q @ e0, q @ e1], axis=1)
        return len(np.unique(np.round(cells / 0.10).astype(np.int64), axis=0))

    if plan_area(h > hi - 0.15 * (hi - lo)) > plan_area(h < lo + 0.15 * (hi - lo)):
        up = -up
        h = -h
        lo, hi = -hi, -lo
        e0, e1, _ = basis_from_up(up)

    # ---- refine: RANSAC the floor plane -------------------------------
    #
    # Least squares over the whole slab was the previous method and it is
    # not robust: the slab is not only floor. Rug edges, cable runs, the
    # bed frame and the legs of the desk all sit inside it, and a plain fit
    # is dragged by every one of them. On this room it landed 19.5 degrees
    # away from the true floor, which is not a small error -- every
    # candidate pose the rendering search generates is built around `up`,
    # so a tilted `up` means no candidate ever resembles a level hand-held
    # camera, and initialisation cycles forever without ever accepting.
    #
    # The check that catches it: measured along the floor normal the room is
    # 2.62 m tall, against 2.08 m along the old axis, and the tape measure
    # says 2.65 m.
    # The slab has to be chosen along the CURRENT estimate of up, so a bad
    # starting axis selects a wedge cutting across the room instead of the
    # floor -- and then any fit, robust or not, simply confirms the error it
    # started from. That is exactly what happened here: RANSAC on the thin
    # slab returned the same axis to within one degree. So take a generous
    # slice, fit, then re-cut the slab along the answer and repeat.
    source = "thinnest direction"
    rng = np.random.default_rng(seed)
    tol = 0.02
    for _round in range(4):
        hh = P @ up
        floor_slab = P[hh <= np.quantile(hh, 0.25)]
        if len(floor_slab) < 500:
            break
        best_count, best_n, best_p = 0, None, None
        for a, b, c in rng.integers(0, len(floor_slab), (800, 3)):
            p0 = floor_slab[a]
            n = np.cross(floor_slab[b] - p0, floor_slab[c] - p0)
            nn = float(np.linalg.norm(n))
            if nn < 1e-9:
                continue
            n = n / nn
            cnt = int((np.abs((floor_slab - p0) @ n) < tol).sum())
            if cnt > best_count:
                best_count, best_n, best_p = cnt, n, p0
        if best_n is None or best_count < 0.08 * len(floor_slab):
            break
        if float(best_n @ up) < 0:
            best_n = -best_n
        inl = floor_slab[np.abs((floor_slab - best_p) @ best_n) < 1.5 * tol]
        if len(inl) < 300:
            break
        X = inl - inl.mean(axis=0)
        # eigh on the 3x3 scatter, not svd on the full slab: same answer,
        # and it cannot blow up on a large point set
        n = np.linalg.eigh(X.T @ X)[1][:, 0]
        if float(n @ up) < 0:
            n = -n
        moved = float(np.degrees(np.arccos(np.clip(n @ up, -1, 1))))
        up = n
        source = (f"floor plane, RANSAC iterated, {len(inl):,} inliers")
        if moved < 0.5:
            break

    e0, e1, _ = basis_from_up(up)
    h = P @ up
    lo, hi = np.percentile(h, [2, 98])
    floor_point = up * lo

    nearest = int(np.argmax(np.abs(up)))
    tilt = float(np.degrees(np.arccos(np.clip(abs(up[nearest]), -1, 1))))

    if verbose:
        print(f"  [up] {np.round(up, 3)} ({source})")
        print(f"  [up] room thickness {hi - lo:.2f} m, "
              f"{tilt:.1f} deg from {'+' if up[nearest] > 0 else '-'}"
              f"{'XYZ'[nearest]}")

    return {"up": up, "floor_point": floor_point, "height": float(hi - lo),
            "tilt_deg": tilt, "source": source, "thickness": thickness}


def fit_floor_plane(points, iters=600, thresh=0.05, seed=0, sample=120000,
                    verbose=False):
    """
    Find the floor as a plane, and take up to be its normal.

    Choosing among the six signed axes cannot work when the scan is tilted,
    and Luma's are: the export is oriented by the capture, so holding the
    phone at an angle tilts the entire model. Observed directly — the closest
    axis still left the room visibly diagonal.

    So fit the plane instead. The floor is the large planar surface with
    essentially everything else on one side of it, which distinguishes it
    from a wall (points on both sides) and from a table top (small, and with
    plenty of geometry below).

    Returns dict with up (unit normal, pointing into the room), point (a
    point on the plane), inliers, and coverage (its area share).
    """
    P = np.asarray(points, float)
    if len(P) > sample:
        P = P[np.linspace(0, len(P) - 1, sample).astype(np.int64)]
    rng = np.random.default_rng(seed)

    best = None
    for _ in range(iters):
        idx = rng.choice(len(P), 3, replace=False)
        a, b, c = P[idx]
        n = np.cross(b - a, c - a)
        nn = np.linalg.norm(n)
        if nn < 1e-9:
            continue
        n = n / nn
        d = float(n @ a)

        sd = P @ n - d
        inl = int(np.sum(np.abs(sd) < thresh))
        if inl < 200:
            continue

        # Orient so the bulk of the room is on the positive side, then insist
        # it really is one-sided: a wall has room on both sides.
        if np.mean(sd > 0) < 0.5:
            n, d, sd = -n, -d, -sd
        one_sided = float(np.mean(sd > -thresh))
        if one_sided < 0.90:
            continue

        score = inl * one_sided
        if best is None or score > best[0]:
            best = (score, n, d, inl, one_sided)

    if best is None:
        return None

    _s, n, d, inl, one_sided = best
    if verbose:
        print(f"  [floor] plane normal {np.round(n, 3)}, {inl:,} inliers, "
              f"{100*one_sided:.1f}% of the room above it")
    return {"up": n, "point": n * d, "offset": d,
            "inliers": inl, "one_sided": one_sided}


def basis_from_up(up):
    """An orthonormal right-handed basis whose third axis is `up`."""
    up = np.asarray(up, float)
    up = up / np.linalg.norm(up)
    seed = np.array([1.0, 0.0, 0.0])
    if abs(float(seed @ up)) > 0.9:
        seed = np.array([0.0, 1.0, 0.0])
    e0 = np.cross(seed, up)
    e0 /= np.linalg.norm(e0)
    e1 = np.cross(up, e0)
    return e0, e1, up


def detect_up_axis(points, lo_pct=1.0, hi_pct=99.0):
    """
    Backwards-compatible wrapper.

    Returns (axis, floor, ceiling) with floor/ceiling in PHYSICAL order --
    floor first even when up runs along the negative axis. Callers that also
    need the direction should use detect_up().
    """
    d = detect_up(points, lo_pct, hi_pct)
    return d["axis"], d["floor"], d["ceiling"]


def look_at_extrinsic(centre, target, up):
    """
    World->camera 4x4 for a camera at `centre` looking at `target`.

    OpenCV camera convention: x right, y down, z forward. Built so that the
    camera's y axis points along world -up, which is what makes renders come
    out the same way up as a real photo.
    """
    centre = np.asarray(centre, float)
    f = np.asarray(target, float) - centre
    n = np.linalg.norm(f)
    if n < 1e-9:
        raise ValueError("camera centre coincides with target")
    f /= n
    up = np.asarray(up, float)
    up = up / np.linalg.norm(up)

    if abs(float(np.dot(f, up))) > 0.999:      # looking straight up/down
        up = np.array([1.0, 0.0, 0.0]) if abs(up[0]) < 0.9 else np.array([0.0, 1.0, 0.0])

    x = np.cross(f, up)
    x /= np.linalg.norm(x)
    y = np.cross(f, x)
    y /= np.linalg.norm(y)

    R_wc = np.stack([x, y, f], axis=1)          # camera axes in world
    R_cw = R_wc.T
    T = np.eye(4)
    T[:3, :3] = R_cw
    T[:3, 3] = -R_cw @ centre
    return T


def camera_centre_of(extrinsic):
    """Inverse of the above: recover the world-space camera centre."""
    R = extrinsic[:3, :3]
    t = extrinsic[:3, 3]
    return -R.T @ t


def free_space_positions(points, up_ax, eye, clearance=0.6, n_positions=40,
                         voxel=0.2, enclose_range=8.0, verbose=True):
    """
    Find camera positions that are genuinely inside the room's free space.

    An earlier version measured clearance in the 2D plan projection. That is
    wrong in a way that is easy to miss: projecting a room onto its floor
    collapses walls, tables and ceiling into one footprint, so almost every
    interior point looks "too close to geometry". The sampler rejected nearly
    everything and returned 38 copies of the single corner void that passed.

    So: build a 3D occupancy grid, keep voxels that are empty and at least
    `clearance` from anything solid, require them to be ENCLOSED (geometry in
    all four horizontal directions, i.e. actually indoors), then spread the
    chosen positions with farthest-point sampling.
    """
    points = np.asarray(points)
    plan_axes = [a for a in range(3) if a != up_ax]

    lo = np.percentile(points, 0.5, axis=0)
    hi = np.percentile(points, 99.5, axis=0)
    inside = np.all((points >= lo) & (points <= hi), axis=1)
    pts = points[inside]

    dims = np.maximum(np.ceil((hi - lo) / voxel).astype(int), 1)
    idx = np.clip(((pts - lo) / voxel).astype(int), 0, dims - 1)
    occ = np.zeros(dims, bool)
    occ[idx[:, 0], idx[:, 1], idx[:, 2]] = True

    # Distance-to-occupied by iterative dilation (cheap on a grid this size).
    steps = int(np.ceil(clearance / voxel))
    near = occ.copy()
    for _ in range(steps):
        g = near.copy()
        for ax in range(3):
            g |= np.roll(near, 1, axis=ax)
            g |= np.roll(near, -1, axis=ax)
        near = g
    free = ~near

    # Enclosure: solid geometry within enclose_range along +/- each plan axis.
    reach = int(np.ceil(enclose_range / voxel))
    enclosed = np.ones(dims, bool)
    for ax in plan_axes:
        for direction in (1, -1):
            seen = np.zeros(dims, bool)
            acc = np.zeros(dims, bool)
            for s in range(1, reach + 1):
                acc |= np.roll(occ, -direction * s, axis=ax)
                seen |= acc
            enclosed &= seen

    # Restrict to a horizontal slab at eye height...
    ky = int(np.clip((eye - lo[up_ax]) / voxel, 0, dims[up_ax] - 1))
    slab = np.zeros(dims, bool)
    sl = [slice(None)] * 3
    sl[up_ax] = slice(max(0, ky - 1), min(dims[up_ax], ky + 2))
    slab[tuple(sl)] = True

    # ...and to where the room actually is. The bounding box is inflated by
    # scan spillover (this model measures 9.9 m across but the occupied floor
    # is ~6 m), and farthest-point sampling will happily march a camera out
    # into that empty margin where it sees almost nothing.
    room = points[np.abs(points[:, up_ax] - eye) < 0.5]
    if len(room) > 1000:
        for ax in plan_axes:
            a, b = np.percentile(room[:, ax], [3, 97])
            ia = int(np.clip((a - lo[ax]) / voxel, 0, dims[ax] - 1))
            ib = int(np.clip((b - lo[ax]) / voxel, 0, dims[ax] - 1))
            keep_ax = np.zeros(dims[ax], bool)
            keep_ax[ia:ib + 1] = True
            shape = [1, 1, 1]
            shape[ax] = dims[ax]
            slab &= keep_ax.reshape(shape)

    cand = np.argwhere(free & enclosed & slab)
    if len(cand) == 0:
        if verbose:
            print("  [poses] no enclosed free space at eye height — "
                  "relaxing enclosure")
        cand = np.argwhere(free & slab)
    if len(cand) == 0:
        return [], 0

    # Farthest-point sampling alone drifts to the boundary, where a camera
    # sees almost nothing. Score each candidate by how much geometry sits
    # nearby (box sum over the occupancy grid via an integral image) and drop
    # the sparsest, so positions stay in the populated part of the room.
    ii = occ.astype(np.int32)
    for ax in range(3):
        ii = np.cumsum(ii, axis=ax)
    ii = np.pad(ii, ((1, 0), (1, 0), (1, 0)))
    r = int(np.ceil(3.0 / voxel))

    a0 = np.clip(cand - r, 0, None)
    a1 = np.clip(cand + r + 1, None, dims)
    def _corner(sx, sy, sz):
        return ii[np.where(sx, a1[:, 0], a0[:, 0]),
                  np.where(sy, a1[:, 1], a0[:, 1]),
                  np.where(sz, a1[:, 2], a0[:, 2])]
    density = (_corner(1, 1, 1) - _corner(0, 1, 1) - _corner(1, 0, 1)
               - _corner(1, 1, 0) + _corner(1, 0, 0) + _corner(0, 1, 0)
               + _corner(0, 0, 1) - _corner(0, 0, 0))

    keep = density >= 0.45 * np.median(density)
    if keep.sum() >= max(8, n_positions // 2):
        cand = cand[keep]
    elif verbose:
        print("  [poses] density filter would leave too few positions; skipped")

    world = lo + (cand + 0.5) * voxel
    world[:, up_ax] = eye

    # Farthest-point sampling for even coverage.
    chosen = [int(np.argmin(np.linalg.norm(world - world.mean(0), axis=1)))]
    d = np.linalg.norm(world - world[chosen[0]], axis=1)
    while len(chosen) < min(n_positions, len(world)):
        k = int(np.argmax(d))
        if d[k] <= 1e-9:
            break
        chosen.append(k)
        d = np.minimum(d, np.linalg.norm(world - world[k], axis=1))

    return [world[i] for i in chosen], len(cand)


def sample_poses(points, n_positions=40, yaws=8, pitches=(-12.0, 0.0, 12.0),
                 eye_height=1.5, clearance=0.6, seed=0, verbose=True):
    """Camera poses spread through the room's free space, looking outward."""
    points = np.asarray(points)
    d = detect_up(points)
    up_ax, up, floor, ceil = d["axis"], d["up"], d["floor"], d["ceiling"]
    plan_axes = [a for a in range(3) if a != up_ax]

    # Move along UP from the floor, which is not the same as adding when the
    # scan is stored with up along a negative axis.
    eye = floor + d["sign"] * eye_height
    if abs(eye - floor) > abs(ceil - floor) - 0.1:
        eye = 0.5 * (floor + ceil)

    centres, n_free = free_space_positions(points, up_ax, eye, clearance,
                                           n_positions, verbose=verbose)

    poses = []
    for c in centres:
        for k in range(yaws):
            ang = 2.0 * np.pi * k / yaws
            for p in pitches:
                d = np.zeros(3)
                d[plan_axes[0]] = np.cos(ang)
                d[plan_axes[1]] = np.sin(ang)
                d[up_ax] = np.tan(np.radians(p))
                poses.append(look_at_extrinsic(c, c + d, up))

    if verbose:
        print(f"  [poses] up axis = {'XYZ'[up_ax]}, floor {floor:.2f}, "
              f"ceiling {ceil:.2f}, eye {eye:.2f}")
        print(f"  [poses] {n_free} free voxels at eye height -> "
              f"{len(centres)} positions")
        if centres:
            arr = np.array(centres)
            span = arr.max(0) - arr.min(0)
            print(f"  [poses] positions span {np.round(span, 2)} m")
        print(f"  [poses] {len(centres)} positions x {yaws} yaws x "
              f"{len(pitches)} pitches = {len(poses)} views")
        if len(centres) < n_positions:
            print(f"  [poses] only {len(centres)}/{n_positions} positions — "
                  f"try --clearance 0.4")
    return poses, dict(up_axis=up_ax, floor=floor, ceiling=ceil, eye=eye)


def backproject(uv, depth_map, K, extrinsic):
    """
    Pixels + depth -> 3D world points.

    uv is (N,2) float pixel coordinates. Returns (points_world, valid_mask).
    Depth is sampled at the nearest pixel; keypoints on a depth discontinuity
    are dropped by the validity mask, since their 3D position is ambiguous.
    """
    H, W = depth_map.shape
    u = np.round(uv[:, 0]).astype(int)
    v = np.round(uv[:, 1]).astype(int)
    ok = (u >= 1) & (u < W - 1) & (v >= 1) & (v < H - 1)

    d = np.zeros(len(uv))
    d[ok] = depth_map[v[ok], u[ok]]
    ok &= np.isfinite(d) & (d > 1e-6)

    # Reject keypoints straddling a depth edge.
    if ok.any():
        idx = np.where(ok)[0]
        patch = np.stack([depth_map[v[idx] + dy, u[idx] + dx]
                          for dy in (-1, 0, 1) for dx in (-1, 0, 1)], axis=1)
        finite = np.isfinite(patch) & (patch > 1e-6)
        spread = np.where(finite, patch, np.nan)
        rng_d = np.nanmax(spread, axis=1) - np.nanmin(spread, axis=1)
        ok[idx] &= rng_d < 0.15 * d[idx] + 0.02

    fx, fy = K[0, 0], K[1, 1]
    cx, cy = K[0, 2], K[1, 2]
    x = (uv[:, 0] - cx) * d / fx
    y = (uv[:, 1] - cy) * d / fy
    cam = np.stack([x, y, d], axis=1)

    R = extrinsic[:3, :3]
    t = extrinsic[:3, 3]
    world = (cam - t) @ R          # R^T (cam - t), vectorised
    return world, ok


# ══════════════════════════════════════════════════════════════════════
# Rendering (Open3D — imported lazily so the maths above stays testable)
# ══════════════════════════════════════════════════════════════════════

class MeshRenderer:
    """
    Ray-cast renders of the mesh.

    Not the legacy Visualizer: on Open3D 0.17 that accepts an extrinsic,
    reads it back correctly, and then renders the default view regardless --
    silently. Ray casting takes the camera matrices as explicit arguments and
    hands back the world-space hit point for every pixel, so keypoints get
    exact 3D positions with no depth-buffer conventions in the way.
    """

    def __init__(self, model_path, width, height, fov_scale=0.9, use_mesh=True):
        from o3d_camera import RaycastRenderer

        data = load_ply(model_path, shell_percentile=None, max_radius=None,
                        want_faces=True, verbose=True)
        self.points = data["points"]
        if data["faces"] is None:
            raise ValueError(
                "this PLY has no faces — ray casting needs a mesh export.\n"
                "        Use the *_full_mesh.ply, not the point cloud.")

        self._rr = RaycastRenderer(data["points"], data["faces"],
                                   data["colors"], width, height, fov_scale)
        self.W, self.H = self._rr.W, self._rr.H
        self.K = self._rr.K
        self.rejected = 0            # kept for API compatibility; never rises

    def render(self, extrinsic):
        """Returns (bgr, points_world (H,W,3), hit (H,W))."""
        return self._rr.render(extrinsic)

    def close(self):
        pass


def contact_sheet(images, path, cols=6, cell=220):
    if not images:
        return
    rows = int(np.ceil(len(images) / cols))
    sheet = np.zeros((rows * cell, cols * cell, 3), np.uint8)
    for i, im in enumerate(images):
        r, c = divmod(i, cols)
        t = cv2.resize(im, (cell, cell))
        sheet[r * cell:(r + 1) * cell, c * cell:(c + 1) * cell] = t
    cv2.imwrite(path, sheet)


# ══════════════════════════════════════════════════════════════════════
# Main
# ══════════════════════════════════════════════════════════════════════

def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--out", default=DEFAULT_OUT)
    ap.add_argument("--width", type=int, default=800)
    ap.add_argument("--height", type=int, default=600)
    ap.add_argument("--positions", type=int, default=40)
    ap.add_argument("--yaws", type=int, default=8)
    ap.add_argument("--pitches", type=float, nargs="*", default=[-12.0, 0.0, 12.0])
    ap.add_argument("--eye-height", type=float, default=1.5)
    ap.add_argument("--clearance", type=float, default=0.6)
    ap.add_argument("--max-features", type=int, default=800,
                    help="SIFT features per render")
    ap.add_argument("--no-mesh", action="store_true")
    ap.add_argument("--preview-only", action="store_true",
                    help="render 12 views, write the contact sheet, stop")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    if not os.path.exists(args.model):
        print(f"[ERROR] model not found: {args.model}")
        return 1

    print("[1/4] loading model and sampling camera poses ...")
    try:
        renderer = MeshRenderer(args.model, args.width, args.height,
                                use_mesh=not args.no_mesh)
    except ImportError:
        print("[ERROR] open3d is not installed.")
        return 1

    poses, geom = sample_poses(renderer.points, args.positions, args.yaws,
                               tuple(args.pitches), args.eye_height,
                               args.clearance, args.seed)
    if not poses:
        print("[ERROR] no valid camera positions — lower --clearance")
        renderer.close()
        return 1

    if args.preview_only:
        poses = poses[:: max(1, len(poses) // 12)][:12]

    # SIFT feature-map building has been removed: it is the technique Danny
    # ruled out, and this path built a map from a MESH export rather than
    # from the Gaussians. `estimate_up` above is the only part of this file
    # the current pipeline still uses.
    raise SystemExit(
        "build_feature_map's SIFT map builder has been removed. Use "
        "gaussian_locator.py --build-map, which works from the splat.")

    all_pts, all_desc, all_view = [], [], []
    preview = []
    depth_cov = []
    t0 = time.perf_counter()
    for i, T in enumerate(poses):
        bgr, pts3d, hit = renderer.render(T)
        if i < 8:
            depth_cov.append(float(hit.mean()))
        if len(preview) < 12 and i % max(1, len(poses) // 12) == 0:
            preview.append(bgr.copy())

        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        kps, desc = sift.detectAndCompute(gray, None)
        if desc is None or not len(kps):
            continue

        uv = np.array([k.pt for k in kps], dtype=np.float64)
        u = np.clip(np.round(uv[:, 0]).astype(int), 1, renderer.W - 2)
        v = np.clip(np.round(uv[:, 1]).astype(int), 1, renderer.H - 2)

        # Keep a keypoint only if its whole 3x3 neighbourhood hit the mesh and
        # sits on one surface. A keypoint straddling a silhouette edge has no
        # well-defined 3D position, and those are exactly the ones that would
        # poison PnP later.
        ok = hit[v, u].copy()
        if ok.any():
            patch = np.stack([pts3d[v + dy, u + dx]
                              for dy in (-1, 0, 1) for dx in (-1, 0, 1)], axis=1)
            allhit = np.stack([hit[v + dy, u + dx]
                               for dy in (-1, 0, 1) for dx in (-1, 0, 1)], axis=1)
            ok &= allhit.all(axis=1)
            with np.errstate(invalid="ignore"):
                spread = np.nanmax(patch, axis=1) - np.nanmin(patch, axis=1)
            ok &= np.nan_to_num(np.linalg.norm(spread, axis=1), nan=1e9) < 0.10

        world = pts3d[v, u]
        ok &= np.isfinite(world).all(axis=1)
        if ok.any():
            all_pts.append(world[ok])
            all_desc.append(desc[ok])
            all_view.append(np.full(int(ok.sum()), i, np.int32))

        if (i + 1) % 25 == 0 or i == len(poses) - 1:
            n = sum(len(a) for a in all_pts)
            print(f"      {i+1}/{len(poses)} views, {n:,} features "
                  f"({time.perf_counter()-t0:.0f}s)")

    renderer.close()

    if depth_cov:
        cov = float(np.mean(depth_cov))
        print(f"[INFO] ray hit coverage {100*cov:.1f}% of pixels")
        if cov < 0.15:
            print("[WARN] Very little geometry in view — cameras may be outside")
            print("[WARN] the room shell. Run: python o3d_camera.py")

    sheet = os.path.join(HERE, "map_preview.jpg")
    contact_sheet(preview, sheet)
    print(f"[3/4] wrote {sheet} — inspect it before trusting the map")

    if args.preview_only:
        print("      preview only; no map written")
        return 0

    if not all_pts:
        print("[ERROR] no features survived back-projection.")
        print("        Usually means the depth buffer came back empty — try")
        print("        --no-mesh, or check that the render window stayed open.")
        return 1

    pts = np.concatenate(all_pts).astype(np.float32)
    desc = np.concatenate(all_desc).astype(np.float32)
    view = np.concatenate(all_view)

    print(f"[4/4] saving {len(pts):,} features ...")
    np.savez_compressed(
        args.out, points=pts, descriptors=desc, view_id=view,
        model=os.path.basename(args.model),
        K=renderer.K, width=args.width, height=args.height,
        up_axis=geom["up_axis"], floor=geom["floor"],
        ceiling=geom["ceiling"], eye=geom["eye"],
        n_views=len(poses),
    )
    mb = os.path.getsize(args.out) / 1e6
    print(f"      {args.out}  ({mb:.1f} MB)")
    print()
    print("  Next:  python markerless_tracker.py")
    return 0


if __name__ == "__main__":
    sys.exit(main())
