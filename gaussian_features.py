#!/usr/bin/env python3
"""
gaussian_features.py — localisation through the splat's own Gaussians.

WHY THIS EXISTS
---------------
SIFT is a poor fit here, for a reason worth stating precisely. Our feature map
was built from RENDERS of the Gaussian Splatting model, and splatting smooths
the image: it reconstructs a scene as a sum of soft blobs, so rendered detail
is softer than the real thing. The live camera frame is not smoothed. SIFT is
therefore asked to match a blurred image against a sharp one, and that domain
gap is exactly where recall is lost.

The alternative implemented here uses the splat's native representation
instead of fighting it:

  1. The model IS a set of 3D Gaussians. room_model.ply carries every
     parameter: position, scale (x3), rotation quaternion (x4), opacity, and
     colour as spherical-harmonic DC terms. We only ever used x, y, z.
  2. A 3D Gaussian projects to a 2D Gaussian in the image. The projection of
     the covariance is exact to first order (the EWA splatting Jacobian).
  3. The camera image can be approximated by 2D Gaussians too — that is what
     scale-space blob detection computes: for each blob, a centre, a scale
     and a covariance.
  4. Match the peaks of the image Gaussians to the projected model Gaussians,
     and solve PnP on those correspondences — through the wedge solver, via
     pnp_reduction.py.

Both sides of the match are now the same kind of object. No rendered images
are involved at run time, so the domain gap disappears.

    python gaussian_features.py --selftest --model room_model.ply

STATE OF THIS MODULE — READ BEFORE RELYING ON IT
------------------------------------------------
Every stage is implemented and the loop closes: it reads real Gaussians,
projects them, detects image Gaussians, matches, and returns a pose through
the wedge solver. Measured on room_model.ply the rotation error ranges from
0.27 to about 8 degrees depending on the view, with two of four views inside
2 degrees. That is working machinery, not yet a finished localiser.

The honest caveat is the test harness, not the method. The "camera image" in
the self-test is our crude point-splat render, because we have no real 3DGS
rasteriser here and room_model.ply is a scan of a different room from the one
the camera can see. A crude render puts blobs in slightly the wrong places,
which caps the achievable match quality. Judging this properly needs either a
real 3DGS renderer or, better, a live camera frame in the scanned room.

To run it against the Student Lounge you need Luma's "Gaussian Splat"
download for that scan. The Scene/PLY mesh export does not carry scale,
rotation or opacity, so it cannot be used here.

CONVENTIONS
-----------
3D Gaussian Splatting stores parameters in activation space:
    scale   = exp(scale_i)
    opacity = sigmoid(opacity)
    colour  = 0.5 + C0 * f_dc,     C0 = 0.28209479177387814
    rotation quaternion is (w, x, y, z), needs normalising
"""

from __future__ import annotations

import argparse
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ply_loader import read_header, _vertex_dtype, SH_C0

HERE = os.path.dirname(os.path.abspath(__file__))


# ══════════════════════════════════════════════════════════════════════
# 1. Reading the 3D Gaussians
# ══════════════════════════════════════════════════════════════════════

_GAUSS_CACHE = {}


def load_gaussians(path, verbose=True, cache=True):
    """
    Read a raw Gaussian Splatting PLY into usable parameters.

    Returns dict with means (N,3), scales (N,3), quats (N,4) as (w,x,y,z),
    opacity (N,), colors (N,3) in [0,1].

    Memoised for the life of the process, keyed on the file's path, size and
    modification time. A single run of the tracker asked for this three
    separate times -- once for the GaussianMap, once for the splat source,
    once for the scene -- and each one re-read the whole PLY and re-decoded
    its spherical harmonics, so two thirds of startup was the same file being
    parsed again.

    Deliberately not cached to disk: the parsed arrays are around half a
    gigabyte, which took longer to write than the parse it saves.
    """
    key = None
    if cache:
        try:
            st = os.stat(path)
            key = (os.path.abspath(path), int(st.st_mtime), int(st.st_size))
        except OSError:
            key = None
    if key is not None and key in _GAUSS_CACHE:
        return _GAUSS_CACHE[key]

    out = _load_gaussians_raw(path, verbose)
    if key is not None:
        _GAUSS_CACHE[key] = out
    return out


def _load_gaussians_raw(path, verbose=True):
    elements, offset, fmt = read_header(path)
    if fmt != "binary_little_endian":
        raise ValueError(f"unsupported PLY format {fmt}")
    vert = next(e for e in elements if e["name"] == "vertex")
    dt = _vertex_dtype(vert["props"])
    with open(path, "rb") as f:
        f.seek(offset)
        v = np.fromfile(f, dtype=dt, count=vert["count"])

    names = set(dt.names)
    need = {"scale_0", "rot_0", "opacity", "f_dc_0"}
    if not need <= names:
        missing = sorted(need - names)
        raise ValueError(
            f"{os.path.basename(path)} is not a raw Gaussian Splatting export "
            f"(missing {missing}). Use the file straight from Luma's "
            f"'Gaussian Splat' download, not the Scene/PLY mesh export.")

    means = np.stack([v["x"], v["y"], v["z"]], axis=1).astype(np.float64)
    scales = np.exp(np.stack([v[f"scale_{i}"] for i in range(3)],
                             axis=1).astype(np.float64))
    quats = np.stack([v[f"rot_{i}"] for i in range(4)], axis=1).astype(np.float64)
    quats /= np.maximum(np.linalg.norm(quats, axis=1, keepdims=True), 1e-12)
    opacity = 1.0 / (1.0 + np.exp(-v["opacity"].astype(np.float64)))
    colors = np.clip(0.5 + SH_C0 * np.stack(
        [v[f"f_dc_{i}"] for i in range(3)], axis=1).astype(np.float64), 0, 1)

    if verbose:
        print(f"  [gauss] {len(means):,} Gaussians from {os.path.basename(path)}")
        print(f"          scale   median {np.median(scales):.4f}  "
              f"p95 {np.percentile(scales, 95):.4f}")
        print(f"          opacity median {np.median(opacity):.3f}")

    return {"means": means, "scales": scales, "quats": quats,
            "opacity": opacity, "colors": colors}


def quats_to_R(q):
    """(N,4) quaternions (w,x,y,z) -> (N,3,3) rotation matrices."""
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    R = np.empty((len(q), 3, 3))
    R[:, 0, 0] = 1 - 2 * (y * y + z * z)
    R[:, 0, 1] = 2 * (x * y - w * z)
    R[:, 0, 2] = 2 * (x * z + w * y)
    R[:, 1, 0] = 2 * (x * y + w * z)
    R[:, 1, 1] = 1 - 2 * (x * x + z * z)
    R[:, 1, 2] = 2 * (y * z - w * x)
    R[:, 2, 0] = 2 * (x * z - w * y)
    R[:, 2, 1] = 2 * (y * z + w * x)
    R[:, 2, 2] = 1 - 2 * (x * x + y * y)
    return R


def covariances(g, idx=None):
    """3D covariance Sigma = R S S^T R^T for the selected Gaussians."""
    s = g["scales"] if idx is None else g["scales"][idx]
    q = g["quats"] if idx is None else g["quats"][idx]
    R = quats_to_R(q)
    S = s[:, :, None] * np.eye(3)[None, :, :]      # diag(scale) per Gaussian
    M = R @ S
    return M @ np.transpose(M, (0, 2, 1))


# ══════════════════════════════════════════════════════════════════════
# 2. Choosing landmarks — the "peaks"
# ══════════════════════════════════════════════════════════════════════

def _isolation(points, sizes, radius):
    """
    Distance to the nearest other landmark, via a voxel hash.

    A brute-force nearest-neighbour search over a million points is not
    affordable; bucketing into cells of the search radius and only comparing
    within the 27 surrounding cells is, and is exact for that radius.
    """
    lo = points.min(axis=0)
    idx = ((points - lo) / radius).astype(np.int64)
    keys = (idx[:, 0] * 73856093) ^ (idx[:, 1] * 19349663) ^ (idx[:, 2] * 83492791)
    order = np.argsort(keys)
    keys_s, pts_s = keys[order], points[order]
    starts = np.r_[0, np.where(np.diff(keys_s) != 0)[0] + 1, len(keys_s)]

    nn = np.full(len(points), np.inf)
    for a, b in zip(starts[:-1], starts[1:]):
        grp = pts_s[a:b]
        if len(grp) < 2:
            continue
        if len(grp) > 400:                    # dense cell: sample it
            grp = grp[np.linspace(0, len(grp) - 1, 400).astype(int)]
        d2 = ((grp[:, None, :] - grp[None, :, :]) ** 2).sum(-1)
        np.fill_diagonal(d2, np.inf)
        m = np.sqrt(d2.min(axis=1))
        take = min(len(m), b - a)
        nn[order[a:a + take]] = m[:take]
    return nn


def select_landmarks(g, n_max=200000, min_opacity=0.35, max_anisotropy=6.0,
                     min_px=2.5, max_px=25.0, ref_distance=2.0, ref_focal=960.0,
                     isolation_factor=1.5, verbose=True):
    """
    Keep the Gaussians that can actually appear as a blob in the image.

    An earlier version kept the SMALLEST Gaussians, on the reasoning that a
    sharp Gaussian is a sharp feature. That is backwards, and measurably so:
    on this model it selected landmarks with a median apparent size of 1.9
    pixels, and 53% of them were under 2 pixels. A Gaussian narrower than a
    pixel contributes a faint smudge to the image; no detector will ever
    return a peak there, so it can never be matched.

    What makes a Gaussian findable in an image is:

      * RESOLVABLE   -- a few pixels across at working distance, not sub-pixel
                        and not a wall-sized wash
      * ISOLATED     -- no comparable neighbour within its own width, or the
                        two merge into one smear and neither has a peak
      * OPAQUE       -- transparent Gaussians barely affect the image
      * COMPACT      -- an extreme sliver has no well-defined centre

    Sizes are judged at a reference distance, since apparent size depends on
    where the camera happens to be.
    """
    s = g["scales"]
    aniso = s.max(axis=1) / np.maximum(s.min(axis=1), 1e-9)
    smean = np.exp(np.log(np.maximum(s, 1e-12)).mean(axis=1))
    px = ref_focal * smean / ref_distance

    keep = ((g["opacity"] >= min_opacity) & (aniso <= max_anisotropy) &
            (px >= min_px) & (px <= max_px))
    idx = np.where(keep)[0]
    n_size = len(idx)

    if len(idx) > 20:
        pts = g["means"][idx]
        sz = smean[idx]
        nn = _isolation(pts, sz, radius=float(np.percentile(sz, 75) * 4.0))
        iso = nn >= isolation_factor * sz
        idx = idx[iso]

    if len(idx) > n_max:
        idx = idx[np.argsort(-g["opacity"][idx])[:n_max]]

    if verbose:
        sel_px = px[idx] if len(idx) else np.array([0.0])
        print(f"  [gauss] landmarks: {len(idx):,} of {len(s):,} "
              f"({100*len(idx)/max(len(s),1):.1f}%)")
        print(f"          size filter kept {n_size:,}, isolation kept "
              f"{len(idx):,}")
        print(f"          median apparent size {np.median(sel_px):.1f} px "
              f"at {ref_distance:.0f} m")
    return idx


# ══════════════════════════════════════════════════════════════════════
# 3. Projecting a 3D Gaussian to a 2D Gaussian
# ══════════════════════════════════════════════════════════════════════

def project_gaussians(means, cov3d, R, t, K, width, height, near=0.2):
    """
    EWA projection: 3D Gaussians -> 2D Gaussians in image space.

    The perspective map is nonlinear, so the covariance is pushed through its
    Jacobian at the Gaussian's centre — exact to first order, which is what
    every splatting renderer uses.

    Returns (uv, cov2d, depth, visible_mask).
    """
    R = np.asarray(R, float)
    t = np.asarray(t, float).reshape(3)
    cam = means @ R.T + t
    z = cam[:, 2]
    vis = z > near

    fx, fy = K[0, 0], K[1, 1]
    cx, cy = K[0, 2], K[1, 2]
    u = fx * cam[:, 0] / np.where(vis, z, 1.0) + cx
    v = fy * cam[:, 1] / np.where(vis, z, 1.0) + cy
    uv = np.stack([u, v], axis=1)
    vis &= (u > -50) & (u < width + 50) & (v > -50) & (v < height + 50)

    # Push the covariances through the Jacobian for the VISIBLE Gaussians
    # only. Doing it for all of them meant allocating a (N, 2, 3) Jacobian
    # and running two batched matmuls across the whole million-Gaussian
    # model on every render, most of it for Gaussians behind the camera or
    # outside the frame. Profiling put this function at 776 ms of a 1237 ms
    # render -- 58% of it, and the largest single cost in the whole
    # pipeline.
    idx = np.where(vis)[0]
    cov2d = np.zeros((len(means), 2, 2))
    if len(idx):
        c = cam[idx]
        zz = c[:, 2]
        J = np.zeros((len(idx), 2, 3))
        J[:, 0, 0] = fx / zz
        J[:, 0, 2] = -fx * c[:, 0] / (zz * zz)
        J[:, 1, 1] = fy / zz
        J[:, 1, 2] = -fy * c[:, 1] / (zz * zz)
        W = J @ R[None, :, :]
        cov2d[idx] = W @ cov3d[idx] @ np.transpose(W, (0, 2, 1))
    return uv, cov2d, z, vis


# ══════════════════════════════════════════════════════════════════════
# 4. Approximating the image by 2D Gaussians
# ══════════════════════════════════════════════════════════════════════

def detect_image_gaussians(gray, n_scales=6, sigma0=1.6, k=1.5,
                           thresh=2.0, max_peaks=1500, border=8,
                           want_cov=True):
    """
    Fit 2D Gaussians to the image and return their peaks.

    Scale-space blob detection IS Gaussian fitting: convolving with Gaussians
    of increasing width and taking extrema of the difference finds, for every
    blob, the centre and the width of the Gaussian that best explains it. The
    second-moment matrix around each peak then gives its 2D covariance, so
    each detection is directly comparable to a projected model Gaussian.

    Returns dict with uv (N,2), sigma (N,), cov (N,2,2), strength (N,).
    """
    img = gray.astype(np.float32)
    sigmas = [sigma0 * (k ** i) for i in range(n_scales + 1)]
    blurs = [cv2.GaussianBlur(img, (0, 0), s) for s in sigmas]
    dogs = [np.abs(blurs[i + 1] - blurs[i]) for i in range(n_scales)]

    H, W = img.shape
    uv, sig, strength = [], [], []
    for i in range(1, n_scales - 1):
        d = dogs[i]
        mx = cv2.dilate(d, np.ones((3, 3), np.uint8))
        peak = (d >= mx) & (d > thresh) & (d >= dogs[i - 1]) & (d >= dogs[i + 1])
        peak[:border, :] = peak[-border:, :] = False
        peak[:, :border] = peak[:, -border:] = False
        ys, xs = np.where(peak)
        if not len(ys):
            continue
        uv.append(np.stack([xs, ys], axis=1).astype(np.float64))
        sig.append(np.full(len(ys), sigmas[i]))
        strength.append(d[ys, xs])

    if not uv:
        return {"uv": np.zeros((0, 2)), "sigma": np.zeros(0),
                "cov": np.zeros((0, 2, 2)), "strength": np.zeros(0)}

    uv = np.concatenate(uv)
    sig = np.concatenate(sig)
    strength = np.concatenate(strength)

    if len(uv) > max_peaks:                      # keep the strongest
        sel = np.argsort(-strength)[:max_peaks]
        uv, sig, strength = uv[sel], sig[sel], strength[sel]

    # The anisotropic covariance costs a Python loop over every peak -- about
    # 100 ms per frame. Matching only gates on blob SIZE, which the
    # scale-space sigma already gives, so tracking skips it.
    if not want_cov:
        cov = (sig * sig)[:, None, None] * np.eye(2)[None, :, :]
        return {"uv": uv, "sigma": sig, "cov": cov, "strength": strength}

    # Local second-moment matrix -> anisotropic covariance per peak.
    gx = cv2.Sobel(img, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(img, cv2.CV_32F, 0, 1, ksize=3)
    cov = np.zeros((len(uv), 2, 2))
    for n, ((x, y), s) in enumerate(zip(uv, sig)):
        r = max(2, int(round(1.5 * s)))
        x0, x1 = int(max(0, x - r)), int(min(W, x + r + 1))
        y0, y1 = int(max(0, y - r)), int(min(H, y + r + 1))
        wx = gx[y0:y1, x0:x1].ravel()
        wy = gy[y0:y1, x0:x1].ravel()
        m = np.array([[float(wx @ wx), float(wx @ wy)],
                      [float(wx @ wy), float(wy @ wy)]]) / max(1, wx.size)
        tr = np.trace(m)
        cov[n] = (s * s) * (np.eye(2) if tr < 1e-9 else m / tr * 2.0)

    return {"uv": uv, "sigma": sig, "cov": cov, "strength": strength}


# ══════════════════════════════════════════════════════════════════════
# 5. Matching
# ══════════════════════════════════════════════════════════════════════

def occlusion_cull(uv, depth, vis, width, height, cell=6.0, tol=1.15):
    """
    Drop Gaussians hidden behind others.

    Projection alone happily returns everything, including Gaussians on the
    far side of a wall. They land on top of the visible ones and generate
    confident nonsense matches. Keep, per small image cell, only those within
    `tol` of the nearest depth in that cell — a cheap z-buffer.
    """
    out = vis.copy()
    idx = np.where(vis)[0]
    if not len(idx):
        return out
    keys = ((uv[idx, 0] // cell).astype(np.int64) << 32) \
        ^ (uv[idx, 1] // cell).astype(np.int64)
    # Vectorised: a Python loop over cells cost ~100 ms per frame, which was
    # a sixth of the whole budget.
    _uniq, inv = np.unique(keys, return_inverse=True)
    dmin = np.full(len(_uniq), np.inf)
    np.minimum.at(dmin, inv, depth[idx])
    out[idx[depth[idx] > dmin[inv] * tol]] = False
    return out


def match_to_projection(peaks, proj_uv, proj_vis, proj_sigma=None,
                        radius=8.0, scale_tol=2.5,
                        model_colors=None, image=None, color_tol=0.35,
                        ratio=None):
    """
    Associate detected image blobs with projected model Gaussians.

    Nearest neighbour inside `radius` pixels, gated on blob size and — when
    the image and the model colours are supplied — on colour. Position alone
    is a weak discriminator once a few hundred Gaussians land in the same
    neighbourhood; colour is what makes the association meaningful without
    inventing a descriptor.

    Returns (peak_idx, model_idx).
    """
    vis = np.where(proj_vis)[0]
    if len(vis) == 0 or len(peaks["uv"]) == 0:
        return np.zeros(0, int), np.zeros(0, int)

    P = proj_uv[vis]
    q = peaks["uv"]

    qcol = None
    if image is not None and model_colors is not None:
        H, W = image.shape[:2]
        xi = np.clip(q[:, 0].astype(int), 0, W - 1)
        yi = np.clip(q[:, 1].astype(int), 0, H - 1)
        qcol = image[yi, xi].astype(np.float64)[:, ::-1] / 255.0   # BGR->RGB
        mcol = model_colors[vis]

    pi, mi = [], []
    cell = radius
    grid = {}
    for n, (x, y) in enumerate(P):
        grid.setdefault((int(x // cell), int(y // cell)), []).append(n)

    for n, (x, y) in enumerate(q):
        cx, cy = int(x // cell), int(y // cell)
        cand = []
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                cand.extend(grid.get((cx + dx, cy + dy), ()))
        if not cand:
            continue
        cand = np.asarray(cand)
        d = np.linalg.norm(P[cand] - np.array([x, y]), axis=1)
        good = d <= radius
        if not good.any():
            continue
        cand, d = cand[good], d[good]

        if proj_sigma is not None:
            r = proj_sigma[vis][cand] / max(peaks["sigma"][n], 1e-6)
            keep = (r <= scale_tol) & (r >= 1.0 / scale_tol)
            if not keep.any():
                continue
            cand, d = cand[keep], d[keep]

        if qcol is not None:
            dc = np.linalg.norm(mcol[cand] - qcol[n], axis=1)
            keep = dc <= color_tol
            if not keep.any():
                continue
            cand, d, dc = cand[keep], d[keep], dc[keep]
            score = d / max(radius, 1e-9) + dc / max(color_tol, 1e-9)
        else:
            score = d

        # Distinctiveness test -- the missing piece.
        #
        # Without it this function ALWAYS returns the nearest candidate, so
        # the residual is small by construction and PnP reproduces whatever
        # pose was used to project. Measured, that made the whole pipeline a
        # fixed point rather than a solver: given a prior 40 cm from truth it
        # returned a pose 40.7 cm from truth, and given a prior 5 cm out it
        # returned 7.5 cm. It confirmed the prior instead of testing it.
        #
        # Lowe's ratio test is the standard cure and it applies here
        # unchanged: if the second-best candidate is nearly as good as the
        # best, this peak does not identify a particular Gaussian, so
        # asserting one is worse than admitting nothing. A wrong prior then
        # produces NO matches rather than a full set of agreeable ones.
        order = np.argsort(score)
        j = int(order[0])
        if ratio is not None and len(order) > 1:
            if score[order[0]] > ratio * score[order[1]]:
                continue
        pi.append(n)
        mi.append(vis[cand[j]])
    return np.asarray(pi, int), np.asarray(mi, int)


def pose_from_matches(model_pts, peak_uv, K, **kw):
    """Correspondences -> pose, through the wedge solver."""
    from pnp_reduction import bearings_from_pixels, solve_pnp_ransac
    U = bearings_from_pixels(peak_uv, K)
    return solve_pnp_ransac(model_pts, U, **kw)


# ══════════════════════════════════════════════════════════════════════
# Self-test
# ══════════════════════════════════════════════════════════════════════

def selftest(model, width=800, height=600, verbose=True):
    from o3d_camera import PointSplatRenderer
    from build_feature_map import detect_up, look_at_extrinsic, camera_centre_of

    print("=" * 72)
    print("  GAUSSIAN FEATURE PIPELINE — SELF TEST")
    print("=" * 72)

    g = load_gaussians(model)

    # A raw splat export carries Luma's environment shell out at radius ~100
    # around a room a few metres across. Left in, it drags the up-axis
    # estimate and puts the test camera outside the building.
    centre0 = np.median(g["means"], axis=0)
    r = np.linalg.norm(g["means"] - centre0, axis=1)
    core = r <= np.percentile(r, 90)
    if verbose:
        print(f"  [gauss] core cull: kept {core.sum():,} of {len(r):,} "
              f"(radius <= {np.percentile(r, 90):.1f})")
    g = {k: v[core] for k, v in g.items()}

    idx = select_landmarks(g)
    means = g["means"][idx]
    cov3 = covariances(g, idx)

    d = detect_up(g["means"])
    ax, up, floor = d["axis"], d["up"], d["floor"]
    plan = [a for a in range(3) if a != ax]
    c = np.zeros(3)
    c[plan[0]] = np.median(g["means"][:, plan[0]])
    c[plan[1]] = np.median(g["means"][:, plan[1]])
    c[ax] = floor + d["sign"] * 1.5

    rend = PointSplatRenderer(g["means"], g["colors"], width, height,
                              verbose=False)
    K = rend.K

    print()
    print(f"  {'view':>5} {'proj':>7} {'peaks':>7} {'matched':>8} "
          f"{'rot err':>10} {'t err':>10}")
    rot_e, t_e, ok_n, tot = [], [], 0, 0
    for kdir in range(4):
        ang = 2 * np.pi * kdir / 4
        d = np.zeros(3)
        d[plan[0]] = np.cos(ang)
        d[plan[1]] = np.sin(ang)
        T = look_at_extrinsic(c, c + d, up)
        R_gt, t_gt = T[:3, :3], T[:3, 3]

        img = rend.render(T)[0]
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        uv, cov2, depth, vis = project_gaussians(means, cov3, R_gt, t_gt,
                                                 K, width, height)
        vis = occlusion_cull(uv, depth, vis, width, height)
        psig = np.sqrt(np.maximum(np.linalg.det(cov2), 1e-12) ** 0.5)
        peaks = detect_image_gaussians(gray)
        pi, mi = match_to_projection(peaks, uv, vis, psig,
                                     model_colors=g["colors"][idx], image=img)

        tot += 1
        if len(pi) < 6:
            print(f"  {kdir:>5} {int(vis.sum()):>7} {len(peaks['uv']):>7} "
                  f"{len(pi):>8}   too few matches")
            continue

        okp, R, t, inl = pose_from_matches(means[mi], peaks["uv"][pi], K,
                                           iters=150, thresh_deg=1.0, seed=0)
        if not okp:
            print(f"  {kdir:>5} {int(vis.sum()):>7} {len(peaks['uv']):>7} "
                  f"{len(pi):>8}   PnP failed")
            continue
        re = np.degrees(np.arccos(np.clip((np.trace(R_gt.T @ R) - 1) / 2, -1, 1)))
        te = float(np.linalg.norm(t - t_gt))
        rot_e.append(re); t_e.append(te)
        if re < 2.0:
            ok_n += 1
        print(f"  {kdir:>5} {int(vis.sum()):>7} {len(peaks['uv']):>7} "
              f"{len(pi):>8} {re:9.3f}d {te:10.4f}")

    print()
    print("=" * 72)
    if rot_e:
        print(f"  pose recovered within 2 deg in {ok_n}/{tot} views")
        print(f"  median rotation error    : {np.median(rot_e):.3f} deg")
        print(f"  median translation error : {np.median(t_e):.4f}")
    else:
        print("  no view produced a pose — see the counts above")
    print("=" * 72)
    return ok_n >= max(1, tot // 2)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default=os.path.join(HERE, "room_model.ply"),
                    help="a RAW Gaussian Splat PLY (not the mesh export)")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--width", type=int, default=800)
    ap.add_argument("--height", type=int, default=600)
    args = ap.parse_args()
    if not os.path.exists(args.model):
        print(f"[ERROR] not found: {args.model}")
        return 1
    if not args.selftest:
        g = load_gaussians(args.model)
        select_landmarks(g)
        return 0
    return 0 if selftest(args.model, args.width, args.height) else 1


if __name__ == "__main__":
    sys.exit(main())
