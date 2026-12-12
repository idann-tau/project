"""
An actual Gaussian Splatting rasteriser.

Why this exists
---------------
Everything in this project that "rendered the model" was drawing each Gaussian
as a single pixel at its centre. That ignores the covariance, the opacity and
the footprint -- which is to say, it ignores everything that makes a splat a
splat. Measured on our room model at 320x240, that renderer covered 3.2% of
the image and SIFT found 10 keypoints in it. A real splat covers 90.8% and
SIFT finds 323.

That difference invalidates several earlier conclusions rather than merely
improving them. The render-and-compare initialiser scoring 1 correct in 13 was
correlating the camera frame against an image that was 97% empty; the drift
monitor was judging the same. And Danny's prediction that SIFT cannot work on
splat imagery was never actually tested, because we never produced splat
imagery to test it on -- ten keypoints on a black field says nothing about
Gaussian Splatting.

How it works
------------
EWA splatting: each 3D Gaussian projects to a 2D Gaussian via the Jacobian of
the perspective map (`gaussian_features.project_gaussians` already does this).
The footprint is an ellipse, oriented, not a disc.

Rasterising a million oriented ellipses in numpy without a per-Gaussian Python
loop is the whole problem. The trick here is stochastic: represent each
footprint by a handful of samples drawn along its own principal axes, so the
scatter stays one vectorised `np.add.at` over all Gaussians at once and the
ellipse's orientation and extent are carried by where the samples land.

Occlusion is two passes rather than a sort. Pass one keeps the nearest depth
per pixel; pass two accumulates only the samples lying within a tolerance of
that front surface, so a wall does not bleed through from behind. This is the
same z-buffer idea `gaussian_features.occlusion_cull` uses on landmarks.
"""

from __future__ import annotations

import numpy as np

try:
    import cv2
except ImportError:                                  # pragma: no cover
    cv2 = None

from gaussian_features import project_gaussians


def _ellipse_axes(cov2):
    """
    Principal axes and radii of a batch of 2x2 covariances, in closed form.

    np.linalg.eigh on a million 2x2 matrices is needlessly slow when the
    eigen-decomposition of a symmetric 2x2 has a two-line solution.
    """
    a = cov2[:, 0, 0]
    b = cov2[:, 0, 1]
    d = cov2[:, 1, 1]
    tr = a + d
    diff = np.sqrt(np.maximum((a - d) ** 2 + 4.0 * b * b, 0.0))
    l1 = 0.5 * (tr + diff)
    l2 = 0.5 * (tr - diff)
    # Eigenvector for l1; fall back to the x axis where the matrix is isotropic.
    vx = np.where(np.abs(b) > 1e-12, l1 - d, 1.0)
    vy = np.where(np.abs(b) > 1e-12, b, 0.0)
    n = np.sqrt(vx * vx + vy * vy)
    n = np.where(n > 1e-12, n, 1.0)
    return (vx / n, vy / n,
            np.sqrt(np.maximum(l1, 1e-8)), np.sqrt(np.maximum(l2, 1e-8)))


def _sample_offsets(n_samples, seed=0):
    """Fixed unit-disc sample pattern, reused for every Gaussian."""
    rng = np.random.default_rng(seed)
    pts = [(0.0, 0.0)]
    k = n_samples - 1
    for i in range(k):
        # Sunflower pattern: even coverage without clumping.
        r = np.sqrt((i + 0.5) / k)
        th = np.pi * (1 + 5 ** 0.5) * i
        pts.append((r * np.cos(th), r * np.sin(th)))
    return np.array(pts, np.float64) * 1.4        # out to ~1.4 sigma


def render(means, cov3, colors, opacity, R, t, K, width, height,
           n_samples=9, max_radius=24.0, depth_tol=1.06, gray=True,
           seed=0, near=0.2, return_weight=False):
    """
    Render the splat from one pose.

    Returns (image, coverage_mask, depth). `image` is float in [0,1], either
    (H,W) grayscale or (H,W,3) BGR.

    With `return_weight`, also returns the accumulated per-pixel weight. That
    is what makes dominance measurable: a Gaussian's own peak weight divided
    by the total weight at its centre pixel is exactly the share of that
    pixel's light it owns, which is the quantity Danny's method needs to be
    close to 1 and which we measure at a median of 17%.
    """
    uv, cov2, depth, vis = project_gaussians(means, cov3, R, t, K,
                                             width, height, near=near)
    idx = np.where(vis)[0]
    if len(idx) < 32:
        return None, None, None

    # Antialiasing, exactly as the reference 3DGS implementation does it:
    # inflate the 2D covariance by a fraction of a pixel. Our Gaussians are
    # about 3 mm across, which at 2 m and fx=240 projects to 0.36 px -- most
    # of the model is SUB-PIXEL. Without this term each footprint is smaller
    # than the grid it is being drawn on, and the render comes out as
    # scattered dots rather than a surface.
    cov = cov2[idx].copy()
    cov[:, 0, 0] += 0.3
    cov[:, 1, 1] += 0.3
    ex, ey, r1, r2 = _ellipse_axes(cov)
    r1 = np.clip(r1, 0.35, max_radius)
    r2 = np.clip(r2, 0.35, max_radius)

    off = _sample_offsets(n_samples, seed)
    S = len(off)
    n = len(idx)

    # Sample positions: centre + a*(major axis) + b*(minor axis). One
    # vectorised expression over every Gaussian and every sample at once.
    ax = (ex * r1)[:, None] * off[None, :, 0] + (-ey * r2)[:, None] * off[None, :, 1]
    ay = (ey * r1)[:, None] * off[None, :, 0] + (ex * r2)[:, None] * off[None, :, 1]
    px = (uv[idx, 0][:, None] + ax).ravel()
    py = (uv[idx, 1][:, None] + ay).ravel()

    inb = (px >= 0) & (px < width - 1) & (py >= 0) & (py < height - 1)
    if inb.sum() < 32:
        return None, None, None
    px, py = px[inb], py[inb]
    x0 = px.astype(np.int64)
    y0 = py.astype(np.int64)
    fx = px - x0
    fy = py - y0

    dep = np.repeat(depth[idx], S)[inb]

    # Pass 1 -- nearest surface per pixel (nearest cell of the four).
    flat0 = y0 * width + x0
    zbuf = np.full(width * height, np.inf)
    np.minimum.at(zbuf, flat0, dep)

    # Pass 2 -- accumulate only what lies on that surface, so a wall behind
    # does not bleed through.
    front = dep <= zbuf[flat0] * depth_tol
    if front.sum() < 32:
        return None, None, None

    w0 = np.repeat(np.clip(opacity[idx], 0.01, 1.0), S)[inb]
    fall = np.tile(np.exp(-0.5 * (np.linalg.norm(off, axis=1) * 1.4) ** 2),
                   n)[inb]
    w0 = (w0 * fall)[front]
    x0, y0, fx, fy = x0[front], y0[front], fx[front], fy[front]

    src = colors[idx]
    lum = src @ np.array([0.114, 0.587, 0.299])
    chans = [np.repeat(lum, S)[inb][front]] if gray else \
        [np.repeat(src[:, c], S)[inb][front] for c in range(3)]

    npix = width * height
    acc_w = np.zeros(npix)
    accs = [np.zeros(npix) for _ in chans]
    # Bilinear deposit. A sub-pixel footprint dropped into a single integer
    # cell quantises to isolated dots; spreading it across the four
    # neighbours is what makes overlapping Gaussians sum into a surface.
    #
    # np.bincount, not np.add.at. They compute the same thing, but add.at
    # takes the unbuffered ufunc path -- an interpreted loop over every
    # element -- while bincount is a single C pass. There are sixteen of
    # these (four neighbours by weight plus three colours) over a few
    # million elements each, and on this scene that one difference is most
    # of the render time. Nothing about the output changes.
    for dx, dy, wgt in ((0, 0, (1 - fx) * (1 - fy)), (1, 0, fx * (1 - fy)),
                        (0, 1, (1 - fx) * fy), (1, 1, fx * fy)):
        f = (y0 + dy) * width + (x0 + dx)
        ww = w0 * wgt
        acc_w += np.bincount(f, weights=ww, minlength=npix)
        for i, ch in enumerate(chans):
            accs[i] += np.bincount(f, weights=ch * ww, minlength=npix)

    if gray:
        img = np.where(acc_w > 1e-9, accs[0] / np.maximum(acc_w, 1e-9), 0.0)
        img = img.reshape(height, width)
    else:
        img = np.stack([np.where(acc_w > 1e-9, a / np.maximum(acc_w, 1e-9), 0.0)
                        for a in accs], axis=1).reshape(height, width, 3)

    mask = (acc_w > 1e-6).reshape(height, width)
    zb = np.where(np.isfinite(zbuf), zbuf, 0.0).reshape(height, width)
    if return_weight:
        return (np.clip(img, 0.0, 1.0).astype(np.float32), mask, zb,
                acc_w.reshape(height, width), zbuf.reshape(height, width))
    # float32, matching render_small. cv2.Sobel refuses a float64 source
    # against a CV_32F destination, so a float64 return here fails only later,
    # inside photo_score, which is a confusing place to find out.
    return np.clip(img, 0.0, 1.0).astype(np.float32), mask, zb


def render_u8(*args, **kwargs):
    """Convenience: the same render as uint8, ready for SIFT or imwrite."""
    img, mask, z = render(*args, **kwargs)
    if img is None:
        return None, None, None
    return (img * 255).astype(np.uint8), mask, z


def render_ewa(means, cov3, colors, opacity, R, t, K, width, height,
               gray=False, near=0.2, tile=16, chunk=64, max_radius=192,
               w_cap=0.995, t_stop=0.003, max_gaussians=150_000):
    """
    A real EWA rasteriser: full footprint, exact front-to-back compositing.

    `render` above does two things that 3D Gaussian Splatting does not:

      1. it SAMPLES each Gaussian at nine points instead of evaluating it at
         every pixel its footprint covers. Nine samples cannot fill a
         footprint, so pixels no sample lands on stay empty -- the holes and
         speckle every matching experiment then had to fight. It also means
         the image cannot be rendered large: at 1280 px wide the same nine
         samples spread over sixteen times the pixels and coverage falls to
         9%, which is why every earlier measurement was stuck at 320x182.

      2. it composites by WEIGHTED AVERAGE, accs / acc_w. Splatting
         composites front to back with transmittance,
             C = sum_i c_i a_i prod_{j<i} (1 - a_j).
         Order is not a detail here: about 230 footprints cover each pixel of
         this scene, and averaging 230 Gaussians is a completely different
         picture from letting the nearest opaque ones occlude the rest.

    How the ordering is kept while staying vectorised
    -------------------------------------------------
    The image is cut into 16x16 tiles; each Gaussian is entered into the
    tiles its 3-sigma box touches; each tile's list is sorted by depth. A
    tile is then composited in chunks of 64 Gaussians, and within a chunk the
    exact sequential result is recovered with a cumulative product:

        P     = cumprod(1 - W, axis=0)          transmittance after each
        Tpre  = T0 * shift(P)                   transmittance before each
        C    += sum_i Tpre_i * W_i * c_i
        T     = T0 * P[-1]

    which is the strict front-to-back formula, not an approximation of it.
    Tiles stop early once no pixel in them has transmittance above 0.3%,
    which is where most of the speed comes from.

    Two mistakes from my first attempt, recorded because both are easy
    ----------------------------------------------------------------
      * radius was capped at 8 px. The median 3-sigma radius in this scene is
        10.6 px at 320 wide and the 99th percentile is 55, so nearly every
        Gaussian was being cut off square -- those were the visible blocks.
      * each depth layer was divided by its own accumulated weight before
        compositing. Where many Gaussians overlap that collapses the layer to
        its mean colour, which is exactly the contrast the front-to-back
        formula exists to produce. There is no normalisation here.

    Depth returned is the expected depth under the compositing weights,
    sum(T w z) / sum(T w), as in the reference implementation -- not the
    nearest centre, which is what the sampled renderer returned.
    """
    from gaussian_features import project_gaussians

    uv, cov2, depth, vis = project_gaussians(means, cov3, R, t, K,
                                             width, height, near=near)
    idx = np.where(vis)[0]
    if len(idx) < 32:
        return None, None, None

    C = cov2[idx].astype(np.float32)
    a11 = C[:, 0, 0] + 0.3                 # reference antialiasing term
    a22 = C[:, 1, 1] + 0.3
    a12 = C[:, 0, 1]
    det = np.maximum(a11 * a22 - a12 * a12, 1e-9)
    i00, i11, i01 = a22 / det, a11 / det, -a12 / det

    half = 0.5 * (a11 + a22)               # true major axis, not max(a11,a22)
    rad = 3.0 * np.sqrt(half + np.sqrt(np.maximum(half * half - det, 0.0)))
    rad = np.minimum(rad, max_radius).astype(np.float32)

    # Cost cap. How many Gaussians are visible depends enormously on where
    # the camera is: 45,833 at the reference pose in this room, but 402,492
    # from floor level and 370,387 standing 30 cm off a wall, because the
    # frustum then contains most of the scene. Render time follows -- 2.4 s
    # against 9.3 s -- and refinement visits exactly those awkward poses. So
    # when the count runs away, keep the Gaussians that can actually affect
    # the picture (opacity times footprint area) and drop the tail.
    if max_gaussians and len(idx) > max_gaussians:
        weight = (np.clip(opacity.ravel()[idx], 0.0, 1.0)
                  * np.maximum(det, 1e-9) ** 0.25)
        keep = np.argpartition(-weight, max_gaussians)[:max_gaussians]
        idx = idx[keep]
        i00, i11, i01 = i00[keep], i11[keep], i01[keep]
        rad = rad[keep]

    u0 = uv[idx, 0].astype(np.float32)
    v0 = uv[idx, 1].astype(np.float32)
    dep = depth[idx].astype(np.float32)
    alpha = np.clip(opacity.ravel()[idx], 0.0, w_cap).astype(np.float32)
    src = colors[idx].astype(np.float32)
    cols = (src @ np.array([0.114, 0.587, 0.299], np.float32))[:, None] \
        if gray else src
    nch = cols.shape[1]

    # --- which tiles does each Gaussian touch --------------------------
    ntx = (width + tile - 1) // tile
    nty = (height + tile - 1) // tile
    tx0 = np.clip(np.floor((u0 - rad) / tile), 0, ntx - 1).astype(np.int64)
    tx1 = np.clip(np.floor((u0 + rad) / tile), 0, ntx - 1).astype(np.int64)
    ty0 = np.clip(np.floor((v0 - rad) / tile), 0, nty - 1).astype(np.int64)
    ty1 = np.clip(np.floor((v0 + rad) / tile), 0, nty - 1).astype(np.int64)
    nx, ny = tx1 - tx0 + 1, ty1 - ty0 + 1
    cnt = nx * ny
    keep = cnt > 0
    if not keep.any():
        return None, None, None
    total = int(cnt.sum())
    g = np.repeat(np.arange(len(idx)), cnt)
    base = np.repeat(np.cumsum(cnt) - cnt, cnt)
    off = np.arange(total) - base
    nxr = np.repeat(nx, cnt)
    tid = (np.repeat(ty0, cnt) + off // nxr) * ntx \
        + (np.repeat(tx0, cnt) + off % nxr)

    order = np.lexsort((dep[g], tid))      # tile major, depth minor
    g, tid = g[order], tid[order]
    starts = np.searchsorted(tid, np.arange(ntx * nty), side="left")
    ends = np.searchsorted(tid, np.arange(ntx * nty), side="right")

    out = np.zeros((height, width, nch), np.float32)
    zn = np.zeros((height, width), np.float32)
    zd = np.zeros((height, width), np.float32)
    cov = np.zeros((height, width), bool)

    py, px = np.meshgrid(np.arange(tile, dtype=np.float32),
                         np.arange(tile, dtype=np.float32), indexing="ij")
    px, py = px.ravel(), py.ravel()

    for ti in range(ntx * nty):
        s, e = starts[ti], ends[ti]
        if s >= e:
            continue
        tyi, txi = divmod(ti, ntx)
        x0, y0 = txi * tile, tyi * tile
        w_t = min(tile, width - x0)
        h_t = min(tile, height - y0)
        inside = (px < w_t) & (py < h_t)
        X = px + x0
        Y = py + y0
        n = X.size
        T = np.ones(n, np.float32)
        acc = np.zeros((n, nch), np.float32)
        azn = np.zeros(n, np.float32)
        azd = np.zeros(n, np.float32)
        lst = g[s:e]
        for c0 in range(0, len(lst), chunk):
            sel = lst[c0:c0 + chunk]
            dx = X[None, :] - u0[sel][:, None]
            dy = Y[None, :] - v0[sel][:, None]
            q = (i00[sel][:, None] * dx * dx
                 + 2.0 * i01[sel][:, None] * dx * dy
                 + i11[sel][:, None] * dy * dy)
            W = alpha[sel][:, None] * np.exp(-0.5 * np.minimum(q, 60.0))
            W[q > 9.0] = 0.0               # outside 3 sigma, as in reference
            P = np.cumprod(1.0 - W, axis=0)
            Tpre = np.empty_like(P)
            Tpre[0] = T
            Tpre[1:] = T * P[:-1]
            contrib = Tpre * W             # (m, n)
            acc += contrib.T @ cols[sel]
            azd += contrib.sum(0)
            azn += contrib.T @ dep[sel]
            T = T * P[-1]
            if T.max() < t_stop:
                break
        sl = (slice(y0, y0 + h_t), slice(x0, x0 + w_t))
        m = inside.reshape(tile, tile)[:h_t, :w_t]
        out[sl] = acc.reshape(tile, tile, nch)[:h_t, :w_t]
        zn[sl] = azn.reshape(tile, tile)[:h_t, :w_t]
        zd[sl] = azd.reshape(tile, tile)[:h_t, :w_t]
        cov[sl] = m & (zd[sl] > 1e-4)

    img = out[..., 0] if gray else out
    z = np.where(zd > 1e-6, zn / np.maximum(zd, 1e-6), 0.0).astype(np.float32)
    return np.clip(img, 0.0, 1.0).astype(np.float32), cov, z
