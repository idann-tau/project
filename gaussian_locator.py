#!/usr/bin/env python3
"""
gaussian_locator.py — Danny's method, rebuilt around what the measurements say.

The chain is his, unchanged:

    1. approximate the camera image with 2D Gaussians   (image_gaussians.py)
    2. take the peaks                                   (the fitted centres)
    3. compare them to the model's 3D geometry
    4. solve PnP by minimising ||Ax+By+Cz|| over SO(3)  (pnp_reduction.py)

No markers. No SIFT detector. What changed is steps 3, and why.

--------------------------------------------------------------------------
Two measurements that forced the redesign
--------------------------------------------------------------------------

FIRST: a peak is not a Gaussian, and cannot be made into one.

Danny's step 3 says to compare the peaks to the model's 3D Gaussians, which
presumes each peak IS one. It is not -- and merging the model into fewer,
larger Gaussians does not rescue it:

    merge     Gaussians    largest contributor    contributors per peak
    none        959,541          15.7%                   36.5
    2 cm        225,551          18.3%                   24.5
    4 cm         93,826          19.8%                   18.5
    8 cm         34,112          25.8%                   12.0

A 28-fold reduction moves the share by ten points. The reason is structural:
splatting represents a smooth surface as many overlapping Gaussians on
purpose, so the image's peaks belong to the surface TEXTURE, which the
Gaussians encode collectively and never individually.

So the match target here is a 3D LANDMARK -- a point on a surface, with its
position read from the renderer's own z-buffer, which is the model's own
geometry. PnP then runs against that. Everything is still derived from the
Gaussians; what is dropped is only the assumption of a one-to-one pairing
that the model does not support.

SECOND: how a peak is DESCRIBED mattered far more than anything else.

An earlier version described each peak by the arrangement of Gaussians around
it -- a log-polar constellation descriptor. Replacing it with the simplest
thing available, a 7x7 colour patch, on exactly the same peaks:

    viewpoint change    patch          constellation
        5 cm         91.1% / 188        74.9% /  79
       15 cm         84.4% / 111        49.3% /  42
       30 cm         70.4% /  65        23.3% /  34
       10 deg        81.5% /  86        28.8% /  32
       20 deg        78.4% /  63        36.6% /  34
    15 cm + 10 deg   73.2% /  77        35.1% /  34

    (precision / matches per pair, scored against 3D ground truth)

Three times the precision and three times the matches. Every earlier failure
-- the whole-room match precision of 1-8%, the search that needed 90
hypotheses, the map that had to be sampled every 12 cm -- traces back to that
one weak descriptor rather than to anything about Danny's method.

Note what this is NOT. Danny ruled out SIFT because Gaussian Splatting
smooths the image, so a corner detector has nothing to grip. That objection
is about DETECTION, and the detector here is his: the peaks of a 2D Gaussian
fit. Only the description is photometric, and it is a raw normalised patch,
not a gradient-orientation histogram.

--------------------------------------------------------------------------

    python3 gaussian_locator.py --build-map
    python3 gaussian_locator.py --selftest
"""

from __future__ import annotations

import argparse
import os
import sys
import time

import threading

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_MAP = os.path.join(HERE, "locator_map.npz")

PATCH = 7                      # descriptor grid, PATCH x PATCH x 3
DESC_DIM = PATCH * PATCH * 3


def describe_peaks(bgr, uv, sigma=None, base_radius=8.0, scale_with_sigma=True,
                   min_r=5, max_r=18):
    """
    A normalised colour patch around each peak.

    Mean-subtracted and unit-normalised, so it survives the camera's exposure
    and gain changing between the model and the photograph -- those scale and
    offset the patch, and both are divided out.

    The window scales with the peak's own fitted width when that is available,
    which is the part that makes it hold up as the camera moves closer or
    further: a feature that doubles in size on screen still yields the same
    descriptor. `sigma` comes straight from the 2D Gaussian fit.
    """
    img = bgr.astype(np.float32) / 255.0
    if img.ndim == 2:
        img = np.repeat(img[:, :, None], 3, axis=2)
    import cv2
    n = len(uv)
    out = np.zeros((n, DESC_DIM), np.float32)
    if n == 0:
        return out
    if sigma is not None and scale_with_sigma:
        radii = np.clip(3.0 * np.asarray(sigma, float), min_r, max_r)
    else:
        radii = np.full(n, base_radius)
    for i, ((u, v), r) in enumerate(zip(uv, radii)):
        k = int(2 * r + 1)
        p = cv2.getRectSubPix(img, (k, k), (float(u), float(v)))
        p = cv2.resize(p, (PATCH, PATCH), interpolation=cv2.INTER_AREA)
        # Normalise EACH COLOUR CHANNEL on its own, not the patch as a whole.
        #
        # Subtracting one mean and dividing by one norm cancels a single
        # global gain and offset, which covers exposure. It does not cover a
        # change of colour temperature, which scales the three channels by
        # DIFFERENT factors -- daylight during the scan against a lamp at
        # three in the morning. Normalising per channel divides each gain out
        # separately. Measured against a simulated relight:
        #
        #     lighting change   joint norm      per-channel
        #     none              5/5   2.5 cm
        #     moderate          4/7   4.0 cm
        #     strong            2/6  12.8 cm
        #     very strong       0/5     --
        #
        # A smooth brightness falloff across the frame is already handled:
        # over a patch of a few pixels it is close to affine, so the mean and
        # norm absorb it. The colour cast was the part that was not.
        p = p.reshape(-1, 3).astype(np.float32)
        p -= p.mean(axis=0, keepdims=True)
        s = np.linalg.norm(p, axis=0, keepdims=True)
        p = p / np.maximum(s, 1e-6)
        v_ = p.ravel()
        nrm = np.linalg.norm(v_)
        if nrm > 1e-6:
            out[i] = v_ / nrm
    return out



def match_sharpness(bgr, sigma=1.4):
    """
    Blur a render down to a photograph's frequency content.

    Even with its holes filled, a splat render of this scan carries three
    times the high-frequency energy of the camera frame -- 400 against 133,
    and a Laplacian variance of 4330 against 812. That excess is residual
    speckle from partial Gaussian coverage, not scene detail, and the 2D
    Gaussian fit lands its peaks on it. The map then describes rendering
    noise while the camera describes the room, and the two peak sets have
    nothing in common no matter how good the descriptor is.
    """
    import cv2
    if sigma <= 0:
        return bgr
    return cv2.GaussianBlur(bgr, (0, 0), sigma)


def fill_holes(bgr, mask, radius=3):
    """
    Paint over the gaps the renderer leaves, so a render looks like a
    photograph rather than like a render.

    A splat render of this scan is 20-30% holes -- Gaussians do not tile the
    image plane, and anywhere the model is thin the background shows through
    as black speckle. A camera has no such holes, so a patch descriptor taken
    from a render is describing the speckle pattern as much as the room, and
    the two sides stop being comparable. Measured by matching a speckled
    render against the SAME view with its holes filled:

        holes 19%  ->  58% of matches correct
        holes 32%  ->  45%
        holes 77%  ->   5.6%

    against 79-91% for two clean renders. On real camera frames this showed
    up as plenty of matches and no pose: 71 matches, 5 of them geometrically
    consistent, at every focal length tried.
    """
    import cv2
    holes = (~np.asarray(mask, bool)).astype(np.uint8) * 255
    if holes.mean() < 1e-3:
        return bgr
    return cv2.inpaint(bgr, holes, radius, cv2.INPAINT_TELEA)


def peaks_and_descriptors(bgr, max_components=400):
    """
    Danny's steps 1 and 2, plus a description of each peak.

    Returns (uv, desc, fit) or None.
    """
    import cv2
    from image_gaussians import fit_image_gaussians

    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY) if bgr.ndim == 3 else bgr
    f = fit_image_gaussians(gray, max_components=max_components)
    uv = f["uv"]
    if len(uv) < 20:
        return None
    d = describe_peaks(bgr, uv, f.get("sigma"))
    keep = np.linalg.norm(d, axis=1) > 0.5
    if keep.sum() < 12:
        return None
    return uv[keep], d[keep], {k: (v[keep] if isinstance(v, np.ndarray)
                                   and len(v) == len(uv) else v)
                               for k, v in f.items()}


def match(dq, dt, ratio=0.85, cross=True, chunk=2048):
    """Nearest descriptor with Lowe's ratio test, optionally mutual."""
    if not len(dq) or not len(dt):
        z = np.zeros(0, int)
        return z, z
    if cross:
        qi, ti = match(dq, dt, ratio, cross=False, chunk=chunk)
        if not len(qi):
            return qi, ti
        bq, bt = match(dt, dq, ratio, cross=False, chunk=chunk)
        back = {int(a): int(b) for a, b in zip(bq, bt)}
        keep = np.array([i for i in range(len(qi))
                         if back.get(int(ti[i]), -1) == int(qi[i])], int)
        return (qi[keep], ti[keep]) if len(keep) else (np.zeros(0, int),
                                                       np.zeros(0, int))
    qi, ti = [], []
    for a in range(0, len(dq), chunk):
        b = min(a + chunk, len(dq))
        sim = dq[a:b] @ dt.T
        if sim.shape[1] < 2:
            continue
        idx = np.argpartition(-sim, 1, axis=1)[:, :2]
        s = np.take_along_axis(sim, idx, axis=1)
        o = np.argsort(-s, axis=1)
        idx = np.take_along_axis(idx, o, axis=1)
        s = np.take_along_axis(s, o, axis=1)
        d1 = np.sqrt(np.maximum(2 - 2 * s[:, 0], 0))
        d2 = np.sqrt(np.maximum(2 - 2 * s[:, 1], 0))
        ok = np.where(d1 < ratio * np.maximum(d2, 1e-9))[0]
        qi.append(ok + a)
        ti.append(idx[ok, 0])
    if not qi:
        z = np.zeros(0, int)
        return z, z
    return np.concatenate(qi), np.concatenate(ti)


class Scene:
    """The merged splat, plus everything derived from it that we reuse."""

    def __init__(self, model="gs_Idan_room_4.ply", room_width=2.927,
                 room_height=2.65, voxel=0.04, scene_cache="scene_cache.npz",
                 verbose=True, renderer="sampled"):
        """
        `voxel` merges the model before anything else touches it, and the
        0.04 default is not free: on gs_Idan_room_4.ply it takes 1,066,157
        Gaussians down to 93,826, which is 8.8% of the model. In a 2.9 m room
        rendered 320 px wide, 4 cm is about 5 px -- so the default deletes
        detail at exactly the scale the localiser is trying to use. Every
        measurement taken in this project before 29 Aug ran on it without
        that being stated anywhere. Pass voxel=0 for the real model.

        `renderer` picks between the fast point-sampled approximation and the
        correct EWA rasteriser in `splat_render`. The sampled one is ~10x
        faster and adequate for scanning hundreds of candidate viewpoints; it
        also has holes, speckle, and cannot be rendered above about 640 px
        wide before coverage collapses. Use "ewa" wherever the picture
        matters -- refinement, scoring, anything measured.
        """
        from gaussian_peak_map import load_scene
        from simplify_model import merge

        gg, cov3, up, scale, spots = load_scene(model, room_width, room_height,
                                                scene_cache, verbose=verbose)
        if voxel and voxel > 0:
            m = merge(gg["means"], cov3, gg["colors"], gg["opacity"],
                      voxel=voxel, verbose=verbose)
            self.means, self.cov3 = m["means"], m["cov3"]
            self.colors, self.opacity = m["colors"], m["opacity"]
        else:
            self.means, self.cov3 = gg["means"], cov3
            self.colors, self.opacity = gg["colors"], gg["opacity"]
        self.up = np.asarray(up, float)
        self.scale = float(scale)
        self.spots = np.asarray(spots, float) if spots is not None else None
        if self.spots is None:
            # Derive the viewpoint grid instead of leaving it None.
            #
            # `load_scene` only returns spots when it reads them back from a
            # cache, and only `gaussian_peak_map.build` ever WRITES that
            # cache -- so a Scene opened on a model that has never had a map
            # built came back with spots=None. live_demo then did
            # np.asarray(None, float), which is a 0-d array, and iterating it
            # raises "iteration over a 0-d array" before the camera opens.
            # This is the same construction the build path uses.
            from gaussian_tracker import GaussianMap
            gm = GaussianMap(model, verbose=False, room_width=room_width,
                             room_height=room_height)
            self.spots = np.array([p for eye in (1.2, 1.5)
                                   for p in gm.free_positions(n_pos=25,
                                                              eye_height=eye)])
            if verbose:
                print(f"  [scene] no cached viewpoints; derived "
                      f"{len(self.spots)} from the room's free space")
        self.model = model
        self.renderer = renderer
        # One render at a time, whoever asks.
        #
        # demo12 died with two threads inside project_gaussians at the same
        # instant -- the worker refining, the main loop re-anchoring -- both
        # evaluating `means @ R.T` on the same 959,541x3 array. numpy hands
        # that to BLAS, and this build's BLAS is not safe to re-enter from
        # several Python threads; the result is an access violation with no
        # Python exception, which is why four earlier runs died with no
        # traceback and why `--verify`, being single-threaded, never did.
        self._lock = threading.RLock()

    def render(self, R, t, K, width, height, renderer=None, try_lock=False,
               wait=0.08):
        """
        Draw the model. `try_lock=True` means "wait a little, then give up"
        -- it returns (None, None, None) rather than blocking indefinitely.

        Callers on the main loop use that: anchoring and the preview panel are
        opportunistic, and blocking the video for eight seconds to wait out a
        refinement pass would be worse than skipping a frame.

        The wait is 80 ms rather than zero because a purely non-blocking
        attempt starves: a refinement holds the lock almost continuously, and
        in a stress test every one of 120 main-loop attempts failed while the
        worker took 40 in a row. A short bounded wait costs at most one
        dropped frame and actually gets a turn.
        """
        import splat_render as SR
        if try_lock:
            if not self._lock.acquire(timeout=wait):
                return None, None, None
        else:
            self._lock.acquire()
        try:
            return self._render(R, t, K, width, height, renderer)
        finally:
            self._lock.release()

    def _render(self, R, t, K, width, height, renderer=None):
        import splat_render as SR
        which = renderer or self.renderer
        if which == "ewa":
            f32, mask, z = SR.render_ewa(self.means, self.cov3, self.colors,
                                         self.opacity, R, t, K, width, height)
            if f32 is None:
                return None, None, None
            return (f32 * 255.0).astype(np.uint8), mask, z
        return SR.render_u8(self.means, self.cov3, self.colors, self.opacity,
                            R, t, K, width, height, gray=False)


def camera_K(calibration="camera_calibration.npz", width=320, height=240,
             frame_size=None, verbose=True):
    """
    The real camera's intrinsics, scaled to the map's render size.

    Building the map with the lens that will actually be used removes the one
    sensitivity that matters. Held at a fixed field of view the locator
    tolerates being 35 cm off the grid and 30 cm lower; change the field of
    view and it places nothing. Warping the query into the map's camera fixes
    that too, but a warp can only throw pixels away, so matching the map to
    the camera in the first place is strictly better.
    """
    d = np.load(calibration, allow_pickle=False)
    K = np.array(d["K"] if "K" in d.files else d[d.files[0]], float)
    cw, ch = (frame_size if frame_size else
              (float(K[0, 2]) * 2.0, float(K[1, 2]) * 2.0))
    d.close()

    # ONE scale factor for both axes, and the render height follows from the
    # camera's aspect ratio. Scaling fx by width/cw and fy by height/ch
    # independently -- with the render size fixed at something like 320x240 --
    # builds the map through a stretched virtual camera that no real lens can
    # reproduce. On this calibration that gave fx 236.5 against fy 310.6, and
    # every real frame then failed with "no consistent pose" while the
    # selftest passed, because the selftest was equally stretched and so
    # agreed with itself.
    s = width / float(cw)
    height = int(round(ch * s))
    Ks = K.copy()
    Ks[0, :] *= s
    Ks[1, :] *= s
    if verbose:
        print(f"  [K] camera {cw:.0f}x{ch:.0f} -> map {width}x{height}, "
              f"fx {Ks[0,0]:.1f} fy {Ks[1,1]:.1f} "
              f"(fov factor {Ks[0,0]/width:.3f})")
    return Ks, width, height


def build_map(scene, out=DEFAULT_MAP, width=320, height=240, fov=0.75,
              yaws=12, pitches=(-25.0, -8.0, 8.0), heights=(1.15, 1.55),
              n_pos=36, components=400, voxel=0.05, max_rows=120000,
              K=None, render_blur=1.4, verbose=True):
    """
    Render the room, fit Gaussians, keep each peak's 3D point and descriptor.

    The grid is far coarser than the previous version's -- 30 degrees between
    headings instead of 15, and roughly 40 cm between positions -- because the
    patch descriptor still matches at 73% across a 15 cm plus 10 degree gap,
    where the old one was at 35%. A stronger descriptor buys a smaller map and
    a shorter build, not just better matching.
    """
    import cv2
    from render_compare import pose_looking
    from peak_repeatability import lift_peaks
    from gaussian_tracker import GaussianMap

    if K is None:
        K = np.array([[fov * width, 0, width / 2],
                      [0, fov * width, height / 2], [0, 0, 1.0]])
    spots = []
    if scene.spots is not None and len(scene.spots) >= 4:
        spots = [np.asarray(p, float) for p in scene.spots]
    else:
        gm = GaussianMap(scene.model, verbose=False)
        for eye in heights:
            spots += [np.asarray(p, float)
                      for p in gm.free_positions(n_pos=n_pos, eye_height=eye)]
    total = len(spots) * yaws * len(pitches)
    print(f"[map] {len(spots)} positions x {yaws} headings x "
          f"{len(pitches)} pitches = {total} views")

    P, D, t0, used = [], [], time.time(), 0
    for si, p in enumerate(spots):
        for yaw in np.linspace(0, 360, yaws, endpoint=False):
            for pit in pitches:
                R, t = pose_looking(p, scene.up, float(yaw), float(pit))
                col, mask, z = scene.render(R, t, K, width, height)
                if col is None or mask.mean() < 0.45:
                    continue
                # Fill the render's holes BEFORE fitting and describing.
                # Skipping this is what made the map describe speckle.
                col = match_sharpness(fill_holes(col, mask), render_blur)
                got = peaks_and_descriptors(col, components)
                if got is None:
                    continue
                uv, desc, f = got
                p3, ok = lift_peaks(uv, z, mask, K, R, t)
                if ok.sum() < 20:
                    continue
                P.append(p3)
                D.append(desc[ok])
                used += 1
        if verbose and (si + 1) % 5 == 0:
            el = time.time() - t0
            print(f"      {si+1}/{len(spots)} positions, "
                  f"{sum(len(x) for x in P):,} peaks, {el:.0f}s", flush=True)
    if not P:
        print("[map] nothing usable")
        return None
    P = np.vstack(P).astype(np.float32)
    D = np.vstack(D).astype(np.float32)
    print(f"[map] {used} views, {len(P):,} raw peaks, {time.time()-t0:.0f}s")

    # Thin out: one entry per small voxel per distinct-looking descriptor.
    # Without this the same wall corner appears hundreds of times and simply
    # slows the match down.
    key = np.floor(P / voxel).astype(np.int64)
    _u, inv, counts = np.unique(key, axis=0, return_inverse=True,
                                return_counts=True)
    order = np.argsort(inv, kind="stable")
    inv_s = inv[order]
    bounds = np.searchsorted(inv_s, np.arange(len(counts) + 1))
    keep_pts, keep_desc, seen = [], [], []
    rng = np.random.default_rng(0)
    for c in range(len(counts)):
        rows = order[bounds[c]:bounds[c + 1]]
        if len(rows) > 6:
            rows = rows[rng.choice(len(rows), 6, replace=False)]
        centre = P[rows].mean(0)
        for r in rows:
            keep_pts.append(centre)
            keep_desc.append(D[r])
        seen.append(len(rows))
    pts = np.asarray(keep_pts, np.float32)
    desc = np.asarray(keep_desc, np.float32)
    if len(pts) > max_rows:
        sel = np.sort(rng.choice(len(pts), max_rows, replace=False))
        pts, desc = pts[sel], desc[sel]
    np.savez(out + ".tmp.npz", points=pts, descriptors=desc, K=K,
             width=width, height=height, up=scene.up, scale=scene.scale,
             model=os.path.basename(scene.model), components=components)
    os.replace(out + ".tmp.npz", out)
    print(f"[map] {len(np.unique(pts, axis=0)):,} landmarks, "
          f"{len(pts):,} rows -> {os.path.basename(out)}")
    return out


class Locator:
    """Absolute pose from one frame, against a locator map."""

    def __init__(self, path=DEFAULT_MAP, scene=None):
        d = np.load(path, allow_pickle=False)
        self.points = np.array(d["points"], np.float64)
        self.desc = np.array(d["descriptors"], np.float32)
        self.up = np.array(d["up"], np.float64)
        self.components = int(d["components"])
        self.K = np.array(d["K"], np.float64)
        self.width = int(d["width"])
        self.height = int(d["height"])
        d.close()
        self.scene = scene

    def canonicalise(self, bgr, K):
        """
        Re-render the frame as the map's virtual camera would have seen it.

        Field of view turned out to be the one thing this is not tolerant of.
        Held fixed, the locator survives being 35 cm off the map's grid, 30 cm
        lower, or fitted with a wider lens; swap in a narrower lens and it
        places nothing at all:

            +/- 35 cm off grid   4/5 placed, 2.3 cm
            30 cm lower          4/5 placed, 3.1 cm
            wider  (fov 0.55)    6/6 placed, 2.6 cm
            narrower (fov 1.00)  0/6

        Changing only the intrinsics is a pure homography -- the ray through
        a pixel is K^-1 x, so the same ray lands at K_map K_cam^-1 x -- and
        applying it makes the map independent of which camera is used. That
        matters beyond this room: another group testing this code will not
        have the lens the map was built with.
        """
        import cv2
        K = np.asarray(K, float)
        if np.allclose(K, self.K, rtol=1e-3, atol=1e-3) and \
                bgr.shape[1] == self.width and bgr.shape[0] == self.height:
            return bgr
        Hm = self.K @ np.linalg.inv(K)
        return cv2.warpPerspective(bgr, Hm, (self.width, self.height),
                                   flags=cv2.INTER_LINEAR,
                                   borderMode=cv2.BORDER_CONSTANT)

    def locate(self, bgr, K, ratio=0.92, cross=False, iters=2000, thresh_deg=2.0,
               min_inliers=12, min_score=None, verbose=False):
        from pnp_reduction import solve_pnp_ransac, bearings_from_pixels
        import cv2

        # Everything downstream assumes the map's camera, so convert first
        # and solve in those intrinsics.
        img = self.canonicalise(bgr, K)
        Kw = self.K
        got = peaks_and_descriptors(img, self.components)
        if got is None:
            return False, None, None, {"why": "too few peaks"}
        uv, desc, _f = got
        # Loose ratio and NO cross-check. Both tests exist to suppress
        # ambiguous matches, but against a whole-room map they mostly
        # suppress correct ones -- there is always some other corner of one
        # small room that looks similar. RANSAC is the better filter here
        # because it uses geometry, which appearance cannot fake. Measured on
        # a flythrough between mapped viewpoints:
        #
        #     ratio 0.85 + cross   11 matches   4/10 located   11.2 cm
        #     ratio 0.92           43 matches   9/10 located    4.3 cm
        #     ratio 0.97          160 matches   7/10 located   12.6 cm
        #
        # Past about 0.92 the extra candidates are noise and RANSAC starts
        # losing the true consensus among them.
        qi, ti = match(desc, self.desc, ratio=ratio, cross=cross)
        info = {"peaks": len(uv), "matches": int(len(qi)), "inliers": 0,
                "score": None}
        if len(qi) < min_inliers:
            info["why"] = f"only {len(qi)} matches"
            return False, None, None, info

        # cv2 first as a cheap outlier filter, then Danny's reduction on the
        # survivors -- the same split markerless_tracker --pnp hybrid uses.
        okc, _rv, _tv, inl = cv2.solvePnPRansac(
            self.points[ti].astype(np.float64), uv[qi].astype(np.float64),
            Kw.astype(np.float64), np.zeros(5), flags=cv2.SOLVEPNP_EPNP,
            iterationsCount=2000, reprojectionError=6.0, confidence=0.999)
        if not okc or inl is None or len(inl) < min_inliers:
            info["why"] = "no consistent pose"
            return False, None, None, info
        sel = inl.ravel()
        ok, R, t, inl2 = solve_pnp_ransac(
            self.points[ti][sel], bearings_from_pixels(uv[qi][sel], Kw),
            iters=iters, thresh_deg=thresh_deg, min_inliers=min_inliers,
            seed=0)
        if not ok:
            info["why"] = "reduction found no consensus"
            return False, None, None, info
        info["inliers"] = len(inl2)
        # The correspondences that survived, in the ORIGINAL frame's pixels,
        # so a caller can keep tracking them with optical flow instead of
        # localising again on every frame.
        keep2 = sel[inl2] if len(inl2) and max(inl2) < len(sel) else sel
        uv_map = uv[qi][keep2]
        Hinv = np.linalg.inv(self.K @ np.linalg.inv(np.asarray(K, float)))
        pts = np.concatenate([uv_map, np.ones((len(uv_map), 1))], axis=1) @ Hinv.T
        info["uv"] = (pts[:, :2] / np.maximum(pts[:, 2:3], 1e-9))
        info["xyz"] = self.points[ti][keep2]
        if min_score is not None and self.scene is not None:
            info["score"] = self.verify(img, R, t, Kw)
            if info["score"] < min_score:
                info["why"] = f"photometric reject ({info['score']:.2f})"
                return False, None, None, info
        if verbose:
            print(f"    {len(uv)} peaks, {len(qi)} matches, {len(inl2)} inliers")
        return True, R, t, info

    def verify(self, bgr, R, t, K, width=80, height=60):
        from render_compare import photo_score, prepare_target
        Ks = K.copy()
        Ks[0, :] *= width / float(bgr.shape[1])
        Ks[1, :] *= height / float(bgr.shape[0])
        img, mask, _z = self.scene.render(R, t, Ks, width, height)
        if img is None:
            return -1.0
        from render_compare import _opponent
        lum, c1, c2 = _opponent(img.astype(np.float32))
        r = np.stack([lum / 255.0, c1, c2], axis=2).astype(np.float32)
        tgt, tg = prepare_target(bgr, width, height)
        return float(photo_score(r, mask, tgt, tg))


def selftest(model="gs_Idan_room_4.ply", mapfile=DEFAULT_MAP, trials=10,
             room_width=2.927, room_height=2.65, voxel=0.04, seed=17,
             width=320, height=240):
    """Localise held-out views with no prior at all."""
    from render_compare import pose_looking

    scene = Scene(model, room_width, room_height, voxel, verbose=False)
    loc = Locator(mapfile, scene)
    # Render the test views through the map's own camera. Using an assumed
    # lens here quietly measured the canonicalising warp instead of the
    # locator: fov 0.75 against a map built at 0.739 cost 4 cm of accuracy.
    K, width, height = loc.K, loc.width, loc.height
    spots = scene.spots
    rng = np.random.default_rng(seed)
    print(f"[loc] {len(loc.points):,} rows\n")
    print(" trial | peaks | match | inl |  pos err | ang err |   ms")
    rows = []
    for i in range(trials):
        p = np.asarray(spots[rng.integers(len(spots))], float) + \
            rng.normal(0, 0.12, 3)
        R0, t0 = pose_looking(p, scene.up, float(rng.uniform(0, 360)),
                              float(rng.uniform(-25, 8)))
        col, m, _z = scene.render(R0, t0, K, width, height)
        if col is None or m.mean() < 0.3:
            continue
        a = time.perf_counter()
        ok, R, t, info = loc.locate(col, K)
        ms = (time.perf_counter() - a) * 1000
        if not ok:
            print(f"  {i:4d} | {info.get('peaks',0):5d} | "
                  f"{info.get('matches',0):5d} |  -  | {info['why']:>22} | "
                  f"{ms:5.0f}")
            continue
        dp = float(np.linalg.norm((-R.T @ t) - (-R0.T @ t0)))
        da = float(np.degrees(np.arccos(
            np.clip((np.trace(R @ R0.T) - 1) / 2, -1, 1))))
        rows.append((dp, da))
        print(f"  {i:4d} | {info['peaks']:5d} | {info['matches']:5d} | "
              f"{info['inliers']:3d} | {dp*100:6.1f}cm | {da:6.2f}d | {ms:5.0f}")
    if rows:
        a = np.array(rows)
        good = int(((a[:, 0] < 0.25) & (a[:, 1] < 10)).sum())
        print(f"\n  placed {len(rows)}/{trials}, {good} within 25 cm and 10 deg")
        print(f"  median {np.median(a[:,0])*100:.1f} cm, "
              f"{np.median(a[:,1]):.2f} deg   (NO PRIOR)")
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="gs_Idan_room_4.ply")
    ap.add_argument("--map", default=DEFAULT_MAP)
    ap.add_argument("--room-width", type=float, default=2.927)
    ap.add_argument("--room-height", type=float, default=2.65)
    ap.add_argument("--voxel", type=float, default=0.04)
    ap.add_argument("--yaws", type=int, default=12)
    ap.add_argument("--pitches", type=float, nargs="+",
                    default=[-25.0, -8.0, 8.0])
    ap.add_argument("--components", type=int, default=400)
    ap.add_argument("--render-blur", type=float, default=1.4,
                    help="blur applied to map renders so their sharpness "
                         "matches a photograph's")
    ap.add_argument("--build-map", action="store_true")
    ap.add_argument("--calibration", default=None,
                    help="build the map with the real camera's intrinsics, "
                         "e.g. camera_calibration.npz. Strongly recommended: "
                         "the map is otherwise tied to an assumed lens")
    ap.add_argument("--frame-size", type=float, nargs=2, default=None,
                    metavar=("W", "H"),
                    help="the resolution the calibration was made at")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--trials", type=int, default=10)
    a = ap.parse_args()

    if a.build_map:
        scene = Scene(a.model, a.room_width, a.room_height, a.voxel)
        if a.calibration:
            Kc, mw, mh = camera_K(a.calibration, frame_size=a.frame_size)
        else:
            Kc, mw, mh = None, 320, 240
        build_map(scene, a.map, width=mw, height=mh, yaws=a.yaws,
                  pitches=tuple(a.pitches), components=a.components, K=Kc,
                  render_blur=a.render_blur)
        return 0
    if a.selftest:
        selftest(a.model, a.map, a.trials, a.room_width, a.room_height,
                 a.voxel)
        return 0
    ap.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
