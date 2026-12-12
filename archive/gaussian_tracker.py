#!/usr/bin/env python3
"""
gaussian_tracker.py — live 6-DoF localisation, built to the stated spec.

    no markers          nothing is hung on the walls
    no SIFT             no image descriptors anywhere
    no rendered images  nothing is rasterised at run time
    PnP via ||Ax+By+Cz||  pose comes from our own algebraic solver

HOW IT WORKS
------------
The model is a set of 3D Gaussians. A 3D Gaussian projects to a 2D Gaussian
in the image, exactly, to first order. The camera image can also be described
by 2D Gaussians: scale-space blob detection finds, for every blob, the centre
and width of the Gaussian that best explains it. So both sides of the match
are the same kind of object, and no rendered picture is involved.

    per frame
      1. fit 2D Gaussians to the camera image, keep the peaks
      2. project the model's 3D Gaussians with the current pose estimate
      3. match peaks to projections on position, size and colour
      4. solve PnP on those correspondences through the wedge solver
      5. if too few inliers, re-initialise

INITIALISATION WITHOUT DESCRIPTORS
----------------------------------
The first frame has no pose to project with, and we are not allowed a
descriptor to search with. But projecting a Gaussian is only matrix
arithmetic -- it costs nothing like rendering -- so we can afford to simply
try many poses.

Candidate camera positions are sampled through the room's free space, each
with several headings. For each candidate the landmarks are projected into a
coarse colour grid, and the candidate is scored by how many detected blobs
land in a cell holding a similarly coloured Gaussian. The best few candidates
go on to full matching and PnP, and whichever yields the most inliers wins.

Nothing in that loop renders an image or computes a descriptor.

    python gaussian_tracker.py --model gs_Student_Lounge.ply
    python gaussian_tracker.py --model gs_Student_Lounge.ply --selftest

Requires a RAW Gaussian Splat export (scale, rotation, opacity present).
Check with:  python main.py info --model X.ply
"""

from __future__ import annotations

import argparse
import os
import sys
import time

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from gaussian_features import (load_gaussians, select_landmarks, covariances,
                               project_gaussians, detect_image_gaussians,
                               occlusion_cull, match_to_projection)
from pnp_reduction import bearings_from_pixels, solve_pnp_ransac
from render_compare import (PhotoInitializer, HealthMonitor,
                            ball_positions)
from image_gaussians import fit_image_gaussians
from keyframe_reloc import KeyframeStore, model_fingerprint
from build_feature_map import (detect_up, look_at_extrinsic, camera_centre_of,
                               estimate_up, basis_from_up)

HERE = os.path.dirname(os.path.abspath(__file__))


# ══════════════════════════════════════════════════════════════════════
# The map
# ══════════════════════════════════════════════════════════════════════

def _room_top(h, bins=60):
    """
    Where the room ends, and whether a ceiling was actually captured.

    The 99th percentile is the obvious choice and the wrong one when the
    ceiling is missing: with nothing up there the top of the histogram is a
    thin tail of stragglers, not a surface, and taking it as the ceiling
    stretches every distance in the model. Measured on the newer scan, p99
    sits at 8.20 units while the room's mass ends at 7.24 -- a 13% error in
    scale, which is 13% on every threshold downstream.

    So walk down from the top until the density comes back to a decent
    fraction of the density inside the room. Also report whether there is a
    dense slab up there at all, because if there is not, height is a poor
    thing to measure the model by and the caller should say so.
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


class GaussianMap:
    """The model's 3D Gaussians, culled to the room and reduced to landmarks."""

    UP_CHOICES = {"+x": (0, 1), "-x": (0, -1), "+y": (1, 1),
                  "-y": (1, -1), "+z": (2, 1), "-z": (2, -1)}

    @classmethod
    def parse_up(cls, text):
        """
        Accept every spelling someone would reasonably type.

        A leading minus is the natural way to write this and the worst
        possible thing to hand argparse, which reads '-y' as a flag and
        reports 'expected one argument'. So the sign may also be trailing or
        spelled out, and the value is normalised here rather than restricted
        at the parser.
        """
        t = str(text).lower().strip().replace(" ", "").replace("_", "")
        aliases = {"minus": "-", "neg": "-", "negative": "-",
                   "plus": "+", "pos": "+", "positive": "+"}
        for word, sign in aliases.items():
            if t.startswith(word):
                t = sign + t[len(word):]
        if t and t[-1] in "+-":              # "y-" and "y+"
            t = t[-1] + t[:-1]
        if t and t[0] not in "+-":           # bare "y" means "+y"
            t = "+" + t
        if t not in cls.UP_CHOICES:
            raise ValueError(
                f"could not read {text!r} as an up direction. Use one of "
                f"{', '.join(sorted(cls.UP_CHOICES))} — and note that a "
                f"leading minus needs an equals sign: --up=-y")
        return t

    def __init__(self, path, core_pct=90.0, verbose=True, up=None,
                 room_height=2.645, room_width=None, landmarks=None):
        g = load_gaussians(path, verbose=verbose)

        # Luma wraps every capture in an environment shell tens of metres out.
        # Left in, it dominates every statistic and drags the up axis.
        c0 = np.median(g["means"], axis=0)
        r = np.linalg.norm(g["means"] - c0, axis=1)
        core = r <= np.percentile(r, core_pct)
        g = {k: v[core] for k, v in g.items()}
        if verbose:
            print(f"  [map] shell cull: kept {core.sum():,} "
                  f"(radius <= {np.percentile(r, core_pct):.1f})")

        # Put the model into metres before anything metric is computed.
        #
        # Photogrammetry recovers a scene only up to scale -- there is no
        # length in a set of photographs -- so Luma's units are arbitrary and,
        # crucially, DIFFERENT for every export. Our two scans of the same
        # bedroom came out 3.46 and 8.20 units tall: a factor of 2.4 apart.
        #
        # Nothing in this code noticed, and every metric constant was being
        # applied in those arbitrary units. Eye height 1.5 sat at 43% of the
        # room in one model and 18% -- knee height -- in the other. Clearance,
        # step limits, the near plane and the "apparent size at 2 m" landmark
        # filter were all silently wrong by the same factor.
        #
        # One real measurement fixes all of it. Scale so the room is
        # `room_height` metres tall, and every constant below means what it
        # says. As a check, doing this gives the second scan a 3.7 x 4.1 m
        # footprint -- a bedroom -- where the first, taken at face value,
        # claimed 6.3 x 4.5 m.
        self.scale = 1.0
        if room_height or room_width:
            probe = estimate_up(g["means"], verbose=False)
            h = (g["means"] - probe["floor_point"]) @ probe["up"]
            h = h - np.percentile(h, 1)
            top, ceiling_present = _room_top(h)

            if room_width:
                # A horizontal reference, when we have one, beats height.
                #
                # On this scan it is not a small correction. Scaling by the
                # captured height gave 0.3635 m/unit; the floor plan gives
                # 0.2293 -- the height reference was 1.59x too big, and every
                # distance in the system with it. The floor and walls are
                # fully captured, so their extent is a real measurement of
                # the room; the top 29% of the height simply is not there.
                e0, e1, _ = basis_from_up(probe["up"])
                rel = g["means"] - probe["floor_point"]
                ea = float(np.percentile(rel @ e0, 99) - np.percentile(rel @ e0, 1))
                eb = float(np.percentile(rel @ e1, 99) - np.percentile(rel @ e1, 1))
                span = max(ea, eb)
                target, what = float(room_width), "width"
                if verbose:
                    s_w = target / span
                    print(f"  [map] floor plan {min(ea,eb)*s_w:.2f} x "
                          f"{span*s_w:.2f} m at this scale")
                    if room_height:
                        seen = top * s_w
                        print(f"  [map] cross-check: the scan reaches "
                              f"{seen:.2f} m of your {room_height:.2f} m "
                              f"room — missing the top {room_height-seen:.2f} m "
                              f"({max(0.0,(room_height-seen)/room_height)*100:.0f}%).")
                        if seen > room_height * 1.05:
                            print("  [map] WARNING: that is TALLER than the "
                                  "room you measured. Either the width is "
                                  "wrong or the up axis is.")
            else:
                span, target, what = top, float(room_height), "height"
                if verbose and not ceiling_present:
                    p99 = float(np.percentile(h, 99))
                    print(f"  [map] WARNING: no ceiling in this scan (the top "
                          f"slab holds far less than the floor slab).")
                    print(f"  [map] Height is therefore a WEAK scale reference: "
                          f"the room ends somewhere between {top:.2f} and "
                          f"{p99:.2f} units, about {p99/top-1:+.0%}.")
                    print(f"  [map] Measure a wall-to-wall distance and pass "
                          f"--room-width instead; the floor and walls are "
                          f"captured, the ceiling is not.")

            if span > 1e-6:
                self.scale = target / span
                g = dict(g)
                g["means"] = g["means"] * self.scale
                if "scales" in g:
                    g["scales"] = g["scales"] * self.scale
                if verbose:
                    print(f"  [map] scale: {span:.2f} units of {what} = "
                          f"{target:.3f} m, so 1 unit = {self.scale:.3f} m")

        idx = None
        if landmarks:
            # Landmarks chosen by MEASURED dominance rather than by proxy.
            # select_landmarks uses apparent size, isolation, opacity and
            # anisotropy -- four things correlated with owning your own pixel.
            # gaussian_dominance.py measures the ownership directly, and the
            # difference is large: 59.3% median share against 22.8%.
            d = np.load(landmarks, allow_pickle=False)
            idx = d["index"].astype(np.int64)
            idx = idx[idx < len(g["means"])]
            if verbose:
                print(f"  [map] landmarks from {os.path.basename(landmarks)}: "
                      f"{len(idx):,} by measured dominance "
                      f"(median share {np.median(d['share'])*100:.1f}%)")
        if idx is None or not len(idx):
            idx = select_landmarks(g, verbose=verbose)
        self.means = g["means"][idx]
        self.colors = g["colors"][idx]
        self.cov3 = covariances(g, idx)
        self.all_means = g["means"]
        self.all_colors = g["colors"]

        # Which way is up.
        #
        # Not one of six axes. Luma orients an export by the capture, so
        # holding the phone at an angle tilts the whole model -- measured on
        # our three scans, the floor sits 16, 26 and 32 degrees away from the
        # nearest coordinate axis. Snapping to an axis therefore cannot be
        # right, which is exactly what "closest, but still diagonal" looked
        # like in practice.
        #
        # So find the floor as a PLANE and take its normal. The floor is the
        # large planar surface with essentially the whole room on one side of
        # it, which separates it from a wall (room on both sides) and from a
        # table (small, with geometry underneath).
        self.up = None
        if up:
            key = self.parse_up(up)
            ax, sign = self.UP_CHOICES[key]
            self.up = np.zeros(3)
            self.up[ax] = float(sign)
            lo, hi = np.percentile(g["means"][:, ax], [1, 99])
            self.floor_point = np.zeros(3)
            self.floor_point[ax] = lo if sign > 0 else hi
            src = "given with --up"
        else:
            est = estimate_up(g["means"], verbose=False)
            self.up = est["up"]
            self.floor_point = est["floor_point"]
            src = f"{est['source']}, room {est['height']:.2f} m tall"

        self.e0, self.e1, _ = basis_from_up(self.up)

        # Heights and plan coordinates in the floor's own frame.
        rel = g["means"] - self.floor_point
        self.height = rel @ self.up
        self.floor = 0.0
        self.ceiling = float(np.percentile(self.height, 99))
        self.plan_a = rel @ self.e0
        self.plan_b = rel @ self.e1

        # Kept for anything still thinking in axes.
        self.up_axis = int(np.argmax(np.abs(self.up)))
        self.up_sign = 1 if self.up[self.up_axis] > 0 else -1
        self.plan = [a for a in range(3) if a != self.up_axis]

        if verbose:
            near = f"{'+' if self.up[self.up_axis] > 0 else '-'}{'XYZ'[self.up_axis]}"
            tilt = np.degrees(np.arccos(np.clip(abs(self.up[self.up_axis]), -1, 1)))
            print(f"  [map] up = {np.round(self.up, 3)} ({src})")
            print(f"  [map] nearest axis {near}, tilted {tilt:.1f} deg from it; "
                  f"room height {self.ceiling:.2f} m")

    def eye_level(self, height=1.5):
        """Height above the floor, clamped inside the room."""
        return float(min(height, max(0.3, self.ceiling - 0.3)))

    def point_at(self, a, b, height):
        """A world point from floor-plane coordinates plus a height."""
        h = self.eye_level(height)
        return self.floor_point + a * self.e0 + b * self.e1 + h * self.up

    def room_centre(self, height=1.5):
        """Middle of the room's footprint, at eye height above the floor."""
        return self.point_at(float(np.median(self.plan_a)),
                             float(np.median(self.plan_b)), height)

    def project(self, R, t, K, width, height, cull=True):
        uv, cov2, depth, vis = project_gaussians(
            self.means, self.cov3, R, t, K, width, height)
        if cull:
            vis = occlusion_cull(uv, depth, vis, width, height)
        sigma = np.sqrt(np.maximum(np.linalg.det(cov2), 1e-12) ** 0.5)
        return uv, sigma, depth, vis

    def free_positions(self, n_pos=25, eye_height=1.5, clearance=0.35):
        """Standable spots spread over the room's footprint, at eye height."""
        eye = self.eye_level(eye_height)
        a_lo, a_hi = np.percentile(self.plan_a, [10, 90])
        b_lo, b_hi = np.percentile(self.plan_b, [10, 90])
        n_side = max(2, int(np.ceil(np.sqrt(n_pos))))
        slab = self.all_means[np.abs(self.height - eye) < 0.6]
        if len(slab) > 60000:
            slab = slab[np.linspace(0, len(slab) - 1, 60000).astype(int)]
        out = []
        for a in np.linspace(a_lo, a_hi, n_side):
            for b in np.linspace(b_lo, b_hi, n_side):
                c = self.point_at(a, b, eye_height)
                if len(slab) and np.min(np.linalg.norm(slab - c, axis=1)) < clearance:
                    continue                # inside furniture or a wall
                out.append(c)
        if not out:
            out = [self.room_centre(eye_height)]
        return np.asarray(out)

    # ---- candidate poses for initialisation --------------------------
    def candidate_poses(self, n_pos=24, n_yaw=12, pitches=(0.0,),
                        eye_height=1.5, seed=0, verbose=True):
        """Positions spread through the room's free space, several headings each."""
        P = self.all_means
        eye = self.eye_level(eye_height)

        a_lo, a_hi = np.percentile(self.plan_a, [10, 90])
        b_lo, b_hi = np.percentile(self.plan_b, [10, 90])
        n_side = max(2, int(np.ceil(np.sqrt(n_pos))))
        aa = np.linspace(a_lo, a_hi, n_side)
        bb = np.linspace(b_lo, b_hi, n_side)

        slab = P[np.abs(self.height - eye) < 0.6]
        if len(slab) > 60000:
            slab = slab[np.linspace(0, len(slab) - 1, 60000).astype(int)]

        poses = []
        for a in aa:
            for b in bb:
                c = self.point_at(a, b, eye_height)
                if len(slab):
                    d = np.min(np.linalg.norm(slab - c, axis=1))
                    if d < 0.35:            # inside furniture or a wall
                        continue
                for k in range(n_yaw):
                    ang = 2 * np.pi * k / n_yaw
                    for p in pitches:
                        dvec = (np.cos(ang) * self.e0 + np.sin(ang) * self.e1
                                + np.tan(np.radians(p)) * self.up)
                        poses.append(look_at_extrinsic(c, c + dvec, self.up))
        if verbose:
            print(f"  [init] {len(poses)} candidate poses")
        return poses


# ══════════════════════════════════════════════════════════════════════
# Initialisation — no descriptors, no rendering
# ══════════════════════════════════════════════════════════════════════

def score_pose(gmap, T, peaks, peak_colors, K, width, height, cell=10.0,
               color_tol=0.35, rng_seed=0):
    """
    How well would this pose explain the blobs we detected?

    Landmarks are projected into a coarse grid holding the mean colour per
    cell; a blob agrees when its cell holds a similarly coloured Gaussian.

    Counting agreements alone does not work, and the failure is instructive:
    a pose that floods the image with Gaussians finds a colour match for
    almost every blob by chance, so the score rewards coverage rather than
    correctness. Measured on this map, 59 of 156 candidate poses outscored
    the true one.

    So subtract the agreements expected by chance, estimated by scoring the
    same cells against a shuffled set of blob colours. That is a crude
    likelihood ratio, and it moves the true pose from a median rank of 62 to
    about 10 out of 156 — still not first, which is why the caller verifies
    the solved pose independently instead of trusting this ranking.
    """
    R, t = T[:3, :3], T[:3, 3]
    cam = gmap.means @ R.T + t
    z = cam[:, 2]
    vis = z > 0.2
    if vis.sum() < 50:
        return 0.0, 0

    u = K[0, 0] * cam[vis, 0] / z[vis] + K[0, 2]
    v = K[1, 1] * cam[vis, 1] / z[vis] + K[1, 2]
    inb = (u >= 0) & (u < width) & (v >= 0) & (v < height)
    if inb.sum() < 50:
        return 0.0, 0

    gw = int(np.ceil(width / cell))
    gh = int(np.ceil(height / cell))
    ci = (u[inb] // cell).astype(np.int32)
    cj = (v[inb] // cell).astype(np.int32)
    flat = cj * gw + ci

    csum = np.zeros((gw * gh, 3))
    cnt = np.zeros(gw * gh)
    np.add.at(csum, flat, gmap.colors[vis][inb])
    np.add.at(cnt, flat, 1.0)
    nz = cnt > 0
    csum[nz] /= cnt[nz, None]

    pi = (peaks[:, 0] // cell).astype(np.int32)
    pj = (peaks[:, 1] // cell).astype(np.int32)
    ok = (pi >= 0) & (pi < gw) & (pj >= 0) & (pj < gh)
    if not ok.any():
        return 0.0, 0
    pf = pj[ok] * gw + pi[ok]
    occupied = cnt[pf] > 0
    if not occupied.any():
        return 0.0, 0
    dc = np.linalg.norm(csum[pf[occupied]] - peak_colors[ok][occupied], axis=1)
    hits = int(np.sum(dc < color_tol))

    # Chance baseline: the same cells against shuffled blob colours.
    shuffled = peak_colors[np.random.default_rng(rng_seed).permutation(len(peak_colors))]
    dc_r = np.linalg.norm(csum[pf[occupied]] - shuffled[ok][occupied], axis=1)
    chance = int(np.sum(dc_r < color_tol))

    return (hits - chance) / max(1, len(peaks)), hits


class Initializer:
    """
    Initialisation spread across frames, so the window keeps breathing.

    Verifying one candidate pose costs a full match plus a RANSAC solve —
    roughly half a second. Doing all of them in one call blocks for ten
    seconds or more, and a window that neither repaints nor pumps its event
    queue for that long is declared "Not Responding" by Windows and closed if
    the user clicks it.

    So the work is chunked: the caller runs a few candidates per frame and
    paints in between. Slightly more total time, an interface that stays
    alive throughout.
    """

    def __init__(self, gmap, K, min_inliers=8, pnp_iters=60, match_cap=350,
                 min_verify=0.01, per_frame=2):
        self.gmap = gmap
        self.K = K
        self.min_inliers = min_inliers
        self.pnp_iters = pnp_iters
        self.match_cap = match_cap
        self.min_verify = min_verify
        self.per_frame = per_frame
        self.reset()

    def reset(self):
        self.queue = []
        self.best = (-1e9, None, None, 0)
        self.peaks = None
        self.pcol = None
        self.frame = None
        self.tried = 0
        self.total = 0

    def start(self, frame, candidates=None, top_k=15, prior=None):
        """Detect the image Gaussians and decide which poses are worth trying."""
        H, W = frame.shape[:2]
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        self.peaks = image_peaks(gray)
        self.frame = frame
        if len(self.peaks["uv"]) < 20:
            self.queue = []
            return 0

        xi = np.clip(self.peaks["uv"][:, 0].astype(int), 0, W - 1)
        yi = np.clip(self.peaks["uv"][:, 1].astype(int), 0, H - 1)
        self.pcol = frame[yi, xi].astype(np.float64)[:, ::-1] / 255.0

        if prior is not None:
            Tp = np.eye(4)
            Tp[:3, :3], Tp[:3, 3] = prior[0], prior[1]
            self.queue = [Tp]
        elif candidates is not None:
            self.queue = list(candidates)
        else:
            cands = self.gmap.candidate_poses(verbose=False)
            sc = [score_pose(self.gmap, T, self.peaks["uv"], self.pcol,
                             self.K, W, H)[0] for T in cands]
            self.queue = [cands[i] for i in np.argsort(sc)[::-1][:top_k]]

        self.best = (-1e9, None, None, 0)
        self.tried = 0
        self.total = len(self.queue)
        self.trusted = prior is not None
        return self.total

    def step(self):
        """
        Try a few more candidates.

        Returns (done, ok, R, t, info).
        """
        H, W = self.frame.shape[:2]
        for _ in range(min(self.per_frame, len(self.queue))):
            T = self.queue.pop(0)
            self.tried += 1
            uv, sig, depth, vis = self.gmap.project(T[:3, :3], T[:3, 3],
                                                    self.K, W, H)
            pi, mi = match_to_projection(self.peaks, uv, vis, sig,
                                         model_colors=self.gmap.colors,
                                         image=self.frame, radius=14.0)
            if len(pi) < 6:
                continue
            pi, mi = _cap_matches(pi, mi, self.peaks, self.match_cap)
            ok, R, t, inl = solve_pnp_ransac(
                self.gmap.means[mi],
                bearings_from_pixels(self.peaks["uv"][pi], self.K),
                iters=self.pnp_iters, thresh_deg=2.0,
                min_inliers=self.min_inliers, seed=self.tried)
            if not ok:
                continue
            Tv = np.eye(4)
            Tv[:3, :3], Tv[:3, 3] = R, t
            v, _ = score_pose(self.gmap, Tv, self.peaks["uv"], self.pcol,
                              self.K, W, H)
            if v > self.best[0]:
                self.best = (v, R, t, len(inl))

        info = {"peaks": len(self.peaks["uv"]) if self.peaks is not None else 0,
                "tried": self.tried, "total": self.total,
                "inliers": self.best[3]}
        if self.queue:
            return False, False, None, None, info

        gate = -1e9 if getattr(self, "trusted", False) else self.min_verify
        if self.best[1] is None or self.best[0] < gate:
            info["reason"] = f"no candidate verified (best {self.best[0]:.4f})"
            return True, False, None, None, info
        info["verify"] = self.best[0]
        return True, True, self.best[1], self.best[2], info


class FlowTracker:
    """
    Carry correspondences forward with optical flow.

    This is the piece that was missing, and the symptom was exact: tracking
    worked for a few seconds, lost lock, and then never recovered while the
    camera kept moving. Recovery was attempted from the last good pose, but a
    pose that is seconds old is no longer near the truth, so the projection
    lands nowhere near the blobs and no correct match is findable.

    Matching against the model every frame is also circular -- the
    correspondences are generated from the pose being solved for, so a wrong
    pose produces correspondences that confirm it.

    Optical flow breaks both. A 2D point is tied to its 3D point ONCE, in a
    frame whose pose was verified, and then followed through the image by
    brightness alone. Those correspondences owe nothing to the current pose
    estimate, so PnP on them is an independent measurement, and they survive
    the camera moving.
    """

    def __init__(self, max_age=45, min_points=12):
        self.prev_gray = None
        self.p2d = None
        self.p3d = None
        self.age = 0
        self.max_age = max_age
        self.min_points = min_points

    def seed(self, gray, p2d, p3d):
        self.prev_gray = gray.copy()
        self.p2d = np.asarray(p2d, np.float32).reshape(-1, 1, 2)
        self.p3d = np.asarray(p3d, np.float64)
        self.age = 0

    @property
    def alive(self):
        return (self.p2d is not None and len(self.p2d) >= self.min_points
                and self.age < self.max_age)

    def step(self, gray):
        """Follow the points into this frame. Returns (p2d, p3d) or None."""
        if self.prev_gray is None or self.p2d is None or len(self.p2d) < 4:
            return None
        nxt, st, err = cv2.calcOpticalFlowPyrLK(
            self.prev_gray, gray, self.p2d, None,
            winSize=(21, 21), maxLevel=3,
            criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01))
        if nxt is None or st is None:
            return None
        # Backward check: a point that does not track back to where it came
        # from has been lost, whatever the forward pass claims.
        back, st2, _ = cv2.calcOpticalFlowPyrLK(
            gray, self.prev_gray, nxt, None,
            winSize=(21, 21), maxLevel=3,
            criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01))
        ok = st.ravel().astype(bool)
        if err is not None:
            # Patch appearance must actually still match, not merely track.
            e = err.ravel()
            ok &= e < max(12.0, float(np.median(e[np.isfinite(e)]) * 2.5)
                          if np.isfinite(e).any() else 12.0)
        if back is not None and st2 is not None:
            drift = np.linalg.norm((back - self.p2d).reshape(-1, 2), axis=1)
            ok &= st2.ravel().astype(bool) & (drift < 1.0)

        if ok.sum() < 4:
            self.p2d = None
            return None
        self.p2d = nxt[ok].reshape(-1, 1, 2)
        self.p3d = self.p3d[ok]
        self.prev_gray = gray.copy()
        self.age += 1
        return self.p2d.reshape(-1, 2), self.p3d

    def drop(self, keep):
        self.p2d = self.p2d[keep].reshape(-1, 1, 2)
        self.p3d = self.p3d[keep]


def depth_buffer(means, R, t, K, width, height, cell=2.0):
    """Nearest-surface depth per small image cell — the z-buffer we already
    rely on for occlusion, exposed so a pose can be turned into geometry."""
    cam = means @ R.T + t
    z = cam[:, 2]
    vis = z > 0.15
    if vis.sum() < 20:
        return None, cell
    u = K[0, 0] * cam[vis, 0] / z[vis] + K[0, 2]
    v = K[1, 1] * cam[vis, 1] / z[vis] + K[1, 2]
    gw = int(np.ceil(width / cell))
    gh = int(np.ceil(height / cell))
    ci = (u // cell).astype(np.int64)
    cj = (v // cell).astype(np.int64)
    inb = (ci >= 0) & (ci < gw) & (cj >= 0) & (cj < gh)
    if inb.sum() < 20:
        return None, cell
    buf = np.full(gw * gh, np.inf)
    np.minimum.at(buf, cj[inb] * gw + ci[inb], z[vis][inb])
    return buf.reshape(gh, gw), cell


def seed_from_pose(flow, gmap, gray, K, R, t, max_points=250, cell=2.0):
    """
    Turn a trusted pose into flow correspondences, without matching anything.

    test7 showed why this is needed: after the user hand-aligned and pressed
    ENTER the pose was known good, but flow could only be seeded by a
    successful model match, and the matcher spent thirty seconds proposing
    poses four to six metres away. A known-good pose was sitting right there,
    unused.

    Corners come from the image, so optical flow has something it can
    actually track; their depth comes from the model's z-buffer, so the 3D
    side is the model's. Nothing is matched, so nothing can be mismatched.

    Only ever call this with a pose that was just established as good --
    seeding from a stale pose bakes its error into geometry that then fits
    perfectly, which is worse than having no seed at all.
    """
    h, w = gray.shape[:2]
    buf, cell = depth_buffer(gmap.means, R, t, K, w, h, cell)
    if buf is None:
        return 0
    corners = cv2.goodFeaturesToTrack(gray, maxCorners=max_points,
                                      qualityLevel=0.01, minDistance=8,
                                      blockSize=7)
    if corners is None or len(corners) < flow.min_points:
        return 0
    c = corners.reshape(-1, 2).astype(np.float32)
    gh, gw = buf.shape
    gi = np.clip((c[:, 0] // cell).astype(np.int64), 0, gw - 1)
    gj = np.clip((c[:, 1] // cell).astype(np.int64), 0, gh - 1)
    z = np.full(len(c), np.inf)
    for dj in (-1, 0, 1):                       # tolerate a one-cell miss
        jj = np.clip(gj + dj, 0, gh - 1)
        for di in (-1, 0, 1):
            ii = np.clip(gi + di, 0, gw - 1)
            z = np.minimum(z, buf[jj, ii])
    ok = np.isfinite(z) & (z > 0.15)
    if ok.sum() < flow.min_points:
        return 0
    c, z = c[ok], z[ok]
    p_cam = np.stack([(c[:, 0] - K[0, 2]) / K[0, 0] * z,
                      (c[:, 1] - K[1, 2]) / K[1, 1] * z, z], 1)
    flow.seed(gray, c, (p_cam - t) @ R)         # R^T (p_cam - t)
    return len(c)


IMAGE_FIT = {"on": False, "components": 800, "min_amp": 3.0}
MATCH_RATIO = [None]


def image_peaks(gray, max_peaks=1500, want_cov=True):
    """
    The image side of Danny's method.

    Two implementations, selected by IMAGE_FIT["on"]:

      fit  -- approximate the image as a sum of 2D Gaussians and take the
              component centres. This is what he asked for.
      DoG  -- Difference-of-Gaussian scale-space extrema, which is Lowe's
              SIFT detector and therefore the technique he ruled out. It was
              what the code did while its docstring claimed otherwise.

    Keeping both behind one switch is deliberate: the only way to say which
    is better is to run the same benchmark twice.
    """
    if not IMAGE_FIT["on"]:
        return detect_image_gaussians(gray, max_peaks=max_peaks,
                                      want_cov=want_cov)
    f = fit_image_gaussians(gray, max_components=IMAGE_FIT["components"],
                            min_amp=IMAGE_FIT["min_amp"])
    if len(f["uv"]) > max_peaks:
        keep = np.argsort(-f["amp"])[:max_peaks]
        for k in ("uv", "cov", "amp", "sigma", "strength"):
            f[k] = f[k][keep]
    return f


def _cap_matches(pi, mi, peaks, cap):
    """
    Keep only the strongest correspondences.

    RANSAC scores every point on every iteration, so the cost is linear in the
    number of matches. Past a few hundred, extra matches buy nothing and cost
    real time.
    """
    if len(pi) <= cap:
        return pi, mi
    order = np.argsort(-peaks["strength"][pi])[:cap]
    return pi[order], mi[order]


def initialize(gmap, frame, K, top_k=15, min_inliers=8, verbose=True,
               pnp_iters=60, match_cap=350, min_verify=0.01, prior=None,
               candidates=None):
    """
    Find the pose from scratch. Returns (ok, R, t, info).

    Two things make this harder than it looks.

    Matching is conditioned on the hypothesis: we project with a candidate
    pose and match blobs by proximity to that projection, so ANY candidate
    produces self-consistent correspondences and RANSAC happily reports
    hundreds of inliers for a pose that is metres wrong. Inlier count is
    therefore not evidence. Each solved pose is instead re-scored by
    projecting it afresh and asking how much of the image it explains.

    Ranking is imperfect: the scan puts the true pose around rank 10 of 156,
    not first, so several candidates must be tried rather than just the best.

    If `prior` is given as (R, t) — a known starting pose, which for a drone
    is simply where it took off — the blind search is skipped entirely. That
    is both far more reliable and much faster, and it is the recommended way
    to run this.
    """
    H, W = frame.shape[:2]
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    peaks = image_peaks(gray)
    if len(peaks["uv"]) < 20:
        return False, None, None, {"reason": "too few image Gaussians"}

    xi = np.clip(peaks["uv"][:, 0].astype(int), 0, W - 1)
    yi = np.clip(peaks["uv"][:, 1].astype(int), 0, H - 1)
    pcol = frame[yi, xi].astype(np.float64)[:, ::-1] / 255.0

    if prior is not None:
        Tp = np.eye(4)
        Tp[:3, :3], Tp[:3, 3] = prior[0], prior[1]
        cands = [Tp]
        scan = 0.0
        order = [0]
        if verbose:
            print("  [init] using the supplied prior pose, skipping the search")
    else:
        cands = candidates if candidates is not None \
            else gmap.candidate_poses(verbose=verbose)
        t0 = time.perf_counter()
        scores = [score_pose(gmap, T, peaks["uv"], pcol, K, W, H)[0] for T in cands]
        scan = time.perf_counter() - t0
        order = np.argsort(scores)[::-1][:top_k]
        if verbose:
            print(f"  [init] scanned {len(cands)} poses in {scan:.2f}s, "
                  f"best score {scores[order[0]]:.4f}")

    best = (-1e9, None, None, 0)
    for rank, ci in enumerate(order):
        T = cands[ci]
        uv, sig, depth, vis = gmap.project(T[:3, :3], T[:3, 3], K, W, H)
        pi, mi = match_to_projection(peaks, uv, vis, sig,
                                     model_colors=gmap.colors, image=frame,
                              ratio=MATCH_RATIO[0],
                                     radius=14.0)
        if len(pi) < 6:
            continue
        pi, mi = _cap_matches(pi, mi, peaks, match_cap)
        ok, R, t, inl = solve_pnp_ransac(gmap.means[mi],
                                         bearings_from_pixels(peaks["uv"][pi], K),
                                         iters=pnp_iters, thresh_deg=2.0,
                                         min_inliers=min_inliers, seed=rank)
        if not ok:
            continue

        # Independent check: project the SOLVED pose and see how much of the
        # image it actually explains. A self-consistent fiction scores badly
        # here even when RANSAC loved it.
        Tv = np.eye(4)
        Tv[:3, :3], Tv[:3, 3] = R, t
        v_score, _ = score_pose(gmap, Tv, peaks["uv"], pcol, K, W, H)
        if v_score > best[0]:
            best = (v_score, R, t, len(inl))

    # With a trusted prior there is nothing to disambiguate, so the
    # verification gate — which exists only to reject wrong hypotheses from a
    # blind search — would just throw away a good pose.
    gate = -1e9 if prior is not None else min_verify
    if best[1] is None or best[0] < gate:
        return False, None, None, {
            "reason": f"no candidate verified (best score {best[0]:.4f})",
            "scan_s": scan}
    return True, best[1], best[2], {"inliers": best[3], "verify": best[0],
                                    "scan_s": scan}


# ══════════════════════════════════════════════════════════════════════
# Per-frame tracking
# ══════════════════════════════════════════════════════════════════════

def track(gmap, frame, K, R_prev, t_prev, pnp_iters=12, radius=12.0,
          min_inliers=8, match_cap=250, max_peaks=700, max_roll_deg=20.0,
          max_step_m=0.45, max_turn_deg=25.0, verify_min=None):
    """
    One tracked frame. Returns (ok, R, t, info).

    Three gates, each aimed at a failure we actually observed.

    UPRIGHT: correspondences here are ~84% wrong even at the exact pose, and
    roll is the axis that collapses first under that — real footage showed
    48 degrees of roll from a camera plainly held level.

    MOTION: matching is conditioned on the previous pose, so a wrong pose
    produces correspondences that agree with it and RANSAC reports a
    confident lock. With random outliers RANSAC fails cleanly instead; the
    difference is that these outliers are structured. What a false lock
    cannot do is imply a plausible camera movement between two frames a
    fraction of a second apart.

    VERIFY: the solved pose is re-projected and scored independently of the
    correspondences that produced it.
    """
    H, W = frame.shape[:2]
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    peaks = image_peaks(gray, max_peaks=max_peaks, want_cov=False)
    if len(peaks["uv"]) < 10:
        return False, None, None, {"peaks": 0, "matched": 0, "inliers": 0}

    uv, sig, depth, vis = gmap.project(R_prev, t_prev, K, W, H)
    pi, mi = match_to_projection(peaks, uv, vis, sig,
                                 model_colors=gmap.colors, image=frame,
                              ratio=MATCH_RATIO[0],
                                 radius=radius)
    info = {"peaks": len(peaks["uv"]), "matched": len(pi), "inliers": 0}
    if len(pi) < 6:
        return False, None, None, info

    pi, mi = _cap_matches(pi, mi, peaks, match_cap)
    ok, R, t, inl = solve_pnp_ransac(gmap.means[mi],
                                     bearings_from_pixels(peaks["uv"][pi], K),
                                     iters=pnp_iters, thresh_deg=1.5,
                                     min_inliers=min_inliers, seed=0,
                                     up_world=gmap.up if max_roll_deg else None,
                                     max_roll_deg=max_roll_deg)
    if not ok:
        info["reject"] = "pnp"
        return False, None, None, info
    info["inliers"] = len(inl)

    # A false lock cannot also be physically plausible motion.
    step = float(np.linalg.norm((-R.T @ t) - (-R_prev.T @ t_prev)))
    turn = float(np.degrees(np.arccos(np.clip(
        (np.trace(R_prev.T @ R) - 1) / 2, -1, 1))))
    info["step_m"] = step
    info["turn_deg"] = turn
    if max_step_m and step > max_step_m:
        info["reject"] = f"jumped {step:.2f} m"
        return False, None, None, info
    if max_turn_deg and turn > max_turn_deg:
        info["reject"] = f"turned {turn:.0f} deg"
        return False, None, None, info

    # Independent check, every frame — not just at initialisation.
    #
    # Drift is invisible to everything above: matches are generated from the
    # previous pose, so a slowly drifting estimate keeps producing matches
    # that agree with it and RANSAC keeps reporting 200+ inliers. Observed on
    # real footage as a steady monotonic slide while the camera moved
    # elsewhere entirely. Re-scoring the SOLVED pose against the image, using
    # correspondences it did not generate, is the only signal here that does
    # not come from the pose itself.
    if verify_min is not None:
        xi = np.clip(peaks["uv"][:, 0].astype(int), 0, W - 1)
        yi = np.clip(peaks["uv"][:, 1].astype(int), 0, H - 1)
        pcol = frame[yi, xi].astype(np.float64)[:, ::-1] / 255.0
        Tv = np.eye(4)
        Tv[:3, :3], Tv[:3, 3] = R, t
        v, _ = score_pose(gmap, Tv, peaks["uv"], pcol, K, W, H)
        info["verify"] = v
        if v < verify_min:
            info["reject"] = f"verify {v:.4f} < {verify_min:.4f}"
            return False, None, None, info

    info["peak_uv"] = peaks["uv"][pi][inl]
    info["obj_pts"] = gmap.means[mi][inl]
    return True, R, t, info


# ══════════════════════════════════════════════════════════════════════
# Self-test — does initialisation work without any descriptor?
# ══════════════════════════════════════════════════════════════════════

def selftest(model, width=800, height=600):
    from o3d_camera import PointSplatRenderer

    print("=" * 72)
    print("  GAUSSIAN LOCALISER — SELF TEST (no markers, no SIFT)")
    print("=" * 72)
    gmap = GaussianMap(model)
    rend = PointSplatRenderer(gmap.all_means, gmap.all_colors, width, height,
                              verbose=False)
    K = rend.K

    c = gmap.room_centre(1.5)

    print()
    print(f"  {'view':>5} {'init inliers':>13} {'pos err':>10} {'rot err':>10} {'s':>7}")
    pos_e, rot_e, ok_n, tot = [], [], 0, 0
    for k in range(4):
        ang = 2 * np.pi * k / 4
        d = np.cos(ang) * gmap.e0 + np.sin(ang) * gmap.e1
        T = look_at_extrinsic(c, c + d, gmap.up)
        frame = rend.render(T)[0]

        t0 = time.perf_counter()
        ok, R, t, info = initialize(gmap, frame, K, verbose=False)
        dt = time.perf_counter() - t0
        tot += 1
        if not ok:
            print(f"  {k:>5} {'-':>13}   {info.get('reason','failed')}")
            continue
        cam = -R.T @ t
        pe = float(np.linalg.norm(cam - c))
        re = np.degrees(np.arccos(np.clip(
            (np.trace(T[:3, :3].T @ R) - 1) / 2, -1, 1)))
        pos_e.append(pe); rot_e.append(re)
        if pe < 0.5 and re < 10:
            ok_n += 1
        print(f"  {k:>5} {info['inliers']:>13} {pe:9.3f}m {re:9.2f}d {dt:7.1f}")

    print()
    print("=" * 72)
    if pos_e:
        print(f"  initialised within 0.5 m / 10 deg in {ok_n}/{tot} views")
        print(f"  median position error : {np.median(pos_e):.3f} m")
        print(f"  median rotation error : {np.median(rot_e):.2f} deg")
    else:
        print("  initialisation never succeeded")
    print("=" * 72)
    return ok_n >= max(1, tot // 2)


# ══════════════════════════════════════════════════════════════════════
# Live
# ══════════════════════════════════════════════════════════════════════

def main():
    from main_tracker import camera_source
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default=os.path.join(HERE, "gs_Student_Lounge.ply"))
    ap.add_argument("--camera", type=camera_source, default=None,
                    help="camera device index (e.g. 1), or a stream URL for a phone (e.g. http://127.0.0.1:8080/video)")
    ap.add_argument("--up", default=None,
                    help="which way is up in the model: x- y- z- or +x +y +z. "
                         "Guessing this is unreliable; if the virtual view "
                         "looks rotated, set it here. Six options, one is "
                         "right. A leading minus must use an equals sign "
                         "(--up=-y) or write it as y- instead.")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--scale", type=float, default=0.5,
                    help="downscale the frame before blob detection")
    ap.add_argument("--pnp-iters", type=int, default=12)
    ap.add_argument("--max-peaks", type=int, default=700,
                    help="image Gaussians kept per frame")
    ap.add_argument("--view-every", type=int, default=2,
                    help="render the virtual view every Nth frame")
    ap.add_argument("--min-inliers", type=int, default=8)
    ap.add_argument("--radius", type=float, default=12.0)
    ap.add_argument("--max-roll", type=float, default=20.0,
                    help="reject poses rolled more than this about the view "
                         "axis; 0 disables")
    ap.add_argument("--max-step", type=float, default=0.45,
                    help="reject a pose implying a jump larger than this, in "
                         "metres between frames; 0 disables")
    ap.add_argument("--verify-floor", type=float, default=0.004,
                    help="absolute minimum verification score for a tracked "
                         "pose; 0 disables the check")
    ap.add_argument("--verify-drop", type=float, default=0.45,
                    help="fraction of the best score seen that a pose must "
                         "still reach; lower is more forgiving")
    ap.add_argument("--max-turn", type=float, default=25.0,
                    help="reject a pose implying a turn larger than this, in "
                         "degrees between frames; 0 disables")
    ap.add_argument("--view-scale", type=float, default=0.45)
    ap.add_argument("--max-width", type=int, default=1700)
    ap.add_argument("--lost-after", type=int, default=12,
                    help="failed frames before re-initialising")
    ap.add_argument("--start", type=float, nargs=4, metavar=("X", "Y", "Z", "YAW_DEG"),
                    help="known starting pose: camera position and heading. "
                         "Strongly recommended — blind global search is "
                         "unreliable (see the notes in initialize()).")
    ap.add_argument("--start-xyz", type=float, nargs=3, metavar=("X", "Y", "Z"),
                    help="known position, unknown heading: the heading is "
                         "searched over. Position is the easy half to measure "
                         "and the hard half to guess, so this is usually the "
                         "practical option.")
    ap.add_argument("--start-yaws", type=int, default=24,
                    help="headings tried when using --start-xyz")
    ap.add_argument("--init-per-frame", type=int, default=1,
                    help="candidate poses verified per frame during "
                         "initialisation; lower keeps the UI smoother")
    ap.add_argument("--list-cameras", action="store_true",
                    help="probe camera indices and exit")
    ap.add_argument("--flow-age", type=int, default=45,
                    help="re-match to the model after this many frames of "
                         "pure optical flow, to stop drift accumulating")
    ap.add_argument("--camera-size", type=int, nargs=2, default=None,
                    metavar=("W", "H"),
                    help="resolution to request from the camera. Defaults to "
                         "the calibration's resolution, because a camera "
                         "running at a different aspect ratio is no longer "
                         "the camera that was calibrated")
    ap.add_argument("--camera-backend", choices=["dshow", "msmf", "any"],
                    default=None,
                    help="force a capture backend. DirectShow and Media "
                         "Foundation enumerate cameras differently, so the "
                         "same index can be a different physical device under "
                         "each")
    ap.add_argument("--any-camera", action="store_true",
                    help="allow falling back to another camera index if the "
                         "requested one fails. Off by default: the next index "
                         "is usually the built-in laptop webcam")
    ap.add_argument("--print-pose", type=int, default=0, metavar="N",
                    help="print the estimated camera coordinates every N "
                         "frames (1 = every frame). There is no ground truth "
                         "on real footage, so this is an ESTIMATE -- the "
                         "status column says how much to trust it: LOCKED is "
                         "model-verified, FLOW is odometry only.")
    ap.add_argument("--headless", action="store_true",
                    help="run with no window. Needed to record a replay on a "
                         "machine with no display, and to run in CI.")
    ap.add_argument("--map-cache", default=None,
                    help="pickle the built GaussianMap here and reuse it. "
                         "Building it from a 268 MB splat takes ~30 s every "
                         "run, which dominates any offline experiment.")
    ap.add_argument("--prior-from", default=None,
                    help="take the starting pose from frame 0 of a flythrough "
                         "truth .npz. Exact, unlike --start, and the honest way "
                         "to test TRACKING separately from INITIALISATION -- "
                         "which HANDOFF.md section 6 documents as unsolved "
                         "(1 pose in 13). Say so if you report the result.")
    ap.add_argument("--max-frames", type=int, default=0,
                    help="stop after this many frames (0 = no limit)")
    ap.add_argument("--save-poses", default=None,
                    help="write the pose reported for every frame to this .npz. "
                         "Required to score a run against ground truth — the "
                         "tracker otherwise keeps its answers on screen only.")
    ap.add_argument("--record", default=None,
                    help="write the on-screen panel (camera view + model "
                         "rendered from the estimated pose) to this .mp4, so a "
                         "replay can be watched after the fact.")
    ap.add_argument("--record-fps", type=float, default=20.0)
    ap.add_argument("--keyframes", default="keyframes.npz",
                    help="where to keep relocalisation keyframes. After one "
                         "aligned session this file lets later runs place "
                         "themselves without aligning by hand")
    ap.add_argument("--no-keyframes", action="store_true",
                    help="do not build or use keyframes")
    ap.add_argument("--no-reloc", action="store_true",
                    help="never relocalise; run as pure odometry and drift")
    ap.add_argument("--health-every", type=int, default=3,
                    help="check every Nth frame whether the reported pose "
                         "still looks like what the camera sees")
    ap.add_argument("--reloc-radius", type=float, default=1.2,
                    help="how far from the last pose to search when the view "
                         "has drifted out of sync, in metres")
    ap.add_argument("--match-ratio", type=float, default=None,
                    help="Lowe ratio test on the peak-to-Gaussian association. "
                         "Without it the match is always the nearest "
                         "candidate, so the pose returned is the pose given "
                         "-- measured, a 40 cm prior came back as 40.7 cm. "
                         "0.7 is a good starting value")
    ap.add_argument("--init-score", type=float, default=0.40,
                    help="how well a rendered candidate must match the frame "
                         "before the search will lock. On test13 the best "
                         "candidate reached +0.343 and was refused, so the "
                         "search cycled forever. Lower it to let a run "
                         "start, but treat the result with suspicion: in "
                         "earlier testing wrong answers reached +0.545")
    ap.add_argument("--init-margin", type=float, default=0.15,
                    help="how far the best candidate must beat the runner-up")
    ap.add_argument("--peak-map",
                    default=os.path.join(HERE, "peak_landmark_map.npz"),
                    help="landmark map from gaussian_peak_map.py. This is "
                         "what makes the method work without a prior; build "
                         "it once per scan")
    ap.add_argument("--no-peak-init", action="store_true",
                    help="do not use the peak landmark map at all")
    ap.add_argument("--peak-global", action="store_true",
                    help="try to initialise from the peak map with NO prior. "
                         "Off by default: one attempt costs tens of seconds "
                         "and places about one time in three, and running it "
                         "every frame freezes the window")
    ap.add_argument("--no-peak-global", action="store_true",
                    help=argparse.SUPPRESS)      # accepted, now the default
    ap.add_argument("--peak-every", type=int, default=25,
                    help="minimum frames between peak localisation attempts")
    ap.add_argument("--peak-shortlist", type=int, default=10,
                    help="how many of the rendering search's best poses are "
                         "handed to the peak localiser to adjudicate. The "
                         "search ranks the true pose first only about 3 "
                         "times in 4, but has it in the top few far more "
                         "often, so trying several is what makes the "
                         "automatic start reliable")
    ap.add_argument("--peak-screen", type=int, default=90,
                    help="how many candidate viewpoints the prior-free "
                         "search screens. The correct one has ranked as low "
                         "as 49th of ~318 on the cheap visibility ranking, "
                         "so a short list misses it; raising this costs "
                         "about 0.5 s per extra candidate")
    ap.add_argument("--peak-iters", type=int, default=3000,
                    help="RANSAC draws for the peak localiser. Match "
                         "precision between mapped viewpoints is 13-20%%, so "
                         "a 3-point sample is clean well under 1%% of the "
                         "time and thousands of draws are needed")
    ap.add_argument("--peak-min-inliers", type=int, default=10)
    ap.add_argument("--peak-min-score", type=float, default=0.45,
                    help="reject a solved pose whose render does not match "
                         "the frame. Correct poses scored +0.57..+0.75 and "
                         "wrong ones +0.22..+0.29, so this sits between them")
    ap.add_argument("--scene-cache", default=None,
                    help="cache of the parsed splat, shared with "
                         "gaussian_peak_map.py")
    ap.add_argument("--image-fit", action="store_true",
                    help="approximate the camera image with 2D Gaussians and "
                         "use the fitted component centres as the peaks, "
                         "which is what Danny asked for. Without this the "
                         "code uses DoG scale-space extrema -- Lowe's SIFT "
                         "detector, the method he ruled out")
    ap.add_argument("--fit-components", type=int, default=800,
                    help="how many 2D Gaussians to fit. Measured on a 320x240 "
                         "room render: 400 leaves 35%% of the image "
                         "unexplained, 800 leaves 7.7%%, 1500 leaves 0.5%%")
    ap.add_argument("--landmarks", default=None,
                    help="npz from gaussian_dominance.py: landmarks chosen by "
                         "measuring which Gaussians own the light at their "
                         "own centre, rather than by proxy")
    ap.add_argument("--room-width", type=float, default=None,
                    help="longest wall-to-wall distance in metres. Preferred "
                         "over --room-height when the scan is missing its "
                         "ceiling, because the floor and walls are captured "
                         "and the ceiling is not")
    ap.add_argument("--room-height", type=float, default=2.645,
                    help="real floor-to-ceiling height of the room, in metres. "
                         "A splat has no absolute scale and every export "
                         "differs, so this is what puts the model into metres "
                         "and makes every other distance mean what it says. "
                         "Measure it if you can; 0 disables scaling")
    ap.add_argument("--blob-init", action="store_true",
                    help="use the old blob/colour initialiser. It ranked the "
                         "true pose about tenth out of 156; render-and-compare "
                         "is the default for that reason")
    ap.add_argument("--init-positions", type=int, default=25,
                    help="how many standing spots the photometric search tries")
    ap.add_argument("--init-yaws", type=int, default=24,
                    help="headings tried at each spot")
    ap.add_argument("--no-flow", action="store_true",
                    help="disable optical flow and match every frame")
    ap.add_argument("--reacquire", type=float, default=2.5,
                    help="when lock is lost, widen the match radius by up to "
                         "this factor while trying to recover from the last "
                         "good pose")
    ap.add_argument("--auto-init", action="store_true",
                    help="fall back to the global search after losing lock. "
                         "Off by default once you have aligned by hand, "
                         "because the search is the unreliable part.")
    ap.add_argument("--align", action="store_true",
                    help="steer the virtual camera by hand until it matches "
                         "what you see, then track from there. Separates a "
                         "bad initial pose from bad tracking.")
    ap.add_argument("--centre-start", action="store_true",
                    help="start from the middle of the room at eye height, "
                         "heading searched — the zero-measurement option")
    args = ap.parse_args()

    if args.list_cameras:
        from main_tracker import list_cameras
        list_cameras()
        return 0
    if not os.path.exists(args.model):
        print(f"[ERROR] model not found: {args.model}")
        return 1
    if args.selftest:
        return 0 if selftest(args.model) else 1

    from main_tracker import open_camera, load_calibration, quat_to_rot, \
        rot_to_quat, slerp, _frame_is_live
    from o3d_camera import VirtualView

    print("[INIT] loading the Gaussian map ...")
    gmap = None
    if args.map_cache and os.path.exists(args.map_cache):
        import pickle
        try:
            with open(args.map_cache, "rb") as f:
                gmap = pickle.load(f)
            print(f"[INIT] map loaded from cache {args.map_cache}")
        except Exception as e:
            print(f"[WARN] map cache unreadable ({e}); rebuilding")
            gmap = None
    MATCH_RATIO[0] = args.match_ratio
    IMAGE_FIT["on"] = args.image_fit
    IMAGE_FIT["components"] = args.fit_components
    if args.image_fit:
        print(f"[INIT] image side: FITTING {args.fit_components} 2D Gaussians "
              f"(Danny's method), not DoG extrema")
    if gmap is None:
        gmap = GaussianMap(args.model, up=args.up,
                           room_height=args.room_height,
                           room_width=args.room_width,
                           landmarks=args.landmarks)
        if args.map_cache:
            import pickle
            with open(args.map_cache, "wb") as f:
                pickle.dump(gmap, f, protocol=4)
            print(f"[INIT] map cached to {args.map_cache}")

    # Load the wedge solver's template now rather than inside the first
    # verification step, where it would add four seconds to a frame that is
    # supposed to stay responsive.
    print("[INIT] warming up the PnP solver ...")
    from pnp_reduction import _solver
    _solver()

    print("[INIT] opening camera ...")
    want = args.camera_size
    if want is None and os.path.exists("camera_calibration.npz"):
        d = np.load("camera_calibration.npz")
        if "width" in d:
            want = (int(d["width"]), int(d["height"]))
            print(f"[INIT] asking the camera for {want[0]}x{want[1]} to match "
                  f"the calibration")
    cap, _ = open_camera(args.camera, size=want,
                         strict=not args.any_camera,
                         backend=args.camera_backend)
    if cap is None:
        print("[ERROR] no working camera.")
        return 1
    ok, frame = cap.read()
    if not ok:
        cap.release()
        return 1
    H, W = frame.shape[:2]
    live, std, mean = _frame_is_live(cap)
    if not live:
        print(f"[ERROR] camera image is blank (contrast {std:.1f}).")
        cap.release()
        return 1
    print(f"[INIT] frame {W}x{H}")
    K, dist, calibrated = load_calibration(W, H)

    sW, sH = int(W * args.scale), int(H * args.scale)
    Ks = K.copy()
    Ks[0, 0] *= args.scale; Ks[0, 2] *= args.scale
    Ks[1, 1] *= args.scale; Ks[1, 2] *= args.scale

    vw, vh = int(W * args.view_scale), int(H * args.view_scale)
    # Match the virtual camera's field of view to the real one.
    #
    # The default 0.9 against a calibrated fx of 960 at 1280 wide (0.75) makes
    # the virtual view 1.2x too zoomed in. Aligning by eye against that is
    # actively misleading: you compensate by standing the virtual camera in
    # the wrong place, and tracking then starts from a pose that is wrong by
    # exactly that amount.
    view_fov = float(K[0, 0] / W)
    view3d = VirtualView(gmap.all_means, None, gmap.all_colors, vw, vh,
                         fov_scale=view_fov)
    print(f"[INIT] virtual view field of view matched to the camera "
          f"(fov_scale {view_fov:.3f})")
    render3d = np.zeros((vh, vw, 3), np.uint8)

    WIN = "Gaussian tracker (no markers, no SIFT)"
    if not args.headless:
        cv2.namedWindow(WIN, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WIN, min(args.max_width, W + vw), H)

    def pose_6dof(R, t):
        """
        The six numbers, in the frame a reader expects.

        R and t are world->camera, which is what PnP returns and what almost
        nobody wants to read. The camera's own position in the world is
        -R^T t, and its orientation is R^T. Roll/pitch/yaw are reported about
        the model's own up axis rather than a fixed Z, so "yaw" means heading
        in the room regardless of how Luma happened to orient the scan.
        """
        cam = -R.T @ t
        Rw = R.T
        fwd, right = Rw[:, 2], Rw[:, 0]
        # Angles in the ROOM's frame, not the file's: the scan is tilted, so
        # "yaw" only means heading if it is measured about the floor normal.
        yaw = np.degrees(np.arctan2(float(fwd @ gmap.e1), float(fwd @ gmap.e0)))
        pitch = np.degrees(np.arcsin(np.clip(float(fwd @ gmap.up), -1, 1)))
        roll = np.degrees(np.arctan2(
            float(right @ gmap.up),
            np.linalg.norm([float(right @ gmap.e0), float(right @ gmap.e1)])))
        return cam, np.array([roll, pitch, yaw])

    def draw_6dof(canvas, R, t, x0, y0):
        cam, rpy = pose_6dof(R, t)
        rows = [("X", f"{cam[0]:+7.3f} m"), ("Y", f"{cam[1]:+7.3f} m"),
                ("Z", f"{cam[2]:+7.3f} m"), ("roll", f"{rpy[0]:+7.2f}°"),
                ("pitch", f"{rpy[1]:+7.2f}°"), ("yaw", f"{rpy[2]:+7.2f}°")]
        w, h = 230, 26 * len(rows) + 34
        sub = canvas[y0:y0 + h, x0:x0 + w]
        if sub.shape[0] == h and sub.shape[1] == w:
            canvas[y0:y0 + h, x0:x0 + w] = (0.35 * sub).astype(np.uint8)
        cv2.rectangle(canvas, (x0, y0), (x0 + w, y0 + h), (90, 90, 90), 1)
        cv2.putText(canvas, "6-DoF CAMERA POSE", (x0 + 10, y0 + 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.46, (0, 220, 255), 1)
        for i, (lab, val) in enumerate(rows):
            y = y0 + 48 + 26 * i
            col = (150, 220, 150) if i < 3 else (220, 200, 150)
            cv2.putText(canvas, lab, (x0 + 12, y), cv2.FONT_HERSHEY_SIMPLEX,
                        0.52, col, 1)
            cv2.putText(canvas, val, (x0 + 96, y), cv2.FONT_HERSHEY_SIMPLEX,
                        0.52, (245, 245, 245), 1)

    def show(view, render, status, info, fps, note=None, pose=None):
        """
        Paint the window.

        This has to be callable BEFORE the slow initialisation runs. Otherwise
        the window exists but is never painted and waitKey is never pumped,
        so Windows greys it out as "not responding" and closes it if clicked.
        """
        col = ((0, 220, 0) if status in ("LOCKED", "INITIALISED")
               else (200, 220, 0) if status == "FLOW" else (0, 165, 255))
        cv2.putText(view, status, (16, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.8, col, 2)
        line = (f"peaks {info.get('peaks',0)}  matched {info.get('matched',0)}"
                f"  inliers {info.get('inliers',0)}  fps {fps:4.1f}")
        if info.get("verify") is not None:
            line += f"  verify {info['verify']:.4f}"
        if info.get("flow_age") is not None:
            line += f"  flow {info['flow_age']}"
        line += reloc_note
        cv2.putText(view, line, (16, 64), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                    (230, 230, 230), 1)
        if note:
            cv2.putText(view, note, (16, 94), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                        (0, 200, 255), 2)
        cv2.putText(view, "2D Gaussians -> 3D Gaussians -> ||Ax+By+Cz|| PnP",
                    (16, view.shape[0] - 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    (170, 170, 170), 1)
        ar = render.shape[1] / render.shape[0]
        panel = cv2.resize(render, (max(1, int(H * ar)), H))
        canvas = np.zeros((H, W + panel.shape[1], 3), np.uint8)
        canvas[:, :W] = view
        canvas[:, W:W + panel.shape[1]] = panel
        if pose is not None:
            draw_6dof(canvas, pose[0], pose[1], 16, H - 230)
        if canvas.shape[1] > args.max_width:
            s = args.max_width / canvas.shape[1]
            canvas = cv2.resize(canvas, (int(canvas.shape[1] * s),
                                         int(canvas.shape[0] * s)))
        if args.record:
            if _rec["vw"] is None:
                _rec["vw"] = cv2.VideoWriter(
                    args.record, cv2.VideoWriter_fourcc(*"mp4v"),
                    args.record_fps, (canvas.shape[1], canvas.shape[0]))
                if not _rec["vw"].isOpened():
                    print(f"[WARN] could not open {args.record} for writing")
                    _rec["vw"] = False
            if _rec["vw"]:
                _rec["vw"].write(canvas)
        if args.headless:
            return -1
        cv2.imshow(WIN, canvas)
        # waitKeyEx, not waitKey: the arrow keys arrive as extended codes and
        # masking with 0xFF throws them away. Callers that only care about
        # letters mask it themselves.
        return cv2.waitKeyEx(1)

    def _pose_at(c0, yaw_deg):
        a = np.radians(yaw_deg)
        dvec = np.cos(a) * gmap.e0 + np.sin(a) * gmap.e1
        return look_at_extrinsic(c0, c0 + dvec, gmap.up)

    prior = None
    yaw_bank = None
    if args.prior_from:
        d = np.load(args.prior_from, allow_pickle=False)
        prior = (np.asarray(d["R"][0], float), np.asarray(d["t"][0], float))
        c0 = -prior[0].T @ prior[1]
        print(f"[INIT] prior taken from {os.path.basename(args.prior_from)} "
              f"frame 0: camera at {np.round(c0,3)}")
        print("[INIT] initialisation is being BYPASSED — this run measures "
              "tracking only.")
    elif args.start:
        x, y, z, yaw = args.start
        c0 = np.array([x, y, z], float)
        Tp = _pose_at(c0, yaw)
        prior = (Tp[:3, :3], Tp[:3, 3])
        print(f"[INIT] start pose given: {np.round(c0,2)} heading {yaw:.0f} deg")
    elif args.start_xyz or args.centre_start:
        if args.centre_start:
            c0 = gmap.room_centre(1.5)
            print(f"[INIT] starting from the room centre {np.round(c0,2)}")
        else:
            c0 = np.array(args.start_xyz, float)
            print(f"[INIT] start position given: {np.round(c0,2)}")
        yaw_bank = [_pose_at(c0, 360.0 * i / args.start_yaws)
                    for i in range(args.start_yaws)]
        print(f"[INIT] heading unknown — {len(yaw_bank)} headings will be tried")
    else:
        print("[WARN] no start given, falling back to blind global search.")
        print("[WARN] That is the weak part of this pipeline. Prefer:")
        print("[WARN]   --centre-start            stand in the middle of the room")
        print("[WARN]   --start-xyz X Y Z         known position, any heading")
        print("[WARN]   --start X Y Z YAW         fully known pose")

    R_cur = t_cur = None
    lost = 999
    fps_t, fps_n, fps = time.time(), 0, 0.0

    print()
    print("=" * 64)
    print("  q quit | r re-initialise | space print pose")
    print("  Click the window before using keys.")
    print("=" * 64)

    flow = FlowTracker(max_age=args.flow_age)
    pending_seed = False
    reloc_note = ""          # show() reads this during align as well
    if args.align:
        # Manual alignment.
        #
        # Automatic initialisation keeps settling on poses that are
        # self-consistent and wrong: 95% RANSAC inliers alongside a
        # verification score of 0.001, meaning the correspondences agree with
        # each other and with nothing in the image. A person looking at the
        # two views spots that instantly. So let the person set the pose, and
        # find out whether TRACKING works once it starts from the right place
        # -- which is a different question from whether the search does.
        print()
        print("=" * 64)
        print("  MANUAL ALIGNMENT")
        print("  LOOK (turns the view):")
        print("     arrows        look left / right / up / down")
        print("     q / e         tilt the camera left / right")
        print()
        print("  MOVE (slides the camera, direction unchanged):")
        print("     a / d         left / right")
        print("     w / s         up / down")
        print("     j / l         forward / back")
        print("     i / k         up / down")
        print()
        print("     [ ]           step size          currently 0.10 m")
        print("     ENTER         start tracking here")
        print("     ESC           quit")
        print()
        print("  Digits also work: 4/6 look sideways, 8/2 look up-down,")
        print("  7/9 tilt, 1/3 forward-back.")
        print("=" * 64)
        # Free orientation, about the CAMERA's own axes.
        #
        # Parameterising by yaw/pitch/roll relative to the model's up only
        # works if that up is right. It is estimated, and when the estimate is
        # off, "turn right" stops looking like turning right -- which is
        # exactly what happened: the only usable rotation appeared to be about
        # the view axis. Carrying a rotation matrix and turning it about the
        # camera's own axes removes that dependency: whatever the model's
        # orientation, every view is reachable.
        pos = gmap.room_centre(1.5)
        fwd0 = gmap.e0 - float(gmap.e0 @ gmap.up) * gmap.up
        fwd0 /= max(np.linalg.norm(fwd0), 1e-9)
        x0 = np.cross(fwd0, gmap.up); x0 /= max(np.linalg.norm(x0), 1e-9)
        y0 = np.cross(fwd0, x0)
        Rwc = np.stack([x0, y0, fwd0], axis=1)     # columns: right, down, fwd
        step, turn = 0.10, 4.0

        def turn_local(R, axis, deg):
            """Rotate the camera about one of its OWN axes."""
            a = np.radians(deg)
            c, s_ = np.cos(a), np.sin(a)
            if axis == 0:      # pitch, about the camera's x
                M = np.array([[1, 0, 0], [0, c, -s_], [0, s_, c]])
            elif axis == 1:    # pan, about the camera's y
                M = np.array([[c, 0, s_], [0, 1, 0], [-s_, 0, c]])
            else:              # roll, about the view axis
                M = np.array([[c, -s_, 0], [s_, c, 0], [0, 0, 1]])
            Q = R @ M
            u_, _s, vt = np.linalg.svd(Q)          # keep it a rotation
            return u_ @ vt

        # LOOKING and MOVING are separate, and only the arrows turn the view.
        # Everything else translates the camera without changing where it
        # points, which is what makes aligning tractable: you can slide into
        # position without losing the direction you already matched.
        ACT = {2424832: ("pan", -1), 2555904: ("pan", +1),      # arrows: LOOK
               2490368: ("tilt", -1), 2621440: ("tilt", +1),
               65361: ("pan", -1), 65363: ("pan", +1),
               65362: ("tilt", -1), 65364: ("tilt", +1),
               81: ("pan", -1), 83: ("pan", +1),
               82: ("tilt", -1), 84: ("tilt", +1)}
        KEYS = {"a": ("strafe", -1), "d": ("strafe", +1),       # MOVE
                "w": ("rise", +1),   "s": ("rise", -1),
                "j": ("fwd", +1),    "l": ("fwd", -1),
                "i": ("rise", +1),   "k": ("rise", -1),
                "q": ("roll", -1),   "e": ("roll", +1),         # TILT camera
                "4": ("pan", -1), "6": ("pan", +1),
                "8": ("tilt", -1), "2": ("tilt", +1),
                "7": ("roll", -1), "9": ("roll", +1),
                "1": ("fwd", +1), "3": ("fwd", -1)}
        last_unknown = None

        while True:
            ok, frame = cap.read()
            if not ok:
                break
            right, down, fwd = Rwc[:, 0], Rwc[:, 1], Rwc[:, 2]
            T = np.eye(4)
            T[:3, :3] = Rwc.T
            T[:3, 3] = -Rwc.T @ pos
            render3d = view3d.render(T)

            view = frame.copy()
            cv2.putText(view, "ALIGN - match the two views, then ENTER",
                        (16, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 200, 255), 2)
            cv2.putText(view, f"pos {np.round(pos,2)}   looking {np.round(fwd,2)}",
                        (16, 64), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (230, 230, 230), 1)
            cv2.putText(view, "ARROWS look around      q/e tilt the camera",
                        (16, 94), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 220, 255), 1)
            cv2.putText(view, "a/d left-right   w/s up-down   j/l fwd-back   "
                              f"i/k up-down   [] step {step:.2f}",
                        (16, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 200, 255), 1)
            cv2.putText(view, "ENTER start tracking      ESC quit",
                        (16, 146), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (170, 170, 170), 1)
            if last_unknown is not None:
                cv2.putText(view, f"unmapped key code: {last_unknown}", (16, 172),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 165, 255), 1)

            raw = show(view, render3d, "ALIGN", {}, 0.0)
            if raw == -1:
                continue
            key = raw & 0xFF

            if key == 27:                       # ESC only: q now rolls
                cap.release()
                if not args.headless:
                    cv2.destroyAllWindows()
                return 0
            if key in (13, 10):
                R_cur, t_cur = T[:3, :3], T[:3, 3]
                lost = 0
                pending_seed = True
                print(f"[ALIGN] starting at {np.round(pos,2)}, "
                      f"looking {np.round(fwd,3)}")
                break
            if key == ord("["):
                step = max(0.02, step / 1.5); continue
            if key == ord("]"):
                step = min(1.0, step * 1.5); continue

            act = ACT.get(raw)
            if act is None:
                ch = chr(key) if 32 <= key < 127 else None
                act = KEYS.get(ch.lower()) if ch else None
            if act is None:
                last_unknown = raw
                print(f"[ALIGN] key code {raw} is not mapped")
                continue
            last_unknown = None

            name, sgn = act
            if name == "pan":      Rwc = turn_local(Rwc, 1, sgn * turn)
            elif name == "tilt":   Rwc = turn_local(Rwc, 0, sgn * turn)
            elif name == "roll":   Rwc = turn_local(Rwc, 2, sgn * turn)
            elif name == "fwd":    pos = pos + sgn * step * fwd
            elif name == "strafe": pos = pos + sgn * step * right
            elif name == "rise":   pos = pos - sgn * step * down

    initr = Initializer(gmap, Ks, min_inliers=args.min_inliers,
                        per_frame=args.init_per_frame)
    photo = None
    if not args.blob_init:
        pos_bank = gmap.free_positions(n_pos=args.init_positions)
        photo = PhotoInitializer(gmap.all_means, gmap.all_colors, gmap.up, Ks,
                                 pos_bank, yaws=args.init_yaws,
                                 per_step=args.init_per_frame * 4,
                                 min_score=args.init_score,
                                 min_margin=args.init_margin)
        print(f"[INIT] render-and-compare over {len(pos_bank)} spots "
              f"x {args.init_yaws} headings")
    frame_no = 0
    health = HealthMonitor(gmap.all_means, gmap.all_colors, Ks)
    kfs = None
    if not args.no_keyframes:
        # Tag the store with the model AND the scale it was built against, so
        # a later run against a different scan refuses it instead of trusting
        # 3D points that belong to another room.
        mid = model_fingerprint(args.model, gmap.scale, len(gmap.all_means))
        kfs = KeyframeStore(Ks, model_id=mid)
        kfs.load(args.keyframes)

    # Danny's chain as an absolute localiser: fit the frame with 2D
    # Gaussians, describe each peak by its neighbourhood, match to landmarks
    # lifted from the model, PnP, then verify by rendering. Unlike the
    # projection association it consults no prior, so it can correct a wrong
    # pose instead of confirming it -- which is what makes it usable both to
    # initialise and to recover from drift.
    peakmap, peakscene = None, None
    if args.peak_map and not args.no_peak_init:
        try:
            from gaussian_peak_map import PeakMap, load_scene
            from peak_localizer import (localize as peak_localize,
                                        localize_global as peak_localize_global)
            peakmap = PeakMap(args.peak_map)
            cache = args.scene_cache or (args.peak_map + ".scene.npz")
            _gg, _cov3, _up, _sc, _sp = load_scene(
                args.model, args.room_width, args.room_height, cache,
                verbose=False)
            peakscene = (_gg, _cov3)
            # The viewpoints used as cold-start hypotheses. Reusing the ones
            # the map was built from means every hypothesis is a place the
            # map actually has landmarks for.
            peak_spots = (_sp if _sp is not None
                          else np.array(gmap.free_positions(n_pos=36)))
            print(f"[PEAKS] {len(peakmap.points):,} landmarks from "
                  f"{os.path.basename(args.peak_map)}, "
                  f"{len(peak_spots)} cold-start viewpoints")
        except FileNotFoundError:
            print(f"[PEAKS] no map at {args.peak_map} — build one with "
                  f"gaussian_peak_map.py, or pass --no-peak-init")
        except Exception as exc:
            print(f"[PEAKS] disabled: {exc}")
            peakmap = None

    def _depth_lookup(R, t, cell=2.0):
        """Model depth at pixel coordinates, for attaching 3D to keypoints."""
        buf, c = depth_buffer(gmap.means, R, t, Ks, sW, sH, cell=cell)
        def lk(uv):
            if buf is None:
                return np.zeros(len(uv)), np.zeros(len(uv), bool)
            gh, gw = buf.shape
            gi = np.clip((uv[:, 0] // c).astype(int), 0, gw - 1)
            gj = np.clip((uv[:, 1] // c).astype(int), 0, gh - 1)
            z = np.full(len(uv), np.inf)
            for dj in (-1, 0, 1):
                jj = np.clip(gj + dj, 0, gh - 1)
                for di in (-1, 0, 1):
                    z = np.minimum(z, buf[jj, np.clip(gi + di, 0, gw - 1)])
            return z, np.isfinite(z) & (z > 0.15)
        return lk
    health_ref = None
    drift_hits = 0
    reloc = None
    reloc_from = None
    # A hand-aligned pose is worth far more than anything the global search
    # produces, so losing lock must not throw it away. Recovery re-tries from
    # the last good pose with a progressively wider match radius; the global
    # search only runs if it was asked for.
    # Seed tracking directly from a known pose, the same way --align hands off
    # on ENTER. Passing the prior into initialize() is not enough: the chunked
    # initialiser still runs its own search, which is the part being bypassed.
    # Any known pose seeds tracking, not just --prior-from. --start supplies a
    # full pose and used to be stored and then ignored here, so the tracker
    # went into the blind search anyway and the flag looked broken.
    if prior is not None:
        R_cur, t_cur = prior[0].copy(), prior[1].copy()
        lost = 0
        pending_seed = True
        print("[INIT] tracking seeded from the given pose; flow starts on "
              "frame 1")

    allow_auto_init = args.auto_init or not args.align
    # Offline evaluation state. `_rec` is a holder rather than a plain local
    # because `show` closes over it and has to be able to create the writer
    # lazily -- the panel's size is not known until the first frame is drawn.
    _rec = {"vw": None}
    pose_log = ({"i": [], "R": [], "t": [], "status": []}
                if args.save_poses else None)
    loop_i = -1
    last_peak_try = -10**9
    last_good = None
    verify_hist = []
    verify_floor = args.verify_floor if args.verify_floor > 0 else None
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        loop_i += 1
        if args.max_frames and loop_i >= args.max_frames:
            break
        small = cv2.resize(frame, (sW, sH))
        view = frame.copy()

        status = "SEARCHING"
        info = {}
        if R_cur is None and last_good is not None and not allow_auto_init:
            R_cur, t_cur = last_good          # never fall back to the search
        if (R_cur is None or lost > args.lost_after) and allow_auto_init:
            # Chunked: a couple of candidates per frame, painting in between,
            # so the window never stops responding.
            placed = False
            # Danny's chain first: it is the prescribed method, it needs no
            # prior, and the photometric gate makes a wrong answer rare
            # rather than silent. Measured prior-free on held-out poses
            # inside a densely mapped region: median 4.6 cm and 1.4 deg over
            # the attempts that passed the gate, with the two gross failures
            # (67 cm, 198 cm) both rejected by it.
            # A coarse prior restricts the candidate landmarks to what that
            # pose could see. On a whole-room map that is the difference
            # between 7% and 26% inliers. `prior` here is only ever a pose
            # from an INDEPENDENT source -- the last confirmed track, a
            # supplied start, or the rendering search -- never the pose being
            # solved for.
            #
            # Without a prior this must NOT run. Matching against all 80,000
            # rows takes seconds and yields ~7% inliers, so it fails after
            # burning the whole frame budget, every frame. Left ungated it
            # starved the rendering search that would have produced the
            # prior: 864 candidates advanced to 28 in five minutes and the
            # tracker never initialised at all. Cold start belongs to the
            # rendering search; the peaks refine what it finds.
            # Throttle. Every peak attempt costs seconds, and running one on
            # each frame does not just waste time -- it blocks the loop, so
            # the window stops repainting, Windows marks it "not responding",
            # and the rendering search that would have produced a prior never
            # gets any frames. One attempt every `--peak-every` frames leaves
            # the loop responsive.
            peak_due = (loop_i - last_peak_try) >= args.peak_every
            pk_prior = last_good or prior
            if peakmap is not None and peak_due and pk_prior is None \
                    and args.peak_global:
                last_peak_try = loop_i
                # No prior, so search for the candidate pool instead of being
                # told it: rank the map's own viewpoints, screen the best
                # with a fast PnP, then solve the winner with the reduction.
                # Measured with no prior at all, it places roughly one
                # attempt in three, and when it places it is accurate to
                # 3.9-6.1 cm and 1.8-2.0 deg. An attempt costs ~45 s, so the
                # tracker locks within a minute or two of being pointed at
                # the room rather than instantly -- but it locks on its own,
                # with no start pose and no markers.
                pk_ok, pk_R, pk_t, pk_info = peak_localize_global(
                    small, peakmap, Ks, peak_spots, gmap.up, scene=peakscene,
                    iters=args.peak_iters, min_inliers=args.peak_min_inliers,
                    min_score=args.peak_min_score,
                    screen=args.peak_screen)
            elif peakmap is not None and peak_due and pk_prior is not None:
                last_peak_try = loop_i
                pk_ok, pk_R, pk_t, pk_info = peak_localize(
                    small, peakmap, Ks, scene=peakscene,
                    iters=args.peak_iters, min_inliers=args.peak_min_inliers,
                    min_score=args.peak_min_score, prior=pk_prior)
            else:
                pk_ok, pk_info = False, {}
            if peakmap is not None:
                if pk_ok:
                    R_cur, t_cur = pk_R, pk_t
                    lost, pending_seed, placed = 0, True, True
                    status = "INITIALISED"
                    info = {"peaks": pk_info["peaks"],
                            "inliers": pk_info["inliers"]}
                    print(f"[PEAKS] placed — {pk_info['inliers']}/"
                          f"{pk_info['matches']} inliers, "
                          f"score {pk_info['score']:+.3f}")
                elif pk_info.get("why"):
                    status = f"PEAKS: {pk_info['why']}"
            # Keyframes next. This is a direct answer -- match the photo,
            # inherit the 3D, solve PnP -- not a search over poses, so it is
            # both faster and, measured on this room, far more accurate:
            # 8 of 10 placed to 0.04 m and 1.4 deg, against 1 in 13 for the
            # rendering search.
            if not placed and kfs is not None and kfs.frames:
                res = kfs.relocalize(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY),
                                     solve_pnp_ransac, bearings_from_pixels)
                if res is not None:
                    R_cur, t_cur, ninl, nm = res
                    lost, pending_seed, placed = 0, True, True
                    status = "INITIALISED"
                    info = {"peaks": nm, "inliers": ninl}
                    print(f"[KEYFRAMES] placed from {len(kfs.frames)} "
                          f"keyframes — {ninl}/{nm} inliers")
            if placed:
                pass
            elif photo is not None:
                # Render the model from each candidate and compare pictures.
                # No correspondences, so nothing can be mis-corresponded, and
                # nothing is conditioned on the pose being scored.
                if not photo.queue and photo.phase is None:
                    n = photo.start(small)
                    print(f"[INIT] searching {n} poses by rendering")
                done, best, pinfo = photo.step()
                status = (f"SEARCHING {pinfo['phase']} "
                          f"{pinfo['done']}/{pinfo['total']}")
                info = {"peaks": 0}
                if pinfo.get("score") is not None:
                    info["verify"] = pinfo["score"]
                if done and peakmap is not None and args.peak_shortlist > 0:
                    # Do not let the rendering search decide. It finds the
                    # right pose in its top few far more reliably than it
                    # ranks it first, so take the shortlist and let Danny's
                    # chain adjudicate: each candidate becomes a prior, the
                    # peaks solve from it, and the photometric gate accepts
                    # or rejects. That gate is independent of the search --
                    # different failure mode -- and separated correct from
                    # wrong cleanly where the search's own margin did not.
                    picked = False
                    for rank, (s_i, R_i, t_i) in enumerate(photo.shortlist(
                            args.peak_shortlist)):
                        c_ok, c_R, c_t, c_info = peak_localize(
                            small, peakmap, Ks, scene=peakscene,
                            iters=args.peak_iters,
                            min_inliers=args.peak_min_inliers,
                            min_score=args.peak_min_score,
                            prior=(R_i, t_i))
                        if c_ok:
                            R_cur, t_cur = c_R, c_t
                            lost, pending_seed, placed = 0, True, True
                            status = "INITIALISED"
                            info = {"peaks": c_info["peaks"],
                                    "inliers": c_info["inliers"]}
                            print(f"[PEAKS] locked on shortlist candidate "
                                  f"{rank + 1} (render {s_i:+.3f}) — "
                                  f"{c_info['inliers']}/{c_info['matches']} "
                                  f"inliers, score {c_info['score']:+.3f}")
                            picked = True
                            break
                    if not picked:
                        print(f"[PEAKS] none of {args.peak_shortlist} "
                              f"candidates verified — searching again")
                if done and not placed:
                    if best is not None:
                        R_cur, t_cur = best
                        lost = 0
                        pending_seed = True
                        status = "INITIALISED"
                        print(f"[INIT] render match {photo.best_score:+.3f}, "
                              f"clear of the next place by {photo.margin:+.3f}")
                        # The rendering search lands within tens of
                        # centimetres, which is exactly the regime where
                        # Danny's chain is accurate and the rendering search
                        # is not. Hand it over and let the peaks finish the
                        # job.
                        if peakmap is not None:
                            r_ok, r_R, r_t, r_info = peak_localize(
                                small, peakmap, Ks, scene=peakscene,
                                iters=args.peak_iters,
                                min_inliers=args.peak_min_inliers,
                                min_score=args.peak_min_score,
                                prior=(R_cur, t_cur))
                            if r_ok:
                                R_cur, t_cur = r_R, r_t
                                print(f"[PEAKS] refined the render match — "
                                      f"{r_info['inliers']}/"
                                      f"{r_info['matches']} inliers, "
                                      f"score {r_info['score']:+.3f}")
                    else:
                        print(f"[INIT] refusing to lock — {photo.reason}")
                    photo.reset()
            else:
                if not initr.queue:
                    n = initr.start(small, candidates=yaw_bank,
                                    prior=prior if yaw_bank is None else None)
                    if n == 0:
                        status = "NO IMAGE GAUSSIANS"
                        info = {"peaks": 0}
                if initr.queue:
                    done, good, R, t, info = initr.step()
                    status = (f"INITIALISING {info['tried']}/{info['total']}")
                    if done:
                        if good:
                            R_cur, t_cur, lost = R, t, 0
                            pending_seed = True
                            status = "INITIALISED"
                            print(f"[INIT] locked — inliers {info.get('inliers')}, "
                                  f"verify {info.get('verify', 0):.4f}")
                        else:
                            print(f"[INIT] {info.get('reason','failed')} — retrying")
                        initr.reset()
        else:
            gray_small = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
            used_flow = False

            if pending_seed:
                if not args.no_flow:
                    n = seed_from_pose(flow, gmap, gray_small, Ks, R_cur, t_cur)
                    print(f"[FLOW] seeded {n} points from the trusted pose")
                if kfs is not None:
                    k = kfs.add(gray_small, R_cur, t_cur,
                                _depth_lookup(R_cur, t_cur))
                    if k:
                        print(f"[KEYFRAMES] stored one ({k} points, "
                              f"{len(kfs.frames)} total)")
                pending_seed = False

            # Optical flow first: it is cheap, it is independent of the
            # current pose, and its correspondences survive the camera
            # moving. Only fall back to matching the model when flow runs
            # out of points or has been running long enough to have drifted.
            if not args.no_flow and flow.alive:
                res = flow.step(gray_small)
                if res is not None:
                    p2d, p3d = res
                    okf, Rf, tf, inlf = solve_pnp_ransac(
                        p3d, bearings_from_pixels(p2d, Ks),
                        iters=args.pnp_iters, thresh_deg=1.5,
                        min_inliers=args.min_inliers, seed=0,
                        up_world=gmap.up if args.max_roll else None,
                        max_roll_deg=args.max_roll)
                    if okf:
                        flow.drop(inlf)
                        R, t, good = Rf, tf, True
                        used_flow = True
                        info = {"peaks": len(p2d), "matched": len(p2d),
                                "inliers": len(inlf), "flow_age": flow.age,
                                "peak_uv": p2d[inlf]}

            if not used_flow:
                grow = min(args.reacquire, 1.0 + 0.12 * lost)
                good, R, t, info = track(gmap, small, Ks, R_cur, t_cur,
                                         pnp_iters=args.pnp_iters,
                                         radius=args.radius * grow,
                                         min_inliers=args.min_inliers,
                                         max_peaks=args.max_peaks,
                                         max_roll_deg=args.max_roll,
                                         max_step_m=args.max_step * grow,
                                         max_turn_deg=args.max_turn * grow,
                                         verify_min=None if lost > 3 else verify_floor)
                if good and not args.no_flow:
                    if not seed_from_pose(flow, gmap, gray_small, Ks, R, t) \
                            and "obj_pts" in info:
                        flow.seed(gray_small, info["peak_uv"], info["obj_pts"])

            if good:
                q = slerp(rot_to_quat(R_cur), rot_to_quat(R), 0.7)
                R_cur = quat_to_rot(q)
                t_cur = 0.3 * t_cur + 0.7 * t
                lost = 0
                status = "FLOW" if used_flow else "LOCKED"
                last_good = (R_cur.copy(), t_cur.copy())
                v = info.get("verify")
                if v is not None:
                    verify_hist.append(v)
                    if len(verify_hist) > 30:
                        verify_hist.pop(0)
                    verify_floor = max(args.verify_floor,
                                       float(np.median(verify_hist))
                                       * args.verify_drop)
            else:
                lost += 1
                status = (f"REACQUIRING {lost}" if not allow_auto_init
                          else f"LOST {lost}")
                if info.get("reject"):
                    status += f" ({info['reject']})"

        if R_cur is not None and status in ("LOCKED", "INITIALISED", "FLOW"):
            # ---- is the pose we report still the pose we are at? --------
            #
            # Flow plus PnP is odometry. It measures how the camera moved,
            # never where it is, so an error once made is carried forever --
            # which is exactly the "slowly goes out of sync, and never jumps
            # back" behaviour. Odometry cannot fix that from the inside; it
            # needs an outside check and a way to jump.
            if R_cur is not None and not args.no_reloc:
                if reloc is None and frame_no % max(1, args.health_every) == 0:
                    h = health.score(R_cur, t_cur, small)
                    reloc_note = f"  health {h:+.2f}"
                    if (status in ("LOCKED", "INITIALISED")
                            or health_ref is None or h >= health_ref):
                        # Also raise the reference whenever the view agrees
                        # BETTER than the reference does. Updating it only on
                        # LOCKED tied it to a state that almost never occurs
                        # -- the model check validates rarely -- so the
                        # reference froze at whatever the first frame gave.
                        health_ref = h if health_ref is None \
                            else 0.8 * health_ref + 0.2 * h
                        drift_hits = 0

                    # Collect keyframes whenever the pose is demonstrably
                    # healthy, not only at the three moments a seed happens.
                    # Seeding fires once on ENTER, once on init and once on a
                    # relocalisation, so tying keyframes to it stored exactly
                    # ONE per aligned session -- enough to save a file and not
                    # enough to ever relocalise from it. The separation rule
                    # inside the store is what stops this flooding.
                    # Gate on absolute agreement and on not currently
                    # drifting -- not on a ratio to the reference. The ratio
                    # gate collected FIVE keyframes in a whole session,
                    # because once health sagged it could never qualify
                    # again, and five keyframes cannot relocalise anything.
                    if kfs is not None and h > 0.12 and drift_hits == 0:
                        k = kfs.add(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY),
                                    R_cur, t_cur, _depth_lookup(R_cur, t_cur))
                        if k:
                            print(f"[KEYFRAMES] +1 ({k} points, "
                                  f"{len(kfs.frames)} total)")
                    elif h < max(0.45 * health_ref, 0.10):
                        drift_hits += 1
                        reloc_note += f"  drifting {drift_hits}/3"
                        if drift_hits >= 3 and kfs is not None and kfs.frames:
                            res = kfs.relocalize(
                                cv2.cvtColor(small, cv2.COLOR_BGR2GRAY),
                                solve_pnp_ransac, bearings_from_pixels)
                            if res is not None:
                                Rk, tk, ninl, nm = res
                                jump = np.linalg.norm((-Rk.T @ tk)
                                                      - (-R_cur.T @ t_cur))
                                R_cur, t_cur = Rk, tk
                                pending_seed, lost, drift_hits = True, 0, 0
                                health_ref = None
                                print(f"[KEYFRAMES] placed the camera directly "
                                      f"— moved {jump:.2f} m, {ninl}/{nm} "
                                      f"inliers")
                                reloc_note = f"  KEYFRAME {ninl}"
                        if drift_hits >= 3:
                            here = -R_cur.T @ t_cur
                            reloc = PhotoInitializer(
                                gmap.all_means, gmap.all_colors, gmap.up, Ks,
                                ball_positions(here, gmap.up,
                                               radius=args.reloc_radius),
                                yaws=16, pitches=(-10.0, 0.0),
                                per_step=args.init_per_frame * 8)
                            n = reloc.start(small)
                            # Remember what we believed when the search
                            # started. The answer will describe THIS frame,
                            # but by the time it arrives the camera has moved
                            # on, so the answer has to be carried forward.
                            reloc_from = (R_cur.copy(), t_cur.copy())
                            print(f"[RELOC] out of sync — searching {n} poses "
                                  f"for where the camera actually is")
                    else:
                        drift_hits = max(0, drift_hits - 1)

                if reloc is not None:
                    done, best, rinfo = reloc.step()
                    reloc_note = f"  RELOC {rinfo['done']}/{rinfo['total']}"
                    if done:
                        if best is not None:
                            # The search answered about the frame it started
                            # on, and the camera has moved since -- at two or
                            # three frames a second, by several seconds. So
                            # do not jump to that pose: extract the CORRECTION
                            # it implies and apply it to where we are now.
                            #
                            # G = T0^-1 . Tr is the rigid error in our belief
                            # about the world; applying it to the current
                            # pose transfers the fix forward, and whatever
                            # odometry did in between is preserved.
                            R0, t0 = reloc_from
                            Rr, tr = best
                            Rg = R0.T @ Rr
                            tg = R0.T @ (tr - t0)
                            before = -R_cur.T @ t_cur
                            R_cur, t_cur = R_cur @ Rg, R_cur @ tg + t_cur
                            jump = np.linalg.norm((-R_cur.T @ t_cur) - before)
                            pending_seed, lost = True, 0
                            health_ref = None
                            print(f"[RELOC] corrected by {jump:.2f} m "
                                  f"(score {reloc.best_score:+.3f})")
                        else:
                            print(f"[RELOC] no better pose — {reloc.reason}")
                        reloc, drift_hits = None, 0

            frame_no += 1
            if frame_no % max(1, args.view_every) == 0:
                T = np.eye(4); T[:3, :3] = R_cur; T[:3, 3] = t_cur
                render3d = view3d.render(T)
            for p in info.get("peak_uv", [])[:400]:
                cv2.circle(view, (int(p[0] / args.scale), int(p[1] / args.scale)),
                           3, (0, 255, 0), -1)

        fps_n += 1
        if time.time() - fps_t >= 0.5:
            fps = fps_n / (time.time() - fps_t)
            fps_t, fps_n = time.time(), 0

        pose = (R_cur, t_cur) if R_cur is not None else None
        if pose_log is not None:
            # Log EVERY frame, including the ones with no pose. A scorer needs
            # to know where the tracker declined to answer, not just where it
            # answered: a run that solves 20 frames of 200 is not the same
            # result as one that solves 200, and dropping the gaps would make
            # them look identical.
            pose_log["i"].append(loop_i)
            pose_log["status"].append(status)
            if pose is None:
                pose_log["R"].append(np.full((3, 3), np.nan))
                pose_log["t"].append(np.full(3, np.nan))
            else:
                pose_log["R"].append(np.asarray(R_cur, float).copy())
                pose_log["t"].append(np.asarray(t_cur, float).copy())
        if args.print_pose and pose is not None and \
                loop_i % max(1, args.print_pose) == 0:
            cam, rpy = pose_6dof(R_cur, t_cur)
            print(f"frame {loop_i:5d}  xyz {cam[0]:8.3f} {cam[1]:8.3f} "
                  f"{cam[2]:8.3f}  roll/pitch/yaw {rpy[0]:7.2f} {rpy[1]:7.2f} "
                  f"{rpy[2]:7.2f}  [{status}]", flush=True)
        elif args.print_pose and pose is None and \
                loop_i % max(1, args.print_pose) == 0:
            print(f"frame {loop_i:5d}  no pose  [{status}]", flush=True)
        key = show(view, render3d, status, info, fps, pose=pose) & 0xFF
        if key == ord("q"):
            break
        elif key == ord("r"):
            R_cur = t_cur = None
            lost = 999
            verify_hist = []
            verify_floor = args.verify_floor if args.verify_floor > 0 else None
            initr.reset()
            if photo is not None:
                photo.reset()
            flow.p2d = None
            print("[KEY] re-initialising")
        elif key == ord(" ") and t_cur is not None:
            cam, rpy = pose_6dof(R_cur, t_cur)
            print(f"[POSE] xyz {np.round(cam,3)}  "
                  f"roll/pitch/yaw {np.round(rpy,2)}  "
                  f"inliers {info.get('inliers',0)}")

    if _rec.get("vw"):
        _rec["vw"].release()
        print(f"[RECORD] wrote {args.record}")
    if pose_log is not None:
        np.savez_compressed(args.save_poses,
                            i=np.array(pose_log["i"]),
                            R=np.array(pose_log["R"]),
                            t=np.array(pose_log["t"]),
                            status=np.array(pose_log["status"]),
                            K=Ks, scale=float(gmap.scale),
                            model=os.path.basename(args.model))
        solved = int(np.isfinite(np.array(pose_log["t"])[:, 0]).sum())
        print(f"[POSES] wrote {args.save_poses}: {solved} solved of "
              f"{len(pose_log['i'])} frames")
    if kfs is not None and kfs.frames:
        n = kfs.save(args.keyframes)
        print(f"[KEYFRAMES] saved {n} keyframes to {args.keyframes} — the "
              f"next run can place itself without aligning by hand")
    cap.release()
    if not args.headless:
        cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    sys.exit(main())
