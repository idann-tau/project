"""
Relocalisation against real camera frames, not against the splat.

The problem this solves
-----------------------
Flow plus PnP is odometry: it measures how the camera MOVED, never where it
IS. An error once made is carried forever and grows, which is exactly the
"slowly goes out of sync, and never jumps back" behaviour we recorded in
test8 and test9. Odometry cannot fix that from the inside.

Render-and-compare was the first attempt at an outside fix. It works as a
DETECTOR -- it reliably notices when the reported pose has drifted past about
0.3 m -- but as a SEARCH it is both slow and weak: 224 renders take seconds,
and measured on this room it solves 1 pose in 13 correctly, because a 2.65 x
2.93 m room with similar walls is genuinely ambiguous from a single frame.

Why SIFT is allowed here
------------------------
Danny's objection to SIFT is that Gaussian Splatting smooths the image, so
corner detectors behave badly on it. That objection is about running SIFT on
the MODEL. Here it never touches the model: SIFT runs on a photograph from
the camera and matches it against other photographs from the same camera,
which is the case SIFT was designed for and is good at.

The 3D comes from somewhere else entirely. When a keyframe is stored its pose
is already known and verified, so each of its keypoints can be given a 3D
position by reading the model's depth buffer at that pose. The keyframe
therefore carries 2D-to-3D correspondences outright, and relocalising a new
frame is: match photo to photo, inherit the 3D, solve PnP. No search over
poses, no rendering, and nothing conditioned on the pose being solved for.

This is also what restores the "jump". Matching is global and independent of
where we currently think we are, so a frame taken anywhere in the room can be
placed directly, without a prior and without walking there.

Persistence
-----------
The store is saved to disk. That matters for more than convenience: the first
session needs one manual alignment to produce verified poses, and every
session after it can relocalise from the saved keyframes instead. The manual
alignment becomes a one-off setup step rather than something to repeat.
"""

from __future__ import annotations

import os

import cv2
import numpy as np


def _detector(kind="sift", n_features=1200):
    """
    REMOVED. This module used SIFT (or ORB) to relocalise against stored
    keyframes, on the argument that the detector only ever ran on photographs
    and never on the model. Danny ruled out SIFT for this project, so rather
    than rely on that distinction the call is gone; nothing in the current
    pipeline reaches here.

    Correspondence is now handled in `loftr_locator.py` by a dense
    detector-free matcher, and the live system is `live_demo.py`.
    """
    raise NotImplementedError(
        "keyframe relocalisation used SIFT/ORB and has been removed; "
        "use live_demo.py, which matches with LoFTR instead")


def model_fingerprint(path, scale, n_points=None):
    """
    Identify the model a keyframe store's 3D belongs to.

    A keyframe's descriptors are just image patches and would work against any
    model; its 3D points are not. They were read out of ONE model's depth
    buffer, at ONE scale, and they mean nothing anywhere else.

    Both halves matter. A different scan obviously invalidates them, but so
    does the SAME scan re-exported (Luma assigns a different scale each time)
    and so does the same file run with a different --room-width, because the
    metric coordinates are recomputed from that flag on every run. Hence the
    fingerprint covers the file AND the applied scale, not just the filename:
    two runs of one file at different scales are different maps.
    """
    import hashlib
    import os
    parts = [os.path.basename(str(path))]
    try:
        parts.append(str(os.path.getsize(path)))
    except OSError:
        parts.append("?")
    parts.append(f"{float(scale):.9g}")
    if n_points is not None:
        parts.append(str(int(n_points)))
    raw = "|".join(parts)
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()[:16]


class KeyframeStore:
    """
    Camera frames whose pose was verified, with 3D attached to each keypoint.

    Keyframes are kept spread out. Twenty views of the same corner add
    nothing but matching cost -- what makes relocalisation work is covering
    the places and headings the camera actually visits, so a new frame taken
    anywhere has some stored frame that overlaps it.
    """

    def __init__(self, K, max_frames=60, min_sep_m=0.25, min_sep_deg=18.0,
                 kind="sift", ratio=0.75, min_inliers=14, model_id=None):
        self.K = np.asarray(K, float)
        # Which model this store's 3D belongs to. See model_fingerprint.
        self.model_id = model_id
        self.max_frames = max_frames
        self.min_sep_m = min_sep_m
        self.min_sep_deg = min_sep_deg
        self.kind = kind
        self.ratio = ratio
        self.min_inliers = min_inliers
        self.det = _detector(kind)
        if kind == "orb":
            self.matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
        else:
            self.matcher = cv2.FlannBasedMatcher(
                dict(algorithm=1, trees=4), dict(checks=48))
        self.frames = []
        self._pool_des = None
        self._pool_p3d = None
        self._pool_n = -1

    # ---- building -------------------------------------------------------

    def _far_enough(self, R, t):
        c = -R.T @ t
        for f in self.frames:
            if np.linalg.norm(c - f["c"]) < self.min_sep_m:
                cos = (np.trace(R @ f["R"].T) - 1.0) / 2.0
                if np.degrees(np.arccos(np.clip(cos, -1, 1))) < self.min_sep_deg:
                    return False
        return True

    def add(self, gray, R, t, depth_lookup, force=False):
        """
        Store a frame. `depth_lookup(uv) -> (z, ok)` supplies model depth.

        Returns the number of keypoints kept, or 0 if the frame was skipped.
        """
        if not force and not self._far_enough(R, t):
            return 0
        kp, des = self.det.detectAndCompute(gray, None)
        if des is None or len(kp) < self.min_inliers:
            return 0
        uv = np.array([k.pt for k in kp], np.float32)
        z, ok = depth_lookup(uv)
        if ok.sum() < self.min_inliers:
            return 0
        uv, z, des = uv[ok], z[ok], des[ok]
        K = self.K
        p3d_cam = np.stack([(uv[:, 0] - K[0, 2]) / K[0, 0] * z,
                            (uv[:, 1] - K[1, 2]) / K[1, 1] * z, z], 1)
        self.frames.append({
            "des": des,
            "p3d": (p3d_cam - t) @ R,          # R^T (p_cam - t), world frame
            "uv": uv,
            "R": R.copy(), "t": t.copy(), "c": -R.T @ t,
        })
        if len(self.frames) > self.max_frames:
            self._evict()
        self._pool_n = -1
        return len(uv)

    def _evict(self):
        """
        Drop the most redundant keyframe, never simply the oldest.

        Evicting by age quietly destroys coverage: the early keyframes are
        the ones from wherever the session started, so a first-in-first-out
        cap empties one part of the room. Measured, that cost more than half
        the relocalisations -- 4 of 8 placed instead of 8 of 10. Redundancy
        is the right thing to shed, since two keyframes a hand's width apart
        say almost the same thing.
        """
        c = np.array([f["c"] for f in self.frames])
        d = np.linalg.norm(c[:, None, :] - c[None, :, :], axis=2)
        np.fill_diagonal(d, np.inf)
        nearest = d.min(axis=1)
        self.frames.pop(int(np.argmin(nearest)))

    # ---- using ----------------------------------------------------------

    def relocalize(self, gray, solve_pnp, bearings, max_frames=None):
        """
        Place this frame in the room, with no prior on where we are.

        `solve_pnp(p3d, bearings, ...)` and `bearings(uv, K)` are injected so
        this module stays independent of which PnP implementation is used --
        the project solves PnP through the wedge reduction, not OpenCV.

        Returns (R, t, n_inliers, n_matches) or None.
        """
        if not self.frames:
            return None
        kp, des = self.det.detectAndCompute(gray, None)
        if des is None or len(kp) < self.min_inliers:
            return None
        uv = np.array([k.pt for k in kp], np.float32)

        pool_des, pool_p3d = self._pool()
        if pool_des is None:
            return None

        # One search over every keyframe at once, not one search per
        # keyframe. Matching each of 60 keyframes separately took 10 seconds
        # per attempt, which is useless while the camera is moving; pooling
        # the descriptors into a single index makes it one query.
        m = self.matcher.knnMatch(des, pool_des, k=3)

        # Lowe's ratio test, with the usual correction for a pooled index.
        # The same physical point appears in several keyframes, so its two
        # nearest descriptors are often two views of that ONE point --
        # plainly not ambiguous, yet the plain ratio test throws it away. So
        # only count a rival that is a genuinely DIFFERENT place in the room.
        q, tr = [], []
        for pair in m:
            if not pair:
                continue
            a = pair[0]
            rival = None
            for b in pair[1:]:
                if np.linalg.norm(pool_p3d[a.trainIdx]
                                  - pool_p3d[b.trainIdx]) > 0.15:
                    rival = b
                    break
            if rival is None or a.distance < self.ratio * rival.distance:
                q.append(a.queryIdx)
                tr.append(a.trainIdx)
        if len(q) < self.min_inliers:
            return None

        p2d = uv[np.array(q)]
        p3d = pool_p3d[np.array(tr)]
        ok, R, t, inl = solve_pnp(p3d, bearings(p2d, self.K),
                                  iters=150, thresh_deg=2.0,
                                  min_inliers=self.min_inliers, seed=0)
        if ok:
            return R, t, len(inl), len(q)
        return self._per_frame(uv, des, solve_pnp, bearings)

    def _per_frame(self, uv, des, solve_pnp, bearings):
        """
        The slow, more sensitive path: match each keyframe on its own.

        Pooling every descriptor into one index is about five times faster
        and succeeds most of the time, but its ratio test has to compete
        against all sixty keyframes at once and it loses borderline matches
        -- measured, 6 placements in 10 against 8 in 10 for per-keyframe
        matching. So use pooling first and fall back to this only when it
        finds nothing, which keeps the fast path fast and the failures rare.
        """
        best = None
        bf = cv2.BFMatcher(cv2.NORM_HAMMING if self.kind == "orb"
                           else cv2.NORM_L2)
        for f in self.frames:
            m = bf.knnMatch(des, f["des"], k=2)
            q, tr = [], []
            for pair in m:
                if len(pair) < 2:
                    continue
                a, b = pair
                if a.distance < self.ratio * b.distance:
                    q.append(a.queryIdx)
                    tr.append(a.trainIdx)
            if len(q) < self.min_inliers:
                continue
            ok, R, t, inl = solve_pnp(f["p3d"][np.array(tr)],
                                      bearings(uv[np.array(q)], self.K),
                                      iters=120, thresh_deg=2.0,
                                      min_inliers=self.min_inliers, seed=0)
            if ok and (best is None or len(inl) > best[2]):
                best = (R, t, len(inl), len(q))
        return best

    def _pool(self):
        """Concatenate every keyframe's descriptors and 3D points, once."""
        if self._pool_n == len(self.frames) and self._pool_des is not None:
            return self._pool_des, self._pool_p3d
        if not self.frames:
            return None, None
        self._pool_des = np.vstack([f["des"] for f in self.frames])
        self._pool_p3d = np.vstack([f["p3d"] for f in self.frames])
        self._pool_n = len(self.frames)
        return self._pool_des, self._pool_p3d

    # ---- persistence ----------------------------------------------------

    def save(self, path):
        if not self.frames:
            return 0
        np.savez_compressed(
            path,
            kind=self.kind,
            K=self.K,
            model_id=str(self.model_id or ""),
            n=len(self.frames),
            **{f"des{i}": f["des"] for i, f in enumerate(self.frames)},
            **{f"p3d{i}": f["p3d"] for i, f in enumerate(self.frames)},
            **{f"uv{i}": f["uv"] for i, f in enumerate(self.frames)},
            **{f"R{i}": f["R"] for i, f in enumerate(self.frames)},
            **{f"t{i}": f["t"] for i, f in enumerate(self.frames)})
        return len(self.frames)

    def load(self, path, verbose=True):
        """
        Reload a store, but only if it belongs to this camera.

        Descriptors are fine anywhere, the 3D is not: it was computed in one
        model, at one scale. Loading a store built against a different scan --
        or the same scan exported again, which Luma gives a different scale --
        would place every point confidently in the wrong place.
        """
        if not os.path.exists(path):
            return 0
        d = np.load(path, allow_pickle=False)
        if abs(float(d["K"][0, 0]) - self.K[0, 0]) > 1.0:
            if verbose:
                print(f"[KEYFRAMES] {os.path.basename(path)} was built with "
                      f"fx={float(d['K'][0,0]):.1f}, this camera is "
                      f"fx={self.K[0,0]:.1f} — ignoring it.")
            return 0
        if str(d["kind"]) != self.kind:
            return 0
        # The model check the docstring above promises. Until this existed the
        # only guards were fx and detector kind, so a store built against one
        # scan loaded silently into a session running another -- every 3D point
        # confidently in the wrong place, which is the one failure this project
        # says it would rather refuse than commit.
        if self.model_id is not None:
            stored = str(d["model_id"]) if "model_id" in d.files else ""
            if not stored:
                if verbose:
                    print(f"[KEYFRAMES] {os.path.basename(path)} predates model "
                          f"tagging, so which scan its 3D came from cannot be "
                          f"established — ignoring it.")
                    print("[KEYFRAMES] Rebuild it with --align; it will be "
                          "tagged from then on.")
                return 0
            if stored != str(self.model_id):
                if verbose:
                    print(f"[KEYFRAMES] {os.path.basename(path)} was built "
                          f"against a DIFFERENT model or scale "
                          f"({stored} vs {self.model_id}) — ignoring it.")
                    print("[KEYFRAMES] Its 3D points belong to the other scan. "
                          "Rebuild with --align.")
                return 0
        self.frames = []
        for i in range(int(d["n"])):
            R = d[f"R{i}"]
            t = d[f"t{i}"]
            self.frames.append({"des": d[f"des{i}"], "p3d": d[f"p3d{i}"],
                                "uv": d[f"uv{i}"], "R": R, "t": t,
                                "c": -R.T @ t})
        if verbose:
            print(f"[KEYFRAMES] loaded {len(self.frames)} keyframes from "
                  f"{os.path.basename(path)}")
        return len(self.frames)
