"""
Pose initialisation by rendering and comparing, with no correspondences.

Why this exists
---------------
The previous initialiser scored a candidate pose by detecting blobs in the
camera image, projecting the model's Gaussians into a coarse colour grid, and
counting how often a blob's cell held a similarly coloured Gaussian. Measured
on our own map, that ranked the true pose about **tenth out of 156**. Every
downstream failure we recorded -- locking onto the wrong corner of the room,
the ninety-degree rotation, the "jumped 4-6 m" rejections in test7 -- traces
back to that ranking being too weak to trust.

The mistake was structural, not a tuning problem. Matching blobs to individual
Gaussians assumes a blob in the image corresponds to one Gaussian in the
model. In a splat it does not: the rendered image is a *sum* of many
overlapping Gaussians, so a bright blob is a property of the sum and has no
unique parent. Worse, the correspondences were generated from the very pose
being scored, so a wrong pose produced blobs that agreed with it.

Rendering sidesteps all of it. Draw the model from a candidate pose and
compare the picture to the camera frame directly. There are no
correspondences to get wrong, nothing is conditioned on the hypothesis beyond
the render itself, and the comparison uses the whole image instead of a few
dozen isolated peaks.

This also sits comfortably with Danny's objection to SIFT -- that splatting
smooths the image, so corner detectors misbehave. Render-and-compare does not
fight the smoothing; both sides of the comparison are smoothed the same way.

What is compared
----------------
Not raw colour. A phone camera and a splat disagree about white balance,
exposure and gamma, and that disagreement is a constant offset and gain --
exactly what normalised cross-correlation removes. We score zero-mean NCC on
intensity *and* on gradient magnitude, because structure (where the edges
are) survives the appearance gap far better than brightness does.
"""

from __future__ import annotations

import numpy as np

try:
    import cv2
except ImportError:                              # pragma: no cover
    cv2 = None


class PositionView:
    """
    Everything about a camera position that does not depend on where it looks.

    Profiling put 80% of a render in the depth argsort, and that sort was
    being redone for every heading at the same spot. It does not need to be:
    the painter's order only has to be correct along each ray, and distance
    from the camera centre gives exactly that order regardless of which way
    the camera is turned. So sort once per position, then each heading is a
    60k x 3 matmul and a store.
    """

    def __init__(self, means, colors, pos):
        pos = np.asarray(pos, float)
        rel = means - pos
        order = np.argsort(-np.einsum("ij,ij->i", rel, rel))   # far first
        self.rel = np.ascontiguousarray(rel[order])
        c = np.clip(np.asarray(colors)[order], 0.0, 1.0) * 255.0
        lum, c1, c2 = _opponent(c)
        self.chan = np.stack([lum / 255.0, c1, c2], axis=1).astype(np.float32)

    def render(self, R, K, width, height, bg=0.0):
        cam = self.rel @ R.T
        z = cam[:, 2]
        vis = z > 0.15
        if vis.sum() < 50:
            return None, None
        zv = z[vis]
        sx = width / (2.0 * K[0, 2])
        sy = height / (2.0 * K[1, 2])
        ui = ((K[0, 0] * cam[vis, 0] / zv + K[0, 2]) * sx).astype(np.int32)
        vi = ((K[1, 1] * cam[vis, 1] / zv + K[1, 2]) * sy).astype(np.int32)
        inb = (ui >= 0) & (ui < width) & (vi >= 0) & (vi < height)
        if inb.sum() < 50:
            return None, None
        flat = vi[inb] * width + ui[inb]
        img = np.full((width * height, 3), bg, np.float32)
        seen = np.zeros(width * height, bool)
        img[flat] = self.chan[vis][inb]          # already far-to-near
        seen[flat] = True
        return (img.reshape(height, width, 3),
                seen.reshape(height, width))


def render_small(means, colors, R, t, K, width, height, bg=0.0):
    """
    Paint the model from one pose at low resolution.

    Painter's algorithm rather than a real splat: sort far-to-near and let
    near points overwrite. Numpy fancy assignment keeps the *last* write for
    a duplicated index, so one vectorised store does the whole z-buffer. At
    the resolutions used for searching this is indistinguishable from proper
    z-buffering and about twenty times faster than looping cells.

    Returns (gray, mask) where mask marks cells that any point reached.
    """
    cam = means @ R.T + t
    z = cam[:, 2]
    vis = z > 0.15
    if vis.sum() < 50:
        return None, None

    zv = z[vis]
    u = (K[0, 0] * cam[vis, 0] / zv + K[0, 2]) * (width / (2.0 * K[0, 2]))
    v = (K[1, 1] * cam[vis, 1] / zv + K[1, 2]) * (height / (2.0 * K[1, 2]))
    ui = u.astype(np.int32)
    vi = v.astype(np.int32)
    inb = (ui >= 0) & (ui < width) & (vi >= 0) & (vi < height)
    if inb.sum() < 50:
        return None, None

    flat = vi[inb] * width + ui[inb]
    depth = zv[inb]
    c = np.clip(colors[vis][inb], 0.0, 1.0) * 255.0      # colors are BGR
    lum, c1, c2 = _opponent(c)
    chan = np.stack([lum / 255.0, c1, c2], axis=1).astype(np.float32)

    order = np.argsort(-depth)                   # far first, near overwrites
    img = np.full((width * height, 3), bg, np.float32)
    seen = np.zeros(width * height, bool)
    img[flat[order]] = chan[order]
    seen[flat] = True
    return img.reshape(height, width, 3), seen.reshape(height, width)


def _zncc(a, b, mask):
    """Zero-mean normalised cross-correlation over the masked cells."""
    if mask.sum() < 40:
        return -1.0
    x = a[mask].astype(np.float64)
    y = b[mask].astype(np.float64)
    x -= x.mean()
    y -= y.mean()
    nx = np.linalg.norm(x)
    ny = np.linalg.norm(y)
    if nx < 1e-9 or ny < 1e-9:
        return -1.0
    return float(x @ y / (nx * ny))


def _grad(img):
    gx = cv2.Sobel(img, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(img, cv2.CV_32F, 0, 1, ksize=3)
    return cv2.magnitude(gx, gy)


def _opponent(bgr, eps=1e-6):
    """
    Luminance plus two illumination-normalised chroma channels.

    Dividing the colour differences by total brightness is what makes these
    comparable between a render and a photograph: the camera's exposure and
    white balance scale all three channels together, and that scaling cancels.
    Absolute RGB would not survive the comparison.

        c1  red vs green
        c2  blue vs yellow

    These are the classic opponent axes, and they separate a blue poster from
    a beige wall even when the two have the same brightness -- which is
    exactly the case that defeated the intensity-only score.
    """
    b = bgr[..., 0].astype(np.float32)
    g = bgr[..., 1].astype(np.float32)
    r = bgr[..., 2].astype(np.float32)
    s = np.maximum(r + g + b, eps)
    lum = 0.114 * b + 0.587 * g + 0.299 * r
    return lum, (r - g) / s, (2.0 * b - r - g) / s


def photo_score(rendered, mask, target, target_grad, w_grad=0.6, blur=1.5,
                min_cover=0.25, w_col=0.30):
    """
    How much does this render look like what the camera sees?

    Intensity agreement alone is fooled by any pose that happens to face a
    similarly lit wall. Gradient agreement carries the geometry -- where the
    edges fall -- and is what actually separates the true pose from a
    plausible-looking wrong one, so it gets the larger weight.

    The render is blurred first, and that is not cosmetic. A splat drawn as
    points is speckled; a photograph is smooth. Correlating a speckled image
    against a smooth one throws away most of the signal, and the cost is
    measurable -- on twelve held-out poses against a deliberately degraded
    target the true pose came first 7 times unblurred and 10 times blurred.
    """
    if rendered is None:
        return -1.0
    if float(mask.mean()) < min_cover:           # mostly empty: nothing to say
        return -1.0
    if blur > 0:
        rendered = cv2.GaussianBlur(rendered, (0, 0), blur)

    colour = (rendered.ndim == 3 and np.asarray(target).ndim == 3
              and w_col > 0.0)
    r_lum = rendered[..., 0] if rendered.ndim == 3 else rendered
    t_lum = target[..., 0] if np.asarray(target).ndim == 3 else target

    s_int = _zncc(r_lum, t_lum, mask)
    s_grd = _zncc(_grad(r_lum), target_grad, mask)
    if not colour:
        return (1.0 - w_grad) * s_int + w_grad * s_grd

    # Chroma agreement, averaged over the two opponent axes. Intensity and
    # gradient describe how the light falls; these describe what colour the
    # surface is, which is close to independent of the other two and is the
    # signal that tells one wall of a room from another.
    s_col = 0.5 * (_zncc(rendered[..., 1], target[..., 1], mask) +
                   _zncc(rendered[..., 2], target[..., 2], mask))
    w_int = max(0.0, 1.0 - w_grad - w_col)
    return w_int * s_int + w_grad * s_grd + w_col * s_col


def prepare_target(frame, width, height):
    """
    Downsample the camera frame to render resolution, once.

    Returns (target, grad). `target` is (H, W, 3) = luminance and the two
    opponent chroma channels when the frame is colour, or (H, W) when it is
    already grey; `photo_score` accepts either.
    """
    if frame.ndim == 3:
        small = cv2.resize(frame, (width, height),
                           interpolation=cv2.INTER_AREA)
        lum, c1, c2 = _opponent(small)
        out = np.stack([lum / 255.0, c1, c2], axis=2).astype(np.float32)
        return out, _grad(out[..., 0])
    small = cv2.resize(frame.astype(np.float32) / 255.0, (width, height),
                       interpolation=cv2.INTER_AREA)
    return small, _grad(small)


def _basis(up):
    up = np.asarray(up, float)
    up = up / np.linalg.norm(up)
    seed = np.array([1.0, 0.0, 0.0])
    if abs(seed @ up) > 0.9:
        seed = np.array([0.0, 1.0, 0.0])
    e0 = seed - (seed @ up) * up
    e0 /= np.linalg.norm(e0)
    return e0, np.cross(up, e0), up


def pose_looking(pos, up, yaw_deg, pitch_deg):
    """Extrinsic for a camera at `pos`, level with `up`, given yaw and pitch."""
    e0, e1, u = _basis(up)
    ya = np.radians(yaw_deg)
    pa = np.radians(pitch_deg)
    fwd = np.cos(pa) * (np.cos(ya) * e0 + np.sin(ya) * e1) + np.sin(pa) * u
    fwd /= np.linalg.norm(fwd)
    right = np.cross(fwd, u)
    n = np.linalg.norm(right)
    if n < 1e-6:
        right = e0.copy()
        n = 1.0
    right /= n
    down = np.cross(fwd, right)
    R = np.stack([right, down, fwd])
    return R, -R @ np.asarray(pos, float)


class _Refiner:
    """
    Compass search on the photometric score, over five degrees of freedom.

    The coarse grid cannot represent the true pose -- it is 13 places and 24
    headings -- and nudging heading by +-7.5 degrees at a fixed place does
    not fix a position that is half a metre out. Measured that way, 7 of 8
    accepted initialisations were wrong, several with the right spot and a
    heading 27 degrees off.

    So refine properly. Compass search needs no derivatives (the score is not
    differentiable -- it is a painter's-algorithm render), needs no scipy,
    and simply tries a step each way along every axis, moving when that helps
    and halving the step when nothing does. Roll is not searched: gravity is
    known from the map, so the camera is level by construction.
    """

    def __init__(self, pos, yaw, pitch, up, K, means, colors,
                 e0, e1, step=0.3, yaw_step=8.0, pitch_step=5.0, splat=None):
        self.p = np.asarray(pos, float)
        self.yaw = float(yaw)
        self.pitch = float(pitch)
        self.up, self.K = up, K
        self.means, self.colors = means, colors
        self.e0, self.e1 = e0, e1
        self.step, self.yaw_step, self.pitch_step = step, yaw_step, pitch_step
        self.splat = splat
        self.score = None
        self.done = False
        self._view = None
        self._view_at = None

    def _eval(self, p, yaw, pitch, w, h, tgt, tgrad):
        key = tuple(np.round(p, 4))
        if self._view_at != key:
            self._view = PositionView(self.means, self.colors, p)
            self._view_at = key
        R, tt = pose_looking(p, self.up, yaw, pitch)
        if self.splat is not None:
            img, mask = self.splat.render(R, tt, self.K, w, h)
        else:
            img, mask = self._view.render(R, self.K, w, h)
        return photo_score(img, mask, tgt, tgrad)

    def iterate(self, w, h, tgt, tgrad):
        """One compass sweep. Returns the current best score."""
        if self.score is None:
            self.score = self._eval(self.p, self.yaw, self.pitch, w, h, tgt, tgrad)
        moved = False
        for d in (self.e0, self.e1, self.up):
            for sgn in (1, -1):
                cand = self.p + sgn * self.step * d
                sc = self._eval(cand, self.yaw, self.pitch, w, h, tgt, tgrad)
                if sc > self.score:
                    self.p, self.score, moved = cand, sc, True
                    break
        for sgn in (1, -1):
            sc = self._eval(self.p, self.yaw + sgn * self.yaw_step,
                            self.pitch, w, h, tgt, tgrad)
            if sc > self.score:
                self.yaw += sgn * self.yaw_step
                self.score, moved = sc, True
                break
        for sgn in (1, -1):
            sc = self._eval(self.p, self.yaw,
                            self.pitch + sgn * self.pitch_step, w, h, tgt, tgrad)
            if sc > self.score:
                self.pitch += sgn * self.pitch_step
                self.score, moved = sc, True
                break
        if not moved:
            self.step *= 0.5
            self.yaw_step *= 0.5
            self.pitch_step *= 0.5
            if self.step < 0.05 and self.yaw_step < 1.0:
                self.done = True
        return self.score


class PhotoInitializer:
    """
    Coarse-to-fine search over poses, scored by rendering.

    The pitch list leans downward on purpose. Measured on this map, views
    are usable (enough model in frame to correlate) 80% of the time at -30
    degrees and only 33% at +30, because the scan is missing most of the
    ceiling. Searching upward mostly wastes candidates on empty renders.

    Chunked on purpose. The window must keep painting while this runs, and a
    blocking multi-second search is what made the tracker show "Not
    Responding" earlier in the project. `step()` does a fixed slice of work
    and returns.
    """

    def __init__(self, means, colors, up, K, positions,
                 yaws=24, pitches=(-20.0, -10.0, 0.0, 10.0),
                 coarse=(64, 40), fine=(96, 60),
                 coarse_points=60000, fine_points=200000,
                 top_k=5, per_step=24, seed=0,
                 min_score=0.40, min_margin=0.15, splat=None):
        rng = np.random.default_rng(seed)
        n = len(means)
        ic = rng.choice(n, min(coarse_points, n), replace=False)
        i_f = rng.choice(n, min(fine_points, n), replace=False)
        self.cm, self.cc = means[ic], colors[ic]
        self.fm, self.fc = means[i_f], colors[i_f]
        self.up = np.asarray(up, float)
        self.K = K
        self.positions = np.asarray(positions, float)
        self.yaws = yaws
        self.pitches = tuple(pitches)
        self.coarse = coarse
        self.fine = fine
        self.top_k = top_k
        self.per_step = per_step
        self.min_score = min_score
        self.min_margin = min_margin
        self.splat = splat
        self.reset()

    def reset(self):
        self.queue = []
        self.phase = None
        self.results = []
        self.best = None

    def start(self, frame):
        """Build the coarse candidate list for this frame."""
        cw, ch = self.coarse
        self.tgt_c = prepare_target(frame, cw, ch)
        fw, fh = self.fine
        self.tgt_f = prepare_target(frame, fw, fh)
        # Grouped by position so the per-position sort is paid once.
        self.queue = [(tuple(p), [(y * 360.0 / self.yaws, pi)
                                  for y in range(self.yaws)
                                  for pi in self.pitches])
                      for p in self.positions]
        self.total = sum(len(v) for _, v in self.queue)
        self.done_n = 0
        self.phase = "coarse"
        self.results = []
        self.best = None
        self._view = None
        self._view_pos = None
        return self.total

    def _view_for(self, pos, fine):
        if self.splat is not None:
            return self.splat          # EWA needs no per-position precompute
        key = (pos, fine)
        if self._view_pos != key:
            m, c = (self.fm, self.fc) if fine else (self.cm, self.cc)
            self._view = PositionView(m, c, np.array(pos))
            self._view_pos = key
        return self._view

    def step(self):
        """
        Score the next slice. Returns (done, best_pose, info).

        best_pose is (R, t) or None.
        """
        if not self.queue:
            return True, self.best, self._info()

        if self.phase == "refine":
            w, h = self.fine
            tgt, tgrad = self.tgt_f
            live = [r for r in self.refiners if not r.done]
            for r in live[:max(1, self.per_step // 12)]:
                r.iterate(w, h, tgt, tgrad)
                self.done_n += 1
            if any(not r.done for r in self.refiners) and self.done_n < self.total:
                return False, self.best, self._info()
            self.results = [(r.score, tuple(r.p), r.yaw, r.pitch)
                            for r in self.refiners if r.score is not None]
            self.queue = []
            if not self.results:
                self.best, self.reason = None, "nothing to refine"
                return True, None, self._info()
            self.results.sort(key=lambda x: -x[0])
            return self._finish()

        fine = False
        w, h = self.coarse
        tgt, tgrad = self.tgt_c

        budget = self.per_step
        while budget > 0 and self.queue:
            pos, angles = self.queue[0]
            view = self._view_for(pos, fine)
            take = min(budget, len(angles))
            for yaw, pitch in angles[:take]:
                R, tt = pose_looking(pos, self.up, yaw, pitch)
                img, mask = (view.render(R, tt, self.K, w, h)
                             if self.splat is not None
                             else view.render(R, self.K, w, h))
                self.results.append((photo_score(img, mask, tgt, tgrad),
                                     pos, yaw, pitch))
            del angles[:take]
            budget -= take
            self.done_n += take
            if not angles:
                self.queue.pop(0)

        if self.queue:
            return False, self.best, self._info()

        self.results.sort(key=lambda r: -r[0])
        if self.phase == "coarse":
            e0, e1, u = _basis(self.up)
            self.refiners = [
                _Refiner(pos, yaw, pitch, self.up, self.K, self.cm, self.cc,
                         e0, e1, splat=self.splat)
                for _, pos, yaw, pitch in self.results[:self.top_k]]
            self.results = []
            self.phase = "refine"
            self.total = len(self.refiners) * 10
            self.done_n = 0
            self.queue = [1]                     # non-empty: work remains
            return False, self.best, self._info()

        return self._finish()

    def shortlist(self, n=10):
        """
        The best n poses, without judging them.

        Measured render-against-render on this scan, the top-scoring pose is
        the right one only about three times in four, and the gap to the
        runner-up is often a couple of hundredths -- the room is genuinely
        self-similar at search resolution, white walls and repeated fittings.
        Asking this search to make the final call therefore either refuses
        good starts or accepts wrong ones.

        It is much better at producing a SHORTLIST containing the right
        answer than at picking the winner, so callers should take several and
        let something with an independent failure mode adjudicate -- the peak
        localiser's photometric gate separated correct poses (+0.57..+0.75)
        from wrong ones (+0.22..+0.29) cleanly.
        """
        out = []
        for s, pos, yaw, pitch in self.results[:n]:
            R, t = pose_looking(pos, self.up, yaw, pitch)
            out.append((float(s), R, t))
        return out

    def _finish(self):
        s, pos, yaw, pitch = self.results[0]
        self.best_score = s
        self.reason = None

        # Refuse to answer when the answer is not clearly separated.
        #
        # Calibrated on thirteen held-out poses in a 2.65 x 2.93 m room,
        # with the model correctly scaled. Of the thirteen, exactly ONE was
        # solved correctly -- score +0.624, margin +0.279 -- and the twelve
        # wrong answers topped out at score +0.545 and margin +0.162.
        #
        # So the guard works: at these thresholds the one good answer is
        # accepted and all twelve bad ones refused. But do not read that as
        # the initialiser working. It refuses 12 times out of 13, because
        # single-frame global localisation in a small room with repetitive
        # walls and no ceiling is genuinely ambiguous -- most of the failures
        # are heading errors near 180 degrees, the opposite wall looking much
        # like this one. Fixing that needs evidence from several frames, not
        # a better threshold on one.
        #
        # A confident wrong initialisation is the most expensive failure this
        # project has: it locks the tracker onto the wrong corner and every
        # later frame inherits the error. Silence is recoverable, a wrong
        # lock is not. So require both an absolute score and a real gap over
        # the best DIFFERENT place -- a near-tie between two headings at the
        # same spot is fine, a near-tie between two corners of the room means
        # the room is ambiguous and we should say so.
        rival = next((r for r in self.results[1:]
                      if np.linalg.norm(np.array(r[1]) - np.array(pos)) > 0.5),
                     None)
        margin = s - rival[0] if rival else s
        if s < self.min_score:
            self.reason = f"best score {s:+.3f} below {self.min_score:+.3f}"
        elif margin < self.min_margin:
            self.reason = (f"ambiguous: {s:+.3f} vs {rival[0]:+.3f} "
                           f"elsewhere in the room")
        self.margin = margin
        self.best = None if self.reason else pose_looking(pos, self.up,
                                                          yaw, pitch)
        return True, self.best, self._info()

    def _info(self):
        return {"phase": self.phase,
                "done": getattr(self, "done_n", 0),
                "total": getattr(self, "total", 0),
                "score": max((r[0] for r in self.results), default=None)}


class HealthMonitor:
    """
    Is the pose we are reporting still the pose the camera is actually at?

    Nothing in the tracker asked this. Flow plus PnP is odometry: it measures
    how the camera MOVED, never where it IS, so an error once made is carried
    forever and quietly grows. test8 shows the result -- long runs of FLOW
    with the model check returning verify values of 0.0071, -0.0100, -0.0129,
    at or below chance, while the view slid steadily out of sync.

    The photometric score answers the question directly and cheaply: render
    the model from the pose we believe, and see whether it looks like the
    frame. It needs no correspondences and no matching, so it is an honest
    outside check rather than another measurement from the same broken chain.
    """

    def __init__(self, means, colors, K, size=(64, 40), n_points=200000, seed=0,
                 splat=None):
        rng = np.random.default_rng(seed)
        idx = rng.choice(len(means), min(n_points, len(means)), replace=False)
        self.m, self.c = means[idx], colors[idx]
        self.K = K
        self.size = size
        self.splat = splat            # SplatSource, or None for point render
        # More points than the search uses. The search can afford a sparse
        # render because it only has to RANK candidates, and thin coverage
        # hurts them all alike. A health check is an absolute judgement about
        # one pose, and at 60k a perfectly good pose facing a thinly-scanned
        # wall reported 0.04 coverage and got scored -1 -- indistinguishable
        # from being completely lost.

    def score(self, R, t, frame):
        w, h = self.size
        tgt, tgrad = prepare_target(frame, w, h)
        if getattr(self, "splat", None) is not None:
            img, mask = self.splat.render(R, t, self.K, w, h)
        else:
            img, mask = render_small(self.m, self.c, R, t, self.K, w, h)
        return photo_score(img, mask, tgt, tgrad)


def ball_positions(centre, up, radius=1.2, rings=(0.0, 0.7), per_ring=6):
    """Candidate standing spots around a pose, on the level plane through it."""
    e0, e1, _ = _basis(up)
    out = [np.asarray(centre, float)]
    for r in rings:
        if r <= 0:
            continue
        for k in range(per_ring):
            a = 2 * np.pi * k / per_ring
            out.append(np.asarray(centre, float)
                       + r * (np.cos(a) * e0 + np.sin(a) * e1))
    return np.asarray(out)


class SplatSource:
    """
    An EWA-rendered view of the model, as a drop-in for PositionView.

    PositionView draws each Gaussian as one pixel. At the 64x40 the search and
    the health check actually use, that fills 35% of the image; a real splat
    fills 99%. (The 3% figure quoted elsewhere was measured at 320x240 -- the
    point renderer degrades with resolution, and at the sizes these components
    run at it was bad rather than catastrophic.)

    The trade is cost. EWA is dominated by projecting every Gaussian, so it is
    resolution-independent and roughly linear in count:

        count     coverage    ms at 64x40
         25,000     0.478          22
         50,000     0.721          45
        100,000     0.899          92
        200,000     0.988         183

    against 0.348 and 11.6 ms for the point renderer at 200k. So even the
    cheapest EWA setting buys more coverage than the point renderer at eight
    times the count, and the caller picks where on that curve to sit: a search
    over hundreds of candidates wants 25-50k, a once-every-third-frame health
    check can afford 100k.
    """

    def __init__(self, means, cov3, colors, opacity, n_points=50000, seed=0):
        n = len(means)
        if n_points and n_points < n:
            idx = np.random.default_rng(seed).choice(n, n_points, replace=False)
            self.means = means[idx]
            self.cov3 = cov3[idx]
            self.colors = colors[idx]
            self.opacity = opacity[idx]
        else:
            self.means, self.cov3 = means, cov3
            self.colors, self.opacity = colors, opacity

    def render(self, R, t, K, width, height):
        """
        Render at (width, height) using the CAMERA's K, rescaled to fit.

        PositionView.render quietly rescales the intrinsics to the render
        size inside itself; splat_render.render takes K at face value. Passing
        a full-resolution K straight through therefore renders a wildly
        zoomed-in crop into a 64x40 buffer -- which looks like a coverage
        problem and scores like a bad pose, so the mistake reads as a result.
        """
        import splat_render as SR
        sx = width / (2.0 * K[0, 2])
        sy = height / (2.0 * K[1, 2])
        Ks = np.array([[K[0, 0] * sx, 0.0, K[0, 2] * sx],
                       [0.0, K[1, 1] * sy, K[1, 2] * sy],
                       [0.0, 0.0, 1.0]])
        # Render in colour and hand back the same three channels the point
        # renderers now produce, so photo_score sees chroma from every source.
        img, mask, _ = SR.render(self.means, self.cov3, self.colors,
                                 self.opacity, R, t, Ks, width, height,
                                 gray=False)
        if img is None:
            return None, None
        lum, c1, c2 = _opponent(np.clip(img, 0.0, 1.0) * 255.0)
        return (np.stack([lum / 255.0, c1, c2], axis=2).astype(np.float32),
                mask)


def splat_source_for(model, gmap, n_points=50000, seed=0, verbose=False):
    """Build a SplatSource from a model path and its GaussianMap (for scale)."""
    from gaussian_features import load_gaussians, covariances
    g = load_gaussians(model, verbose=verbose)
    s = gmap.scale
    gg = {"means": g["means"] * s, "scales": g["scales"] * s,
          "quats": g["quats"], "opacity": g["opacity"], "colors": g["colors"]}
    return SplatSource(gg["means"], covariances(gg, None), gg["colors"],
                       gg["opacity"], n_points=n_points, seed=seed)
