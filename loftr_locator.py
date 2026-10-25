#!/usr/bin/env python3
"""
loftr_locator.py — close the render-to-photo gap with a dense learned matcher.

    pip install torch kornia
    python3 loftr_locator.py --test-gt      # does LoFTR match where patches fail?
    python3 loftr_locator.py --demo --camera 0

Why
---
Every sparse descriptor tried here fails to match a photograph of the room
against a render of the model, even at the SAME pose:

    7x7 colour patch                1.2% of matches correct
    log-polar constellation         0.6%
    constellation + Gaussian shape  0.6%
    geometry only                   0.6%

That is not a local mistake. iGaussian (arXiv 2511.14149, Table II) reports
the same thing on Mip-NeRF 360: matching a real image to a Gaussian render,
SIFT and SuperPoint both FAIL on more than half the pairs, and their error
figures are quoted only over the successes. Their pipeline uses LoFTR
instead -- a dense, detector-free, learned matcher built for exactly the
low-texture, cross-domain case that defeats sparse features.

So the correspondence step gets a matcher suited to the problem, and
everything else stays as it was.

The loop, and why it is not circular
------------------------------------
    render the model at the CURRENT pose estimate
    match photograph <-> render, densely            (LoFTR)
    3D for each match, from the RENDER's z-buffer   (model geometry)
    solve PnP by minimising ||Ax+By+Cz|| over SO(3) (Danny's reduction)

The 3D comes from the model and is correct whatever the current estimate
happens to be; the correspondence comes from comparing two actual images.
So a wrong pose produces matches that disagree with it, and PnP moves the
answer. That is the difference from `demo.py`, which read 3D out of the
z-buffer at pixels chosen BY the current pose and could therefore only ever
confirm it.

This is the structure iComMa and iGaussian both use for their refinement
stage. Coarse initialisation still comes from render-and-compare, which on a
real photograph of this room ranked the true pose 1st of 516.

Honest note on the assignment
-----------------------------
Danny asked for the peaks of a 2D Gaussian fit to be compared with the
model's 3D Gaussians. That comparison is implemented three ways in
`danny_method.py` and measured; none survives a scan of this quality,
because an image peak is a blend of ~36 Gaussians with the largest
contributing 15.7%. LoFTR replaces THAT step and only that step. Steps 1, 2
and 4 -- the 2D Gaussian fit, the peaks, and the ||Ax+By+Cz|| reduction --
are unchanged, and the reduction still produces every pose.
"""

from __future__ import annotations

import argparse
import os
import sys
import time

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

_MATCHER = None
_TORCH_LOCK = __import__("threading").Lock()
_PROC = None                       # torch lives in its own process
STAGE = lambda _m: None            # set by the caller to log progress


def get_matcher(device=None):
    """LoFTR, pretrained, from kornia. Loaded once."""
    global _MATCHER
    if _MATCHER is not None:
        return _MATCHER
    try:
        import torch
        import kornia.feature as KF
    except ImportError as exc:
        raise SystemExit(
            "LoFTR needs torch and kornia:\n"
            "    pip install torch kornia\n"
            f"({exc})")
    dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
    # One thread. Torch on Windows ships its own OpenMP runtime, and when a
    # second one is already loaded by numpy/OpenCV the two fight over thread
    # pools. Calling torch for the first time from a background thread then
    # dies with an access violation across every thread at once -- which is
    # exactly how demo8 and demo9 ended, both on the first FIX, both with no
    # Python traceback because the process was killed rather than raising.
    torch.set_num_threads(1)
    m = KF.LoFTR(pretrained="indoor_new").to(dev).eval()
    _MATCHER = (m, dev)
    print(f"[loftr] loaded, running on {dev}")
    return _MATCHER


def _match_server(q_in, q_out):
    """Child process: nothing but torch, its own OpenMP, its own address space."""
    import numpy as _np                                    # noqa: F401
    while True:
        job = q_in.get()
        if job is None:
            return
        try:
            a, b, conf, sa, sb = job
            q_out.put(("ok", match_images(a, b, conf=conf,
                                          side_a=sa, side_b=sb)))
        except Exception as exc:
            q_out.put(("err", f"{type(exc).__name__}: {exc}"))


class _Remote:
    """
    LoFTR in a separate process, because on Windows it cannot share one.

    demo8, demo9 and demo10 all died at the same instruction -- the first
    torch call inside the worker thread -- with "Windows fatal exception:
    access violation" raised simultaneously on eight threads and no Python
    traceback, meaning the process was killed rather than raising. Torch
    ships its own OpenMP runtime and numpy/OpenCV have already loaded
    another; calling into torch off the main thread makes the two collide.
    Building the model on the main thread first (tried in demo10) does not
    help, because it is the CALL that crashes, not the construction.

    A thread cannot be given its own copy of a DLL. A process can. So torch
    gets one, talks over a queue, and if it dies it dies alone -- the demo
    reports a failed FIX and carries on instead of vanishing.
    """

    def __init__(self, timeout=60.0):
        import multiprocessing as mp
        ctx = mp.get_context("spawn")           # Windows has no fork
        self.q_in, self.q_out = ctx.Queue(), ctx.Queue()
        self.p = ctx.Process(target=_match_server,
                             args=(self.q_in, self.q_out), daemon=True)
        self.p.start()
        self.timeout = timeout

    def match(self, a, b, conf=0.2, side_a=416, side_b=320):
        """
        Send one pair over and wait -- but never wait on a corpse.

        A plain q_out.get(timeout=...) blocks for the full timeout even when
        the child is already gone, which turns a fast, clear failure into a
        long unexplained stall. So the wait is polled and gives up the moment
        the process stops being alive.
        """
        import queue as _q
        import time as _t
        if not self.p.is_alive():
            raise RuntimeError("matcher process is not running")
        self.q_in.put((a, b, conf, side_a, side_b))
        deadline = _t.time() + self.timeout
        while _t.time() < deadline:
            try:
                kind, payload = self.q_out.get(timeout=0.25)
            except _q.Empty:
                if not self.p.is_alive():
                    raise RuntimeError(
                        f"matcher process died (exit {self.p.exitcode}) - "
                        f"this is the crash, contained")
                continue
            if kind == "err":
                raise RuntimeError(payload)
            return payload
        raise RuntimeError(f"matcher timed out after {self.timeout:.0f}s")


def get_remote():
    global _PROC
    if _PROC is None or not _PROC.p.is_alive():
        _PROC = _Remote()
    return _PROC


def warm_up():
    """
    Build the matcher and run one tiny pair through it, on whatever thread
    calls this. Call it from the MAIN thread at start-up: it forces model
    construction and every lazily-initialised kernel to happen there, so the
    worker thread only ever re-enters code that is already warm.
    """
    import numpy as _np
    get_matcher()
    dummy = _np.zeros((64, 64, 3), _np.uint8)
    try:
        match_images(dummy, dummy, conf=0.99, side_a=64, side_b=64)
    except Exception:
        pass
    return True


def match_images(img_a, img_b, conf=0.2, side_a=416, side_b=320):
    """
    Dense correspondences between two images. Returns (pts_a, pts_b, conf).

    Both are converted to greyscale and scaled to a common size -- UPWARDS if
    need be, which matters more than it sounds. LoFTR matches on a coarse
    grid at one eighth resolution, so a 320x182 render offers it 40x22 = 880
    cells and it returned only 14 matches. Those 14 were excellent (57%
    within 6 px, 100% within 15 px, against 1.2% for a colour patch), so the
    limit was how many cells it had, not whether it could match. Upsampling
    to 832 px gives roughly seven times the grid.

    The confidence floor is 0.2 rather than LoFTR's usual 0.5 for the same
    reason: this is a cross-domain pair, render against photograph, so
    absolute confidence runs lower than on the photo pairs it was trained on
    while the ranking stays informative. RANSAC removes what gets through.
    """
    import torch
    m, dev = get_matcher()

    def prep(x, side):
        g = cv2.cvtColor(x, cv2.COLOR_BGR2GRAY) if x.ndim == 3 else x
        h, w = g.shape[:2]
        s = side / float(max(h, w))
        g = cv2.resize(g, (max(8, int(round(w * s / 8) * 8)),
                           max(8, int(round(h * s / 8) * 8))))
        t = torch.from_numpy(g).float()[None, None].to(dev) / 255.0
        return t, (x.shape[1] / g.shape[1], x.shape[0] / g.shape[0])

    # The two sides get their own size on purpose. Upsampling a 320 px render
    # to 832 does not create detail, it only blurs, and matches collapsed from
    # 108 to zero when both sides were forced up. The photograph, on the other
    # hand, arrives at 1280x720 and should not be thrown away -- the earlier
    # version downsampled it to the render's size first, which discarded the
    # one image that actually had detail in it.
    ta, sa = prep(img_a, side_a)
    tb, sb = prep(img_b, side_b)
    # Serialise every call into torch. There is one worker today, but a
    # second caller would reintroduce the crash above.
    with _TORCH_LOCK, torch.no_grad():
        out = m({"image0": ta, "image1": tb})
    ka = out["keypoints0"].cpu().numpy()
    kb = out["keypoints1"].cpu().numpy()
    cf = out["confidence"].cpu().numpy()
    keep = cf >= conf
    ka, kb, cf = ka[keep], kb[keep], cf[keep]
    ka = ka * np.array(sa)
    kb = kb * np.array(sb)
    return ka, kb, cf


def fill_depth(z, mask, rounds=6):
    """
    Grow the z-buffer into its holes, nearest value first.

    A match is useless without depth under it, and this render is ~16% holes,
    so 108 LoFTR matches yielded only 23 usable ones. The colour image was
    already inpainted for matching; the depth was not, and it is the depth
    that decides whether a match survives.
    """
    zf = np.array(z, np.float32)
    m = np.array(mask, bool)
    k = np.ones((3, 3), np.uint8)
    for _ in range(rounds):
        if m.all():
            break
        zd = cv2.dilate(zf, k)
        md = cv2.dilate(m.astype(np.uint8), k).astype(bool)
        grow = md & (~m)
        zf[grow] = zd[grow]
        m = md
    return zf, m


def refine(scene, photo, K, R, t, W, H, min_inliers=8, conf=0.2):
    """
    One correction step: render, match, lift, solve.

    Returns (ok, R_new, t_new, info).
    """
    from gaussian_locator import fill_holes, match_sharpness
    from peak_repeatability import lift_peaks
    from pnp_reduction import solve_pnp_ransac, bearings_from_pixels

    STAGE("refine: rendering")
    col, mask, z = scene.render(R, t, K, W, H)
    if col is None:
        return False, R, t, {"why": "render failed"}
    ren = match_sharpness(fill_holes(col, mask))
    zf, mf = fill_depth(z, mask)

    # Match the photograph at ITS resolution, not the render's.
    STAGE("refine: matching")
    if _PROC is not None and _PROC.p.is_alive():
        pa, pb, cf = _PROC.match(photo, ren, conf=conf)
    else:
        pa, pb, cf = match_images(photo, ren, conf=conf)
    STAGE(f"refine: {len(pa)} matches, solving")
    # bring the photo's points into the canonical camera the render used
    pa = pa * np.array([W / float(photo.shape[1]), H / float(photo.shape[0])])
    if len(pa) < min_inliers:
        return False, R, t, {"why": f"only {len(pa)} LoFTR matches",
                             "matches": int(len(pa))}
    # 3D under the RENDER's matched pixels, from the model's own z-buffer
    p3, ok = lift_peaks(pb, zf, mf, K, R, t)
    if ok.sum() < min_inliers:
        return False, R, t, {"why": "no depth under the matches",
                             "matches": int(len(pa))}
    uv = pa[ok]
    good, R2, t2, inl = solve_pnp_ransac(
        p3, bearings_from_pixels(uv, K), iters=800, thresh_deg=2.0,
        min_inliers=min_inliers, seed=0)
    info = {"matches": int(len(pa)), "with_depth": int(ok.sum()),
            "inliers": int(len(inl)) if good else 0}
    if not good:
        info["why"] = "PnP found no consensus"
        return False, R, t, info
    return True, R2, t2, info


def test_gt(model="gs_Idan_room_4.ply", gt="gt_capture.npz",
            room_width=2.927, room_height=2.65, voxel=0.04):
    """
    The decisive test: does LoFTR match a photograph to a render of this
    model, where every sparse descriptor scored ~1%?

    Also checks that a deliberately WRONG pose gets corrected, which is what
    `demo.py` could never do.
    """
    from gaussian_locator import Scene, fill_holes, match_sharpness

    scene = Scene(model, room_width, room_height, voxel, verbose=False,
                  renderer=renderer)
    print(f"  {len(scene.means):,} gaussians, {renderer} renderer")
    d = np.load(gt, allow_pickle=False)
    img, R0, t0, K = d["image"], d["R"], d["t"], d["K"]
    W, H = int(d["width"]), int(d["height"])
    d.close()
    photo = cv2.resize(img, (W, H))

    col, mask, z = scene.render(R0, t0, K, W, H)
    ren = match_sharpness(fill_holes(col, mask))
    a = time.perf_counter()
    pa, pb, cf = match_images(img, ren)
    ms = (time.perf_counter() - a) * 1000
    print(f"\n  LoFTR: {len(pa)} matches in {ms:.0f} ms")
    if len(pa) >= 8:
        pa = pa * np.array([W / float(img.shape[1]), H / float(img.shape[0])])
        disp = pb - pa
        med = np.median(disp, axis=0)
        res = np.linalg.norm(disp - med, axis=1)
        print(f"  consistent within 6 px : {(res < 6).mean()*100:5.1f}%")
        print(f"  consistent within 15 px: {(res < 15).mean()*100:5.1f}%")
        print("  (sparse descriptors managed 1.2% and 4.9% here)")

    print("\n  correcting a deliberately wrong pose:")
    C0 = -R0.T @ t0
    rng = np.random.default_rng(0)
    for off in (0.0, 0.15, 0.30, 0.50):
        v = rng.normal(size=3)
        v /= np.linalg.norm(v)
        Cw = C0 + v * off
        Rw = R0
        tw = -Rw @ Cw
        ok, R2, t2, info = refine(scene, img, K, Rw, tw, W, H)
        if not ok:
            print(f"    start {off*100:3.0f} cm off -> {info.get('why')}")
            continue
        e0 = float(np.linalg.norm(Cw - C0))
        e1 = float(np.linalg.norm((-R2.T @ t2) - C0))
        print(f"    start {off*100:3.0f} cm off -> {e1*100:5.1f} cm after "
              f"({info['inliers']}/{info['matches']} inliers)"
              f"{'   CORRECTED' if e1 < e0 * 0.6 else ''}")
    return 0


def sweep(model="gs_Idan_room_4.ply", gt="gt_capture.npz",
          room_width=2.927, room_height=2.65, voxel=0.04):
    """How many matches, and how good, as a function of the two knobs."""
    from gaussian_locator import Scene, fill_holes, match_sharpness
    scene = Scene(model, room_width, room_height, voxel, verbose=False,
                  renderer=renderer)
    print(f"  {len(scene.means):,} gaussians, {renderer} renderer")
    d = np.load(gt, allow_pickle=False)
    img, R0, t0, K = d["image"], d["R"], d["t"], d["K"]
    W, H = int(d["width"]), int(d["height"])
    d.close()
    photo = cv2.resize(img, (W, H))
    col, mask, z = scene.render(R0, t0, K, W, H)
    ren = match_sharpness(fill_holes(col, mask))
    from peak_repeatability import lift_peaks
    zf, mf = fill_depth(z, mask)
    full = img
    print("  photo | render | conf | matches | <6px | with depth | ms")
    for sa_ in (416, 640, 960):
        for sb_ in (320, 416, 640):
            cf_ = 0.2
            a = time.perf_counter()
            pa, pb, _c = match_images(full, ren, conf=cf_,
                                      side_a=sa_, side_b=sb_)
            pa = pa * np.array([W / float(full.shape[1]),
                                H / float(full.shape[0])])
            el = (time.perf_counter() - a) * 1000
            if len(pa) < 4:
                print(f"  {sa_:5d} | {sb_:6d} | {cf_:.1f}  | {len(pa):7d} | -")
                continue
            disp = pb - pa
            res = np.linalg.norm(disp - np.median(disp, axis=0), axis=1)
            _p3, ok = lift_peaks(pb, zf, mf, K, R0, t0)
            print(f"  {sa_:5d} | {sb_:6d} | {cf_:.1f}  | {len(pa):7d} | "
                  f"{(res<6).mean()*100:4.0f}% | {int(ok.sum()):10d} | {el:.0f}")
    return 0


def refine_iter(scene, photo, K, R, t, W, H, rounds=4, min_inliers=8,
                conf=0.2, score_fn=None, verbose=False):
    """
    Apply the correction repeatedly, keeping the best pose by photometry.

    One step improves the pose but is noisy: from five different starts the
    single-step answers landed 16 cm apart on average, while scoring better
    photometrically than the pose they started from (+0.2868 against
    +0.2328). That is a refinement operator, not a solver -- each application
    moves toward the truth without landing on it, which is why iComMa and
    iNeRF iterate and why iGaussian's contribution is described as avoiding
    the iteration rather than as not needing it.

    The photometric score decides which iterate to keep, so a step that makes
    things worse is discarded rather than propagated.
    """
    best = (score_fn(R, t) if score_fn else None, R, t)
    cur_R, cur_t = R, t
    for i in range(rounds):
        ok, R2, t2, info = refine(scene, photo, K, cur_R, cur_t, W, H,
                                  min_inliers=min_inliers, conf=conf)
        if not ok:
            break
        cur_R, cur_t = R2, t2
        if score_fn is not None:
            s = score_fn(R2, t2)
            if verbose:
                print(f"      round {i+1}: score {s:+.4f} "
                      f"({info['inliers']}/{info['matches']} inliers)")
            if best[0] is None or s > best[0]:
                best = (s, R2, t2)
        else:
            best = (None, R2, t2)
    return best[1], best[2], best[0]


def verify_converge(model="gs_Idan_room_4.ply", gt="gt_capture.npz",
                    room_width=2.927, room_height=2.65, voxel=0.04,
                    renderer="sampled", rounds=4):
    """
    Does it converge to ONE pose, and is that pose better than the assumed one?

    The reference pose in gt_capture.npz is the viewpoint you lined up against
    by eye, so it is itself only good to 10-20 cm. Distance from it is
    therefore not a measure of error. Two things are:

      1. AGREEMENT -- run the correction from several different starts. If
         they land in the same place, the fixed point is real and it is not
         following the start.
      2. PHOTOMETRY -- render at the converged pose and at the assumed pose
         and compare each against the photograph. The higher score is the
         better pose, and this does not care which one we called "truth".
    """
    from gaussian_locator import Scene, fill_holes, match_sharpness
    from render_compare import photo_score, prepare_target, _opponent

    scene = Scene(model, room_width, room_height, voxel, verbose=False,
                  renderer=renderer)
    print(f"  {len(scene.means):,} gaussians, {renderer} renderer")
    d = np.load(gt, allow_pickle=False)
    img, R0, t0, K = d["image"], d["R"], d["t"], d["K"]
    W, H = int(d["width"]), int(d["height"])
    d.close()
    C0 = -R0.T @ t0
    photo = cv2.resize(img, (W, H))
    tgt, tg = prepare_target(photo, W, H)

    def score(R, t):
        im, mask, _z = scene.render(R, t, K, W, H)
        if im is None or mask.mean() < 0.35:
            return -1.0
        f = match_sharpness(fill_holes(im, mask))
        lum, c1, c2 = _opponent(f.astype(np.float32))
        r = np.stack([lum / 255.0, c1, c2], 2).astype(np.float32)
        return float(photo_score(r, mask, tgt, tg))

    rng = np.random.default_rng(1)
    sols = []
    print("  start offset | iterated result | score")
    for off in (0.0, 0.10, 0.20, 0.30, 0.30):
        v = rng.normal(size=3)
        v /= np.linalg.norm(v)
        Cw = C0 + v * off
        Rw = R0
        tw = -Rw @ Cw
        R2, t2, sc = refine_iter(scene, img, K, Rw, tw, W, H, rounds=rounds,
                                 score_fn=score, verbose=True)
        C2 = -R2.T @ t2
        sols.append((C2, R2, t2))
        print(f"  {off*100:9.0f} cm | {np.linalg.norm(C2-C0)*100:12.1f} cm | "
              f"{sc:+.4f}")
    if len(sols) >= 2:
        P = np.array([s[0] for s in sols])
        centre = P.mean(0)
        spread = np.linalg.norm(P - centre, axis=1)
        print(f"\n  AGREEMENT: {len(sols)} runs, spread about their own mean "
              f"{spread.mean()*100:.1f} cm (max {spread.max()*100:.1f})")
        print(f"  they agree with each other far better than with the assumed"
              f" pose ({np.linalg.norm(centre-C0)*100:.0f} cm away)"
              if spread.mean() < 0.5 * np.linalg.norm(centre - C0) else "")
        s_assumed = score(R0, t0)
        s_conv = score(sols[0][1], sols[0][2])
        print(f"\n  PHOTOMETRY  assumed pose {s_assumed:+.4f}")
        print(f"              converged pose {s_conv:+.4f}"
              f"   {'BETTER - the correction is real' if s_conv > s_assumed else 'worse'}")
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="gs_Idan_room_4.ply")
    ap.add_argument("--gt", default="gt_capture.npz")
    ap.add_argument("--room-width", type=float, default=2.927)
    ap.add_argument("--room-height", type=float, default=2.65)
    ap.add_argument("--voxel", type=float, default=0.04)
    ap.add_argument("--test-gt", action="store_true")
    ap.add_argument("--sweep", action="store_true")
    ap.add_argument("--verify", action="store_true")
    ap.add_argument("--renderer", choices=("sampled", "ewa"), default="sampled")
    ap.add_argument("--rounds", type=int, default=4)
    a = ap.parse_args()
    if a.verify:
        return verify_converge(a.model, a.gt, a.room_width, a.room_height,
                               a.voxel, a.renderer, a.rounds)
    if a.sweep:
        return sweep(a.model, a.gt, a.room_width, a.room_height, a.voxel)
    if a.test_gt:
        return test_gt(a.model, a.gt, a.room_width, a.room_height, a.voxel)
    ap.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
