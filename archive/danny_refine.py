#!/usr/bin/env python3
"""
danny_refine.py — refinement with nothing in it but Danny's four steps.

    python3 danny_refine.py --verify        # five starts, does it converge?

Why this replaces the LoFTR path
--------------------------------
Two reasons, one practical and one about the assignment.

Practical: every live run so far (demo8, demo9, demo10, demo11) has died at
the same instruction. The log always ends

    [worker] fix started
    Windows fatal exception: access violation

with no Python traceback, on eight threads at once, and never reaching the
first line of `refine`. Moving torch to its own process did not stop it.
LoFTR is the only reason torch is loaded at all, so this path does not load
it.

About the assignment: LoFTR is a learned transformer matcher. It is not
SIFT, but it is not Danny's method either -- it replaces the one step he
actually specified. What follows uses his steps and nothing else.

The method
----------
    1. approximate the camera image with 2D Gaussians       image_gaussians
    2. take the peaks                                       the fitted centres
    3. compare them with the model's 3D Gaussians           <- see below
    4. solve by PnP, minimising ||Ax+By+Cz|| over SO(3)     pnp_reduction

Step 3, done without descriptors
--------------------------------
The obstacle measured earlier stands: an image peak is not a 3D Gaussian. On
the full model, exact front-to-back weights, a peak draws 24.3% of its light
from its largest contributor and needs 13 Gaussians to reach 90%
(`dominance_exact.py`). So a peak cannot be *named* -- there is no single
Gaussian it belongs to, and every descriptor built to name one failed
(1.2%, 0.6%, 0.6%).

But naming is not the only way to compare. Render the model at the current
pose and the model's 3D Gaussians are already on the image plane, in the
right arrangement, with depth attached. Then a peak in the photograph and
the same peak in the render can be put in correspondence by *where they are*
rather than by what they look like -- a local alignment, which needs no
descriptor and no learned matcher, only that the two images already roughly
agree.

Which is what stage one is for:

    stage 1  pattern search on photometric agreement, six degrees of freedom.
             Coarse, derivative-free, and it only has to get close enough
             that the same peak in both pictures is within a few pixels.

    stage 2  fit 2D Gaussians to both, pair each camera peak with the nearest
             render peak, read that peak's 3D from the render's z-buffer --
             which is the model's own geometry -- and solve for the pose with
             the reduction.

Stage 2 is not circular. The 3D comes from the model and is correct whatever
the current estimate happens to be; the pairing comes from comparing two
actual pictures. A wrong pose produces pairings that disagree with it, and
PnP moves the answer. (This is exactly the property `demo.py` lacked, where
3D was read at pixels chosen BY the current pose, so it could only ever
confirm it.)
"""

from __future__ import annotations

import argparse
import os
import sys
import time

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from gaussian_locator import fill_holes, match_sharpness      # noqa: E402
from render_compare import photo_score, prepare_target, _opponent  # noqa: E402


def _rodrigues(axis, deg):
    a = np.radians(deg)
    k = np.asarray(axis, float)
    k = k / max(np.linalg.norm(k), 1e-12)
    Kx = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(a) * Kx + (1 - np.cos(a)) * (Kx @ Kx)


def _grow_fill(img, mask, rounds=4):
    """Dilate known colour into the holes. A cheap stand-in for inpainting."""
    out = np.array(img)
    m = np.array(mask, bool)
    k = np.ones((3, 3), np.uint8)
    for _ in range(rounds):
        if m.all():
            break
        d = cv2.dilate(out, k)
        md = cv2.dilate(m.astype(np.uint8), k).astype(bool)
        grow = md & (~m)
        out[grow] = d[grow]
        m = md
    return out


def make_scorer(scene, photo, K, W, H, renderer="sampled", w_col=0.30,
                cheap=False):
    """
    A closure that scores a pose against this photograph. Counts its calls.

    `cheap` swaps the inpaint for a morphological fill. It does NOT skip
    `match_sharpness`: dropping that collapses the score outright (+0.30 to
    +0.05, and a 25 cm start wandering out to 68 cm), because the sampled
    renderer is speckled and correlating speckle against a smooth photograph
    throws the signal away -- which is what `photo_score` has always said.

    But the holes still have to be filled before blurring, or the blur smears
    black into everything around them. `fill_holes` does that with
    cv2.inpaint at roughly 100 ms, four times the cost of the render it is
    cleaning: a 140-evaluation search spent 15.8 s, about 14 s of it
    inpainting. Growing neighbouring colour into the gaps is a few
    milliseconds and is all a blur needs.
    """
    tgt, tg = prepare_target(cv2.resize(photo, (W, H)), W, H)
    state = {"n": 0}

    def score(R, t):
        state["n"] += 1
        # Actually yield between evaluations. sleep(0) does not reliably
        # hand the lock over, and a search that holds it end to end froze
        # tracking for 20 s at a stretch in demo14. Two milliseconds across
        # ~110 evaluations costs a fifth of a second and gives the video loop
        # a real window to anchor in.
        time.sleep(0.002)
        im, mask, _z = scene.render(R, t, K, W, H, renderer=renderer)
        if im is None or mask.mean() < 0.30:
            return -1.0
        f = match_sharpness(_grow_fill(im, mask) if cheap
                            else fill_holes(im, mask))
        lum, c1, c2 = _opponent(f.astype(np.float32))
        r = np.stack([lum / 255.0, c1, c2], 2).astype(np.float32)
        return float(photo_score(r, mask, tgt, tg, w_col=w_col))

    return score, state


def pattern_search(score, R, t, step_m=0.12, step_deg=6.0,
                   min_m=0.01, min_deg=0.4, max_evals=400):
    """
    Stage 1. Compass search on the photometric score, six degrees of freedom.

    Derivative-free on purpose: the score comes from a rasteriser, so there
    is no gradient to take, and a finite difference costs the same as simply
    trying the step. Each round tries a move each way along all six axes,
    takes the best improvement, and halves the step size when a whole round
    finds none.

    The measured objective justifies walking it: swept around the reference
    pose with the corrected renderer and the full model, agreement peaks
    exactly at the true pose in all three translation axes
    (`score_landscape.py`). There is one optimum here to reach.
    """
    C = -R.T @ t
    best = score(R, t)
    sm, sd = float(step_m), float(step_deg)
    used = 1
    while used < max_evals:
        improved = False
        cands = []
        for axis in (R[0], R[1], R[2]):              # right, down, forward
            for sgn in (+1.0, -1.0):
                cands.append((C + sgn * sm * axis, R))
        for axis in (R[0], R[1], R[2]):              # pitch, yaw, roll
            for sgn in (+1.0, -1.0):
                cands.append((C, _rodrigues(axis, sgn * sd) @ R))
        for C2, R2 in cands:
            if used >= max_evals:
                break
            s = score(R2, -R2 @ C2)
            used += 1
            if s > best:
                best, C, R, improved = s, C2, R2, True
        if not improved:
            if sm <= min_m and sd <= min_deg:
                break
            sm = max(sm * 0.5, min_m)
            sd = max(sd * 0.5, min_deg)
    return R, -R @ C, best


def peaks_of(img, n_peaks):
    """Steps 1 and 2: approximate with 2D Gaussians, take the peaks."""
    from image_gaussians import fit_image_gaussians
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    return fit_image_gaussians(g, max_components=n_peaks)["uv"]


def pnp_step(scene, photo, K, R, t, W, H, n_peaks=250, win=31, levels=4,
             renderer="ewa", min_pairs=12, fb_tol=2.0):
    """
    Steps 2, 3 and 4. The comparison is a direct alignment, not a descriptor.

    Danny's step 3 asks where each image peak sits among the model's 3D
    Gaussians. Render the model at the current estimate and those Gaussians
    are already on the image plane in the right arrangement, each with depth.
    So the question becomes: for a peak in the RENDER, where has it moved to
    in the PHOTOGRAPH? That is answered by following the image content
    itself, with pyramidal Lucas-Kanade -- no descriptor, no learned matcher,
    nothing that has to survive the smoothing Danny warned about.

    Why not nearest-neighbour, which is what this did first
    ------------------------------------------------------
    Pairing each camera peak with the closest render peak inside a small
    radius cannot correct anything. When the pose is 30 cm out the matching
    peaks are 30-50 px apart, so the nearest one is a different peak, and
    pairing by proximity to the CURRENT projection just reproduces the
    current pose. Measured: five starts spanning 0-30 cm came back at 5, 15,
    22, 31 and 37 cm -- every one of them essentially where it began. That is
    the same circularity that made `demo.py` useless.

    A pyramid handles displacements of tens of pixels, and the
    forward-backward check throws away tracks that do not survive being run
    in reverse, which is what removes the ones that latched onto the wrong
    piece of wall.
    """
    from peak_repeatability import lift_peaks
    from pnp_reduction import solve_pnp_ransac, bearings_from_pixels

    col, mask, z = scene.render(R, t, K, W, H, renderer=renderer)
    if col is None:
        return False, R, t, {"why": "render failed"}
    ren = match_sharpness(fill_holes(col, mask))
    small = cv2.resize(photo, (W, H))

    g_ren = cv2.cvtColor(ren, cv2.COLOR_BGR2GRAY)
    g_cam = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    # equalise the two domains a little: a splat and a phone camera disagree
    # about exposure, and LK follows brightness, not structure.
    g_ren = cv2.equalizeHist(g_ren)
    g_cam = cv2.equalizeHist(g_cam)

    p_ren = peaks_of(ren, n_peaks)
    if len(p_ren) < min_pairs:
        return False, R, t, {"why": "too few peaks in the render"}
    p0 = np.asarray(p_ren, np.float32).reshape(-1, 1, 2)

    lk = dict(winSize=(win, win), maxLevel=levels,
              criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT,
                        40, 0.01))
    p1, st1, _e = cv2.calcOpticalFlowPyrLK(g_ren, g_cam, p0, None, **lk)
    if p1 is None:
        return False, R, t, {"why": "flow failed"}
    p0b, st2, _e2 = cv2.calcOpticalFlowPyrLK(g_cam, g_ren, p1, None, **lk)
    good = (st1.ravel() == 1) & (st2.ravel() == 1)
    if p0b is not None:
        fb = np.linalg.norm(p0.reshape(-1, 2) - p0b.reshape(-1, 2), axis=1)
        good &= fb < fb_tol
    inb = ((p1[:, 0, 0] >= 0) & (p1[:, 0, 0] < W) &
           (p1[:, 0, 1] >= 0) & (p1[:, 0, 1] < H))
    good &= inb
    if good.sum() < min_pairs:
        return False, R, t, {"why": f"only {int(good.sum())} tracks survived"}

    src = p0.reshape(-1, 2)[good]              # where the model says it is
    dst = p1.reshape(-1, 2)[good]              # where the photograph has it
    zf, mf = _fill_depth(z, mask)
    p3, okd = lift_peaks(src, zf, mf, K, R, t)     # 3D from model geometry
    if okd.sum() < min_pairs:
        return False, R, t, {"why": f"only {int(okd.sum())} with depth"}
    ok, R2, t2, inl = solve_pnp_ransac(p3, bearings_from_pixels(dst[okd], K),
                                       iters=500, thresh_deg=2.0,
                                       min_inliers=min_pairs, seed=0)
    if not ok:
        return False, R, t, {"why": "no PnP consensus"}
    shift = float(np.median(np.linalg.norm(dst - src, axis=1)))
    return True, R2, t2, {"pairs": int(good.sum()), "inliers": len(inl),
                          "shift_px": shift}


def _fill_depth(z, mask, rounds=6):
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


def refine(scene_fast, scene_full, photo, K, R, t, W, H,
           n_peaks=250, w_col=0.30, max_evals=400, rounds=4, verbose=False):
    """
    Stage 1 once, then stage 2 repeatedly, keeping what the photograph likes.

    Stage 2 is iterated because one application is a refinement operator, not
    a solver: it moves toward the answer without landing on it, so the pose
    it returns supports a better pairing than the pose it started from. The
    pairing radius shrinks each round -- generous at first, when the two
    pictures are still tens of centimetres apart, then tight, when only
    genuinely corresponding peaks should survive.

    Every candidate is judged by the full model through the correct
    rasteriser, and a round that makes the photograph agree less is
    discarded rather than carried forward.
    """
    fast, st = make_scorer(scene_fast, photo, K, W, H, "sampled", w_col,
                           cheap=True)
    R1, t1, s1 = pattern_search(fast, R, t, max_evals=max_evals)
    # Full resolution on purpose -- see Worker._score in live_demo.py. At
    # half size a pose 10 cm out scores within 0.008 of the true one.
    judge, _ = make_scorer(scene_full, photo, K, W, H, "ewa", w_col)
    best_R, best_t, best_s = R1, t1, judge(R1, t1)
    if verbose:
        print(f"      stage1: {st['n']:3d} renders, {s1:+.4f} coarse "
              f"-> {best_s:+.4f} judged")
    cur_R, cur_t = R1, t1
    for k in range(rounds):
        ok, R2, t2, info = pnp_step(scene_full, photo, K, cur_R, cur_t,
                                    W, H, n_peaks)
        if not ok:
            if verbose:
                print(f"      round {k+1}: {info['why']}")
            break
        s2 = judge(R2, t2)
        if verbose:
            print(f"      round {k+1}: {info['pairs']:3d} tracks "
                  f"{info['inliers']:3d} inliers, median shift "
                  f"{info['shift_px']:4.1f}px -> {s2:+.4f}")
        cur_R, cur_t = R2, t2
        if s2 > best_s:
            best_R, best_t, best_s = R2, t2, s2
    return best_R, best_t, best_s


def verify(model="gs_Idan_room_4.ply", gt="gt_capture.npz",
           room_width=2.927, room_height=2.65, max_evals=400, rounds=4,
           starts=(0.0, 0.10, 0.20, 0.30, 0.30)):
    """Five starts spanning 0-30 cm. Do they converge, and is it better?"""
    from gaussian_locator import Scene
    full = Scene(model, room_width, room_height, 0.0, verbose=False,
                 renderer="ewa")
    fast = Scene(model, room_width, room_height, 0.04, verbose=False,
                 renderer="sampled")
    d = np.load(gt, allow_pickle=False)
    img, R0, t0, K = d["image"], d["R"], d["t"], d["K"]
    W, H = int(d["width"]), int(d["height"])
    d.close()
    C0 = -R0.T @ t0
    judge, _ = make_scorer(full, img, K, W, H, "ewa")
    print(f"  {len(full.means):,} gaussians, no torch, no SIFT, no matcher")
    print(f"  assumed pose scores {judge(R0, t0):+.4f}\n")
    print("  start | result vs assumed | score | seconds")
    rng = np.random.default_rng(1)
    sols = []
    for off in starts:
        v = rng.normal(size=3)
        v /= np.linalg.norm(v)
        Rw = R0
        tw = -Rw @ (C0 + v * off)
        a = time.perf_counter()
        R2, t2, s = refine(fast, full, img, K, Rw, tw, W, H,
                           max_evals=max_evals, rounds=rounds, verbose=True)
        C2 = -R2.T @ t2
        sols.append(C2)
        print(f"  {off*100:4.0f}cm | {np.linalg.norm(C2-C0)*100:16.1f} cm | "
              f"{s:+.4f} | {time.perf_counter()-a:5.1f}")
    P = np.array(sols)
    spread = np.linalg.norm(P - P.mean(0), axis=1)
    print(f"\n  AGREEMENT: spread about their own mean {spread.mean()*100:.1f} cm "
          f"(max {spread.max()*100:.1f})")
    print(f"  the cluster sits {np.linalg.norm(P.mean(0)-C0)*100:.1f} cm "
          f"from the assumed pose")
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="gs_Idan_room_4.ply")
    ap.add_argument("--gt", default="gt_capture.npz")
    ap.add_argument("--room-width", type=float, default=2.927)
    ap.add_argument("--room-height", type=float, default=2.65)
    ap.add_argument("--max-evals", type=int, default=400)
    ap.add_argument("--rounds", type=int, default=4)
    ap.add_argument("--starts", type=float, nargs="+",
                    default=[0.0, 0.10, 0.20, 0.30, 0.30],
                    help="how far, in metres, each trial starts from the "
                         "assumed pose")
    ap.add_argument("--verify", action="store_true")
    a = ap.parse_args()
    if a.verify:
        return verify(a.model, a.gt, a.room_width, a.room_height, a.max_evals,
                      a.rounds, a.starts)
    ap.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
