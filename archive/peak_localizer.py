#!/usr/bin/env python3
"""
peak_localizer.py — find the camera with no prior, using only Danny's chain.

The pipeline, and where each piece came from
-------------------------------------------
  1. fit the camera image with 2D Gaussians      image_gaussians.py
  2. take the peaks                              (the fitted centres)
  3. describe each peak by its neighbourhood     peak_descriptor.py
  4. match to 3D landmarks                       gaussian_peak_map.py
  5. solve PnP                                   pnp_reduction.py  (the
                                                 ||Ax+By+Cz|| reduction)
  6. verify photometrically                      splat_render + photo_score
  7. refine                                      the projection association

Steps 1, 2 and 5 are Danny's instruction verbatim. Steps 3 and 4 are the part
that had to be built: the instruction says to compare the peaks to the model's
3D Gaussians, and measurement showed that individual Gaussians are not
identifiable from a peak (the largest contributor to a peak supplies 17.4% of
its light, averaged over 10.7 contributors). Landmarks -- places that reliably
produce a peak -- are identifiable, and they are still 3D geometry taken from
the model's Gaussians via the renderer's z-buffer.

Step 6 exists because matching at ~29% precision means RANSAC occasionally
returns a confident wrong answer. Rendering the candidate pose and comparing
it to the frame is an independent check that shares no failure mode with the
descriptor: it uses the whole image rather than the peaks.

What this replaces
------------------
`match_to_projection` associated each peak with the model Gaussian nearest to
where the CURRENT pose predicted it, so PnP could only return the prior it was
given (prior off by 0/5/20/40 cm -> answer 3.0/7.5/21.5/41.5 cm). Nothing
here consults a prior, so a wrong pose can be corrected rather than confirmed.

    python3 peak_localizer.py --selftest --model gs_Idan_room_4.ply
"""

from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def peaks_from_frame(bgr, components=500):
    """Danny's steps 1 and 2, on any image: fit, then take the peaks."""
    import cv2
    from image_gaussians import fit_image_gaussians
    import peak_descriptor as PD

    if bgr.ndim == 3:
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        col = bgr
    else:
        gray = bgr
        col = np.repeat(bgr[:, :, None], 3, axis=2)
    f = fit_image_gaussians(gray, max_components=components)
    uv = f["uv"]
    if len(uv) < 20:
        return None
    H, W = gray.shape
    xi = np.clip(uv[:, 0].astype(int), 0, W - 1)
    yi = np.clip(uv[:, 1].astype(int), 0, H - 1)
    icol = col[yi, xi].astype(float)[:, ::-1] / 255.0        # BGR -> RGB
    d = PD.describe(uv, f["amp"], icol)
    good = np.linalg.norm(d, axis=1) > 0.5
    if good.sum() < 12:
        return None
    return uv[good], d[good], f


def verify(bgr, R, t, scene, K, width=None, height=None):
    """
    Does a render from this pose look like the frame? Returns a ZNCC-style
    score in [-1, 1], or -1 if it could not be judged.

    An independent check, and it has to be: RANSAC's own inlier count comes
    from the same descriptor matches that produced the pose, so when the
    matches are wrong together the inlier count is happy to agree with them.
    Photometric agreement uses the whole image instead of the peaks and fails
    differently, which is the only reason it is worth consulting.
    """
    from render_compare import photo_score, prepare_target
    import splat_render as SR

    gg, cov3 = scene
    W = width or 64
    H = height or 48
    Ks = K.copy()
    sx, sy = W / float(bgr.shape[1]), H / float(bgr.shape[0])
    Ks[0, :] *= sx
    Ks[1, :] *= sy
    img, mask, _z = SR.render_u8(gg["means"], cov3, gg["colors"],
                                 gg["opacity"], R, t, Ks, W, H)
    if img is None:
        return -1.0
    tgt, tgrad = prepare_target(bgr, W, H)
    return float(photo_score(img.astype(np.float32) / 255.0, mask, tgt, tgrad))


def localize(bgr, pmap, K, components=None, ratio=0.85, iters=3000,
             thresh_deg=2.0, min_inliers=10, seed=0, scene=None,
             min_score=0.45, prior=None, prior_depth=3.0, verbose=False):
    """
    Absolute pose from one frame, with no prior. Returns (ok, R, t, info).

    `iters` is high on purpose. Match precision against a dense map is around
    13-20% once the query sits between mapped viewpoints, so a 3-point sample
    is all-correct roughly 0.3-0.8% of the time and a few thousand draws are
    needed before RANSAC has seen a clean one. At 6 ms per solve that is a
    few seconds -- fine for initialisation and relocalisation, which is what
    this is for; frame-to-frame tracking is carried by optical flow.

    Pass `scene` (the (gg, cov3) tuple from `gaussian_peak_map.load_scene`)
    to enable the photometric gate. Measured over prior-free trials it
    separates cleanly, which is why `min_score` defaults to 0.45:

        correct poses (<30 cm)   score +0.573 .. +0.749,  12-60 inliers
        wrong poses  (67, 198cm) score +0.219 .. +0.289,  8 inliers both

    Without `scene` the gate is skipped and a wrong pose is returned with no
    warning, so it is worth passing.

    `prior` is a coarse (R, t) -- the previous frame's pose, or whatever the
    rendering search came up with. It restricts candidates to the landmarks
    that pose could see, which is what makes this usable on a whole-room map:
    matching against all 26,681 landmarks gives ~7% inliers, against the
    frustum ~26%. A prior wrong by 40 cm and 15 degrees still yields 20.9%,
    so it only has to be roughly right. See `PeakMap.frustum_rows` for why
    this is not the circular association that `match_to_projection` was.
    """
    from pnp_reduction import solve_pnp_ransac, bearings_from_pixels

    got = peaks_from_frame(bgr, components or pmap.components)
    if got is None:
        return False, None, None, {"why": "too few peaks"}
    uv, desc, _f = got
    rows = None
    if prior is not None:
        H, W = bgr.shape[:2]
        rows = pmap.frustum_rows(prior[0], prior[1], K, W, H,
                                 max_depth=prior_depth)
        if len(rows) < 200:
            rows = None
    if rows is not None:
        qi, ti, _ = pmap.match(desc, ratio=ratio, rows=rows)
    else:
        qi, ti, _ = pmap.match_retrieved(desc, ratio=ratio)
    if len(qi) < min_inliers:
        return False, None, None, {"why": f"only {len(qi)} matches",
                                   "peaks": len(uv), "matches": len(qi)}
    ok, R, t, inl = solve_pnp_ransac(pmap.points[ti],
                                     bearings_from_pixels(uv[qi], K),
                                     iters=iters, thresh_deg=thresh_deg,
                                     min_inliers=min_inliers, seed=seed)
    info = {"peaks": len(uv), "matches": len(qi),
            "inliers": len(inl) if ok else 0, "score": None}
    if not ok:
        info["why"] = "PnP failed"
        return False, None, None, info
    if scene is not None:
        info["score"] = verify(bgr, R, t, scene, K)
        if min_score is not None and info["score"] < min_score:
            info["why"] = f"photometric reject ({info['score']:.2f})"
            return False, None, None, info
    if verbose:
        print(f"    {len(uv)} peaks, {len(qi)} matches, {len(inl)} inliers, "
              f"score {info['score']}")
    return True, R, t, info


def localize_fast(bgr, pmap, K, scene=None, knn=10, vote_cell=0.45,
                  vote_radius=1.30, iters=3000, thresh_deg=2.0,
                  min_inliers=10, min_score=0.45, max_query=400,
                  verbose=False):
    """
    Absolute pose, no prior, no start pose, in about a second.

    What was wrong before
    ---------------------
    The previous prior-free search ranked ~318 candidate viewpoints and then
    ran a separate brute-force descriptor match inside each of the best 90
    frustums. Each of those matches is a few hundred million multiply-adds,
    so ninety of them cost 45 seconds -- and the ranking that chose them was
    weak enough that the correct viewpoint was often not in the list at all.

    The mistake was thinking the matching had to be made local. It does not.
    Comparing all 400 query descriptors against all 80,000 map rows is ONE
    matrix product, 3 GFLOP, roughly a third of a second. The ninety local
    matches were doing that same work ninety times over.

    Why the ambiguity does not sink it
    ----------------------------------
    Matching against the whole map is ambiguous -- that much was measured, at
    ~7% inliers -- but the ambiguity was made far worse by insisting on one
    match per peak. Lowe's ratio test and the mutual-consistency check both
    throw away a correct match whenever some unrelated corner of the room
    looks similar, which in a single small room is most of the time.

    So take the best `knn` map rows for each peak instead of the single best,
    and let geometry choose between them. Wrong candidates are scattered all
    over the room; correct ones all lie in the part the camera is looking at.
    A coarse vote over the 3D positions finds that cluster, and everything
    outside it is dropped before RANSAC ever runs.

    The pose still comes from the ||Ax+By+Cz|| reduction, and it is still
    checked by rendering it.
    """
    from pnp_reduction import solve_pnp_ransac, bearings_from_pixels
    import cv2

    got = peaks_from_frame(bgr, pmap.components)
    if got is None:
        return False, None, None, {"why": "too few peaks"}
    uv, desc, f = got
    H, W = bgr.shape[:2]

    if len(desc) > max_query:
        order = np.argsort(-f["amp"][:len(desc)])[:max_query]
        order.sort()
        desc, uv = desc[order], uv[order]

    # One matmul against the entire map, then k candidates per peak.
    sim = desc @ pmap.desc.T                       # (q, rows), unit vectors
    k = min(knn, sim.shape[1])
    cand = np.argpartition(-sim, k - 1, axis=1)[:, :k]
    cand_s = np.take_along_axis(sim, cand, axis=1)

    qi = np.repeat(np.arange(len(desc)), k)
    ti = cand.ravel()
    ws = cand_s.ravel()
    keep = ws > 0.0
    qi, ti, ws = qi[keep], ti[keep], ws[keep]
    if len(ti) < 3 * min_inliers:
        return False, None, None, {"why": f"only {len(ti)} candidates",
                                   "peaks": len(uv), "matches": len(ti)}

    # Coarse 3D vote: where in the room do the candidates agree?
    P = pmap.points[ti]
    cell = np.floor(P / vote_cell).astype(np.int64)
    _u, inv = np.unique(cell, axis=0, return_inverse=True)
    tally = np.bincount(inv, weights=np.maximum(ws, 0.0))
    centre = P[inv == int(np.argmax(tally))].mean(axis=0)
    near = np.linalg.norm(P - centre, axis=1) < vote_radius
    if int(near.sum()) < 3 * min_inliers:
        near = np.ones(len(P), bool)
    qi, ti = qi[near], ti[near]

    P3 = pmap.points[ti].astype(np.float64)
    P2 = uv[qi].astype(np.float64)
    okc, _rv, _tv, inl = cv2.solvePnPRansac(
        P3, P2, K.astype(np.float64), np.zeros(5), flags=cv2.SOLVEPNP_EPNP,
        iterationsCount=4000, reprojectionError=8.0, confidence=0.999)
    info = {"peaks": len(uv), "matches": int(len(ti)), "score": None,
            "voted": int(near.sum()), "inliers": 0}
    if not okc or inl is None or len(inl) < min_inliers:
        info["why"] = "no consistent pose among the candidates"
        return False, None, None, info

    sel = inl.ravel()
    ok, R, t, inl2 = solve_pnp_ransac(
        pmap.points[ti][sel], bearings_from_pixels(uv[qi][sel], K),
        iters=iters, thresh_deg=thresh_deg, min_inliers=min_inliers, seed=0)
    if not ok:
        info["why"] = "reduction found no consensus"
        return False, None, None, info
    info["inliers"] = len(inl2)
    if scene is not None:
        info["score"] = verify(bgr, R, t, scene, K)
        if min_score is not None and info["score"] < min_score:
            info["why"] = f"photometric reject ({info['score']:.2f})"
            return False, None, None, info
    if verbose:
        print(f"    {len(ti)} candidates, {len(sel)} screened, "
              f"{len(inl2)} inliers, score {info['score']}")
    return True, R, t, info


def localize_global(bgr, pmap, K, spots, up, scene=None, yaw_steps=8,
                    pitch=-8.0, screen=90, ratio=0.85, iters=3000,
                    thresh_deg=2.0, min_inliers=10, min_score=0.45,
                    screen_inliers=8, max_query=350, verbose=False):
    """
    Absolute pose with NO prior and no manual start. Returns (ok, R, t, info).

    The problem this solves
    -----------------------
    Matching a frame against the whole map does not work -- 26,681 landmarks
    give ~7% inliers and PnP finds no consensus. Restricting to one camera's
    frustum gives 26.6%. So the pool has to be local, and until now the only
    way to make it local was to be handed a pose.

    But the pool can be SEARCHED for instead. The map already knows the
    viewpoints it was built from, and any one of them is a usable hypothesis.
    Trying each properly would cost a full match per hypothesis, which is far
    too slow, so this ranks them cheaply first:

      1. one loose global match, no cross-check. Individually these are
         mostly wrong (~7% correct), but the correct ones are not scattered
         -- they all lie in the part of the room the camera is actually
         looking at.
      2. for each candidate viewpoint, count how many of those matched
         landmarks fall inside its frustum, normalised by how many landmarks
         it can see at all. Without the normalisation a hypothesis staring at
         a dense wall wins every time regardless of the frame.
      3. take the best few and do the real work on them: proper match with
         the ratio test and cross-check, PnP, then the photometric gate.

    Step 2 is a visibility count, not a projection test -- it never asks
    whether a landmark lands where a hypothesis predicts, so it cannot
    manufacture agreement the way `match_to_projection` did. It only decides
    which candidates are worth the expensive step.
    """
    from pnp_reduction import solve_pnp_ransac, bearings_from_pixels
    from render_compare import pose_looking
    import peak_descriptor as PD

    got = peaks_from_frame(bgr, pmap.components)
    if got is None:
        return False, None, None, {"why": "too few peaks"}
    uv, desc, _f = got
    H, W = bgr.shape[:2]

    qi, ti, _ = PD.match(desc, pmap.desc, ratio=0.97, cross=False)
    if len(ti) < 20:
        return False, None, None, {"why": f"only {len(ti)} rough matches",
                                   "peaks": len(uv), "matches": len(ti)}
    hits = pmap.points[ti]

    lim_x = (W / 2.0) / K[0, 0] * 1.35
    lim_y = (H / 2.0) / K[1, 1] * 1.35

    def seen(P, R, t):
        Pc = (P @ np.asarray(R).T) + np.asarray(t)
        z = Pc[:, 2]
        with np.errstate(invalid="ignore", divide="ignore"):
            x = np.abs(Pc[:, 0] / np.maximum(z, 1e-6))
            y = np.abs(Pc[:, 1] / np.maximum(z, 1e-6))
        return (z > 0.15) & (z < 3.0) & (x < lim_x) & (y < lim_y)

    cand = []
    for p in np.asarray(spots, float):
        for yaw in np.linspace(0, 360, yaw_steps, endpoint=False):
            R, t = pose_looking(p, up, float(yaw), pitch)
            n_hit = int(seen(hits, R, t).sum())
            if n_hit < 8:
                continue
            n_all = int(seen(pmap.points, R, t).sum())
            if n_all < 200:
                continue
            cand.append((n_hit / np.sqrt(n_all), R, t, n_hit))
    if not cand:
        return False, None, None, {"why": "no viewpoint saw the matches",
                                   "peaks": len(uv), "matches": len(ti)}
    cand.sort(key=lambda c: -c[0])

    # The visibility count alone is far too weak to pick a winner: measured
    # against ground truth the correct viewpoint came 5th, 25th, 28th, 42nd
    # and 49th of ~318, and the top-ranked one was 90-170 cm away. With 93%
    # of the rough matches wrong, counting them barely discriminates. So it
    # is used only to shortlist, and the shortlist has to be generous.
    #
    # Each shortlisted hypothesis then gets a real match and a fast
    # OpenCV RANSAC purely as a SCREEN -- it answers "do these
    # correspondences admit any consistent pose", in milliseconds, where the
    # action-matrix solver takes seconds. The winner is then re-solved with
    # our own reduction, which is what actually produces the pose, and only
    # that pose is rendered and verified. Screening with cv2 and solving
    # with the reduction is the same split `markerless_tracker --pnp hybrid`
    # already uses.
    import cv2
    dist = np.zeros(5)
    best = None
    tried = 0

    # Match only the strongest query peaks. The descriptors were computed
    # from the FULL peak set, so this changes no descriptor -- it just stops
    # carrying the faintest third of them through 45 separate matches, and
    # the match is what dominates the runtime here.
    if len(desc) > max_query:
        order = np.argsort(-_f["amp"][:len(desc)])[:max_query]
        order.sort()
        desc_q, uv_q = desc[order], uv[order]
    else:
        desc_q, uv_q = desc, uv

    for score, R0, t0, n_hit in cand[:screen]:
        rows = pmap.frustum_rows(R0, t0, K, W, H)
        if len(rows) < 200:
            continue
        tried += 1
        q, tt, _ = pmap.match(desc_q, ratio=ratio, rows=rows)
        if len(q) < screen_inliers:
            continue
        P3 = pmap.points[tt].astype(np.float64)
        P2 = uv_q[q].astype(np.float64)
        okc, rvec, tvec, inl = cv2.solvePnPRansac(
            P3, P2, K.astype(np.float64), dist, flags=cv2.SOLVEPNP_EPNP,
            iterationsCount=1200, reprojectionError=8.0, confidence=0.995)
        if not okc or inl is None or len(inl) < screen_inliers:
            continue
        if best is None or len(inl) > len(best[0]):
            best = (inl.ravel(), q, tt, uv_q)
    if best is None:
        return False, None, None, {"why": f"{tried} hypotheses, none screened",
                                   "peaks": len(uv), "matches": len(ti),
                                   "inliers": 0}

    keep, q, tt, uv_used = best
    ok, R, t, inl = solve_pnp_ransac(
        pmap.points[tt][keep], bearings_from_pixels(uv_used[q][keep], K),
        iters=iters, thresh_deg=thresh_deg, min_inliers=min_inliers, seed=0)
    info = {"peaks": len(uv), "matches": len(q), "screened": len(keep),
            "inliers": len(inl) if ok else 0, "score": None,
            "hypotheses": tried}
    if not ok:
        info["why"] = "reduction found no consensus"
        return False, None, None, info
    if scene is not None:
        info["score"] = verify(bgr, R, t, scene, K)
        if min_score is not None and info["score"] < min_score:
            info["why"] = f"photometric reject ({info['score']:.2f})"
            return False, None, None, info
    if verbose:
        print(f"    {tried} hypotheses, best {len(keep)} screened, "
              f"{len(inl)} inliers, score {info['score']}")
    return True, R, t, info


def selftest(model="gs_Idan_room_4.ply", mapfile=None, room_width=2.927,
             room_height=2.65, trials=10, width=320, height=240, seed=23,
             components=500):
    """
    Localise held-out renders from scratch: no prior, no initialisation.

    The old association could not even be given this test -- with no pose to
    start from it had nothing to associate against.
    """
    import cv2
    from gaussian_tracker import GaussianMap
    from gaussian_features import load_gaussians, covariances
    from render_compare import pose_looking
    from gaussian_peak_map import PeakMap, DEFAULT_OUT
    import splat_render as SR

    pmap = PeakMap(mapfile or DEFAULT_OUT)
    gm = GaussianMap(model, verbose=False, room_width=room_width,
                     room_height=room_height)
    g = load_gaussians(model, verbose=False)
    s = gm.scale
    c0 = np.median(g["means"], axis=0)
    r = np.linalg.norm(g["means"] - c0, axis=1)
    core = r <= np.percentile(r, 90.0)
    gg = {k: v[core] for k, v in g.items()}
    gg["means"] = gg["means"] * s
    gg["scales"] = gg["scales"] * s
    cov3 = covariances(gg, None)

    K = np.array([[0.75 * width, 0, width / 2],
                  [0, 0.75 * width, height / 2], [0, 0, 1.0]])
    spots = gm.free_positions(n_pos=25)
    rng = np.random.default_rng(seed)

    print(f"[loc ] map {len(pmap.points):,} rows, model {model}")
    print("\n trial | peaks | match | inl |  position err | angle err |    ms")
    print(" " + "-" * 66)
    rows = []
    for i in range(trials):
        # Deliberately off the map's own grid: displaced position, arbitrary
        # heading, and a pitch between the ones the map was built at.
        p = spots[rng.integers(len(spots))] + rng.normal(0, 0.10, 3)
        yaw = float(rng.uniform(0, 360))
        pit = float(rng.uniform(-22, -2))
        R0, t0 = pose_looking(p, gm.up, yaw, pit)
        col, mask, _z = SR.render_u8(gg["means"], cov3, gg["colors"],
                                     gg["opacity"], R0, t0, K, width, height,
                                     gray=False)
        if col is None or mask.mean() < 0.2:
            continue
        tt = time.perf_counter()
        ok, R, t, info = localize(col, pmap, K, components=components)
        ms = (time.perf_counter() - tt) * 1000
        if not ok:
            print(f"  {i:4d} | {info.get('peaks',0):5d} | "
                  f"{info.get('matches',0):5d} | {info.get('inliers',0):3d} | "
                  f"{info['why']:>26} | {ms:6.0f}")
            continue
        dp = float(np.linalg.norm((-R.T @ t) - (-R0.T @ t0)))
        da = float(np.degrees(np.arccos(
            np.clip((np.trace(R @ R0.T) - 1) / 2, -1, 1))))
        rows.append((dp, da))
        print(f"  {i:4d} | {info['peaks']:5d} | {info['matches']:5d} | "
              f"{info['inliers']:3d} | {dp*100:10.1f} cm | {da:8.2f}d | "
              f"{ms:6.0f}", flush=True)
    if rows:
        a = np.array(rows)
        good = int(((a[:, 0] < 0.30) & (a[:, 1] < 15)).sum())
        print(f"\n  placed {len(rows)}/{trials};  "
              f"{good}/{len(rows)} within 30 cm and 15 deg")
        print(f"  median {np.median(a[:,0])*100:.1f} cm, "
              f"{np.median(a[:,1]):.2f} deg   (NO PRIOR)")
    else:
        print("\n  nothing localised")
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--model", default="gs_Idan_room_4.ply")
    ap.add_argument("--map", default=None)
    ap.add_argument("--room-width", type=float, default=2.927)
    ap.add_argument("--room-height", type=float, default=2.65)
    ap.add_argument("--trials", type=int, default=10)
    ap.add_argument("--components", type=int, default=500)
    a = ap.parse_args()
    if a.selftest:
        selftest(a.model, a.map, a.room_width, a.room_height, a.trials,
                 components=a.components)
        return 0
    ap.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
