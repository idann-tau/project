#!/usr/bin/env python3
"""
gaussian_peak_map.py — a 3D landmark map made of Gaussian-fit peaks.

What this is for
----------------
Danny's instruction ends "...compare them to the model's 3D Gaussians with
PnP". Taken literally, each 2D peak should name one 3D Gaussian. Measured on
this model, it cannot:

    a peak in a splat render is a blend of  10.7  Gaussians on average
    the largest single contributor supplies 17.4% of the light
    only 19% of peaks have any Gaussian above 50%

So "which Gaussian is this peak?" has no stable answer, and any matcher built
on it is guessing. But the question one level up does have an answer. A peak
is the image of a specific PLACE in the room -- the blend is stable even
though its ingredients are not -- and `peak_repeatability.py` measured exactly
that:

    20 cm baseline  ->  35.7% of peaks recur within 2 cm, 78.1% within 5 cm
    10 deg rotation ->  44.5% within 2 cm

This module turns that into a map. The splat is rendered from many
viewpoints, each render is fit with 2D Gaussians (Danny's step, unchanged),
and every peak is lifted to 3D through the render's own z-buffer. Peaks that
land in the same place from many different viewpoints are the stable ones;
they become landmarks, and each carries a few `peak_descriptor` descriptors
covering the range of angles it was seen from.

The result is still 3D geometry derived from the model's Gaussians, and PnP
still runs against it. What changes is that the target of the match is a
place that reliably produces a peak, instead of an individual Gaussian that
does not reliably produce anything.

    python3 gaussian_peak_map.py --model gs_Idan_room_4.ply
    python3 gaussian_peak_map.py --stats
"""

from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_OUT = os.path.join(HERE, "peak_landmark_map.npz")


def _representative_subset(D, m, iters=6, seed=0):
    """
    Pick m rows of D that are TYPICAL of the landmark, while still covering
    the range of viewpoints it was seen from.

    The first version of this used farthest-point sampling, which is exactly
    wrong here: farthest-point deliberately selects the extremes of the set,
    so every landmark ended up represented by its three most atypical
    descriptors -- the grazing views, the half-occluded ones. A query showing
    the landmark from an ordinary angle then had nothing near it to match.

    Instead: cluster into m groups and keep each group's medoid. Clustering
    preserves the viewpoint spread that motivated keeping several descriptors,
    and the medoid makes each kept row the most representative of its group
    rather than the least.
    """
    n = len(D)
    if n <= m:
        return np.arange(n)
    rng = np.random.default_rng(seed)
    # k-means++ seeding, on unit-norm descriptors
    cent = [int(rng.integers(n))]
    d2 = np.sum((D - D[cent[0]]) ** 2, axis=1)
    for _ in range(m - 1):
        tot = d2.sum()
        if tot <= 1e-12:
            break
        cent.append(int(rng.choice(n, p=d2 / tot)))
        d2 = np.minimum(d2, np.sum((D - D[cent[-1]]) ** 2, axis=1))
    C = D[cent].copy()
    lab = np.zeros(n, int)
    for _ in range(iters):
        dist = np.linalg.norm(D[:, None, :] - C[None, :, :], axis=2)
        lab = np.argmin(dist, axis=1)
        for c in range(len(C)):
            rows = np.where(lab == c)[0]
            if len(rows):
                C[c] = D[rows].mean(0)
    pick = []
    for c in range(len(C)):
        rows = np.where(lab == c)[0]
        if not len(rows):
            continue
        # medoid: the member closest to its own cluster's mean
        pick.append(int(rows[np.argmin(np.linalg.norm(D[rows] - C[c], axis=1))]))
    return np.asarray(sorted(set(pick)), int)


def consolidate(P, D, V, voxel=0.03, min_views=3, per_landmark=3,
                max_rows=80000, verbose=True):
    """
    Group peaks by location, keep the ones many viewpoints agree on.

    `min_views` is what separates a landmark from an accident. A peak seen
    from one direction only is usually a specular highlight or a silhouette
    edge -- it moves when the camera moves, so it can never be matched. A
    place that produced a peak from several distinct viewpoints is, by
    construction, viewpoint-stable.
    """
    key = np.floor(P / voxel).astype(np.int64)
    _, inv, counts = np.unique(key, axis=0, return_inverse=True,
                               return_counts=True)
    order = np.argsort(inv, kind="stable")
    inv_s = inv[order]
    bounds = np.searchsorted(inv_s, np.arange(len(counts) + 1))

    pts, desc, nviews, src = [], [], [], []
    for c in range(len(counts)):
        rows = order[bounds[c]:bounds[c + 1]]
        vs = np.unique(V[rows])
        if len(vs) < min_views:
            continue
        centre = P[rows].mean(0)
        sub = rows[_representative_subset(D[rows], per_landmark)]
        for r in sub:
            pts.append(centre)
            desc.append(D[r])
            nviews.append(len(vs))
            src.append(V[r])
    if not pts:
        return None
    pts = np.asarray(pts, np.float32)
    desc = np.asarray(desc, np.float32)
    nviews = np.asarray(nviews, np.int32)
    src = np.asarray(src, np.int32)

    if len(pts) > max_rows:
        # Keep the most-agreed-upon landmarks. Matching cost is linear in the
        # number of rows and this runs on every relocalisation attempt.
        keep = np.argsort(-nviews)[:max_rows]
        keep.sort()
        pts, desc, nviews, src = pts[keep], desc[keep], nviews[keep], src[keep]
    if verbose:
        print(f"  [map] {len(counts):,} occupied voxels -> "
              f"{len(np.unique(pts, axis=0)):,} landmarks, {len(pts):,} rows")
    return pts, desc, nviews, src


def load_scene(model, room_width, room_height, cache=None, verbose=True):
    """
    The splat in metres, with a cache.

    Parsing a million-Gaussian .ply and rebuilding the covariances costs about
    a minute. The map build has to run in several short passes (see `build`),
    and paying that on every pass would dominate the run, so the finished
    arrays are cached.
    """
    from gaussian_tracker import GaussianMap
    from gaussian_features import load_gaussians, covariances

    # A cache that does not say which model it came from is a trap. The
    # filename defaults to scene_cache.npz regardless of the .ply, so pointing
    # Scene at a NEW scan silently returned the OLD one -- same variable
    # names, same shapes, no error, every downstream number quietly about the
    # wrong room. The fingerprint below refuses that.
    tag = f"{os.path.basename(str(model))}|{room_width}|{room_height}"
    if cache and os.path.exists(cache):
        d = np.load(cache, allow_pickle=False)
        cached_tag = str(d["tag"]) if "tag" in d.files else None
        if cached_tag is not None and cached_tag != tag:
            if verbose:
                print(f"  [scene] cache holds '{cached_tag}' but this is "
                      f"'{tag}' — rebuilding")
            d.close()
            d = None
        elif cached_tag is None:
            if verbose:
                print(f"  [scene] cache predates the model fingerprint — "
                      f"rebuilding to be sure it is {tag}")
            d.close()
            d = None
    else:
        d = None
    if d is not None:
        gg = {"means": d["means"], "colors": d["colors"],
              "opacity": d["opacity"]}
        cov3 = d["cov3"]
        up = np.array(d["up"], np.float64)
        scale = float(d["scale"])
        spots = np.array(d["spots"], np.float64)
        d.close()
        if verbose:
            print(f"  [scene] cached: {len(gg['means']):,} Gaussians, "
                  f"{len(spots)} viewpoints")
        return gg, cov3, up, scale, spots

    gm = GaussianMap(model, verbose=verbose, room_width=room_width,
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
    return gg, cov3, gm.up, gm.scale, None


def _view_list(spots, yaws, pitches):
    """Deterministic, index-addressable list of every view to render."""
    out = []
    for p in spots:
        for yaw in np.linspace(0, 360, yaws, endpoint=False):
            for pit in pitches:
                out.append((p, float(yaw), float(pit)))
    return out


def build(model="gs_Idan_room_4.ply", out=DEFAULT_OUT, room_width=2.927,
          room_height=2.65, width=320, height=240, fov=0.75, n_pos=16,
          heights=(1.0, 1.6), yaws=10, pitches=(-30.0, -12.0, 4.0),
          components=500, voxel=0.03, min_views=3, per_landmark=3,
          work_dir=None, budget_sec=0.0, scene_cache=None, spot_limit=0,
          verbose=True):
    """
    Render, fit, lift and describe. Resumable.

    `budget_sec` stops the pass after that many seconds and writes what it has
    to a shard in `work_dir`; the next call picks up the views that are still
    missing. This is not an optimisation -- the environment this runs in
    reaps long-lived processes, so a build that cannot be interrupted and
    resumed never finishes at all.
    """
    import cv2
    from render_compare import pose_looking
    from image_gaussians import fit_image_gaussians
    from peak_repeatability import lift_peaks
    import peak_descriptor as PD
    import splat_render as SR

    work_dir = work_dir or (out + ".shards")
    os.makedirs(work_dir, exist_ok=True)

    gg, cov3, up, scale, spots = load_scene(model, room_width, room_height,
                                            scene_cache, verbose)
    K = np.array([[fov * width, 0, width / 2],
                  [0, fov * width, height / 2], [0, 0, 1.0]])

    if spots is None:
        from gaussian_tracker import GaussianMap
        gm = GaussianMap(model, verbose=False, room_width=room_width,
                         room_height=room_height)
        spots = np.array([p for eye in heights
                          for p in gm.free_positions(n_pos=n_pos,
                                                     eye_height=eye)])
        if scene_cache:
            np.savez(scene_cache + ".tmp.npz", means=gg["means"],
                     colors=gg["colors"], opacity=gg["opacity"], cov3=cov3,
                     up=up, scale=scale, spots=spots,
                     tag=f"{os.path.basename(str(model))}|"
                         f"{room_width}|{room_height}")
            os.replace(scene_cache + ".tmp.npz", scene_cache)
            print(f"  [scene] cached -> {os.path.basename(scene_cache)}")

    if spot_limit:
        spots = spots[:spot_limit]
    views = _view_list(spots, yaws, pitches)
    total = len(views)

    done = set()
    shards = sorted(f for f in os.listdir(work_dir) if f.endswith(".npz"))
    for fn in shards:
        try:
            z = np.load(os.path.join(work_dir, fn), allow_pickle=False)
            done.update(int(v) for v in z["done"])
            z.close()
        except Exception:
            pass
    todo = [i for i in range(total) if i not in done]
    print(f"[pmap] {len(spots)} viewpoints x {yaws} headings x "
          f"{len(pitches)} pitches = {total} views; "
          f"{len(done)} done, {len(todo)} to go")

    P, D, V, did = [], [], [], []
    t0 = time.time()
    for n, vid in enumerate(todo):
        if budget_sec and (time.time() - t0) > budget_sec:
            print(f"       budget reached after {n} views this pass")
            break
        p, yaw, pit = views[vid]
        did.append(vid)
        R, t = pose_looking(np.asarray(p, float), up, yaw, pit)
        col, mask, z = SR.render_u8(gg["means"], cov3, gg["colors"],
                                    gg["opacity"], R, t, K,
                                    width, height, gray=False)
        if col is None or mask.mean() < 0.25:
            continue
        gray = cv2.cvtColor(col, cv2.COLOR_BGR2GRAY)
        f = fit_image_gaussians(gray, max_components=components)
        if len(f["uv"]) < 40:
            continue
        uv = f["uv"]
        xi = np.clip(uv[:, 0].astype(int), 0, width - 1)
        yi = np.clip(uv[:, 1].astype(int), 0, height - 1)
        icol = col[yi, xi].astype(float)[:, ::-1] / 255.0
        p3, ok = lift_peaks(uv, z, mask, K, R, t)
        if ok.sum() < 40:
            continue
        # Describe the FULL peak set, then keep the rows that lifted.
        #
        # Not interchangeable with describing uv[ok] directly: the descriptor
        # is built from a peak's NEIGHBOURHOOD, so removing peaks first
        # changes the neighbours of everything that remains. Describing the
        # filtered set here while the live query describes every peak it
        # found made the two sides incomparable, and the map matched at
        # chance (0-4% inliers) despite the same descriptor scoring 28.7% on
        # render-to-render pairs.
        d_all = PD.describe(uv, f["amp"], icol)
        d = d_all[ok]
        good = np.linalg.norm(d, axis=1) > 0.5          # describe() zeroes
        if good.sum() < 20:                              # degenerate rows
            continue
        P.append(p3[good])
        D.append(d[good])
        V.append(np.full(int(good.sum()), vid, np.int32))
        if verbose and (n + 1) % 25 == 0:
            el = time.time() - t0
            print(f"       {n+1}/{len(todo)} this pass, "
                  f"{sum(len(x) for x in P):,} peaks, {el:.0f}s "
                  f"({el/(n+1):.2f}s/view)", flush=True)

    if did:
        sh = os.path.join(work_dir, f"shard_{len(shards):04d}.npz")
        np.savez(sh + ".tmp.npz",
                 P=np.vstack(P).astype(np.float32) if P else np.zeros((0, 3), np.float32),
                 D=np.vstack(D).astype(np.float32) if D else np.zeros((0, 96), np.float32),
                 V=np.concatenate(V) if V else np.zeros(0, np.int32),
                 done=np.asarray(did, np.int32))
        os.replace(sh + ".tmp.npz", sh)
        print(f"[pmap] pass wrote {len(did)} views -> {os.path.basename(sh)}")

    remaining = total - len(done) - len(did)
    if remaining > 0:
        print(f"[pmap] {remaining} views still to do — run again to continue")
        return None

    return finish(out, work_dir, K, width, height, scale, up, model,
                  components, voxel, min_views, per_landmark, verbose)


def finish(out, work_dir, K, width, height, scale, up, model, components,
           voxel, min_views, per_landmark, verbose=True):
    """Merge every shard and consolidate into the final landmark map."""
    P, D, V = [], [], []
    for fn in sorted(os.listdir(work_dir)):
        if not fn.endswith(".npz"):
            continue
        z = np.load(os.path.join(work_dir, fn), allow_pickle=False)
        if len(z["P"]):
            P.append(z["P"])
            D.append(z["D"])
            V.append(z["V"])
        z.close()
    if not P:
        print("[pmap] no shard held any peaks")
        return None
    P = np.vstack(P)
    D = np.vstack(D)
    V = np.concatenate(V)
    print(f"[pmap] {len(np.unique(V)):,} views, {len(P):,} raw peaks")

    got = consolidate(P, D, V, voxel, min_views, per_landmark, verbose=verbose)
    if got is None:
        print("[pmap] no landmark survived min_views — lower it")
        return None
    pts, desc, nviews, src = got
    tmp = out + ".tmp.npz"
    np.savez(tmp, points=pts, descriptors=desc, n_views=nviews, src_view=src,
             K=K, width=width, height=height, scale=scale, up=up,
             model=os.path.basename(model), components=components,
             voxel=voxel, min_views=min_views)
    os.replace(tmp, out)
    print(f"[pmap] {len(pts):,} rows -> {os.path.basename(out)}")
    return out


class PeakMap:
    """The saved landmark map, ready to match against."""

    def __init__(self, path=DEFAULT_OUT):
        d = np.load(path, allow_pickle=False)
        self.points = np.array(d["points"], np.float64)
        self.desc = np.array(d["descriptors"], np.float32)
        self.n_views = np.array(d["n_views"])
        self.src_view = (np.array(d["src_view"], np.int32)
                         if "src_view" in d.files else None)
        self.up = np.array(d["up"], np.float64)
        self.scale = float(d["scale"])
        self.components = int(d["components"])
        d.close()

    def frustum_rows(self, R, t, K, width, height, pad=1.35, max_depth=3.0):
        """
        Rows for landmarks that a camera at (R, t) could plausibly see.

        This is the single most useful thing a coarse pose buys. Descriptor
        matching degrades as the candidate pool grows -- on a whole-room map
        of 26,681 landmarks the inlier rate collapsed to ~7%, while the same
        descriptor on a 3-viewpoint map held 13-20%. Restricting to the
        frustum restores it:

            candidate pool          inliers
            whole map (80,000)         7%
            frustum (~18,000)         26.6%

        and it degrades gently, so the prior does not have to be good:

            prior off by  0 cm /  0 deg  ->  26.6%
            prior off by 20 cm /  8 deg  ->  21.8%
            prior off by 40 cm / 15 deg  ->  20.9%

        Note what this does NOT do: it selects candidates by visibility only,
        never by where the prior predicts a particular peak should land. The
        correspondence still comes from image content, so a prior that is
        wrong by tens of centimetres gets corrected rather than confirmed --
        which is exactly where `match_to_projection` failed.
        """
        Pc = (self.points @ np.asarray(R).T) + np.asarray(t)
        z = Pc[:, 2]
        with np.errstate(invalid="ignore", divide="ignore"):
            x = np.abs(Pc[:, 0] / np.maximum(z, 1e-6))
            y = np.abs(Pc[:, 1] / np.maximum(z, 1e-6))
        lim_x = (width / 2.0) / K[0, 0] * pad
        lim_y = (height / 2.0) / K[1, 1] * pad
        return np.where((z > 0.15) & (z < max_depth) &
                        (x < lim_x) & (y < lim_y))[0]

    def match(self, desc, ratio=0.85, cross=True, rows=None):
        import peak_descriptor as PD
        if rows is None:
            return PD.match(desc, self.desc, ratio=ratio, cross=cross)
        q, t, d = PD.match(desc, self.desc[rows], ratio=ratio, cross=cross)
        return q, rows[t], d

    def match_retrieved(self, desc, top_views=20, ratio=0.85, wide=0.97):
        """
        Retrieve first, then match — the standard two-stage arrangement, and
        the thing that makes a whole-room database usable.

        Matching straight against every row punishes the query twice over.
        Lowe's ratio test asks whether the best candidate is clearly better
        than the second best, and in a 26,000-row map covering one small room
        there is almost always some unrelated corner that looks vaguely
        similar, so the test rejects good matches and keeps ambiguous ones.
        Measured that way the inlier rate was 0-13%, far below the 28.7% the
        same descriptor reached on 400-candidate pairs. The database size was
        doing that, not the descriptor.

        So: a first loose pass votes for the map VIEWS the frame resembles,
        the top few are kept, and the real match runs only against rows from
        those views. The second pass sees a few hundred candidates from one
        part of the room -- the regime the descriptor was measured in.
        """
        import peak_descriptor as PD
        if self.src_view is None or not len(desc):
            return self.match(desc, ratio=ratio)
        qi, ti, _ = PD.match(desc, self.desc, ratio=wide, cross=False)
        if len(ti) < 5:
            return self.match(desc, ratio=ratio)
        votes = np.bincount(self.src_view[ti],
                            minlength=int(self.src_view.max()) + 1)
        top = np.argsort(-votes)[:top_views]
        top = top[votes[top] > 0]
        sel = np.where(np.isin(self.src_view, top))[0]
        if len(sel) < 50:
            return self.match(desc, ratio=ratio)
        q2, t2, d2 = PD.match(desc, self.desc[sel], ratio=ratio, cross=True)
        return q2, sel[t2], d2


def stats(path=DEFAULT_OUT):
    m = PeakMap(path)
    print(f"  rows        {len(m.points):,}")
    print(f"  landmarks   {len(np.unique(m.points, axis=0)):,}")
    print(f"  views/lmk   median {np.median(m.n_views):.0f}, "
          f"max {m.n_views.max()}")
    h = m.points @ m.up
    h -= h.min()
    for lo, hi in ((0, 0.4), (0.4, 0.8), (0.8, 1.2), (1.2, 1.6), (1.6, 3.0)):
        f = ((h >= lo) & (h < hi)).mean()
        print(f"    {lo:.1f}-{hi:.1f} m above floor: {f*100:5.1f}%")
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="gs_Idan_room_4.ply")
    ap.add_argument("--out", default=DEFAULT_OUT)
    ap.add_argument("--room-width", type=float, default=2.927)
    ap.add_argument("--room-height", type=float, default=2.65)
    ap.add_argument("--positions", type=int, default=16)
    ap.add_argument("--heights", type=float, nargs="+", default=[1.0, 1.6])
    ap.add_argument("--yaws", type=int, default=10)
    ap.add_argument("--pitches", type=float, nargs="+",
                    default=[-30.0, -12.0, 4.0])
    ap.add_argument("--components", type=int, default=500)
    ap.add_argument("--voxel", type=float, default=0.03)
    ap.add_argument("--min-views", type=int, default=3)
    ap.add_argument("--per-landmark", type=int, default=3)
    ap.add_argument("--stats", action="store_true")
    ap.add_argument("--work-dir", default=None,
                    help="where partial passes are checkpointed")
    ap.add_argument("--budget-sec", type=float, default=0.0,
                    help="stop the pass after this long and save; run again "
                         "to continue. 0 means run to completion")
    ap.add_argument("--scene-cache", default=None,
                    help="cache the parsed splat so repeated passes are cheap")
    ap.add_argument("--spot-limit", type=int, default=0,
                    help="use only the first N viewpoints (for a dense map "
                         "over part of the room)")
    a = ap.parse_args()
    if a.stats:
        return stats(a.out)
    build(a.model, a.out, a.room_width, a.room_height, n_pos=a.positions,
          heights=tuple(a.heights), yaws=a.yaws, pitches=tuple(a.pitches),
          components=a.components, voxel=a.voxel, min_views=a.min_views,
          per_landmark=a.per_landmark, work_dir=a.work_dir,
          budget_sec=a.budget_sec, scene_cache=a.scene_cache,
          spot_limit=a.spot_limit)
    return 0


if __name__ == "__main__":
    sys.exit(main())
