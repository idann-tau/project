#!/usr/bin/env python3
"""
peak_descriptor.py — describe a fitted 2D Gaussian by the arrangement of the
Gaussians around it.

Why a new descriptor
--------------------
`match_to_projection` associates each image peak with the model Gaussian
nearest to where the CURRENT pose predicts it. The correspondences are
therefore produced by the pose being solved for, and PnP hands the prior
straight back:

    prior off by  0 / 5 / 20 / 40 cm   ->   pose returned  3.0 / 7.5 / 21.5 / 41.5 cm

To break that loop the correspondence has to come from the image itself. The
first attempt (`gaussian_descriptors.py`) built a descriptor from a peak's k
nearest neighbours, listed in distance order, plus their colours. It matched
near-randomly. The reason is structural rather than a tuning problem: a raw
k-NN LIST is brittle. Drop one neighbour -- and the fit drops and adds
neighbours constantly between views -- and every entry after it shifts by one
slot, so the vector changes completely although the scene did not.

`peak_repeatability.py` then established that the peaks themselves are fine:

    baseline   20 cm  ->  35.7% of peaks recur within 2 cm, 78.1% within 5 cm
    rotation   10 deg ->  44.5% within 2 cm

That is ordinary detector-grade repeatability. So the shared structure the
descriptor needs is present, and the list encoding was throwing it away.

The encoding used here
----------------------
A soft log-polar histogram -- the shape-context idea, over Gaussians instead
of edge points. A neighbour contributes to a spatial BIN, not to a slot, so a
missing or extra neighbour perturbs one bin slightly instead of permuting the
whole vector. That is the specific property the previous attempt lacked.

  scale        rho = median distance to the nearest `k_scale` peaks, and the
               neighbourhood is 3*rho. Distances divided by rho, so the
               descriptor does not change when the camera moves closer.

  orientation  the direction from the peak to the amplitude-weighted centroid
               of its neighbourhood. Computed from the Gaussian ensemble, not
               from image gradients. It is a real direction rather than an
               axis, so unlike the major axis of the peak's own covariance it
               carries no 180-degree ambiguity, and it stays defined when the
               peak is nearly isotropic (which most are).

  bins         3 radial x 8 angular = 24, bilinear soft assignment in
               (log r, angle) so a neighbour sitting on a boundary does not
               flip between bins.

  per bin      summed amplitude, plus amplitude-weighted mean colour.
               24 x 4 = 96 dimensions.

  normalise    L2, clip at 0.2, L2 again -- Lowe's contrast trick, which stops
               one very bright neighbour from dominating.

Everything is computed from the output of `image_gaussians.fit_image_gaussians`
alone: centres, amplitudes, colours. No gradients, no scale-space extrema, no
SIFT.

    python3 peak_descriptor.py --selftest --model gs_Idan_room_4.ply
"""

from __future__ import annotations

import argparse
import os
import sys

import numpy as np

N_RADIAL = 3
N_ANGULAR = 8
N_BINS = N_RADIAL * N_ANGULAR
DIM = N_BINS * 4          # amplitude + 3 colour channels per bin


def _shape_features(cov, eps=1e-9):
    """
    Size, elongation and axis direction of each fitted 2D Gaussian.

    This is information the fit already produces and the first version of the
    descriptor discarded. Danny's instruction is to approximate the image
    with 2D Gaussians; a Gaussian is a centre AND a covariance, so using only
    the centres throws away half of what was computed. Returned as
    (sigma, eccentricity, axis_angle).
    """
    a = cov[:, 0, 0]
    b = cov[:, 0, 1]
    d = cov[:, 1, 1]
    tr = a + d
    det = np.maximum(a * d - b * b, eps)
    disc = np.sqrt(np.maximum(tr * tr / 4.0 - det, 0.0))
    l1 = tr / 2.0 + disc
    l2 = np.maximum(tr / 2.0 - disc, eps)
    sigma = np.sqrt(np.sqrt(np.maximum(l1 * l2, eps)))
    ecc = (l1 - l2) / np.maximum(l1 + l2, eps)
    theta = 0.5 * np.arctan2(2.0 * b, a - d)     # major axis, mod pi
    return sigma, ecc, theta


def describe(uv, amp, colors, cov=None, k_scale=12, reach=3.0, eps=1e-9):
    """
    One 96-D descriptor per peak.

    uv      (N,2)  peak centres in pixels
    amp     (N,)   peak amplitudes
    colors  (N,3)  colour at each peak, 0..1

    Identical code runs on the camera image and on a render of the model --
    that symmetry is required, since the two sides have to end up comparable.
    """
    uv = np.asarray(uv, float)
    n = len(uv)
    use_shape = cov is not None
    dim = DIM + (N_BINS * 3 + 3 if use_shape else 0)
    out = np.zeros((n, dim), np.float32)
    if n < k_scale + 2:
        return out
    if use_shape:
        sig_all, ecc_all, th_all = _shape_features(np.asarray(cov, float))
    amp = np.asarray(amp, float)
    C = np.asarray(colors, float)
    if C.ndim == 1:
        C = np.repeat(C[:, None], 3, axis=1)

    D = np.linalg.norm(uv[:, None, :] - uv[None, :, :], axis=2)
    np.fill_diagonal(D, np.inf)
    part = np.partition(D, k_scale, axis=1)[:, :k_scale]
    rho = np.median(part, axis=1)                     # local scale, in pixels
    rho = np.maximum(rho, 1.0)

    for i in range(n):
        R = reach * rho[i]
        near = np.where((D[i] < R) & np.isfinite(D[i]))[0]
        if len(near) < 4:
            continue
        d = uv[near] - uv[i]
        r = D[i, near] / rho[i]                       # scale-free radius
        w = np.maximum(amp[near], 0.0)

        # Orientation: towards the amplitude-weighted centre of mass.
        cm = (w[:, None] * d).sum(0) / max(w.sum(), eps)
        if np.linalg.norm(cm) < 1e-6:
            cm = d.mean(0)
            if np.linalg.norm(cm) < 1e-6:
                continue
        th0 = np.arctan2(cm[1], cm[0])

        ang = (np.arctan2(d[:, 1], d[:, 0]) - th0) % (2 * np.pi)

        # Soft assignment. Radial position is logarithmic so that near
        # neighbours, which are the better-localised ones, get finer bins.
        fr = np.log1p(r) / np.log1p(reach) * N_RADIAL - 0.5
        fa = ang / (2 * np.pi) * N_ANGULAR

        r0 = np.floor(fr).astype(int)
        a0 = np.floor(fa).astype(int)
        wr = fr - r0
        wa = fa - a0

        nch = 4 + (3 if use_shape else 0)
        extra = None
        if use_shape:
            # Size relative to the local scale, so it survives the camera
            # moving closer; elongation; and axis direction measured against
            # the neighbourhood's own orientation, doubled because a Gaussian
            # axis has no head or tail.
            rel = np.log(np.maximum(sig_all[near], eps) / rho[i])
            dth = 2.0 * (th_all[near] - th0)
            extra = (rel, np.cos(dth) * ecc_all[near],
                     np.sin(dth) * ecc_all[near])
        hist = np.zeros((N_RADIAL, N_ANGULAR, nch))
        for dr in (0, 1):
            rb = r0 + dr
            valid = (rb >= 0) & (rb < N_RADIAL)
            if not valid.any():
                continue
            cr = (wr if dr else 1.0 - wr)
            for da in (0, 1):
                ab = (a0 + da) % N_ANGULAR
                ca = (wa if da else 1.0 - wa)
                ww = w * cr * ca * valid
                np.add.at(hist[:, :, 0], (rb[valid], ab[valid]), ww[valid])
                for ch in range(3):
                    np.add.at(hist[:, :, 1 + ch], (rb[valid], ab[valid]),
                              (ww * C[near, ch])[valid])
                if use_shape:
                    for j, e in enumerate(extra):
                        np.add.at(hist[:, :, 4 + j], (rb[valid], ab[valid]),
                                  (ww * e)[valid])

        # Colour bins hold amplitude-weighted sums; divide to get the mean so
        # that a bin's colour does not also encode how bright it is (the
        # amplitude channel already says that).
        tot = np.maximum(hist[:, :, 0:1], eps)
        hist[:, :, 1:] /= tot

        v = hist.reshape(-1)
        if use_shape:
            # The peak's own shape, which no bin carries.
            v = np.concatenate([v, [np.log(max(sig_all[i], eps) / rho[i]),
                                    ecc_all[i] * np.cos(2 * (th_all[i] - th0)),
                                    ecc_all[i] * np.sin(2 * (th_all[i] - th0))]])
        nrm = np.linalg.norm(v)
        if nrm < eps:
            continue
        v = v / nrm
        np.clip(v, -0.2, 0.2, out=v)
        nrm = np.linalg.norm(v)
        if nrm < eps:
            continue
        out[i] = (v / nrm).astype(np.float32)
    return out


def match(dq, dt, ratio=0.85, cross=True, chunk=4096):
    """
    Nearest descriptor with Lowe's ratio test, by cosine distance.

    Descriptors are unit norm, so ||a-b||^2 = 2 - 2 a.b and one matmul ranks
    everything. Returns (query_idx, train_idx, distance).

    `cross` additionally requires the match to be mutual: b must also pick a
    as its own best match. Measured on 15 cm baseline pairs, scored against
    3D truth:

        ratio  cross   matches   precision
        0.75   no          39      25.9%
        0.75   yes         18      35.5%
        0.85   no         106      18.9%
        0.85   yes         40      28.7%     <- default
        0.90   yes         62      24.8%

    Chance is 1.1%. The default trades some precision for keeping enough
    matches that RANSAC has material to work with -- 40 matches at 28.7% is
    about 11 correct, and a 3-point sample is then all-correct 2.4% of the
    time, so a few hundred iterations suffice.
    """
    if not len(dq) or not len(dt):
        z = np.zeros(0, int)
        return z, z, np.zeros(0)
    if cross:
        qi, ti, dd = match(dq, dt, ratio, cross=False, chunk=chunk)
        if not len(qi):
            return qi, ti, dd
        bq, bt, _ = match(dt, dq, ratio, cross=False, chunk=chunk)
        back = {}
        for a, b in zip(bq, bt):
            back[int(a)] = int(b)
        keep = [i for i in range(len(qi)) if back.get(int(ti[i]), -1) == int(qi[i])]
        keep = np.asarray(keep, int)
        return qi[keep], ti[keep], dd[keep]
    qi, ti, dd = [], [], []
    for a in range(0, len(dq), chunk):
        b = min(a + chunk, len(dq))
        sim = dq[a:b] @ dt.T
        if sim.shape[1] < 2:
            continue
        idx = np.argpartition(-sim, 1, axis=1)[:, :2]
        s = np.take_along_axis(sim, idx, axis=1)
        order = np.argsort(-s, axis=1)
        idx = np.take_along_axis(idx, order, axis=1)
        s = np.take_along_axis(s, order, axis=1)
        d1 = np.sqrt(np.maximum(2 - 2 * s[:, 0], 0))
        d2 = np.sqrt(np.maximum(2 - 2 * s[:, 1], 0))
        ok = d1 < ratio * np.maximum(d2, 1e-9)
        w = np.where(ok)[0]
        qi.append(w + a)
        ti.append(idx[w, 0])
        dd.append(d1[w])
    if not qi:
        z = np.zeros(0, int)
        return z, z, np.zeros(0)
    return np.concatenate(qi), np.concatenate(ti), np.concatenate(dd)


def selftest(model="gs_Idan_room_4.ply", room_width=2.927, room_height=2.65,
             components=500, width=320, height=240, trials=5,
             baseline=0.15, seed=11, compare_old=True):
    """
    Match precision, scored against 3D truth rather than against a pose.

    Two views separated by `baseline`. Both are fit, described and matched. A
    match is CORRECT if the two peaks lift, through their own z-buffers, to
    within 5 cm of each other in the world -- which is the tolerance at which
    `peak_repeatability.py` measured 78% of peaks to recur, so it is the
    honest ceiling here, not a lenient one.

    The old k-NN-list descriptor is run on the identical peaks for contrast,
    so the comparison isolates the encoding.
    """
    import cv2
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from gaussian_tracker import GaussianMap
    from gaussian_features import load_gaussians, covariances
    from render_compare import pose_looking
    from image_gaussians import fit_image_gaussians
    from peak_repeatability import lift_peaks
    import splat_render as SR

    gm = GaussianMap(model, verbose=False, room_width=room_width,
                     room_height=room_height)
    g = load_gaussians(model, verbose=False)
    s = gm.scale
    c0 = np.median(g["means"], axis=0)
    rr = np.linalg.norm(g["means"] - c0, axis=1)
    core = rr <= np.percentile(rr, 90.0)
    gg = {k: v[core] for k, v in g.items()}
    gg["means"] = gg["means"] * s
    gg["scales"] = gg["scales"] * s
    cov3 = covariances(gg, None)

    K = np.array([[0.75 * width, 0, width / 2],
                  [0, 0.75 * width, height / 2], [0, 0, 1.0]])
    spots = gm.free_positions(n_pos=25)
    rng = np.random.default_rng(seed)

    def view(R, t):
        col, mask, z = SR.render_u8(gg["means"], cov3, gg["colors"],
                                    gg["opacity"], R, t, K, width, height,
                                    gray=False)
        if col is None or mask.mean() < 0.2:
            return None
        gray = cv2.cvtColor(col, cv2.COLOR_BGR2GRAY)
        f = fit_image_gaussians(gray, max_components=components)
        if len(f["uv"]) < 30:
            return None
        uv = f["uv"]
        xi = np.clip(uv[:, 0].astype(int), 0, width - 1)
        yi = np.clip(uv[:, 1].astype(int), 0, height - 1)
        icol = col[yi, xi].astype(float)[:, ::-1] / 255.0     # BGR -> RGB
        p3, ok = lift_peaks(uv, z, mask, K, R, t)
        return uv[ok], f["amp"][ok], icol[ok], p3

    print(f"[desc] {model}  baseline {baseline*100:.0f} cm, "
          f"{components} components")
    print("\n trial | peaks | matches |  new precision | old precision")
    print(" " + "-" * 60)
    newp, oldp, nm = [], [], []
    for i in range(trials):
        p = spots[rng.integers(len(spots))]
        yaw = float(rng.uniform(0, 360))
        R0, t0 = pose_looking(p, gm.up, yaw, -8.0)
        A = view(R0, t0)
        if A is None:
            continue
        right = R0.T @ np.array([1.0, 0.0, 0.0])
        R1, t1 = pose_looking(p + right * baseline, gm.up, yaw, -8.0)
        B = view(R1, t1)
        if B is None:
            continue
        uvA, ampA, colA, p3A = A
        uvB, ampB, colB, p3B = B

        da = describe(uvA, ampA, colA)
        db = describe(uvB, ampB, colB)
        qi, ti, _ = match(da, db)
        if len(qi) < 5:
            print(f"  {i:4d} | {len(uvA):5d} | {len(qi):7d} | too few")
            continue
        err = np.linalg.norm(p3A[qi] - p3B[ti], axis=1)
        pr = float((err < 0.05).mean())
        newp.append(pr)
        nm.append(len(qi))

        po = float("nan")
        if compare_old:
            try:
                from gaussian_descriptors import describe as old_desc, match as old_match
                oa = old_desc(uvA, colA)
                ob = old_desc(uvB, colB)
                oq, ot = old_match(oa, ob, p3B)
                if len(oq) >= 5:
                    eo = np.linalg.norm(p3A[oq] - p3B[ot], axis=1)
                    po = float((eo < 0.05).mean())
                    oldp.append(po)
            except Exception:
                pass
        print(f"  {i:4d} | {len(uvA):5d} | {len(qi):7d} | {pr*100:12.1f}% | "
              f"{po*100:11.1f}%", flush=True)

    if newp:
        print(f"\n  new descriptor: {np.mean(newp)*100:.1f}% precision, "
              f"{np.mean(nm):.0f} matches per pair")
    if oldp:
        print(f"  old descriptor: {np.mean(oldp)*100:.1f}% precision")
    print("  RANSAC needs roughly 20% to place a pose reliably.")
    return newp, oldp


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--model", default="gs_Idan_room_4.ply")
    ap.add_argument("--room-width", type=float, default=2.927)
    ap.add_argument("--room-height", type=float, default=2.65)
    ap.add_argument("--components", type=int, default=500)
    ap.add_argument("--baseline", type=float, default=0.15)
    ap.add_argument("--trials", type=int, default=5)
    a = ap.parse_args()
    if a.selftest:
        selftest(a.model, a.room_width, a.room_height, a.components,
                 trials=a.trials, baseline=a.baseline)
        return 0
    ap.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
