"""
line_track.py - follow a locked pose with only a few straight lines in view.

The problem with following lines
--------------------------------
Their ICP (edge_fit.refine) solves all six numbers from the matched lines
alone. With twelve edges from three objects that is fine. With four edges -
the side of a window and the top of the wardrobe, say - some directions of
motion are simply not seen by those lines: slide the camera along them and
every line stays where it was. The solver then wanders in that direction,
and that wandering is the 40-80 cm tail we measured in "TRACK weak".

The fix: a motion prior
-----------------------
A hand-held drone does not teleport. Between two processed frames it moves
a few centimetres and turns a few degrees. So we solve for the pose that
best explains the lines AND stays close to where the camera was predicted
to be:

    minimise   sum over matched edges  (distance of projected endpoints
                                         to the image line, px)^2
             + |C - C_pred|^2 / pos_sigma^2  * px_sigma^2
             + |rot(R R_pred^T)|^2 / rot_sigma^2 * px_sigma^2

Directions the lines DO see are decided by the lines (many px residuals
outweigh the prior). Directions they do not see stay at the prediction
instead of drifting. With plenty of lines the prior changes almost nothing.

Roll and pitch get no special treatment - the drone is hand-held in these
videos, so they move freely like yaw; rot_sigma covers all three.
"""
from __future__ import annotations
import numpy as np, cv2


def _solve(res, x0, iters=15, huber=3.0, n_prior=6):
    """Small Gauss-Newton with Huber weights on the line residuals and a
    numeric Jacobian. Six unknowns, so this is cheap; no scipy needed."""
    x = np.array(x0, float)
    def cost(x):
        r = res(x); rl = r[:-n_prior]; a = np.abs(rl)
        h = np.where(a <= huber, 0.5 * rl**2, huber * (a - 0.5 * huber))
        return h.sum() + 0.5 * (r[-n_prior:]**2).sum()
    lam, c = 1e-3, cost(x)
    for _ in range(iters):
        r = res(x)
        J = np.empty((len(r), len(x)))
        for j in range(len(x)):
            d = np.zeros_like(x); d[j] = 1e-6
            J[:, j] = (res(x + d) - r) / 1e-6
        w = np.ones(len(r)); a = np.abs(r[:-n_prior])
        w[:-n_prior] = np.where(a <= huber, 1.0, huber / np.maximum(a, 1e-9))
        Jw = J * w[:, None]
        Hm = J.T @ Jw; g = Jw.T @ r
        while True:
            try:
                dx = -np.linalg.solve(Hm + lam * np.diag(np.diag(Hm) + 1e-9), g)
            except np.linalg.LinAlgError:
                return x
            xn = x + dx; cn = cost(xn)
            if cn < c:
                x, c, lam = xn, cn, max(lam / 3, 1e-7); break
            lam *= 4
            if lam > 1e6:
                return x
        if np.linalg.norm(dx) < 1e-7:
            break
    return x


def _proj_resid(rv, C, A, B, L, K, dist):
    R = cv2.Rodrigues(rv)[0]
    t = (-R @ C).reshape(3, 1)
    r = rv.reshape(3, 1)
    pa = cv2.projectPoints(A, r, t, K, dist)[0].reshape(-1, 2)
    pb = cv2.projectPoints(B, r, t, K, dist)[0].reshape(-1, 2)
    ra = np.einsum("ij,ij->i", pa, L[:, :2]) + L[:, 2]
    rb = np.einsum("ij,ij->i", pb, L[:, :2]) + L[:, 2]
    return np.concatenate([ra, rb])


def refine_prior(ef, A, B, R0, C0, R_pred, C_pred, K, dist, segs, W, H,
                 pos_sigma=0.04, rot_sigma_deg=8.0, px_sigma=2.0,
                 iters=4, gate0=30.0, min_edges=2):
    """ICP like edge_fit.refine, but each solve carries the motion prior.
    Returns (R, t, n_matched) or None."""
    R = np.array(R0, float); C = np.array(C0, float).ravel()
    Cp = np.asarray(C_pred, float).ravel(); Rp = np.asarray(R_pred, float)
    wC = px_sigma / pos_sigma
    wR = px_sigma / np.radians(rot_sigma_deg)
    n = 0
    for it in range(iters):
        gate = gate0 * (0.65 ** it)
        t = -R @ C
        Ac, Bc, _ = clip_edges(A, B, R, t, K, W, H)
        if len(Ac) < min_edges:
            break
        ms = ef.match(Ac, Bc, R, t, K, dist, segs, W, H,
                      max_dist=gate, max_ang=max(6.0, 14.0 - 2.0 * it))
        keep = [i for i, m in enumerate(ms) if m is not None]
        if len(keep) < min_edges:
            break
        L = np.array([ms[i]["line"] for i in keep])
        Ak, Bk = Ac[keep], Bc[keep]

        def res(p):
            rv, Cc = p[:3], p[3:]
            Rr = cv2.Rodrigues(rv)[0]
            dR = cv2.Rodrigues(Rr @ Rp.T)[0].ravel()
            return np.concatenate([_proj_resid(rv, Cc, Ak, Bk, L, K, dist),
                                   wC * (Cc - Cp), wR * dR])

        x0 = np.concatenate([cv2.Rodrigues(R)[0].ravel(), C])
        xs = _solve(res, x0)
        Rn = cv2.Rodrigues(xs[:3])[0]; Cn = xs[3:]
        if not np.all(np.isfinite(Cn)) or np.linalg.norm(Cn - C) > 0.5:
            break
        move = np.linalg.norm(Cn - C)
        R, C, n = Rn, Cn, len(keep)
        if move < 1e-4:
            break
    if n == 0:
        return None
    return R, -R @ C, n


# ── edges clipped to what the camera can actually see ───────────────
#
# Why: a model edge that runs out of the picture (the long side of the
# mattress, the top of the window when you are close) used to be projected
# from its two 3-D endpoints. Those endpoints are far outside the field of
# view, where the lens-distortion polynomial is meaningless (k3 = -0.19 on
# this camera blows up past the image corners), so the "projected edge" was
# a line through two garbage points - the long diagonals across the screen.
# Matching against that line pulls the pose the wrong way.
#
# So every edge is first cut to the part inside the view frustum (a little
# wider than the image, and at least 10 cm in front of the lens). The cut
# edge lies on the same 3-D line, so it constrains the pose exactly as the
# real edge does, but now it projects where the camera really sees it.

def view_planes(K, W, H, margin=0.10):
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    xl = (-margin * W - cx) / fx; xr = ((1 + margin) * W - cx) / fx
    yt = (-margin * H - cy) / fy; yb = ((1 + margin) * H - cy) / fy
    # each plane as n . X >= 0 in camera coordinates (plus near plane)
    return [np.array([1, 0, -xl]), np.array([-1, 0, xr]),
            np.array([0, 1, -yt]), np.array([0, -1, yb])]


def clip_edges(A, B, R, t, K, W, H, near=0.10, margin=0.10):
    """Returns (A2, B2, idx): the visible part of each edge, world coords,
    and the index of the original edge. Edges with nothing visible drop.
    Vectorised Liang-Barsky against the near plane and the 4 side planes."""
    t = np.asarray(t, float).ravel()
    A = np.asarray(A, float); B = np.asarray(B, float)
    Ac = A @ R.T + t; Bc = B @ R.T + t; D = Bc - Ac
    planes = np.array([[0, 0, 1.0]] + [list(p) for p in view_planes(K, W, H, margin)])
    offs = np.array([-near, 0, 0, 0, 0])
    fa = Ac @ planes.T + offs            # (n,5) value at A (>=0 inside)
    fd = D @ planes.T                    # (n,5) change along the edge
    lo = np.zeros(len(A)); hi = np.ones(len(A))
    with np.errstate(divide="ignore", invalid="ignore"):
        sgl = -fa / fd
    par = np.abs(fd) < 1e-12
    out = par & (fa < 0)
    enter = (~par) & (fd > 0); leave = (~par) & (fd < 0)
    lo = np.max(np.where(enter, sgl, 0.0), axis=1, initial=0.0)
    hi = np.min(np.where(leave, sgl, 1.0), axis=1, initial=1.0)
    ok = (~out.any(axis=1)) & (hi - lo > 1e-3)
    idx = np.flatnonzero(ok)
    if len(idx) == 0:
        return np.zeros((0, 3)), np.zeros((0, 3)), np.zeros(0, int)
    pa = Ac[idx] + lo[idx, None] * D[idx]; pb = Ac[idx] + hi[idx, None] * D[idx]
    return (pa - t) @ R, (pb - t) @ R, idx


def agreement(A, B, lab, R, t, K, dist, segs, W, H, min_len=50.0,
              max_ang=12.0, gate_px=25.0, stats=None):
    """The partner's edge_fit.agreement, on clipped edges.
    Returns (median px, [(label, px), ...])."""
    if segs is None or len(segs) == 0:
        return float("nan"), []
    t = np.asarray(t, float).ravel()
    A2, B2, idx = clip_edges(A, B, R, t, K, W, H, margin=0.0)
    if len(idx) == 0:
        return float("nan"), []
    mids = (segs[:, :2] + segs[:, 2:]) / 2
    dv = segs[:, 2:] - segs[:, :2]; lens = np.linalg.norm(dv, axis=1)
    dirs = dv / np.maximum(lens, 1e-9)[:, None]
    rv = cv2.Rodrigues(R)[0]
    pa = cv2.projectPoints(A2, rv, t.reshape(3, 1), K, dist)[0].reshape(-1, 2)
    pb = cv2.projectPoints(B2, rv, t.reshape(3, 1), K, dist)[0].reshape(-1, 2)
    rows = []
    st = {"expected": 0, "texture": 0}   # edges that SHOULD be found / lie on stripes
    for k, i in enumerate(idx):
        p0, p1 = pa[k], pb[k]
        L = float(np.linalg.norm(p1 - p0))
        if not np.isfinite(L) or L < min_len:
            continue
        st["expected"] += 1
        u = (p1 - p0) / L; nrm = np.array([-u[1], u[0]]); off = float(nrm @ p0)
        perp = np.abs(mids @ nrm - off)
        ang = np.degrees(np.arccos(np.clip(np.abs(dirs @ u), 0, 1)))
        along = (mids - p0) @ u
        ok = (ang < max_ang) & (lens > 40) & (along > -0.2 * L) & (along < 1.2 * L)
        d = float(perp[ok].min()) if ok.any() else float("inf")
        if d <= gate_px:
            # Louvres, tiles, a striped blanket: many parallel lines inside the
            # gate will "support" any edge laid across them. If three or more
            # separate parallel lines sit within the gate, this is texture, not
            # the edge - it is no evidence either way.
            offs = np.sort((mids[ok] @ nrm - off)[perp[ok] <= gate_px])
            distinct = 1 + int(np.sum(np.diff(offs) > 4.0)) if len(offs) else 0
            if distinct >= 3:
                st["texture"] += 1
                continue
            rows.append((lab[i], d))
    fin = [v for _, v in rows]
    if stats is not None:
        stats.update(st)
    agreement.expected = st["expected"]          # kept for old callers (single thread only)
    return (float(np.median(fin)) if fin else float("nan")), rows


def project_visible(A, B, R, t, K, dist, W, H):
    """For drawing: [(edge index, p0, p1)] of the part of each edge in view."""
    t = np.asarray(t, float).ravel()
    A2, B2, idx = clip_edges(A, B, R, t, K, W, H, margin=0.02)
    if len(idx) == 0:
        return []
    rv = cv2.Rodrigues(R)[0]
    pa = cv2.projectPoints(A2, rv, t.reshape(3, 1), K, dist)[0].reshape(-1, 2)
    pb = cv2.projectPoints(B2, rv, t.reshape(3, 1), K, dist)[0].reshape(-1, 2)
    return [(int(i), pa[k], pb[k]) for k, i in enumerate(idx)
            if np.isfinite(pa[k]).all() and np.isfinite(pb[k]).all()]
