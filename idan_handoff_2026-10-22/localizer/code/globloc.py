"""
globloc.py - where am I, from ONE frame, with no start position and no
complete rectangle in view. Works on partial straight lines.

How
---
1. ROTATION from the room's own straight lines. Almost every edge in a room
   runs along one of three perpendicular directions (walls, wardrobe, window
   frames). Parallel lines meet at vanishing points, and three vanishing
   points ARE the camera's rotation - up to which axis is which, so a few
   candidates (the partner's vp_init.py does this part, unchanged).
2. POSITION by sliding the camera through the room with that rotation
   fixed. Every model edge is sampled every few cm; for each candidate
   position all samples are projected at once (numpy, no Python loop over
   poses) and looked up in a distance map of the image lines OF THE SAME
   DIRECTION. Score = samples that land on a line, minus a penalty for
   samples that should be visible and land on nothing.
3. The best few are pulled onto the lines (line_track.refine_prior) and
   kept only if the full agreement test passes.

Louvres / stripes: line segments that sit in a stack of 3+ close parallel
neighbours are texture, not structure - they are removed before anything
else sees them (that is what made a wardrobe 'fit' a window blind).
"""
from __future__ import annotations
import math, time
import numpy as np, cv2

N_BINS = 12            # orientation bins over 180 deg
TRUNC = 20.0           # px, distance maps are truncated here
INLIER = 4.0           # px, a sample this close to a same-direction line counts


def texture_mask(segs, ang_tol=5.0, gap=(3.0, 40.0), min_nb=3):
    """True for segments that are part of a stripe pattern."""
    if segs is None or len(segs) == 0:
        return np.zeros(0, bool)
    p0, p1 = segs[:, :2], segs[:, 2:]
    d = p1 - p0; L = np.linalg.norm(d, axis=1) + 1e-9; u = d / L[:, None]
    ang = np.degrees(np.arctan2(u[:, 1], u[:, 0])) % 180
    mid = (p0 + p1) / 2
    n = len(segs); out = np.zeros(n, bool)
    for i in range(n):
        da = np.abs(ang - ang[i]); da = np.minimum(da, 180 - da)
        nrm = np.array([-u[i, 1], u[i, 0]])
        off = np.abs((mid - mid[i]) @ nrm)
        along = np.abs((mid - mid[i]) @ u[i])
        nb = (da < ang_tol) & (off > gap[0]) & (off < gap[1]) & (along < 0.6 * (L + L[i]) / 2)
        nb[i] = False
        out[i] = nb.sum() >= min_nb
    return out


def oriented_dt(segs, W, H):
    """One distance map per orientation bin, from segments within +-1 bin."""
    p0, p1 = segs[:, :2], segs[:, 2:]
    ang = np.degrees(np.arctan2(p1[:, 1] - p0[:, 1], p1[:, 0] - p0[:, 0])) % 180
    b = (ang / (180 / N_BINS)).astype(int) % N_BINS
    maps = []
    for k in range(N_BINS):
        sel = (np.abs(((b - k + N_BINS // 2) % N_BINS) - N_BINS // 2) <= 1)
        img = np.full((H, W), 255, np.uint8)
        for s in segs[sel]:
            cv2.line(img, (int(round(s[0])), int(round(s[1]))), (int(round(s[2])), int(round(s[3]))), 0, 1)
        dt = cv2.distanceTransform(img, cv2.DIST_L2, 3)
        maps.append(np.minimum(dt, TRUNC).astype(np.float32))
    return np.stack(maps)           # (N_BINS, H, W)


class GlobalLocalizer:
    def __init__(self, A, B, room, sample_m=0.06):
        P, D = [], []
        for a, b in zip(np.asarray(A, float), np.asarray(B, float)):
            v = b - a; L = np.linalg.norm(v)
            if L < 1e-6:
                continue
            n = max(2, int(L / sample_m))
            t = (np.arange(n) + 0.5) / n
            P.append(a + np.outer(t, v)); D.append(np.repeat((v / L)[None], n, 0))
        self.P = np.concatenate(P); self.D = np.concatenate(D)
        self.room = room                # (L, W, H)

    def grid(self, step=0.15, z=(0.3, 1.8), z_step=0.2, margin=0.2):
        L, W, _ = self.room
        xs = np.arange(margin, L - margin + 1e-9, step)
        ys = np.arange(margin, W - margin + 1e-9, step)
        zs = np.arange(z[0], z[1] + 1e-9, z_step)
        return np.stack(np.meshgrid(xs, ys, zs, indexing="ij"), -1).reshape(-1, 3)

    def score(self, R, Cs, K, dtm, W, H, miss_w=0.35, batch=192):
        """Vectorised score of every camera centre in Cs for rotation R."""
        fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
        Pc0 = self.P @ R.T                       # (N,3) rotated, before translation
        Dc = self.D @ R.T
        out = np.empty(len(Cs)); nin = np.empty(len(Cs), int); nvis = np.empty(len(Cs), int)
        for s in range(0, len(Cs), batch):
            C = Cs[s:s + batch]
            Xc = Pc0[None] - (C @ R.T)[:, None]          # (b,N,3)
            z = Xc[..., 2]
            vis = z > 0.15
            zs = np.where(vis, z, 1.0)
            u = fx * Xc[..., 0] / zs + cx; v = fy * Xc[..., 1] / zs + cy
            vis &= (u >= 2) & (u < W - 2) & (v >= 2) & (v < H - 2)
            # projected direction of the edge at each sample
            X2 = Xc + 0.03 * Dc[None]
            z2 = np.where(X2[..., 2] > 0.05, X2[..., 2], 1.0)
            du = fx * X2[..., 0] / z2 + cx - u; dv = fy * X2[..., 1] / z2 + cy - v
            ang = np.degrees(np.arctan2(dv, du)) % 180
            bins = (ang / (180 / N_BINS)).astype(int) % N_BINS
            ui = np.clip(u, 0, W - 1).astype(int); vi = np.clip(v, 0, H - 1).astype(int)
            d = dtm[bins, vi, ui]
            inl = vis & (d < INLIER)
            ni = inl.sum(1); nv = vis.sum(1)
            out[s:s + len(C)] = ni - miss_w * (nv - ni)
            nin[s:s + len(C)] = ni; nvis[s:s + len(C)] = nv
        return out, nin, nvis

    def candidates(self, segs, K, W, H, rots, top=12, step=0.15, fine=True):
        dtm = oriented_dt(segs, W, H)
        G = self.grid(step=step)
        res = []
        for R in rots:
            sc, ni, nv = self.score(R, G, K, dtm, W, H)
            order = np.argsort(-sc)[:top]
            for i in order:
                res.append((sc[i], R, G[i], ni[i], nv[i]))
        res.sort(key=lambda r: -r[0])
        res = res[:top]
        if fine:                                    # local 5 cm refinement of each
            off = np.stack(np.meshgrid(*[np.array([-0.07, 0, 0.07])] * 3, indexing="ij"), -1).reshape(-1, 3)
            better = []
            for s, R, C, _, _ in res:
                Cs = C[None] + off
                sc, ni, nv = self.score(R, Cs, K, dtm, W, H)
                j = int(np.argmax(sc)); better.append((sc[j], R, Cs[j], ni[j], nv[j]))
            res = sorted(better, key=lambda r: -r[0])
        return res


def up_in_camera(segs, K, max_tilt_deg=30.0):
    """World 'up' in camera coordinates, from the near-vertical lines (they
    meet at the vertical vanishing point). None if there are too few."""
    p0, p1 = segs[:, :2], segs[:, 2:]
    d = p1 - p0; L = np.linalg.norm(d, axis=1)
    ang = np.degrees(np.arctan2(np.abs(d[:, 1]), np.abs(d[:, 0])))   # 90 = vertical
    sel = (ang > 90 - max_tilt_deg) & (L > 30)
    if sel.sum() < 3:
        return None
    Kinv = np.linalg.inv(K)
    h0 = np.c_[p0[sel], np.ones(sel.sum())] @ Kinv.T
    h1 = np.c_[p1[sel], np.ones(sel.sum())] @ Kinv.T
    n = np.cross(h0, h1); n /= np.linalg.norm(n, axis=1)[:, None]      # line normals (calibrated)
    w = L[sel]
    # the vertical direction is orthogonal to every line normal: smallest
    # singular vector of the weighted normals, with one robust re-weighting
    v = None
    for _ in range(3):
        _, _, Vt = np.linalg.svd(n * w[:, None]); v = Vt[-1]
        r = np.abs(n @ v); w = L[sel] / (1.0 + (r / 0.02) ** 2)
    up = -v if v[1] > 0 else v           # camera y points down, so up has y < 0
    tilt = np.degrees(np.arccos(np.clip(-up[1], -1, 1)))
    return up if tilt < max_tilt_deg else None


def level_R(yaw_deg, up_cam=None):
    """world->camera rotation for a camera looking along yaw, tilted so that
    world up appears as up_cam (pitch and roll from the vertical lines)."""
    y = math.radians(yaw_deg)
    f = np.array([math.cos(y), math.sin(y), 0.0]); r = np.cross(f, [0, 0, 1.0]); dn = np.cross(f, r)
    R0 = np.vstack([r, dn, f])
    if up_cam is None:
        return R0
    a = np.array([0.0, -1.0, 0.0]); b = up_cam / np.linalg.norm(up_cam)
    v = np.cross(a, b); c = float(a @ b)
    if np.linalg.norm(v) < 1e-9:
        return R0
    vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    Rt = np.eye(3) + vx + vx @ vx / (1 + c)
    return Rt @ R0


def soft_score(gl, R, Cs, K, dtm, W, H, tol=12.0, miss_w=0.25, sub=2):
    """Coarse-search score: forgiving (a pose 20 cm / 8 deg off still scores)."""
    P, D = gl.P[::sub], gl.D[::sub]
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    Xc = (P @ R.T)[None] - (Cs @ R.T)[:, None]
    z = Xc[..., 2]; vis = z > 0.15; zs = np.where(vis, z, 1.0)
    u = fx * Xc[..., 0] / zs + cx; v = fy * Xc[..., 1] / zs + cy
    vis &= (u >= 2) & (u < W - 2) & (v >= 2) & (v < H - 2)
    X2 = Xc + 0.03 * (D @ R.T)[None]; z2 = np.where(X2[..., 2] > 0.05, X2[..., 2], 1.0)
    ang = np.degrees(np.arctan2(fy * X2[..., 1] / z2 + cy - v, fx * X2[..., 0] / z2 + cx - u)) % 180
    bins = (ang / (180 / N_BINS)).astype(int) % N_BINS
    d = dtm[bins, np.clip(v, 0, H - 1).astype(int), np.clip(u, 0, W - 1).astype(int)]
    good = np.where(vis, np.clip(1.0 - d / tol, 0, 1), 0).sum(1)
    nv = vis.sum(1)
    return good - miss_w * (nv - good), nv


def search_yaw(gl, S, K, W, H, up, yaw_step=10, xy_step=0.25, zs=(0.5, 0.9, 1.3, 1.7),
               top=40, min_vis=40, per_yaw=6, yaws=None):
    """No vanishing point needed for yaw: try every heading, coarse grid."""
    dtm = oriented_dt(S, W, H)
    L, Wr, _ = gl.room
    xs = np.arange(0.25, L - 0.2, xy_step); ys = np.arange(0.25, Wr - 0.2, xy_step)
    G = np.stack(np.meshgrid(xs, ys, np.array(zs), indexing="ij"), -1).reshape(-1, 3)
    res = []
    for yaw in (range(0, 360, yaw_step) if yaws is None else yaws):
        R = level_R(yaw, up)
        sc, nv = soft_score(gl, R, G, K, dtm, W, H)
        sc = np.where(nv >= min_vis // 2, sc, -1e9)
        for i in np.argsort(-sc)[:per_yaw]:
            res.append((sc[i], yaw, G[i]))
    res.sort(key=lambda r: -r[0])
    res = res[:top]
    # local polish: +-5 deg, +-12 cm, with the finer score
    out = []
    off = np.stack(np.meshgrid(*[np.array([-0.12, 0.0, 0.12])] * 3, indexing="ij"), -1).reshape(-1, 3)
    for s0, yaw, C in res:
        best = None
        for dy in (-5, 0, 5):
            R = level_R(yaw + dy, up)
            sc, ni, nv = gl.score(R, C[None] + off, K, dtm, W, H)
            j = int(np.argmax(sc))
            if best is None or sc[j] > best[0]:
                best = (sc[j], R, (C[None] + off)[j], ni[j], nv[j])
        out.append(best)
    out.sort(key=lambda r: -r[0])
    return out


def locate(gl, segs, K, dist, W, H, refine_fn, accept_fn, vp, top=40, verbose=False):
    """Full pipeline on one frame. Returns (best dict or None, info)."""
    t0 = time.time()
    tex = texture_mask(segs)
    S = segs[~tex] if len(segs) else segs
    info = {"segments": len(segs), "texture": int(tex.sum())}
    if len(S) < 8:
        info["why"] = "too few lines"; return None, info
    up = up_in_camera(S, K)
    info["up"] = "from lines" if up is not None else "assumed level"
    cands = search_yaw(gl, S, K, W, H, up)
    info["search_ms"] = (time.time() - t0) * 1000
    best = None
    for s, R, C, ni, nv in cands[:top]:
        r = refine_fn(R, C, S)
        if r is None:
            continue
        ok, r = accept_fn(r)
        if not ok:
            continue
        r["gscore"] = float(s)
        if best is None or (len(r["sup"]), -r["px"]) > (len(best["sup"]), -best["px"]):
            best = r
    info["total_ms"] = (time.time() - t0) * 1000
    return best, info
