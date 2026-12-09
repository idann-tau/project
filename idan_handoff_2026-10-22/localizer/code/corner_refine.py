#!/usr/bin/env python3
"""
corner_refine.py - sharpen the tiny model's corners with plain geometry.

The tiny model works at 160x96, so its corners are only good to ~2-3 of its
pixels (15-90 px on the real frame) - enough to say WHERE the window is, not
enough for PnP (replay vs the line tracker: ~1 m, against 25 cm for YOLOE).
So: the network finds the object, geometry finds the edges. For each side of
the quad, take a narrow band around it in the full-resolution frame, keep the
edge pixels whose gradient is across the side, fit a line (robust), and
intersect neighbouring lines for the corners. A side that runs off the frame
keeps the network's corners. numpy + OpenCV, only the bands are processed, so
it is cheap enough for the Pi.
"""
from __future__ import annotations
import numpy as np, cv2


def _fit_side(gray_blur, gx, gy, mag, p, q, band, thr, dark_inside=False):
    """Line near segment p->q: edge pixels within +-band of it, gradient across it.
    dark_inside: keep only edges that get BRIGHTER going outwards - the outer
    edge of a dark window frame / TV against a light wall, not the blinds."""
    H, W = gray_blur.shape
    d = q - p
    L = float(np.hypot(*d))
    if L < 10:
        return None
    t = d / L
    nrm = np.array([-t[1], t[0]])
    # sample a grid of points along the side (skip the ends: corners are messy)
    s = np.linspace(0.12 * L, 0.88 * L, max(8, int(L / 3)))
    o = np.arange(-band, band + 1)
    pts = p[None, None, :] + s[:, None, None] * t[None, None, :] + o[None, :, None] * nrm[None, None, :]
    xi, yi = np.rint(pts[..., 0]).astype(int), np.rint(pts[..., 1]).astype(int)
    inside = (xi >= 1) & (xi < W - 1) & (yi >= 1) & (yi < H - 1)
    if inside.mean() < 0.6:
        return None                                   # mostly off the frame: keep the network's side
    xi, yi = np.clip(xi, 0, W - 1), np.clip(yi, 0, H - 1)
    m = mag[yi, xi] * inside
    d_in = gx[yi, xi] * nrm[0] + gy[yi, xi] * nrm[1]      # nrm points INTO the quad
    across = (-d_in if dark_inside else np.abs(d_in)) / (m + 1e-6)
    m = m * (across > 0.8)                            # gradient across the side (and the right way)
    # per sample position along the side: the strongest edge in the band
    k = m.argmax(1)
    best = m[np.arange(len(s)), k]
    ok = best > thr
    if ok.sum() < max(6, 0.35 * len(s)):
        return None
    P = pts[np.arange(len(s)), k][ok].astype(np.float32)
    vx, vy, x0, y0 = cv2.fitLine(P, cv2.DIST_HUBER, 0, 0.01, 0.01).ravel()
    return np.array([x0, y0]), np.array([vx, vy])


def _meet(a, b):
    (p1, d1), (p2, d2) = a, b
    A = np.array([d1, -d2]).T
    if abs(np.linalg.det(A)) < 1e-6:
        return None
    t = np.linalg.solve(A, p2 - p1)
    return p1 + t[0] * d1


def refine(frame, quad, band_frac=0.15, min_band=6, max_shift=0.12, dark_inside=False, report=False):
    """quad: 4x2 corners in screen order (TL, TR, BR, BL). Returns 4x2 (refined where possible).
    report=True: also how many of the 4 corners were actually found on image edges."""
    q = np.asarray(quad, float).reshape(4, 2)
    g = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
    x0, y0 = np.floor(q.min(0)).astype(int) - 40
    x1, y1 = np.ceil(q.max(0)).astype(int) + 40
    H, W = g.shape
    x0, y0, x1, y1 = max(0, x0), max(0, y0), min(W, x1), min(H, y1)
    roi = cv2.GaussianBlur(g[y0:y1, x0:x1], (5, 5), 0).astype(np.float32)
    gx = cv2.Sobel(roi, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(roi, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.hypot(gx, gy)
    thr = float(np.percentile(mag, 75))
    qq = q - [x0, y0]
    size = float(np.mean([np.linalg.norm(qq[i] - qq[(i + 1) % 4]) for i in range(4)]))
    band = max(min_band, int(band_frac * size))
    sides = [_fit_side(roi, gx, gy, mag, qq[i], qq[(i + 1) % 4], band, thr, dark_inside) for i in range(4)]
    out = q.copy()
    found = 0
    for i in range(4):                                # corner i is between side i-1 and side i
        a, b = sides[(i - 1) % 4], sides[i]
        if a is None or b is None:
            continue
        c = _meet(a, b)
        if c is None:
            continue
        c = c + [x0, y0]
        if np.linalg.norm(c - q[i]) < max_shift * size + band:   # do not wander off to another object
            out[i] = c
            found += 1
    return (out, found) if report else out
