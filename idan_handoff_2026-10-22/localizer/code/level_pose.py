#!/usr/bin/env python3
"""
level_pose.py - the camera is level: solve only x, y, z and heading.

Flight 09.12 18:25 (Pi Zero, tiny model): every position said z ~0.68 m and
pitch +12 deg, while the pictures show the camera ABOVE the headboard (1.12 m).
Four corners of one window cannot tell "higher and level" from "lower and
looking up": 12 deg at 2.8 m is 0.6 m of height. The Neo's gimbal holds the
camera level, so here the pitch is fixed (gimbal_pitch, default 0) and roll 0,
and the pose is fitted with 4 unknowns instead of 6.
"""
from __future__ import annotations
import math
import numpy as np, cv2


def R_level(yaw_deg, pitch_deg=0.0):
    y, p = math.radians(yaw_deg), math.radians(pitch_deg)
    f = np.array([math.cos(p) * math.cos(y), math.cos(p) * math.sin(y), math.sin(p)])
    r = np.cross(f, [0.0, 0.0, 1.0]); r /= np.linalg.norm(r)
    d = np.cross(f, r)
    return np.array([r, d, f])                      # world -> camera rows: right, down, forward


def _res(p, P, q, K, dist, pitch):
    R = R_level(p[0], pitch)
    t = -R @ p[1:4]
    pr = cv2.projectPoints(P, cv2.Rodrigues(R)[0], t.reshape(3, 1), K, dist)[0].reshape(-1, 2)
    return (pr - q).ravel()


def solve_level(q, P, K, dist, C0, yaw0, pitch=0.0, iters=12):
    """q: Nx2 image corners, P: Nx3 their room points. -> (C, R, yaw, rms px) or None."""
    q = np.asarray(q, float).reshape(-1, 2); P = np.asarray(P, float).reshape(-1, 3)
    p = np.array([yaw0, *np.asarray(C0, float).ravel()], float)
    steps = np.array([0.2, 0.005, 0.005, 0.005])
    lam = 1e-3
    r = _res(p, P, q, K, dist, pitch); cost = float(r @ r)
    for _ in range(iters):
        J = np.empty((r.size, 4))
        for k in range(4):
            dp = np.zeros(4); dp[k] = steps[k]
            J[:, k] = (_res(p + dp, P, q, K, dist, pitch) - r) / steps[k]
        H = J.T @ J; g = J.T @ r
        for _ in range(6):
            try:
                dx = -np.linalg.solve(H + lam * np.diag(np.diag(H) + 1e-9), g)
            except np.linalg.LinAlgError:
                return None
            pn = p + dx
            rn = _res(pn, P, q, K, dist, pitch); cn = float(rn @ rn)
            if cn < cost:
                p, r, cost, lam = pn, rn, cn, lam * 0.3
                break
            lam *= 10
        else:
            break
        if np.abs(dx).max() < 1e-4:
            break
    if not np.all(np.isfinite(p)):
        return None
    R = R_level(p[0], pitch)
    return p[1:4].copy(), R, float(((p[0] + 180) % 360) - 180), float(np.sqrt(cost / (r.size / 2)))
