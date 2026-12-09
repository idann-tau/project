#!/usr/bin/env python3
"""
context_loc.py - do not be lost: the room model says what MUST be in view.

The tiny network knows only windows. But the room is known: after the window
above the bed, turning right brings the picture, then the wardrobe, then the
other window. With the last position held and the visual gyro's rotation, every
flat object of the room model can be projected into the picture: that is where
it must be. Sharpen each predicted outline on the real image edges
(corner_refine) and solve ONE PnP over all objects found - picture, wardrobe
doors, door, TV, windows - no network involved.

Guarded, because a prediction that finds no edges would only "confirm" the
held guess: an object counts only if all 4 of its corners were found on image
edges, and the answer must stay near the held position and the gyro heading.
"""
from __future__ import annotations
import numpy as np, cv2
import yolo_pose as YP
import corner_refine as CR

# flat things on the walls with clear outlines; mutually exclusive families
CANDIDATES = ["window above bed", "window", "picture", "door", "tv",
              "wardrobe tall door A", "wardrobe tall door B", "wardrobe tall door C",
              "wardrobe upper door A", "wardrobe upper door B", "mirror"]


def predict(R, C, K, dist, cat, room, W, H, names=CANDIDATES, margin=12, min_px=40):
    """name -> 4x2 image corners (screen order) for objects wholly in view."""
    out = {}
    rv, tv = cv2.Rodrigues(R)[0], (-R @ C).reshape(3, 1)
    for name in names:
        if name not in cat:
            continue
        P = YP.model_corners(name, cat, room)
        Pc = (R @ P.T).T + tv.ravel()
        if (Pc[:, 2] < 0.3).any():
            continue
        q = cv2.projectPoints(P.astype(np.float64), rv, tv, K, dist)[0].reshape(-1, 2)
        if not ((q[:, 0] > margin).all() and (q[:, 0] < W - margin).all()
                and (q[:, 1] > margin).all() and (q[:, 1] < H - margin).all()):
            continue
        qi = YP.order_image(q)
        if min(np.linalg.norm(qi[i] - qi[(i + 1) % 4]) for i in range(4)) < min_px:
            continue
        out[name] = qi
    return out


def relocalize(frame, R_pred, C_held, K, dist, cat, room, W, H,
               band=0.25, max_shift=0.3, gate_m=1.0, gate_deg=30.0, max_px=6.0):
    """-> dict like yolo_pose.frame_pose (C, R, yaw, pitch, px, obj) or None."""
    pred = predict(R_pred, C_held, K, dist, cat, room, W, H)
    Q, Pm, names = [], [], []
    for name, qp in pred.items():
        q, found = CR.refine(frame, qp, band_frac=band, max_shift=max_shift, report=True)
        if found < 4:
            continue
        Q.append(q); Pm.append(YP.model_corners(name, cat, room)); names.append(name)
    if not Q:
        return None
    Q = np.vstack(Q).astype(np.float64); P = np.vstack(Pm).astype(np.float64)
    rv0, tv0 = cv2.Rodrigues(R_pred)[0], (-R_pred @ C_held).reshape(3, 1)
    ok, rv, tv = cv2.solvePnP(P, Q, K, dist, rv0, tv0, useExtrinsicGuess=True, flags=cv2.SOLVEPNP_ITERATIVE)
    if not ok:
        return None
    R = cv2.Rodrigues(rv)[0]; C = (-R.T @ tv).ravel()
    pr = cv2.projectPoints(P, rv, tv, K, dist)[0].reshape(-1, 2)
    rms = float(np.sqrt(np.mean(np.sum((pr - Q) ** 2, 1))))
    yaw, pitch = YP.pitch_yaw(R)
    yaw_pred = YP.pitch_yaw(R_pred)[0]
    if (rms > max_px or not YP.plausible(R, C, room) or np.linalg.norm(C - C_held) > gate_m
            or abs((yaw - yaw_pred + 180) % 360 - 180) > gate_deg):
        return None
    return {"C": C, "R": R, "yaw": yaw, "pitch": pitch, "px": rms, "obj": "+".join(names),
            "word": "context", "conf": 1.0, "context": True, "quads": Q.reshape(-1, 4, 2)}
