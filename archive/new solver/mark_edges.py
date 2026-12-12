#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
mark_edges.py — mark EDGES, not corners, and never touch a hidden corner.

    python3 "new solver/mark_edges.py" --selftest
    python3 "new solver/mark_edges.py" --image shot.png
    python3 "new solver/mark_edges.py" --camera 0

Why this exists
---------------
A mattress covers the corners of a bed frame. The edges stay visible -- you
can see where the wood meets the floor and where it meets the mattress, all
the way along -- but the four places those lines would MEET are under
bedding. So a tool that asks you to click corners is asking for the one
thing the scene does not show, and what you actually supply is a guess.
Measured on the real frame: hand-marked corners gave a 5.9 px residual, and
the four corners that got marked all lay on one face of the box, which
collapses to the planar case and throws away the reason for using a box.

So: mark edges. One click per edge, on any visible piece of it.

The click does not have to be accurate. It selects which DETECTED segment
belongs to which model edge, and the geometry then comes from the detector's
sub-pixel line fit, not from where the mouse was. Being within a few pixels
of the right line is enough, and a crisp edge is far easier to point at than
a corner that is not there.

Getting an initial pose without corners
---------------------------------------
PnL refines; it needs somewhere to start. Two ways here, tried in order.

  INTERSECTIONS. Two marked edges that meet at a known 3D corner give that
  corner in the image by intersecting their fitted lines -- even when the
  corner itself is buried under a duvet, off the frame, or in shadow. Those
  virtual corners go to PnP. They are not a poor substitute for clicking:
  measured, corners from intersections beat clicked corners by 3.6x, because
  each one is backed by two whole edges instead of one mouse position.

  COARSE SEARCH. If the marked edges share too few corners, the camera pose
  is searched over the room on a grid, scored by line residual, and the best
  few are polished. This is cheap here for a reason that does not generalise:
  the room is 2.9 x 2.7 m and the model says where its walls are, so the set
  of places a camera can be is small and known.

Then PnL over every marked edge, which is where the accuracy comes from.
"""

from __future__ import annotations

import argparse
import math
import os
import sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PARENT = os.path.dirname(HERE)
for _p in (HERE, PARENT):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from pnl import fit_line, solve_pnl, look_at              # noqa: E402
from edge_fit import detect_segments, model_edges, seg_props  # noqa: E402


# ══════════════════════════════════════════════════════════════════════
# Initialisation
# ══════════════════════════════════════════════════════════════════════

def shared_corner(model, ia, ib):
    """
    The 3D point where two model edges meet, or None.

    Edges are carried around as endpoint pairs, so "meet" means an endpoint
    of one coincides with an endpoint of the other, to within a millimetre.
    """
    A, B, _ = model
    for p in (A[ia], B[ia]):
        for q in (A[ib], B[ib]):
            if np.linalg.norm(p - q) < 1e-3:
                return p
    return None


def intersect(l1, l2, min_angle_deg=12.0):
    """
    Where two image lines cross. None if they are too nearly parallel.

    The angle floor matters: two almost-parallel lines cross at a point
    whose position is wildly sensitive to their exact slopes, so a virtual
    corner built from them carries enormous error while looking like an
    ordinary observation.
    """
    n1, n2 = l1[:2], l2[:2]
    c = abs(float(n1 @ n2)) / (np.linalg.norm(n1) * np.linalg.norm(n2))
    if np.degrees(np.arccos(np.clip(c, 0, 1))) < min_angle_deg:
        return None
    M = np.array([l1[:2], l2[:2]])
    if abs(np.linalg.det(M)) < 1e-9:
        return None
    return np.linalg.solve(M, -np.array([l1[2], l2[2]]))


def init_from_intersections(model, idx, lines, K, dist):
    """Virtual corners from pairs of marked edges, then PnP."""
    A, B, lab = model
    pts3, pts2 = [], []
    for i in range(len(idx)):
        for j in range(i + 1, len(idx)):
            P = shared_corner(model, idx[i], idx[j])
            if P is None:
                continue
            x = intersect(lines[i], lines[j])
            if x is None:
                continue
            pts3.append(P)
            pts2.append(x)
    if len(pts3) < 4:
        return None, len(pts3)
    P3 = np.array(pts3, float)
    P2 = np.array(pts2, float)
    sv = np.linalg.svd(P3 - P3.mean(0), compute_uv=False)
    flags = (cv2.SOLVEPNP_IPPE if sv[2] < 1e-6 * sv[0]
             else cv2.SOLVEPNP_SQPNP)
    try:
        ok, rvec, tvec = cv2.solvePnP(
            np.ascontiguousarray(P3.reshape(-1, 1, 3)),
            np.ascontiguousarray(P2.reshape(-1, 1, 2)), K, dist, flags=flags)
    except cv2.error:
        return None, len(pts3)
    if not ok:
        return None, len(pts3)
    R, _ = cv2.Rodrigues(rvec)
    return (R, tvec.reshape(3)), len(pts3)


def line_cost(model, idx, lines, K, dist, R, t):
    A, B, _ = model
    rv, _ = cv2.Rodrigues(R)
    tv = np.asarray(t, float).reshape(3, 1)
    a = np.array([A[i] for i in idx])
    b = np.array([B[i] for i in idx])
    if ((R @ a.T).T + t)[:, 2].min() <= 0.05:
        return 1e9
    pa, _ = cv2.projectPoints(a, rv, tv, K, dist)
    pb, _ = cv2.projectPoints(b, rv, tv, K, dist)
    L = np.asarray(lines, float)
    ra = np.einsum("ij,ij->i", pa.reshape(-1, 2), L[:, :2]) + L[:, 2]
    rb = np.einsum("ij,ij->i", pb.reshape(-1, 2), L[:, :2]) + L[:, 2]
    return float(np.sqrt(np.mean(np.concatenate([ra, rb]) ** 2)))


def init_by_search(model, idx, lines, K, dist, room, step=0.5,
                   yaws=16, pitches=(-25.0, 0.0), eye=(1.5,)):
    """
    Grid search over where the camera can be, scored by line residual.

    Affordable only because the model knows the room: 2.9 x 2.7 m sampled
    every 35 cm at two eye heights, 24 headings and three pitches is a few
    thousand poses, each costing one small projection. Nothing about this
    scales to a building, and it is not meant to.
    """
    L, W, H = room
    best = (1e18, None)
    for x in np.arange(0.35, L - 0.2, step):
        for y in np.arange(0.35, W - 0.2, step):
            for z in eye:
                C = np.array([x, y, z])
                for yaw in np.linspace(0, 360, yaws, endpoint=False):
                    for pit in pitches:
                        d = np.array([
                            math.cos(math.radians(pit)) *
                            math.cos(math.radians(yaw)),
                            math.cos(math.radians(pit)) *
                            math.sin(math.radians(yaw)),
                            math.sin(math.radians(pit))])
                        R, t = look_at(C, C + d)
                        c = line_cost(model, idx, lines, K, dist, R, t)
                        if c < best[0]:
                            best = (c, (R, t))
    return best[1], best[0]


def solve_from_edges(model, idx, lines, K, dist, room, verbose=True):
    """Initialise, then PnL. Returns (R, t, rms, how)."""
    A, B, lab = model
    a = np.array([A[i] for i in idx])
    b = np.array([B[i] for i in idx])

    def finite(pose):
        """A pose is only a pose if all twelve numbers are numbers."""
        return (pose is not None and np.isfinite(pose[0]).all()
                and np.isfinite(pose[1]).all())

    init, n_virt = init_from_intersections(model, idx, lines, K, dist)
    how = f"{n_virt} virtual corners from edge intersections"

    # An initialisation can come back as NaN, and it used to be returned.
    #
    # Mark six edges that all lie on the bed and the mattress -- two boxes
    # stacked in one corner -- and their virtual corners are very nearly
    # coplanar. PnP on them returns a pose of NaNs rather than failing, and
    # every check downstream silently passes it along: the self-test
    # reported "6 virtual corners" and an error of nan for 7 runs in 60, and
    # the live path would have handed those NaNs to the tracker. The caller
    # cannot tell a NaN pose from a bad one, so it has to be caught here.
    #
    # Falling back to the grid search is right rather than giving up: the
    # intersections being degenerate says nothing about whether the edges
    # themselves determine the pose, and the search uses the edges directly.
    if not finite(init):
        if verbose:
            if init is not None:
                print(f"    the {n_virt} intersections were degenerate "
                      f"(the pose came out NaN) — falling back to a grid "
                      f"search")
            else:
                print(f"    only {n_virt} virtual corners — falling back to "
                      f"a grid search over the room")
        init, c0 = init_by_search(model, idx, lines, K, dist, room)
        how = f"grid search (residual {c0:.1f} px)"
        if not finite(init):
            return None, None, None, "no initialisation"
    R0, t0 = init
    rv0, _ = cv2.Rodrigues(R0)
    R, t, rms = solve_pnl(a, b, np.asarray(lines, float), K, dist, rv0, t0)
    if not (np.isfinite(R).all() and np.isfinite(t).all()
            and np.isfinite(rms)):
        # PnL itself can diverge. Same rule: do not hand back NaN.
        if verbose:
            print("    PnL diverged — no pose")
        return None, None, None, "PnL diverged"
    if verbose:
        print(f"    init: {how}")
        print(f"    PnL over {len(idx)} edges -> residual {rms:.2f} px")
    return R, t, rms, how


# ══════════════════════════════════════════════════════════════════════
# The marking UI
# ══════════════════════════════════════════════════════════════════════

RECT_EDGE_NAMES = ("top", "right side", "bottom", "left side")


def describe_edge(model, obj, ei):
    """
    Words that identify the edge in the ROOM, not just in the model file.

    A label like "window[2]" is useless at the moment of marking, because a
    window and two posters all render as the same bare quadrilateral in the
    schematic. On the fourth frame that ambiguity cost a whole session: the
    window's edge was marked on a poster and the poster's on the window
    sill, and the solve came back at 160 px residual.

    Size is what separates them instantly -- 1.07 x 0.97 m against
    0.43 x 0.30 m -- so it goes in the prompt, together with which wall the
    thing is on and which of its edges is wanted.
    """
    nm = obj.get("name", "?")
    c = model.corners(obj)
    if model.kind(obj) == "box":
        # "edge 7" told the person nothing.
        #
        # A rectangle's edges got words -- top, right side -- but a box's
        # got their index, so the prompt for the one edge of the mattress
        # that cannot be seen at all read "mattress, 0.92 x 1.92 x 0.18 m
        # box, edge 7". There is no way to act on that except to guess,
        # and the guess was wrong twice.
        #
        # Which rim it is, plus the midpoint in room coordinates, is
        # unambiguous: the person can put a finger on the spot.
        from room_model import BOX_EDGES
        s = c.max(0) - c.min(0)
        e = BOX_EDGES[ei % len(BOX_EDGES)]
        mid = (c[e[0]] + c[e[1]]) / 2.0
        rim = ("bottom rim" if ei < 4 else
               "top rim" if ei < 8 else "upright corner")
        return (f"{nm}", f"{s[0]:.2f} x {s[1]:.2f} x {s[2]:.2f} m box",
                f"{rim}, middle at ({mid[0]:.2f}, {mid[1]:.2f}, "
                f"{mid[2]:.2f}) m")
    w = float(np.linalg.norm(c[1] - c[0]))
    h = float(np.linalg.norm(c[3] - c[0]))
    wall = obj.get("on", "?")
    return (f"{nm}", f"{w:.2f} x {h:.2f} m on wall {wall}",
            RECT_EDGE_NAMES[ei % 4])


def edge_schematic(model_obj_corners, kind, edges, target, az, el, panel=300,
                   title=None, subtitle=None):
    """Wireframe with ONE EDGE highlighted, rather than one corner."""
    c = np.asarray(model_obj_corners, float)
    if kind == "box" and len(c) == 8:
        axes = [c[1] - c[0], c[3] - c[0], c[4] - c[0]]
        lens = np.array([np.linalg.norm(x) for x in axes])
        if lens.min() > 1e-9:
            fac = np.maximum(1.0, 0.35 * lens.max() / lens)
            if fac.max() > 1.05:
                u = [x / l for x, l in zip(axes, lens)]
                mid = c.mean(0)
                rel = c - mid
                c = mid + sum(np.outer(rel @ ui, ui) * f
                              for ui, f in zip(u, fac))
    ctr = c.mean(0)
    rad = float(np.linalg.norm(c - ctr, axis=1).max()) * 3.0
    a, e = math.radians(az), math.radians(el)
    eye = ctr + rad * np.array([math.cos(e) * math.cos(a),
                                math.cos(e) * math.sin(a), math.sin(e)])
    f = ctr - eye
    f /= np.linalg.norm(f)
    up = np.array([0.0, 0.0, 1.0])
    r = np.cross(f, up)
    r /= max(np.linalg.norm(r), 1e-9)
    d = np.cross(f, r)
    R = np.stack([r, d, f])
    cam = (c - eye) @ R.T
    q = cam[:, :2] / cam[:, 2:3]
    m = 0.16 * panel
    lo, hi = q.min(0), q.max(0)
    s = (panel - 2 * m) / max((hi - lo).max(), 1e-9)
    pix = (q - (lo + hi) / 2) * s + panel / 2

    img = np.full((panel, panel, 3), 30, np.uint8)
    depth = cam[:, 2]
    dmid = depth.mean()
    for k, (a_, b_) in enumerate(edges):
        near = (depth[a_] + depth[b_]) / 2 <= dmid
        if k == target:
            col, th = (60, 220, 255), 4
        else:
            col, th = ((190, 190, 190), 2) if near else ((70, 70, 70), 1)
        cv2.line(img, tuple(pix[a_].astype(int)), tuple(pix[b_].astype(int)),
                 col, th, cv2.LINE_AA)
    cv2.rectangle(img, (0, 0), (panel - 1, panel - 1), (120, 120, 120), 1)
    if title:
        cv2.rectangle(img, (0, 0), (panel, 44), (18, 18, 18), -1)
        cv2.putText(img, title, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.60,
                    (60, 220, 255), 2, cv2.LINE_AA)
        if subtitle:
            cv2.putText(img, subtitle, (8, 37), cv2.FONT_HERSHEY_SIMPLEX,
                        0.40, (180, 180, 180), 1, cv2.LINE_AA)
    cv2.putText(img, "[ ] turn   - = tilt", (8, panel - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.44, (160, 160, 160), 1,
                cv2.LINE_AA)
    return img


def pick_edges(img, model, segs, order, labels, obj_of_edge,
               desc_of_edge, verbose=True):
    """
    One click per model edge, on any detected segment belonging to it.

    The segment under the cursor is highlighted, so what is being selected
    is never in doubt. 's' skips an edge that is not visible; four are
    needed and more is better.
    """
    H, W = img.shape[:2]
    mids, dirs, lens = seg_props(segs)
    PANEL, PAD, BANNER, FOOTER = min(300, max(200, W // 4)), 14, 64, 30
    CW = W + PANEL + 2 * PAD
    CH = max(H, BANNER + PANEL + PAD) + BANNER + FOOTER
    OY = BANNER

    chosen = {}
    cur = [0, 0]
    az, el = [35.0], [22.0]
    state = {"quit": False, "next": 0, "hover": -1}

    def nearest(x, y):
        if not len(segs):
            return -1
        p = np.array([x, y], float)
        ap = segs[:, :2]
        bp = segs[:, 2:]
        d = bp - ap
        L2 = np.maximum((d ** 2).sum(1), 1e-9)
        tt = np.clip(((p - ap) * d).sum(1) / L2, 0, 1)
        proj = ap + tt[:, None] * d
        dist = np.linalg.norm(proj - p, axis=1)
        k = int(np.argmin(dist))
        return k if dist[k] <= 18.0 else -1

    def on_mouse(ev, x, y, _f, _p):
        x, y = x - 0, y - OY
        cur[0], cur[1] = x, y
        state["hover"] = nearest(x, y) if (0 <= x < W and 0 <= y < H) else -1
        if ev == cv2.EVENT_LBUTTONDOWN and state["next"] < len(order):
            if state["hover"] >= 0:
                chosen[order[state["next"]]] = state["hover"]
                state["next"] += 1

    win = "mark EDGES - click a detected line, s to skip, ENTER when done"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    sw = min(1500, CW)
    cv2.resizeWindow(win, sw, int(sw * CH / CW))
    cv2.setMouseCallback(win, on_mouse)

    while True:
        k = state["next"]
        v = img.copy()
        for x1, y1, x2, y2 in segs:
            cv2.line(v, (int(x1), int(y1)), (int(x2), int(y2)),
                     (80, 80, 80), 1, cv2.LINE_AA)
        for ei, si in chosen.items():
            x1, y1, x2, y2 = segs[si]
            cv2.line(v, (int(x1), int(y1)), (int(x2), int(y2)),
                     (120, 255, 120), 3, cv2.LINE_AA)
        if state["hover"] >= 0 and k < len(order):
            x1, y1, x2, y2 = segs[state["hover"]]
            cv2.line(v, (int(x1), int(y1)), (int(x2), int(y2)),
                     (60, 220, 255), 3, cv2.LINE_AA)

        canvas = np.full((CH, CW, 3), 22, np.uint8)
        canvas[OY:OY + H, 0:W] = v
        cv2.rectangle(canvas, (-1, OY - 1), (W, OY + H), (90, 90, 90), 1)

        if k < len(order):
            oc_, kind_, edges_, ei_ = obj_of_edge[order[k]]
            nm_, size_, which_ = desc_of_edge[order[k]]
            cv2.putText(canvas, f"{k+1}/{len(order)}   {nm_.upper()}  -  "
                                f"{which_}",
                        (PAD, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.72,
                        (60, 220, 255), 2, cv2.LINE_AA)
            cv2.putText(canvas, f"{size_}   |   click any visible piece of "
                                f"this edge; the click only picks the line",
                        (PAD, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.46,
                        (190, 190, 190), 1, cv2.LINE_AA)
        else:
            enough = len(chosen) >= 4
            cv2.putText(canvas, f"{len(chosen)} edges marked - "
                                + ("ENTER to solve" if enough
                                   else "need at least 4"),
                        (PAD, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.70,
                        (120, 255, 120) if enough else (80, 80, 255), 2,
                        cv2.LINE_AA)
        cv2.putText(canvas, "u undo | s skip | r reset | q quit",
                    (PAD, CH - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.54,
                    (200, 200, 200), 1, cv2.LINE_AA)

        if k < len(order):
            oc, kind, edges, ei_local = obj_of_edge[order[k]]
            nm2, sz2, wh2 = desc_of_edge[order[k]]
            sch = edge_schematic(oc, kind, edges, ei_local, az[0], el[0],
                                 PANEL, title=nm2, subtitle=sz2)
            canvas[OY:OY + PANEL, W + PAD:W + PAD + PANEL] = sch

        cv2.imshow(win, canvas)
        key = cv2.waitKey(16) & 0xFF
        if key == ord("q"):
            state["quit"] = True
            break
        if key == ord("["):
            az[0] -= 12
        if key == ord("]"):
            az[0] += 12
        if key == ord("-"):
            el[0] = max(-80, el[0] - 10)
        if key in (ord("="), ord("+")):
            el[0] = min(80, el[0] + 10)
        if key == ord("s") and k < len(order):
            state["next"] += 1
        if key == ord("u") and state["next"] > 0:
            state["next"] -= 1
            chosen.pop(order[state["next"]], None)
        if key == ord("r"):
            chosen.clear()
            state["next"] = 0
        if key in (13, 10) and len(chosen) >= 4:
            break

    cv2.destroyWindow(win)
    if state["quit"] or len(chosen) < 4:
        return None
    return chosen


# ══════════════════════════════════════════════════════════════════════

def edge_owners(rmodel):
    """
    Which object and which local edge each flattened edge belongs to.

    `model_edges` concatenates every object's edges into one list, and the
    index into that list is all the rest of the code ever sees. Several
    things need to get back from the index to the object -- which is why
    this is one function rather than the same loop written out three times.
    """
    from room_model import BOX_EDGES
    out = []
    for o in rmodel.objects:
        kind = rmodel.kind(o)
        n = len(BOX_EDGES) if kind == "box" else 4
        for j in range(n):
            out.append((o, kind, j))
    return out


def hidden_box_edges(rmodel, C):
    """
    Box edges on the far side, which the box itself hides.

    A box has twelve edges and never shows more than nine. The other three
    are behind it, and offering one for marking is asking the person to
    click a line that is not in the picture -- so they click the nearest
    line that looks like it, which is a different edge or a different
    object, and the solve absorbs the mistake by moving the pose.

    This cost two markings before it was noticed, and both times the
    offending edge was the same one: `mattress[7]`, the top rim along
    x = 0, which lies against the wall behind the mattress and cannot be
    seen from anywhere in the room. It was duly offered, duly clicked, and
    took the residual from 2.3 px to 24.3 px.

    A box is convex, so the test is exact and cheap: an edge is visible if
    at least one of the two faces meeting at it faces the camera.
    """
    from room_model import BOX_EDGES, BOX_FACES
    hidden = {}
    for o in rmodel.objects:
        if rmodel.kind(o) != "box":
            continue
        c = np.asarray(rmodel.corners(o), float)
        centre = c.mean(0)
        front = []
        for f in BOX_FACES:
            fc = c[list(f)].mean(0)
            nrm = np.cross(c[f[1]] - c[f[0]], c[f[2]] - c[f[1]])
            nl = np.linalg.norm(nrm)
            if nl < 1e-12:
                front.append(False)
                continue
            nrm = nrm / nl
            if nrm @ (fc - centre) < 0:        # make it point outwards
                nrm = -nrm
            front.append(bool(nrm @ (np.asarray(C, float) - fc) > 0))
        flags = []
        for e in BOX_EDGES:
            adj = [k for k, f in enumerate(BOX_FACES)
                   if e[0] in f and e[1] in f]
            flags.append(not any(front[k] for k in adj))
        hidden[id(o)] = flags
    return hidden


def build_order(model, rmodel, R_guess, t_guess, K, dist, W, H):
    """Which edges to offer, longest-looking first."""
    from edge_fit import floor_shadow_px
    A, B, lab = model
    sh = floor_shadow_px(A, B, R_guess, t_guess, K, dist)
    rv, _ = cv2.Rodrigues(R_guess)
    tv = t_guess.reshape(3, 1)
    owners = edge_owners(rmodel)
    hidden = hidden_box_edges(rmodel, -R_guess.T @ t_guess)
    scored = []
    for i, (a, b) in enumerate(zip(A, B)):
        if (R_guess @ a + t_guess)[2] < 0.05 or sh[i] < 18:
            continue
        if i < len(owners):
            o, kind, j = owners[i]
            if kind == "box" and hidden.get(id(o), [False] * 12)[j]:
                continue          # the box is in the way of its own edge
        p, _ = cv2.projectPoints(np.stack([a, b]), rv, tv, K, dist)
        p = p.reshape(2, 2)
        if not np.isfinite(p).all():
            continue
        if p[:, 0].max() < 0 or p[:, 0].min() > W:
            continue
        if p[:, 1].max() < 0 or p[:, 1].min() > H:
            continue
        scored.append((np.linalg.norm(p[1] - p[0]), i))
    scored.sort(reverse=True)
    return [i for _, i in scored]


def selftest():
    from room_model import RoomModel, BOX_EDGES
    print("=" * 74)
    print("  MARK-EDGES SELF TEST — no corner is ever observed")
    print("=" * 74)
    m = RoomModel.load(os.path.join(PARENT, "room.json"))
    K = np.array([[963.6, 0, 651.9], [0, 960.4, 371.1], [0, 0, 1.0]])
    Z = np.zeros(5)
    A, B, lab = model_edges(m)
    model = (A, B, lab)
    Rt, tt = look_at(np.array([2.20, 2.20, 1.50]), np.array([0.5, 0.6, 0.55]))
    Ctrue = -Rt.T @ tt
    rv, _ = cv2.Rodrigues(Rt)
    L, Wr, Hr = m.room
    print(f"  camera ({Ctrue[0]:.2f}, {Ctrue[1]:.2f}, {Ctrue[2]:.2f}) m "
          f"inside: {bool(0<=Ctrue[0]<=L and 0<=Ctrue[1]<=Wr)}")

    rng = np.random.default_rng(0)
    order = build_order(model, m, Rt, tt, K, Z, 1280, 720)
    print(f"  {len(order)} edges offered for marking")

    # Two ways of choosing which edges get marked.
    #
    # CONNECTED mimics what a person does: they work around one object, so
    # the edges they mark meet each other and intersections are available.
    # SCATTERED picks at random across all four objects, which almost never
    # shares a corner and forces the grid-search fallback. The first is the
    # realistic case and the second is the one that has to not break.
    A_, B_, _ = model

    def connected_pick(n):
        start = int(rng.choice(order))
        picked = [start]
        while len(picked) < n:
            cands = [i for i in order if i not in picked and
                     any(shared_corner(model, i, j) is not None
                         for j in picked)]
            if not cands:
                cands = [i for i in order if i not in picked]
            if not cands:
                break
            picked.append(int(rng.choice(cands)))
        return picked

    print()
    print("  marking N edges, no corner ever observed, 40 trials each:")
    print()
    print("   pick      | edges | init by intersections | final err")
    print("   ----------+-------+-----------------------+----------")
    ok = False
    for mode in ("connected", "scattered"):
      for n in (4, 6, 8):
        errs, hows = [], []
        for _ in range(40):
            idx = (connected_pick(n) if mode == "connected"
                   else list(rng.choice(order, size=min(n, len(order)),
                                        replace=False)))
            lines = []
            for i in idx:
                p, _ = cv2.projectPoints(np.stack([A[i], B[i]]), rv,
                                         tt.reshape(3, 1), K, Z)
                p = p.reshape(2, 2)
                d = p[1] - p[0]
                nn = np.linalg.norm(d)
                u = d / max(nn, 1e-9)
                nvec = np.array([-u[1], u[0]])
                ts = np.linspace(0.1, 0.9, max(2, int(nn / 4)))
                pts = p[0] + np.outer(ts, d)
                pts = pts + np.outer(rng.normal(0, 1.0, len(pts)), nvec)
                lines.append(fit_line(pts))
            R, t, rms, how = solve_from_edges(model, idx, lines, K, Z,
                                              m.room, verbose=False)
            if R is None:
                continue
            errs.append(float(np.linalg.norm(-R.T @ t - Ctrue)) * 100)
            hows.append("intersections" if "virtual" in how else "grid")
        if not errs:
            print(f"   {mode:<9} | {n:4d}  | (no solution)")
            continue
        e = np.array(errs)
        frac = 100.0 * sum(1 for h in hows if h == "intersections") / len(hows)
        print(f"   {mode:<9} | {n:4d}  |        {frac:3.0f}%           | "
              f"{np.median(e):6.2f} cm")
        if mode == "connected" and n >= 6 and np.median(e) < 2.0:
            ok = True

    print()
    print("=" * 74)
    print(f"  {'PASS' if ok else 'FAIL'}")
    print("=" * 74)
    return 0 if ok else 1


def main():
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--image")
    ap.add_argument("--camera")
    ap.add_argument("--model", default=os.path.join(PARENT, "room.json"))
    ap.add_argument("--calib", default=None, help="path to the calibration for THIS camera. A drone and a phone have different intrinsics; pointing at the wrong file scales every distance by a constant and nothing in the output says so.")
    ap.add_argument("--min-len", type=float, default=15.0)
    ap.add_argument("--out", default=None,
                    help="basename for what this run writes. By default a "
                         "fresh numbered one, so runs never overwrite.")
    ap.add_argument("--resolve", metavar="MARKING_NPZ",
                    help="re-run the solve on a saved marking, without "
                         "marking anything again")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    if args.selftest:
        return selftest()

    if args.resolve:
        from room_model import RoomModel as _RM, print_6dof as _p6
        mm = _RM.load(args.model)
        A_, B_, lab_ = model_edges(mm)
        d = np.load(args.resolve, allow_pickle=True)
        idx = [int(i) for i in d["edge_idx"]]
        lines = np.array(d["lines"], float)
        K_ = np.array(d["K"], float)
        dist_ = np.array(d["dist"], float).ravel()
        print(f"  re-solving {len(idx)} marked edges: "
              f"{', '.join(str(x) for x in d['labels'])}")
        R, t, rms, how = solve_from_edges((A_, B_, lab_), idx, lines, K_,
                                          dist_, mm.room)
        if R is None:
            print("  could not solve.")
            return 1
        print()
        _p6(R, t, mm)
        out = args.resolve.replace("_marking.npz", "_pose.npz")
        np.savez(out, R=R, t=t, K=K_, dist=dist_, rms=rms)
        print(f"\n  wrote {out}")
        return 0

    # Never overwrite a previous run.
    #
    # A fixed output name is fine while there is one frame and fatal the
    # moment there are four: marking the second frame silently destroys the
    # first, and the whole point of four frames is comparing them. So the
    # default picks the next free number instead.
    if args.out is None:
        n = 1
        while os.path.exists(os.path.join(HERE, f"marked{n:02d}_pose.npz")):
            n += 1
        args.out = os.path.join(HERE, f"marked{n:02d}")
        print(f"  this run writes marked{n:02d}_*  "
              f"(pass --out to choose)")

    from room_model import RoomModel, BOX_EDGES, print_6dof
    from rect_pnp import load_calibration, grab_frame
    if args.camera:
        img = grab_frame(args.camera)
        if img is None:
            return 1
        cv2.imwrite(args.out + "_frame.png", img)
        print(f"  saved {args.out}_frame.png")
    elif args.image:
        img = cv2.imread(args.image)
    else:
        ap.print_help()
        return 1
    if img is None:
        print("[ERROR] no image")
        return 1
    H, W = img.shape[:2]
    K, dist, calib = load_calibration(
        W, H, **({'path': args.calib} if args.calib else {}))
    m = RoomModel.load(args.model)
    A, B, lab = model_edges(m)
    model = (A, B, lab)

    segs, how = detect_segments(img, args.min_len)
    print(f"\n  {how}: {len(segs)} segments over {args.min_len:.0f} px")

    # A crude starting guess only to decide which edges to OFFER; the pose
    # itself is never taken from it.
    Rg, tg = look_at(np.array([m.room[0] * 0.75, m.room[1] * 0.75, 1.5]),
                     np.array([m.room[0] * 0.2, m.room[1] * 0.2, 0.6]))
    order = build_order(model, m, Rg, tg, K, dist, W, H)
    obj_of_edge, desc_of_edge = {}, {}
    k = 0
    for o in m.objects:
        c = m.corners(o)
        pairs = (BOX_EDGES if m.kind(o) == "box"
                 else [(0, 1), (1, 2), (2, 3), (3, 0)])
        for j in range(len(pairs)):
            obj_of_edge[k] = (c, m.kind(o), pairs, j)
            desc_of_edge[k] = describe_edge(m, o, j)
            k += 1
    print(f"  offering {len(order)} edges to mark")

    chosen = pick_edges(img, m, segs, order, lab, obj_of_edge,
                        desc_of_edge)
    if chosen is None:
        print("  cancelled or fewer than 4 edges marked.")
        return 1
    idx = list(chosen.keys())
    lines = []
    for ei in idx:
        s = segs[chosen[ei]]
        lines.append(fit_line(np.array([[s[0], s[1]], [s[2], s[3]]])))
    print(f"\n  {len(idx)} edges marked")

    # Save the MARKING before attempting to solve.
    #
    # Marking is the part that costs a person minutes; solving costs
    # milliseconds and is the part that can throw. A crash after marking
    # therefore destroys the only expensive thing in the run, and leaves
    # nothing to reproduce it with either -- which is exactly what happened
    # on the fourth frame of the repeatability set.
    mk = args.out + "_marking.npz"
    np.savez(mk, edge_idx=np.array(idx, int),
             seg_idx=np.array([chosen[e] for e in idx], int),
             lines=np.array(lines, float), segs=segs, K=K, dist=dist,
             labels=np.array([lab[i] for i in idx]))
    print(f"  marking saved to {os.path.basename(mk)} "
          f"(re-solvable with --resolve)")

    try:
        R, t, rms, howinit = solve_from_edges(model, idx, lines, K, dist,
                                              m.room)
    except Exception as exc:
        import traceback
        log = args.out + "_error.txt"
        with open(log, "w", encoding="utf-8") as f:
            traceback.print_exc(file=f)
        traceback.print_exc()
        print(f"\n  the solve threw, but your marking is safe in "
              f"{os.path.basename(mk)}")
        print(f"  the traceback is in {os.path.basename(log)} — send me that")
        return 1
    if R is None:
        print("  could not solve.")
        return 1
    print()
    print_6dof(R, t, m)

    v = m.overlay(img, R, t, K, dist)
    for ei in idx:
        s = segs[chosen[ei]]
        cv2.line(v, (int(s[0]), int(s[1])), (int(s[2]), int(s[3])),
                 (120, 255, 120), 3, cv2.LINE_AA)
    cv2.rectangle(v, (0, 0), (W, 30), (24, 24, 24), -1)
    cv2.putText(v, f"solved from {len(idx)} EDGES, no corners  |  "
                   f"residual {rms:.2f} px", (12, 21),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (235, 235, 235), 1,
                cv2.LINE_AA)
    cv2.imwrite(args.out + "_overlay.png", v)
    np.savez(args.out + "_pose.npz", R=R, t=t, K=K, dist=dist, rms=rms)
    print(f"\n  wrote {args.out}_overlay.png")
    cv2.namedWindow("result", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("result", min(1500, W), int(min(1500, W) * H / W))
    cv2.imshow("result", v)
    cv2.waitKey(0)
    cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    sys.exit(main())
