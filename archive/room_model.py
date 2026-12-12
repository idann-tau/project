#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
room_model.py — an abstract, low-feature model of a room, built with a tape.

    python3 room_model.py --template            # a corner model to edit
    python3 room_model.py --wizard              # or answer questions instead
    python3 room_model.py --check               # does it make physical sense?
    python3 room_model.py --view                # 3D and plan, eyeball it
    python3 room_model.py --solve shot.jpg      # the real test: on a photo
    python3 room_model.py --selftest

What this is
------------
The model is a handful of labelled BOXES (bed, nightstand, desk, shelf) and
flat RECTANGLES (window, door, poster) with real metric sizes, placed in a
frame anchored to one corner of the room. That is the whole model. There are
no features in it, no descriptors, no appearance of any kind -- which is the
point: it is a thing to match SHAPES against, not points.

Boxes rather than ellipsoids, deliberately. On the reference results for this
approach, the same room and the same cameras gave

    true boxes, matched on the rectangles' sides     27 cm /  8 deg
    ellipsoid inscribed in the true box              38 cm /  7 deg
    mass ellipsoid                                  175 cm / 43 deg

An ellipsoid fitted to an object's mass has no stable outline to match --
it bulges wherever the object happens to be dense -- while a box has six
flat faces and twelve straight edges that project to straight lines.

Why a corner, and why it is not a compromise
--------------------------------------------
A corner is already a coordinate system. Put the origin where two walls meet
the floor and the room is described by three planes:

    wall B  -> the plane x = 0
    wall A  -> the plane y = 0
    floor   -> the plane z = 0

with the room occupying x, y, z >= 0. Every measurement is then a distance
from a surface you can physically put a tape against, which is the only kind
of measurement that does not accumulate error.

It is also the right choice for the solver, not just the easiest. Three
mutually perpendicular planes is the best-conditioned case there is:
`rect_pnp.py --selftest` measures one rectangle at 4 m giving 2.4 to 5.2 cm,
against 1.5 cm for two rectangles on perpendicular walls seen from 4.95 m.
Perpendicularity is what buys that, and a corner is where perpendicularity
lives.

Measuring: the one rule
-----------------------
Every `u_m` is measured from the ORIGIN CORNER along that wall, and every
`z_m` from the floor. You never have to think about which way is left in the
image -- this file works that out from which side of the wall the room is
on, which is the part that is easy to get wrong by hand and impossible to
get wrong here.

Getting the proportions right
-----------------------------
Three checks, in increasing order of how much they catch:

    --check    arithmetic. Objects inside the room, not inside each other,
               not intersecting walls, sizes in a plausible range. Catches
               typos and unit slips, which are most first-draft errors.

    --view     3D and plan drawings. Catches an object on the wrong wall or
               rotated ninety degrees -- things that are arithmetically fine
               and obviously wrong to look at.

    --solve    the real one. Mark the four corners of ONE rectangle you
               trust, usually a window or door frame, which gives the camera
               pose; then the WHOLE model is projected onto your photograph.
               Every other measurement in the model is checked at once,
               against the room itself, in the one place errors cannot hide.

Nothing here reads a scan, a point cloud or a splat, and nothing here has to.
The model is the tape measurements and the photographs, and that is the whole
input. Both this file and `rect_pnp.py` import cleanly with every Gaussian,
PLY and torch module blocked, which is checked rather than assumed.

That independence is the point of the approach, not a side effect: a
photogrammetric scan carries an unknown global scale and whatever it failed
to capture, while a tape gives metres directly and a missing measurement is
a measurement you can go and take.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT = os.path.join(HERE, "room.json")

# Which planes a rectangle may live on, and how the room sits relative to
# each. `axis` is the coordinate the plane fixes; `side` is +1 when the room
# is on the positive side of it.
WALLS = {
    "x0":      dict(axis=0, at="0", side=+1),
    "y0":      dict(axis=1, at="0", side=+1),
    "xL":      dict(axis=0, at="L", side=-1),
    "yW":      dict(axis=1, at="W", side=-1),
    "floor":   dict(axis=2, at="0", side=+1),
    "ceiling": dict(axis=2, at="H", side=-1),
}

PALETTE = ["#c8873f", "#4f7fc0", "#5a9e5a", "#b1543f", "#8267ad",
           "#4aa3a3", "#b07aa1", "#7f7f7f"]


# ══════════════════════════════════════════════════════════════════════
# Geometry
# ══════════════════════════════════════════════════════════════════════

def wall_axes(on, room):
    """
    Where a wall's own 2D frame sits in room coordinates.

    Returns (origin, right, up) with `right` pointing to the RIGHT AS SEEN
    FROM INSIDE THE ROOM and `up` vertical. That "as seen from inside" is the
    entire reason this function exists: on the y = 0 wall the room is at
    y > 0, so you look at it along -y, and the room's +x then runs to your
    LEFT. Writing the corners out by hand gets this backwards about half the
    time, and a rectangle whose corners are ordered backwards produces a
    mirrored pose that reprojects perfectly and is wrong.

    So `u_m` in the model file always means "distance from the origin corner
    along the wall", measured the way a tape lies, and the visual ordering is
    derived here instead of being the user's problem.
    """
    L, W, H = room
    if on == "x0":
        return np.array([0.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0]), \
            np.array([0.0, 0.0, 1.0])
    if on == "xL":
        return np.array([L, 0.0, 0.0]), np.array([0.0, -1.0, 0.0]), \
            np.array([0.0, 0.0, 1.0])
    if on == "y0":
        return np.array([0.0, 0.0, 0.0]), np.array([-1.0, 0.0, 0.0]), \
            np.array([0.0, 0.0, 1.0])
    if on == "yW":
        return np.array([0.0, W, 0.0]), np.array([1.0, 0.0, 0.0]), \
            np.array([0.0, 0.0, 1.0])
    if on == "floor":
        return np.array([0.0, 0.0, 0.0]), np.array([1.0, 0.0, 0.0]), \
            np.array([0.0, 1.0, 0.0])
    if on == "ceiling":
        return np.array([0.0, 0.0, H]), np.array([1.0, 0.0, 0.0]), \
            np.array([0.0, 1.0, 0.0])
    raise ValueError(f"unknown wall {on!r}; use one of {sorted(WALLS)}")


def _wall_u_axis(on):
    """The direction `u_m` is measured in, which is always away from origin."""
    return {"x0": np.array([0.0, 1.0, 0.0]),
            "xL": np.array([0.0, 1.0, 0.0]),
            "y0": np.array([1.0, 0.0, 0.0]),
            "yW": np.array([1.0, 0.0, 0.0]),
            "floor": np.array([1.0, 0.0, 0.0]),
            "ceiling": np.array([1.0, 0.0, 0.0])}[on]


def rect_corners(obj, room):
    """
    Four corners of a flat rectangle, ordered top-left, top-right,
    bottom-right, bottom-left AS SEEN FROM INSIDE THE ROOM.

    That ordering is what `rect_pnp.py` asks you to click, so it has to match
    the picture rather than the arithmetic.
    """
    if "corners_m" in obj:
        return np.asarray(obj["corners_m"], float).reshape(4, 3)

    on = obj["on"]
    o, right, up = wall_axes(on, room)
    uax = _wall_u_axis(on)
    u, w = float(obj["u_m"]), float(obj["w_m"])

    # `offset_m` pushes the rectangle off its wall, into the room.
    #
    # A wall is rarely one plane. The club room's door wall carries several
    # surfaces at different depths -- recesses, a boxed-in pillar, a service
    # duct -- and a rectangle on one of them is NOT on the wall plane. Giving
    # the corners explicitly would express it, but computing four 3D points
    # by hand is exactly the arithmetic this shorthand exists to avoid, and
    # the one place a sign error produces a plausible-looking wrong answer.
    #
    # This is not a nuisance to work around. Surfaces at different depths are
    # extra PLANES, and planes are what condition the solve: a flat wall
    # contributes one, a wall with two recesses contributes three.
    off = float(obj.get("offset_m", 0.0))
    if off:
        inward = {"x0": np.array([1.0, 0, 0]), "xL": np.array([-1.0, 0, 0]),
                  "y0": np.array([0, 1.0, 0]), "yW": np.array([0, -1.0, 0]),
                  "floor": np.array([0, 0, 1.0]),
                  "ceiling": np.array([0, 0, -1.0])}[on]
        o = o + off * inward

    if on in ("floor", "ceiling"):
        v, h = float(obj["v_m"]), float(obj["h_m"])
        base = o + u * uax + v * np.array([0.0, 1.0, 0.0])
    else:
        z, h = float(obj["z_m"]), float(obj["h_m"])
        base = o + u * uax + z * up

    # The two in-plane corners of the patch, in ROOM terms, then ordered by
    # which is visually left.
    p0 = base
    p1 = base + w * uax
    second = up if on not in ("floor", "ceiling") else np.array([0.0, 1.0, 0.0])
    if on in ("floor", "ceiling"):
        second = np.array([0.0, 1.0, 0.0])
        q0, q1 = p0 + h * second, p1 + h * second
        # viewed from above with +y as image-up
        lo, hi = (p0, p1) if float(right @ uax) > 0 else (p1, p0)
        lo2, hi2 = (q0, q1) if float(right @ uax) > 0 else (q1, q0)
        return np.array([lo2, hi2, hi, lo])

    top0, top1 = p0 + h * up, p1 + h * up
    if float(right @ uax) > 0:          # u runs to the right as seen
        return np.array([top0, top1, p1, p0])
    return np.array([top1, top0, p0, p1])


def box_corners(obj):
    """
    Eight corners of an oriented box.

    `at_m` is the corner NEAREST THE ORIGIN before rotation -- the corner you
    can actually reach with a tape from two walls -- and the box extends from
    it along +x, +y, +z by `size_m`. `yaw_deg` then turns it about the
    vertical line through `at_m`, so rotating a box never moves the corner
    you measured.
    """
    at = np.asarray(obj["at_m"], float)
    sx, sy, sz = [float(v) for v in obj["size_m"]]
    c = np.array([[0, 0, 0], [sx, 0, 0], [sx, sy, 0], [0, sy, 0],
                  [0, 0, sz], [sx, 0, sz], [sx, sy, sz], [0, sy, sz]], float)
    yaw = math.radians(float(obj.get("yaw_deg", 0.0)))
    if yaw:
        ca, sa = math.cos(yaw), math.sin(yaw)
        R = np.array([[ca, -sa, 0.0], [sa, ca, 0.0], [0.0, 0.0, 1.0]])
        c = c @ R.T
    return c + at


BOX_EDGES = [(0, 1), (1, 2), (2, 3), (3, 0),
             (4, 5), (5, 6), (6, 7), (7, 4),
             (0, 4), (1, 5), (2, 6), (3, 7)]

BOX_FACES = [(0, 1, 2, 3), (4, 5, 6, 7), (0, 1, 5, 4),
             (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)]


# ══════════════════════════════════════════════════════════════════════
# The model
# ══════════════════════════════════════════════════════════════════════

def missing_fields(model, obj):
    """Which numbers this object still needs before it can be used."""
    out = []
    if model.kind(obj) == "box":
        if any(v is None for v in obj.get("at_m", [None] * 3)):
            out.append("at_m")
        sz = obj.get("size_m", [None] * 3)
        if any(v is None for v in sz):
            lbl = ["size along x", "size along y", "height"]
            out += [lbl[k] for k, v in enumerate(sz) if v is None]
    elif "corners_m" not in obj:
        for f in ("u_m", "z_m", "w_m", "h_m"):
            if obj.get(f) is None:
                out.append(f)
        if obj.get("on") in ("floor", "ceiling") and obj.get("v_m") is None:
            out.append("v_m")
    return out


class RoomModel:
    def __init__(self, data):
        self.data = data
        self.room = np.asarray(data["room_m"], float)
        self.objects = data["objects"]

    # ── io ────────────────────────────────────────────────────────────
    @classmethod
    def load(cls, path):
        with open(path, "r", encoding="utf-8") as f:
            return cls(json.load(f))

    def save(self, path):
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.data, f, indent=2, ensure_ascii=False)
        return path

    # ── geometry accessors ────────────────────────────────────────────
    def kind(self, o):
        return o.get("kind", "box" if "at_m" in o else "rect")

    def corners(self, o):
        return (box_corners(o) if self.kind(o) == "box"
                else rect_corners(o, self.room))

    def segments(self, o):
        """Every straight edge of an object, as 3D endpoint pairs."""
        c = self.corners(o)
        if self.kind(o) == "box":
            return [(c[a], c[b]) for a, b in BOX_EDGES]
        return [(c[i], c[(i + 1) % 4]) for i in range(4)]

    def rect_objects(self):
        return [o for o in self.objects if self.kind(o) == "rect"]

    def colour(self, i):
        return self.objects[i].get("colour", PALETTE[i % len(PALETTE)])

    # ── sanity ────────────────────────────────────────────────────────
    def check(self, verbose=True):
        """
        Arithmetic that catches typos and unit slips.

        Deliberately noisy rather than strict: it reports and does not
        refuse, because a wardrobe really can touch the ceiling and a desk
        really can stand 2 cm from a wall. The value is in reading the list,
        not in it being empty.
        """
        L, W, H = self.room
        problems, notes = [], []
        if verbose:
            print(f"  room {L:.2f} x {W:.2f} x {H:.2f} m "
                  f"= {L*W:.1f} m2 floor, {L*W*H:.1f} m3")
            if not (1.0 < L < 20 and 1.0 < W < 20 and 1.8 < H < 5.0):
                problems.append("room dimensions are implausible — metres?")

        seen = set()
        pending = []
        for i, o in enumerate(self.objects):
            nm = o.get("name", f"object {i+1}")
            if nm in seen:
                problems.append(f"{nm}: duplicate name")
            seen.add(nm)

            # A model being measured is half-written for most of its life.
            # Crashing on the first unmeasured field tells you nothing about
            # the other five, so missing values are collected and listed.
            missing = missing_fields(self, o)
            if missing:
                pending.append((nm, missing))
                if verbose:
                    print(f"    {'box ' if self.kind(o) == 'box' else 'rect'}"
                          f" {nm:<16} not measured yet: {', '.join(missing)}")
                continue
            c = self.corners(o)
            lo, hi = c.min(axis=0), c.max(axis=0)
            size = hi - lo

            out = []
            for k, ax in enumerate("xyz"):
                if lo[k] < -0.02:
                    out.append(f"{ax} < 0 by {-lo[k]*100:.0f} cm")
                if hi[k] > self.room[k] + 0.02:
                    out.append(f"{ax} past the room by "
                               f"{(hi[k]-self.room[k])*100:.0f} cm")
            if out:
                # A negative offset_m means the thing is set INTO the wall --
                # a recessed door leaf, a window reveal, a niche. That puts it
                # a little outside the room box by construction, and calling
                # it a problem would flag correct modelling. Only an
                # excursion too large for a reveal is a real error.
                worst = max(max(-lo[k], hi[k] - self.room[k]) for k in range(3))
                if worst <= 0.40:
                    notes.append(f"{nm}: reaches {worst*100:.0f} cm beyond "
                                 f"the room box — a recess or a reveal, not "
                                 f"an error")
                else:
                    problems.append(f"{nm}: outside the room — "
                                    + ", ".join(out))

            if self.kind(o) == "box":
                if size.min() < 0.05:
                    notes.append(f"{nm}: thinnest side {size.min()*100:.0f} cm"
                                 " — a flat panel is better as a rect")
                if size.max() > 3.5:
                    problems.append(f"{nm}: {size.max():.2f} m across — cm "
                                    "entered as metres?")
            else:
                w = float(np.linalg.norm(c[1] - c[0]))
                h = float(np.linalg.norm(c[3] - c[0]))
                if min(w, h) < 0.05:
                    problems.append(f"{nm}: {w*100:.0f} x {h*100:.0f} cm — "
                                    "degenerate")
            if verbose:
                tag = "box " if self.kind(o) == "box" else "rect"
                print(f"    {tag} {nm:<16} {size[0]:.2f} x {size[1]:.2f} x "
                      f"{size[2]:.2f} m   at ({lo[0]:.2f}, {lo[1]:.2f}, "
                      f"{lo[2]:.2f})")

        # Boxes sharing volume is usually a placement error, though a
        # nightstand tucked under a shelf is legitimate, so it is a note.
        boxes = [(i, o) for i, o in enumerate(self.objects)
                 if self.kind(o) == "box" and not missing_fields(self, o)]
        for a in range(len(boxes)):
            for b in range(a + 1, len(boxes)):
                ca, cb = self.corners(boxes[a][1]), self.corners(boxes[b][1])
                lo = np.maximum(ca.min(0), cb.min(0))
                hi = np.minimum(ca.max(0), cb.max(0))
                ov = hi - lo
                if (ov > 0.03).all():
                    notes.append(
                        f"{boxes[a][1].get('name')} and "
                        f"{boxes[b][1].get('name')} overlap by "
                        f"{ov[0]*100:.0f} x {ov[1]*100:.0f} x "
                        f"{ov[2]*100:.0f} cm")

        # Two rectangles on the SAME wall cannot occupy the same patch of it.
        # Worth checking explicitly because it is the one modelling error
        # with no visual tell: the plan view draws coplanar rects as
        # overlapping line segments, which looks like a single thicker line,
        # and the 3D view hides one behind the other exactly.
        rs = [o for o in self.rect_objects()
              if "on" in o and not missing_fields(self, o)]
        for a in range(len(rs)):
            for b in range(a + 1, len(rs)):
                A, B = rs[a], rs[b]
                if A["on"] != B["on"]:
                    continue
                # Same wall NAME is not the same plane. A recessed door and
                # the face it sits in share "y0" and are 27 cm apart, so
                # comparing only u and z reports them as occupying the same
                # patch when they are simply at different depths.
                if abs(float(A.get("offset_m", 0.0))
                       - float(B.get("offset_m", 0.0))) > 0.005:
                    continue
                v1, v2 = ("v_m", "h_m") if A["on"] in ("floor", "ceiling") \
                    else ("z_m", "h_m")
                du = min(A["u_m"] + A["w_m"], B["u_m"] + B["w_m"]) \
                    - max(A["u_m"], B["u_m"])
                dv = min(A[v1] + A[v2], B[v1] + B[v2]) \
                    - max(A[v1], B[v1])
                # Full containment is an inset, not a clash: a door sits
                # inside its wall face, a pane sits inside its door. Only
                # PARTIAL overlap means two things claim the same patch.
                inside = (
                    (A["u_m"] >= B["u_m"] - 1e-6 and
                     A["u_m"] + A["w_m"] <= B["u_m"] + B["w_m"] + 1e-6 and
                     A[v1] >= B[v1] - 1e-6 and
                     A[v1] + A[v2] <= B[v1] + B[v2] + 1e-6) or
                    (B["u_m"] >= A["u_m"] - 1e-6 and
                     B["u_m"] + B["w_m"] <= A["u_m"] + A["w_m"] + 1e-6 and
                     B[v1] >= A[v1] - 1e-6 and
                     B[v1] + B[v2] <= A[v1] + A[v2] + 1e-6))
                if du > 0.01 and dv > 0.01 and inside:
                    notes.append(
                        f"{A.get('name')} sits inside {B.get('name')} "
                        f"— read as an opening, not a clash")
                elif du > 0.01 and dv > 0.01:
                    problems.append(
                        f"{A.get('name')} and {B.get('name')} are both on "
                        f"wall {A['on']} and overlap by {du*100:.1f} x "
                        f"{dv*100:.1f} cm — two things cannot share the "
                        f"same patch of wall")

        # A plane is a wall AND a depth: two faces of a stepped wall are two
        # planes, and that is exactly what conditions the solve.
        planes = {(o.get("on"), round(float(o.get("offset_m", 0.0)), 3))
                  for o in self.rect_objects()
                  if "on" in o and not missing_fields(self, o)}
        if verbose:
            print()
            if len(planes) >= 2:
                desc = ', '.join(f"{w}" + (f"{d:+.2f}m" if d else "")
                                 for w, d in sorted(planes))
                print(f"  rectangles on {len(planes)} different planes "
                      f"({desc}) — good, that is what removes the pose "
                      f"ambiguity")
            elif planes:
                w, d = planes.pop()
                print(f"  rectangles on ONE plane ({w}"
                      + (f"+{d:.2f}m" if d else "") + ") only. Add one on "
                      f"another wall, another depth, or the floor:")
                print(f"  a single plane is the weakly conditioned case.")
            else:
                print("  no flat rectangles yet. --solve needs one to get the")
                print("  pose from; a window or door frame is the usual pick.")
            for p in problems:
                print(f"  [PROBLEM] {p}")
            for n in notes:
                print(f"  [note] {n}")
            if pending:
                print()
                print(f"  {len(pending)} object(s) still unmeasured:")
                for nm, miss in pending:
                    print(f"     {nm}: {', '.join(miss)}")
            if not problems:
                print("  no arithmetic problems in what is measured.")
        return problems, notes

    # ── projection ────────────────────────────────────────────────────
    def project_segments(self, R, t, K, dist, near=0.05):
        """
        Each object's edges in the image, clipped to what is in front.

        Segments crossing the camera plane are clipped rather than dropped:
        an object you are standing inside -- a bed you are leaning over --
        otherwise vanishes entirely at exactly the moment its outline is
        most useful.
        """
        import cv2
        out = []
        for i, o in enumerate(self.objects):
            segs = []
            for A, B in self.segments(o):
                a = R @ A + t
                b = R @ B + t
                if a[2] < near and b[2] < near:
                    continue
                if a[2] < near:
                    s = (near - a[2]) / (b[2] - a[2])
                    a = a + s * (b - a)
                elif b[2] < near:
                    s = (near - b[2]) / (a[2] - b[2])
                    b = b + s * (a - b)
                p, _ = cv2.projectPoints(
                    np.stack([a, b]), np.zeros(3), np.zeros(3), K, dist)
                segs.append(p.reshape(2, 2))
            out.append((i, o, segs))
        return out

    def overlay(self, img, R, t, K, dist, thickness=2, label=True):
        """Draw the model over a photograph, in the style of the references."""
        import cv2
        v = img.copy()
        for i, o, segs in self.project_segments(R, t, K, dist):
            col = _bgr(self.colour(i))
            for s in segs:
                p, q = s[0], s[1]
                if not (np.isfinite(p).all() and np.isfinite(q).all()):
                    continue
                if max(abs(p).max(), abs(q).max()) > 1e5:
                    continue
                # Do not draw an edge that sweeps across the whole picture.
                #
                # An edge running from near the camera out past it projects
                # to a line hundreds of times the width of the frame, and
                # drawing it produces a long diagonal that crosses
                # everything. It looks exactly like a badly placed object:
                # on the drone footage the bed and mattress threw four such
                # diagonals over the posters and the window, and the natural
                # reading was that the bed was modelled in the wrong place.
                # It was not -- the bed was simply almost entirely behind
                # the lens, and the measurement agreed with the model to
                # 1.4 px on everything actually visible.
                #
                # A projected edge longer than a few diagonals of the image
                # carries no usable information about where the object is,
                # so it is clipped to the frame and dropped if nothing of it
                # survives. The overlay then shows what the model predicts
                # you can SEE, which is the only thing a person can check.
                H_, W_ = v.shape[:2]
                diag = float(np.hypot(W_, H_))
                if float(np.linalg.norm(q - p)) > 4.0 * diag:
                    continue
                ok_, a_, b_ = cv2.clipLine(
                    (0, 0, W_, H_),
                    (int(p[0]), int(p[1])), (int(q[0]), int(q[1])))
                if not ok_:
                    continue
                cv2.line(v, a_, b_, col, thickness, cv2.LINE_AA)
            if label and segs:
                # Same magnitude guard as the lines above, which this was
                # missing. An edge passing close to the camera plane
                # projects to a huge but FINITE coordinate, so the isfinite
                # filter lets it through; int() of it is a Python integer too
                # large for a C int, and OpenCV reports that as "Can't parse
                # 'org'. Sequence item has a wrong type" -- a type error for
                # what is really an overflow, which sends you looking in the
                # wrong place entirely.
                pts = np.concatenate(segs, 0)
                pts = pts[np.isfinite(pts).all(1)]
                pts = pts[(np.abs(pts) < 1e5).all(1)]
                if len(pts):
                    c = pts.mean(0)
                    H_, W_ = v.shape[:2]
                    x = int(np.clip(c[0] + 3, 2, W_ - 2))
                    y = int(np.clip(c[1] + 3, 12, H_ - 4))
                    nm = o.get("name", "")
                    cv2.putText(v, nm, (x, y), cv2.FONT_HERSHEY_SIMPLEX,
                                0.62, (0, 0, 0), 4, cv2.LINE_AA)
                    cv2.putText(v, nm, (x, y), cv2.FONT_HERSHEY_SIMPLEX,
                                0.62, col, 2, cv2.LINE_AA)
        return v

    # ── export ────────────────────────────────────────────────────────
    def export_rects(self, path):
        """
        The flat rectangles, in the format `rect_pnp.py --room` reads.

        Only rects, not box faces. A box face's corners are exactly what the
        reference results show performing worst -- hand-marked box corners
        gave 56 cm against 27 cm for the same boxes matched on their sides --
        because the corner of a bed under a duvet is not a place you can
        point at, while its long edge is a line you can follow.
        """
        rects = []
        for o in self.rect_objects():
            rects.append({"name": o.get("name", "rect"),
                          "corners_m": self.corners(o).tolist()})
        out = {"_note": [
            f"generated by room_model.py from {os.path.basename(DEFAULT)}",
            "corner order is top-left, top-right, bottom-right, bottom-left",
            "as seen from inside the room -- which is what the picker asks",
            "you to click. Do not reorder these by hand."],
            "rectangles": rects}
        with open(path, "w", encoding="utf-8") as f:
            json.dump(out, f, indent=2, ensure_ascii=False)
        return path, len(rects)


def _bgr(hexcol):
    h = hexcol.lstrip("#")
    r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
    return (b, g, r)


# ══════════════════════════════════════════════════════════════════════
# Drawing
# ══════════════════════════════════════════════════════════════════════

def view(model, save=None, show=True):
    """3D and plan, side by side. Catches what arithmetic cannot."""
    import matplotlib
    if not show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    L, W, H = model.room
    fig = plt.figure(figsize=(15, 6.5))
    ax = fig.add_subplot(121, projection="3d")

    # The two walls and the floor of the corner, faintly.
    for poly, c in [([[0, 0, 0], [L, 0, 0], [L, 0, H], [0, 0, H]], "#dcdcdc"),
                    ([[0, 0, 0], [0, W, 0], [0, W, H], [0, 0, H]], "#e6e6e6"),
                    ([[0, 0, 0], [L, 0, 0], [L, W, 0], [0, W, 0]], "#f0f0f0")]:
        ax.add_collection3d(Poly3DCollection(
            [poly], facecolor=c, edgecolor="#b0b0b0", alpha=0.55, zorder=0))

    skipped = []
    for i, o in enumerate(model.objects):
        if missing_fields(model, o):
            skipped.append(o.get("name", f"object {i+1}"))
            continue
        c = model.corners(o)
        col = model.colour(i)
        if model.kind(o) == "box":
            ax.add_collection3d(Poly3DCollection(
                [[c[j] for j in f] for f in BOX_FACES],
                facecolor=col, edgecolor="#333333", alpha=0.62, linewidths=0.7))
        else:
            ax.add_collection3d(Poly3DCollection(
                [list(c)], facecolor=col, edgecolor="#333333", alpha=0.85,
                linewidths=0.9))
        m = c.mean(0)
        ax.text(m[0], m[1], m[2], o.get("name", ""), fontsize=8.5,
                weight="bold")

    ax.set_xlim(0, L); ax.set_ylim(0, W); ax.set_zlim(0, H)
    try:
        ax.set_box_aspect((L, W, H))
    except (AttributeError, TypeError):
        pass
    ax.set_xlabel("x (m) — along wall y=0", labelpad=10)
    ax.set_ylabel("y (m) — along wall x=0", labelpad=10)
    ax.set_zlabel("z (m) — up", labelpad=6)
    ax.view_init(elev=22, azim=-125)
    t = "the model — the origin is the corner at (0,0,0)"
    if skipped:
        t += f"\n(not yet measured, not drawn: {', '.join(skipped)})"
    ax.set_title(t, fontsize=10)

    ax2 = fig.add_subplot(122)
    ax2.add_patch(plt.Rectangle((0, 0), L, W, fill=False, lw=2.0,
                                edgecolor="#555555"))
    for i, o in enumerate(model.objects):
        if missing_fields(model, o):
            continue
        c = model.corners(o)
        col = model.colour(i)
        lo, hi = c.min(0), c.max(0)
        if model.kind(o) == "box":
            ax2.add_patch(plt.Rectangle((lo[0], lo[1]), hi[0] - lo[0],
                                        hi[1] - lo[1], facecolor=col,
                                        edgecolor="#333", alpha=0.65))
        else:
            ax2.plot([lo[0], hi[0]], [lo[1], hi[1]], color=col, lw=4,
                     solid_capstyle="butt")
        m = c.mean(0)
        ax2.annotate(o.get("name", ""), (m[0], m[1]), fontsize=8.5,
                     ha="center", weight="bold")
    ax2.plot([0], [0], "ko", ms=9)
    ax2.annotate("origin corner", (0, 0), fontsize=9,
                 xytext=(8, 8), textcoords="offset points")
    ax2.set_xlim(-0.3, L + 0.3); ax2.set_ylim(-0.3, W + 0.3)
    ax2.set_aspect("equal")
    ax2.grid(alpha=0.3)
    ax2.set_xlabel("x (m)"); ax2.set_ylabel("y (m)")
    ax2.set_title("plan — from above")

    fig.tight_layout(pad=1.6)
    if save:
        # bbox_inches="tight" as well as tight_layout: the 3D axes reserve
        # space for labels they then draw outside it, so the plan's x-label
        # gets clipped off the bottom without this.
        fig.savefig(save, dpi=125, bbox_inches="tight")
    if show:
        plt.show()
    else:
        plt.close(fig)
    return save


# ══════════════════════════════════════════════════════════════════════
# Template and wizard
# ══════════════════════════════════════════════════════════════════════

TEMPLATE = {
    "_how_to_measure": [
        "Stand in one corner. That corner is (0, 0, 0). The two walls",
        "meeting there are the planes x=0 and y=0, and the floor is z=0.",
        "",
        "room_m is [L, W, H]: L along the y=0 wall, W along the x=0 wall,",
        "H floor to ceiling. Measure all three with a tape. H especially:",
        "it is the one people guess, and every height in the model sits on",
        "top of it.",
        "",
        "WHAT TO PUT IN, AND WHAT TO LEAVE OUT",
        "Model the room's SHAPES: furniture and architecture. A bed, a desk,",
        "a wardrobe, a door frame, a window. Leave out posters, pictures,",
        "screens and other flat decoration, even though they are easy to",
        "mark -- they move, they are particular to one room, and a poster is",
        "close to being a texture patch, which is the kind of detail this",
        "whole approach exists to stop leaning on. A window frame is part of",
        "the building; a poster is something hanging on it.",
        "",
        "RECTANGLES (window, door, a flat panel that is part of the room):",
        "  on   which plane: x0, y0, xL, yW, floor, ceiling",
        "  u_m  distance FROM THE ORIGIN CORNER along that wall",
        "  z_m  height of its BOTTOM edge off the floor",
        "  w_m, h_m  its width and height",
        "Never mind which way is left in the photo -- that is worked out",
        "for you from which side of the wall the room is on.",
        "",
        "BOXES (bed, desk, nightstand, shelf unit, wardrobe):",
        "  at_m    the corner NEAREST the origin, as [x, y, z]",
        "  size_m  [along x, along y, up] before any rotation",
        "  yaw_deg turn about the vertical through at_m; 0 for furniture",
        "          square to the walls, which is most of it",
        "",
        "Delete what you do not have. Six or seven objects is plenty --",
        "this is meant to be an abstract model, not a copy of the room.",
        "",
        "Then:  --check, then --view, then --solve on a photo.",
        "When --solve asks which object to mark, prefer a BOX. Its corners",
        "span three planes rather than one, which removes the pose",
        "ambiguity outright and conditions the solve far better."
    ],
    "room_m": [3.60, 2.70, 2.65],
    "objects": [
        {"name": "bed", "kind": "box",
         "at_m": [0.40, 0.10, 0.00], "size_m": [1.90, 0.90, 0.45],
         "yaw_deg": 0},
        {"name": "desk", "kind": "box",
         "at_m": [2.55, 0.05, 0.00], "size_m": [1.00, 0.60, 0.75],
         "yaw_deg": 0},
        {"name": "nightstand", "kind": "box",
         "at_m": [0.00, 0.10, 0.00], "size_m": [0.40, 0.38, 0.55],
         "yaw_deg": 0},
        {"name": "wardrobe", "kind": "box",
         "at_m": [0.05, 2.06, 0.00], "size_m": [1.00, 0.60, 2.00],
         "yaw_deg": 0},
        {"name": "window", "kind": "rect", "on": "y0",
         "u_m": 1.05, "z_m": 1.00, "w_m": 1.10, "h_m": 1.20},
        {"name": "door", "kind": "rect", "on": "x0",
         "u_m": 1.15, "z_m": 0.00, "w_m": 0.82, "h_m": 2.02}
    ]
}


def wizard(path):
    """Questions instead of a text editor. The file is editable either way."""
    print("=" * 68)
    print("  Stand in a corner of the room. That corner is the origin.")
    print("  Everything is measured from there, in METRES.")
    print("  Blank answer = stop adding.")
    print("=" * 68)

    def ask(q, default=None):
        s = input(f"  {q}" + (f" [{default}]" if default is not None else "")
                  + ": ").strip()
        if not s and default is not None:
            return float(default)
        return float(s) if s else None

    print("\n  The room itself.")
    L = ask("length along the wall on your right (y=0)", 3.60)
    W = ask("length along the wall on your left  (x=0)", 2.70)
    H = ask("floor to ceiling", 2.65)
    data = {"_how_to_measure": TEMPLATE["_how_to_measure"],
            "room_m": [L, W, H], "objects": []}

    print("\n  Flat rectangles: window, door, poster. At least one, and two")
    print("  on DIFFERENT walls is much better than two on the same wall.")
    while True:
        nm = input("\n  name (blank to move on): ").strip()
        if not nm:
            break
        on = input("    which wall — x0 / y0 / xL / yW / floor: ").strip()
        if on not in WALLS:
            print(f"    not a wall. use one of {sorted(WALLS)}")
            continue
        data["objects"].append({
            "name": nm, "kind": "rect", "on": on,
            "u_m": ask("along that wall, from the origin corner"),
            "z_m": ask("height of its bottom edge"),
            "w_m": ask("width"), "h_m": ask("height")})

    print("\n  Boxes: bed, desk, nightstand, wardrobe.")
    while True:
        nm = input("\n  name (blank to finish): ").strip()
        if not nm:
            break
        data["objects"].append({
            "name": nm, "kind": "box",
            "at_m": [ask("nearest corner, distance from the x=0 wall"),
                     ask("nearest corner, distance from the y=0 wall"),
                     ask("height of its underside", 0.0)],
            "size_m": [ask("size along x"), ask("size along y"),
                       ask("height")],
            "yaw_deg": ask("rotation in degrees, 0 if square to the walls",
                           0.0)})

    m = RoomModel(data)
    m.save(path)
    print(f"\n  wrote {path}")
    print()
    m.check()
    return 0


# ══════════════════════════════════════════════════════════════════════
# Solve against a photograph
# ══════════════════════════════════════════════════════════════════════
# Marking a BOX
# ══════════════════════════════════════════════════════════════════════

def corner_blurb(model, obj, i):
    """
    Plain words for which physical corner number `i` is.

    Box corners cannot be labelled "top-left" the way a rectangle's can --
    which one is left depends entirely on where you are standing. What does
    not depend on that is the room: a corner is near or far from each wall,
    and on the floor or on top. So they are described that way, and the
    schematic beside the photo carries the rest.
    """
    c = box_corners(obj)
    p = c[i]
    L, W, H = model.room
    lo, hi = c.min(0), c.max(0)
    xs = "nearer the x=0 wall" if p[0] <= (lo[0] + hi[0]) / 2 else \
        "further from the x=0 wall"
    ys = "nearer the y=0 wall" if p[1] <= (lo[1] + hi[1]) / 2 else \
        "further from the y=0 wall"
    zs = "underside" if p[2] <= (lo[2] + hi[2]) / 2 else "top"
    return f"{zs}, {xs}, {ys}"


def _schematic(model, obj, az, el, target, panel=300):
    """
    A little wireframe of the object, numbered, drawn from an orbit the
    user controls.

    This exists because the alternative does not work. To mark a box you
    must say which of its eight corners you are clicking, and there is no
    wording that is unambiguous from an unknown viewpoint -- "the left one"
    depends on where you stand, which is the very thing being solved for.
    Letting the viewpoint be turned until the picture matches the photograph
    makes the correspondence something you can see rather than parse.

    Back edges are drawn faint so the near face reads as near; the corner
    being asked for is filled.
    """
    import cv2
    c = model.corners(obj)

    # Exaggerate the thin axis, and say so.
    #
    # A bed frame is 15 cm of wood on a 2 m bed. Fitted honestly into the
    # panel, its eight corner markers collapse onto four: the closest pair
    # sits 10.7 px apart against a marker radius of 6 to 9, and no viewpoint
    # fixes it -- measured across elevations from 5 to 70 degrees, the
    # separation only gets worse, because a 13:1 ratio is a property of the
    # object and not of where you look at it from.
    #
    # This diagram is a key for telling corner 0 from corner 4. It is not a
    # measurement and nothing is read off it, so stretching the short axis
    # costs nothing real and is what makes it usable at all. The caption
    # says "not to scale" so it is never mistaken for the model.
    scaled = False
    if model.kind(obj) == "box" and len(c) == 8:
        axes = [c[1] - c[0], c[3] - c[0], c[4] - c[0]]
        lens = np.array([np.linalg.norm(a) for a in axes])
        if lens.min() > 1e-9:
            want = 0.35 * lens.max()
            fac = np.maximum(1.0, want / lens)
            if fac.max() > 1.05:
                u = [a / l for a, l in zip(axes, lens)]
                mid = c.mean(0)
                rel = c - mid
                c = mid + sum(np.outer(rel @ ui, ui) * f
                              for ui, f in zip(u, fac))
                scaled = True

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
    q = cam[:, :2] / cam[:, 2:3]              # focal 1, then fit to the panel

    m = 0.16 * panel
    lo, hi = q.min(0), q.max(0)
    s = (panel - 2 * m) / max((hi - lo).max(), 1e-9)
    pix = (q - (lo + hi) / 2) * s + panel / 2

    img = np.full((panel, panel, 3), 30, np.uint8)
    depth = cam[:, 2]
    dmid = depth.mean()
    edges = (BOX_EDGES if model.kind(obj) == "box"
             else [(0, 1), (1, 2), (2, 3), (3, 0)])
    for a_, b_ in edges:
        near = (depth[a_] + depth[b_]) / 2 <= dmid
        col = (200, 200, 200) if near else (78, 78, 78)
        cv2.line(img, tuple(pix[a_].astype(int)), tuple(pix[b_].astype(int)),
                 col, 2 if near else 1, cv2.LINE_AA)
    for i, p in enumerate(pix):
        hit = (i == target)
        cv2.circle(img, tuple(p.astype(int)), 9 if hit else 6,
                   (60, 220, 255) if hit else (150, 150, 150),
                   -1 if hit else 1, cv2.LINE_AA)
        cv2.putText(img, str(i), (int(p[0]) + 10, int(p[1]) - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    (60, 220, 255) if hit else (170, 170, 170), 1, cv2.LINE_AA)
    cv2.rectangle(img, (0, 0), (panel - 1, panel - 1), (120, 120, 120), 1)
    cv2.putText(img, "[ ] turn   - = tilt", (8, panel - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.44, (160, 160, 160), 1, cv2.LINE_AA)
    if scaled:
        cv2.putText(img, "thin axis exaggerated - not to scale",
                    (8, panel - 26), cv2.FONT_HERSHEY_SIMPLEX, 0.40,
                    (120, 170, 210), 1, cv2.LINE_AA)
    return img


def pick_object_corners(img, model, obj, refine=True):
    """
    Mark whatever corners of this object you can actually see.

    Occluded corners are SKIPPED rather than guessed. A box against a wall
    hides two or three of its eight corners, and a guessed corner is not a
    weak measurement, it is a wrong one -- it pulls the pose while looking
    exactly like a good observation to the solver.

    Returns (points, indices) so the caller knows which model corners the
    clicks correspond to. Four are needed; five or six spanning both the
    top and the underside are much better, because corners all on one face
    are coplanar and throw away the advantage of using a box at all.
    """
    import cv2
    kind = model.kind(obj)
    n = 8 if kind == "box" else 4
    name = obj.get("name", "object")
    H, W = img.shape[:2]
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    pts, idxs = [], []
    cur = [0, 0]
    az, el = [35.0], [22.0]
    # `next` is the corner being asked for. Both a click and a skip advance
    # it, which is why it is one counter and not len(pts): the two diverge
    # the moment a hidden corner is skipped, and conflating them silently
    # mislabels every corner after the first skip.
    state = {"quit": False, "next": 0}

    # Layout. The photograph gets its own rectangle and NOTHING is drawn on
    # top of it: the banner, the footer and the two insets each have their
    # own space. An earlier version composited the banner over the frame and
    # it covered the top of the wall -- including two of the corners being
    # asked for, which cannot be clicked if they cannot be seen. A marking
    # tool that hides part of what you are marking is worse than no tool.
    BANNER, FOOTER, PANEL = 64, 30, min(300, max(200, W // 4))
    PAD = 14
    CW = W + PANEL + 2 * PAD
    CH = max(H, BANNER + PANEL + PAD + PANEL + PAD) + BANNER + FOOTER
    OX, OY = 0, BANNER                      # where the photo sits in canvas

    def on_mouse(ev, x, y, _f, _p):
        # Canvas coordinates in, image coordinates out.
        x, y = x - OX, y - OY
        cur[0], cur[1] = x, y
        inside = 0 <= x < W and 0 <= y < H
        if ev == cv2.EVENT_LBUTTONDOWN and state["next"] < n and inside:
            p = np.array([[float(x), float(y)]], np.float32)
            if refine:
                try:
                    rr = cv2.cornerSubPix(
                        gray, p.reshape(-1, 1, 2), (7, 7), (-1, -1),
                        (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER,
                         30, 0.01)).reshape(2)
                    if np.linalg.norm(rr - p[0]) < 6.0:
                        p[0] = rr
                except cv2.error:
                    pass
            pts.append((float(p[0][0]), float(p[0][1])))
            idxs.append(state["next"])
            state["next"] += 1

    # ASCII only. OpenCV window titles go through the native Win32 API as
    # bytes, so an em dash comes out as "a euro trademark" gibberish.
    win = f"mark '{name}' - s skips a hidden corner, ENTER when done"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    shown_w = min(1500, CW)
    cv2.resizeWindow(win, shown_w, int(shown_w * CH / CW))
    cv2.setMouseCallback(win, on_mouse)

    while True:
        target = state["next"]
        v = img.copy()
        for k, (x, y) in enumerate(pts):
            cv2.circle(v, (int(x), int(y)), 6, (60, 220, 255), 2, cv2.LINE_AA)
            cv2.putText(v, str(idxs[k]), (int(x) + 9, int(y) - 9),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (60, 220, 255), 2)
        for a_, b_ in (BOX_EDGES if kind == "box"
                       else [(0, 1), (1, 2), (2, 3), (3, 0)]):
            if a_ in idxs and b_ in idxs:
                p1 = pts[idxs.index(a_)]
                p2 = pts[idxs.index(b_)]
                cv2.line(v, (int(p1[0]), int(p1[1])),
                         (int(p2[0]), int(p2[1])), (90, 180, 90), 1,
                         cv2.LINE_AA)

        # ── compose: photo untouched, everything else beside it ───────
        canvas = np.full((CH, CW, 3), 22, np.uint8)
        canvas[OY:OY + H, OX:OX + W] = v
        cv2.rectangle(canvas, (OX - 1, OY - 1), (OX + W, OY + H),
                      (90, 90, 90), 1)

        if target < n:
            blurb = (corner_blurb(model, obj, target) if kind == "box"
                     else CORNER_NAMES_RECT[target])
            cv2.putText(canvas, f"{name}  -  corner {target}: {blurb}",
                        (PAD, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.70,
                        (60, 220, 255), 2, cv2.LINE_AA)
            cv2.putText(canvas, "click it, or press s if it is hidden. "
                                "turn the diagram with [ ] - = until it "
                                "matches your photo",
                        (PAD, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.48,
                        (190, 190, 190), 1, cv2.LINE_AA)
        else:
            enough = len(pts) >= 4
            cv2.putText(canvas, f"{len(pts)} corners marked - "
                                + ("ENTER to solve" if enough
                                   else "need at least 4"),
                        (PAD, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.70,
                        (120, 255, 120) if enough else (80, 80, 255), 2,
                        cv2.LINE_AA)
        cv2.putText(canvas, "u undo | r reset | s skip | q quit",
                    (PAD, CH - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.54,
                    (200, 200, 200), 1, cv2.LINE_AA)

        sx = OX + W + PAD
        sch = _schematic(model, obj, az[0], el[0],
                         target if target < n else -1, PANEL)
        canvas[OY:OY + PANEL, sx:sx + PANEL] = sch

        # Magnifier, sized to the panel so it never has to be clipped.
        RR = 26
        x0 = int(np.clip(cur[0] - RR, 0, max(W - 2 * RR, 0)))
        y0 = int(np.clip(cur[1] - RR, 0, max(H - 2 * RR, 0)))
        crop = img[y0:y0 + 2 * RR, x0:x0 + 2 * RR]
        if crop.size:
            tile = cv2.resize(crop, (PANEL, PANEL),
                              interpolation=cv2.INTER_NEAREST)
            s = PANEL / (2.0 * RR)
            ccx, ccy = (cur[0] - x0) * s, (cur[1] - y0) * s
            if 0 <= ccx < PANEL and 0 <= ccy < PANEL:
                cv2.line(tile, (int(ccx), 0), (int(ccx), PANEL), (0, 0, 255), 1)
                cv2.line(tile, (0, int(ccy)), (PANEL, int(ccy)), (0, 0, 255), 1)
            my = OY + PANEL + PAD
            if my + PANEL <= CH - FOOTER:
                canvas[my:my + PANEL, sx:sx + PANEL] = tile
                cv2.rectangle(canvas, (sx - 1, my - 1),
                              (sx + PANEL, my + PANEL), (120, 120, 120), 1)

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
        if key == ord("s") and target < n:
            state["next"] = target + 1
        if key == ord("u") and state["next"] > 0:
            state["next"] -= 1
            # Only drop a click if the corner stepped back over actually got
            # one; stepping back over a SKIP must not eat the click before it.
            if idxs and idxs[-1] == state["next"]:
                pts.pop()
                idxs.pop()
        if key == ord("r"):
            pts.clear()
            idxs.clear()
            state["next"] = 0
        if key in (13, 10) and len(pts) >= 4:
            break

    cv2.destroyWindow(win)
    if state["quit"] or len(pts) < 4:
        return None, None
    return np.array(pts, float), np.array(idxs, int)


CORNER_NAMES_RECT = ("top-left", "top-right", "bottom-right", "bottom-left")


def pose_6dof(R, t):
    """
    The six numbers, in the room's own frame.

    PnP already returns all six degrees of freedom -- R is three and t is
    three, and nothing further has to be estimated. This only converts them
    into the form a person can check against the room: metres from each of
    the two walls and the floor, and heading, pitch and roll in degrees.

    The convention matches `pose_6dof` in the SIFT build so the two are
    directly comparable: R is world->camera with rows [right, down,
    forward], so the camera centre is -R.T @ t.

    What differs is that the numbers mean something here. That version had
    to print positions in model units, because photogrammetry recovers a
    scene only up to scale and its floor and ceiling sat at -6.70 and +6.13
    for a 2.65 m room. This frame was measured with a tape, so X, Y and Z
    are metres from a corner you can stand in, and yaw is measured from a
    wall you can point at.

        X    from the x=0 wall
        Y    from the y=0 wall
        Z    above the floor
        yaw  0 looking along +x, +90 looking along +y
        pitch  positive looking up
        roll   positive when the camera's right edge tips up
    """
    C = -np.asarray(R, float).T @ np.asarray(t, float)
    u = np.array([0.0, 0.0, 1.0])
    e0 = np.array([1.0, 0.0, 0.0])
    e1 = np.array([0.0, 1.0, 0.0])
    right, fwd = R[0], R[2]
    pitch = float(np.degrees(np.arcsin(np.clip(float(fwd @ u), -1, 1))))
    yaw = float(np.degrees(np.arctan2(float(fwd @ e1), float(fwd @ e0))))
    roll = float(np.degrees(np.arcsin(np.clip(float(right @ u), -1, 1))))
    return C, (roll, pitch, yaw)


def print_6dof(R, t, model=None):
    C, (roll, pitch, yaw) = pose_6dof(R, t)
    print("  SIX DEGREES OF FREEDOM")
    print(f"      X  {C[0]:+7.3f} m   from the x=0 wall")
    print(f"      Y  {C[1]:+7.3f} m   from the y=0 wall")
    print(f"      Z  {C[2]:+7.3f} m   above the floor")
    print(f"      yaw   {yaw:+7.1f} deg   (0 = along +x, +90 = along +y)")
    print(f"      pitch {pitch:+7.1f} deg   (+ = looking up)")
    print(f"      roll  {roll:+7.1f} deg")
    if model is not None:
        L, W, H = model.room
        # A camera outside the room it photographed is the cheapest sanity
        # check there is, and it catches a mirrored pose that reprojection
        # is perfectly happy with.
        #
        # But the room box is not the boundary of where a photographer can
        # stand. A doorway is a hole in the wall and standing in it is the
        # natural way to get the whole room in frame -- one real shot here
        # solved to 14 cm past the wall and was flagged IMPOSSIBLE when it
        # was simply taken from the door. So there are two thresholds: a
        # margin that a doorway or an alcove can explain, and a distance
        # beyond which nothing can.
        over = max(max(-C[0], C[0] - L), max(-C[1], C[1] - W),
                   max(-C[2], C[2] - H))
        if over <= 0.05:
            print("      inside the room: yes")
        elif over <= 0.40:
            print(f"      inside the room: {over*100:.0f} cm outside the "
                  f"walls — a doorway or alcove would explain this")
        else:
            print(f"      inside the room: NO, {over*100:.0f} cm outside "
                  f"— too far to explain, the pose is wrong")
    return C, (roll, pitch, yaw)


def draw_6dof(img, R, t, x0=14, y0=None):
    """The six numbers as a panel on the overlay."""
    import cv2
    C, (roll, pitch, yaw) = pose_6dof(R, t)
    rows = [f"X {C[0]:+.3f} m", f"Y {C[1]:+.3f} m", f"Z {C[2]:+.3f} m",
            f"yaw   {yaw:+.1f}", f"pitch {pitch:+.1f}",
            f"roll  {roll:+.1f}"]
    h = 22 * len(rows) + 34
    w = 210
    if y0 is None:
        y0 = img.shape[0] - h - 14
    sub = img[y0:y0 + h, x0:x0 + w]
    if sub.shape[:2] != (h, w):
        return img
    img[y0:y0 + h, x0:x0 + w] = (0.35 * sub).astype(np.uint8)
    cv2.rectangle(img, (x0, y0), (x0 + w, y0 + h), (150, 150, 150), 1)
    cv2.putText(img, "6-DoF", (x0 + 10, y0 + 22),
                cv2.FONT_HERSHEY_SIMPLEX, 0.58, (90, 220, 255), 2, cv2.LINE_AA)
    for i, s in enumerate(rows):
        cv2.putText(img, s, (x0 + 10, y0 + 46 + 22 * i),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.52, (235, 235, 235), 1,
                    cv2.LINE_AA)
    return img


def solve_on_photo(model, image_path, out_base, refine=True, img=None):
    """
    The verification that matters: ONE object gives the pose, and the whole
    model is then projected onto the photograph.

    The object can be a box -- a bed, a desk -- and not only a flat
    rectangle. That matters beyond convenience. Solving from a wall-mounted
    flat thing means the system leans on decoration: a poster moves, is
    particular to one room, and is close to being a texture patch, which is
    the kind of detail this whole approach exists to stop depending on.
    Furniture and architecture are the room's structure. They are large,
    they stay put, and a detector can be asked for "bed" or "chair"
    generically.

    A box is also the better-conditioned choice. Its corners span three
    planes instead of lying in one, so the planar two-fold ambiguity does
    not arise at all, and the reference results for this approach put boxes
    at 27 cm against 175 cm for mass ellipsoids on the same room.

    Whatever is marked, everything else in the overlay is a PREDICTION --
    the model saying where it thinks the door and the nightstand ought to
    appear, given only the bed. Anything landing badly is a measurement to
    go back and check.
    """
    import cv2
    sys.path.insert(0, HERE)
    from rect_pnp import (load_calibration, solve_planar, solve_general,
                          describe, rectangle_report)

    if img is None:
        img = cv2.imread(image_path)
    if img is None:
        print(f"[ERROR] cannot read {image_path!r}")
        if not os.path.exists(image_path):
            print("        No such file. Either pass the path to a photo you")
            print("        have taken, or use --camera to grab a frame from")
            print("        the camera directly:")
            print("            python3 room_model.py --solve --camera 0")
        return 1
    H_, W_ = img.shape[:2]
    print(f"\n  image {W_}x{H_}")
    K, dist, calibrated = load_calibration(W_, H_)

    if not model.objects:
        print("  The model is empty.")
        return 1

    print("\n  Which object will you mark? Pick whichever is clearest in")
    print("  this photo. A box is preferable to a flat rectangle: its")
    print("  corners span three planes, so there is no pose ambiguity.")
    for i, o in enumerate(model.objects):
        k = model.kind(o)
        extra = (f"on {o.get('on', 'explicit')}" if k == "rect"
                 else "8 corners, skip the hidden ones")
        print(f"    [{i}] {o.get('name'):<14} {k:<5} {extra}")
    sel = input("  number [0]: ").strip()
    idx = int(sel) if sel else 0
    chosen = model.objects[idx]
    kind = model.kind(chosen)
    P3_all = model.corners(chosen)
    print()
    if kind == "rect":
        rectangle_report(P3_all, chosen.get("name", "rect"))

    pts, idxs = pick_object_corners(img, model, chosen, refine=refine)
    if pts is None:
        print("  cancelled, or fewer than four corners marked.")
        return 1
    P3 = P3_all[idxs]
    print(f"  {len(pts)} corners marked"
          + (f" of 8 ({', '.join(str(i) for i in idxs)})" if kind == "box"
             else ""))

    # Corners all on one face of a box are coplanar, which throws away the
    # whole reason for using a box. Detect it and use the planar solver, so
    # the two-fold ambiguity is at least reported rather than hidden.
    coplanar = False
    if len(P3) >= 4:
        c0 = P3 - P3.mean(0)
        sv = np.linalg.svd(c0, compute_uv=False)
        coplanar = bool(sv[2] < 1e-6 * max(sv[0], 1e-9))

    if kind == "rect" or coplanar:
        if coplanar and kind == "box":
            print("  [note] the corners you marked are all on one face, so")
            print("         this is the planar case after all. Marking a")
            print("         corner off that face would condition it better.")
        sols, _flat = solve_planar(P3, pts, K, dist)
    else:
        sols = solve_general(P3, pts, K, dist)
    if not sols:
        print("  PnP failed.")
        return 1
    print()
    print("=" * 68)
    print("  POSE" + ("" if calibrated else "   [scale is a GUESS]"))
    print("=" * 68)
    for i, (R, t, rms) in enumerate(sols):
        describe(R, t, P3, f"solution {i+1} of {len(sols)}", rms)
        print()

    R, t, rms = sols[0]
    print_6dof(R, t, model)
    print()

    # A residual gate, because a thin object fails in a particular way.
    #
    # A box only a few centimetres tall is nearly coplanar, and a nearly
    # coplanar target occasionally flips to the mirrored pose instead of
    # degrading smoothly. Measured on a 1.97 x 1.00 x 0.02 m bed frame at
    # one pixel of clicking noise, the median error is fine -- 0.85 cm at
    # 2.5 m against 0.76 cm for a 45 cm box -- but 0.4% of solves land
    # metres away, rising to 2.2% at 4.5 m. A 45 cm box never did this in
    # the same test.
    #
    # The saving grace is that the flips are loud. Reprojection residual on
    # a flipped solve was 3.4 to 8.9 px against 0.93 to 0.95 px on a good
    # one, so a threshold separates them cleanly. Hence this check: the
    # failure is rare enough to be missed and large enough to matter.
    _sv = np.linalg.svd(P3 - P3.mean(0), compute_uv=False)
    span = float(_sv[2] / max(_sv[0], 1e-12))
    if rms > 3.0:
        print("  " + "!" * 62)
        print(f"  REJECT THIS POSE. Reprojection residual is {rms:.2f} px.")
        print("  A good solve on this many corners sits near 1 px. A residual")
        print("  this high means the solve has flipped to a mirrored pose,")
        print("  not that it is slightly off — the answer will be metres out,")
        print("  and the overlay below will show it.")
        print("  Re-mark, and include a corner well off the object's main")
        print("  plane. Or mark a taller object.")
        print("  " + "!" * 62)
        print()
    elif rms > 1.8:
        print(f"  [warn] residual {rms:.2f} px is higher than a clean solve")
        print("         (~1 px). Check the overlay carefully before using it.")
        print()
    if span < 0.03:
        print(f"  [note] the corners you marked are nearly coplanar "
              f"(thinnest spread {span:.4f} of the largest). That is the")
        print("         configuration that occasionally flips. It is usable —")
        print("         the residual above is what tells you whether it did.")
        print()
    v = model.overlay(img, R, t, K, dist)
    for x, y in pts:
        cv2.circle(v, (int(x), int(y)), 6, (255, 255, 255), 2, cv2.LINE_AA)
    draw_6dof(v, R, t)
    cv2.rectangle(v, (0, 0), (W_, 58), (24, 24, 24), -1)
    cv2.putText(v, f"solved from '{chosen.get('name')}' only "
                   f"(white marks) — everything else is the model PREDICTING "
                   f"where it should be",
                (14, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (235, 235, 235), 1)
    cv2.putText(v, "an object that lands off its real position is a "
                   "measurement to re-check",
                (14, 46), cv2.FONT_HERSHEY_SIMPLEX, 0.54, (150, 200, 255), 1)

    png = os.path.join(HERE, out_base + "_overlay.png")
    cv2.imwrite(png, v)
    np.savez(os.path.join(HERE, out_base + "_pose.npz"),
             R=R, t=t, K=K, dist=dist, corners_2d=pts, corners_3d=P3,
             corner_indices=idxs, rms=rms,
             solved_from=chosen.get("name", "object"),
             solved_kind=kind)
    print(f"  wrote {png}")
    print()
    print(f"  Read the overlay object by object. '{chosen.get('name')}' will")
    print("  always fit — it is what the pose was solved from and proves")
    print("  nothing. Everything else is a genuine prediction, and an object")
    print("  that lands 30 cm from where it really is has told you which")
    print("  measurement to redo.")

    win = "model over photo — any key to close"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(win, min(1500, W_), int(min(1500, W_) * H_ / W_))
    cv2.imshow(win, v)
    cv2.waitKey(0)
    cv2.destroyAllWindows()
    return 0


# ══════════════════════════════════════════════════════════════════════
# Self test
# ══════════════════════════════════════════════════════════════════════

def selftest():
    """
    A known model, a known camera: does the pose come back, and does the
    rest of the model land where it should?

    The second half is what matters. Solving from one rectangle and then
    measuring where every OTHER object projects is exactly what --solve does
    on a real photograph, and it is the step that would silently break if a
    wall's corner ordering were mirrored.
    """
    import cv2
    sys.path.insert(0, HERE)
    from rect_pnp import solve_planar, _synth_pose

    print("=" * 72)
    print("  SELF TEST")
    print("=" * 72)
    m = RoomModel(json.loads(json.dumps(TEMPLATE)))
    L, W, H = m.room
    print(f"  template model: {len(m.objects)} objects in a "
          f"{L} x {W} x {H} m room")

    probs, _notes = m.check(verbose=False)
    print(f"  check(): {len(probs)} problems  "
          f"{'OK' if not probs else 'FAIL: ' + probs[0]}")

    # round trip
    import tempfile
    tmp = os.path.join(tempfile.gettempdir(), "_rm_roundtrip.json")
    m.save(tmp)
    m2 = RoomModel.load(tmp)
    same = all(np.allclose(m.corners(a), m2.corners(b))
               for a, b in zip(m.objects, m2.objects))
    print(f"  JSON round trip: {'OK' if same else 'FAIL'}")
    os.remove(tmp)

    # Corner ordering, checked the only way that means anything: put a
    # camera INSIDE the room, look at a rectangle on each wall in turn, and
    # confirm that the corner the model calls "top-left" really does land up
    # and to the left IN THE IMAGE. Shape-only checks (right size, crossing
    # diagonals) pass happily on a mirrored wall, and a mirrored wall gives a
    # pose that reprojects perfectly and is reflected -- the single most
    # expensive mistake available in this file.
    Kc = np.array([[1450.0, 0, 958.0], [0, 1450.0, 542.0], [0, 0, 1.0]])
    Z = np.zeros(5)
    INWARD = {"x0": np.array([1.0, 0, 0]), "xL": np.array([-1.0, 0, 0]),
              "y0": np.array([0, 1.0, 0]), "yW": np.array([0, -1.0, 0])}
    print()
    print("  corner ordering, seen from inside the room:")
    ok_order = True
    for on in ("x0", "y0", "xL", "yW"):
        o = {"name": "t", "kind": "rect", "on": on, "u_m": 0.5, "z_m": 0.8,
             "w_m": 0.7, "h_m": 0.9}
        c = rect_corners(o, m.room)
        w1 = float(np.linalg.norm(c[1] - c[0]))
        h1 = float(np.linalg.norm(c[3] - c[0]))
        shape = (abs(w1 - 0.7) < 1e-9 and abs(h1 - 0.9) < 1e-9 and
                 abs(np.linalg.norm(c[2] - c[3]) - 0.7) < 1e-9 and
                 abs(np.linalg.norm(c[2] - c[1]) - 0.9) < 1e-9)

        Rw, tw = _synth_pose(c.mean(0), 1.8, 0.0, 0.0, INWARD[on])
        rvw, _ = cv2.Rodrigues(Rw)
        q, _ = cv2.projectPoints(c, rvw, tw.reshape(3, 1), Kc, Z)
        q = q.reshape(4, 2)
        left = q[0, 0] < q[1, 0] and q[3, 0] < q[2, 0]      # TL left of TR
        up = q[0, 1] < q[3, 1] and q[1, 1] < q[2, 1]        # TL above BL
        good = shape and left and up
        ok_order &= good
        print(f"    {on:<6} {w1:.2f} x {h1:.2f} m   TL left of TR: "
              f"{str(left):<5}  TL above BL: {str(up):<5}  "
              f"{'OK' if good else 'FAIL'}")

    # A camera in the room, looking into the corner.
    Kc = np.array([[1450.0, 0, 958.0], [0, 1450.0, 542.0], [0, 0, 1.0]])
    Z = np.zeros(5)
    win = next(o for o in m.objects if o["name"] == "window")
    P_win = m.corners(win)
    R, t = _synth_pose(P_win.mean(0), 2.8, 25.0, 5.0,
                       np.array([0.0, 1.0, 0.0]))
    C_true = -R.T @ t
    print()
    print(f"  camera at ({C_true[0]:.3f}, {C_true[1]:.3f}, {C_true[2]:.3f}) m")
    print(f"  inside the room: "
          f"{bool((C_true > 0).all() and (C_true < m.room).all())}")

    rv, _ = cv2.Rodrigues(R)
    p, _ = cv2.projectPoints(P_win, rv, t.reshape(3, 1), Kc, Z)
    p = p.reshape(-1, 2)
    sols, _f = solve_planar(P_win, p, Kc, Z)
    C = -sols[0][0].T @ sols[0][1]
    err = float(np.linalg.norm(C - C_true))
    print(f"  pose from the window alone: {err*100:.3f} cm  "
          f"({len(sols)} solution(s))")

    # And now the part that catches a mirrored wall: with that recovered
    # pose, does every OTHER object project where the true pose puts it?
    Rr, tr = sols[0][0], sols[0][1]
    worst, worst_nm = 0.0, ""
    for o in m.objects:
        c = m.corners(o)
        a, _ = cv2.projectPoints(c, rv, t.reshape(3, 1), Kc, Z)
        rvr, _ = cv2.Rodrigues(Rr)
        b, _ = cv2.projectPoints(c, rvr, tr.reshape(3, 1), Kc, Z)
        d = float(np.abs(a.reshape(-1, 2) - b.reshape(-1, 2)).max())
        if d > worst:
            worst, worst_nm = d, o.get("name", "")
    print(f"  every other object reprojects to within {worst:.4f} px "
          f"(worst: {worst_nm})")

    # ── solving from a BOX, which is the point of the whole exercise ──
    from rect_pnp import solve_general
    print()
    print("  solving from a box instead of a flat rectangle:")
    bed = next(o for o in m.objects if o["name"] == "bed")
    Pb = m.corners(bed)
    Rb, tb = _synth_pose(Pb.mean(0), 3.0, 35.0, 18.0,
                         np.array([0.0, -1.0, 0.0]))
    Cb = -Rb.T @ tb
    rvb, _ = cv2.Rodrigues(Rb)
    pb, _ = cv2.projectPoints(Pb, rvb, tb.reshape(3, 1), Kc, Z)
    pb = pb.reshape(-1, 2)
    rngb = np.random.default_rng(0)
    ok_box = True
    for tag, keep in (("all 8 corners", list(range(8))),
                      ("6, two hidden", [0, 1, 2, 4, 5, 6]),
                      ("5, three hidden", [0, 1, 3, 4, 6]),
                      ("4 on one face (coplanar)", [0, 1, 2, 3])):
        sub3, sub2 = Pb[keep], pb[keep]
        sv = np.linalg.svd(sub3 - sub3.mean(0), compute_uv=False)
        flat = sv[2] < 1e-6 * sv[0]
        errs = []
        for _ in range(200):
            q = sub2 + rngb.normal(0, 1.0, sub2.shape)
            s = (solve_planar(sub3, q, Kc, Z)[0] if flat
                 else solve_general(sub3, q, Kc, Z))
            if s:
                errs.append(float(np.linalg.norm(-s[0][0].T @ s[0][1] - Cb)))
        e = np.array(errs) * 100
        note = "  <- coplanar, the weak case" if flat else ""
        print(f"    {tag:<26} {np.median(e):6.2f} cm median, "
              f"{np.percentile(e,90):6.2f} cm 90th{note}")
        if not flat and np.median(e) > 5.0:
            ok_box = False

    # ── the six numbers, against poses built by hand ──────────────────
    print()
    print("  6-DoF readout, recovered from PnP vs the pose it was built from:")
    print("     built            ->  recovered")
    ok_6dof = True
    for (pos, yaw_t, pitch_t, roll_t) in (
            ((1.20, 1.60, 1.50),   0.0,   0.0, 0.0),
            ((0.80, 2.10, 1.35),  90.0,   0.0, 0.0),
            ((2.10, 0.70, 1.65), -35.0, -12.0, 0.0),
            ((1.50, 1.90, 1.20), 160.0,  20.0, 0.0)):
        ya, pa = np.radians(yaw_t), np.radians(pitch_t)
        fwd = np.array([np.cos(pa) * np.cos(ya), np.cos(pa) * np.sin(ya),
                        np.sin(pa)])
        up = np.array([0.0, 0.0, 1.0])
        rgt = np.cross(fwd, up)
        rgt /= np.linalg.norm(rgt)
        dwn = np.cross(fwd, rgt)
        Rt = np.stack([rgt, dwn, fwd])
        tt = -Rt @ np.array(pos)
        C, (ro, pi, ya_) = pose_6dof(Rt, tt)
        dp = float(np.linalg.norm(C - np.array(pos)))
        dy = abs((ya_ - yaw_t + 180) % 360 - 180)
        dpi = abs(pi - pitch_t)
        dro = abs(ro - roll_t)
        good = dp < 1e-9 and dy < 1e-6 and dpi < 1e-6 and dro < 1e-6
        ok_6dof &= good
        print(f"     ({pos[0]:.2f},{pos[1]:.2f},{pos[2]:.2f}) "
              f"yaw {yaw_t:+6.1f} pitch {pitch_t:+5.1f}  ->  "
              f"({C[0]:.2f},{C[1]:.2f},{C[2]:.2f}) yaw {ya_:+6.1f} "
              f"pitch {pi:+5.1f} roll {ro:+5.1f}   {'OK' if good else 'FAIL'}")

    # And end to end: project the bed from a known pose, solve, read the six.
    Rr, tr = sols[0][0], sols[0][1]
    C_s, rpy_s = pose_6dof(Rr, tr)
    C_t, rpy_t = pose_6dof(R, t)
    d6 = max(float(np.linalg.norm(C_s - C_t)),
             max(abs(a - b) for a, b in zip(rpy_s, rpy_t)) / 100.0)
    print(f"     through PnP end to end: position {np.linalg.norm(C_s-C_t)*100:.4f} cm, "
          f"angles {max(abs(a-b) for a,b in zip(rpy_s,rpy_t)):.4f} deg")
    ok_6dof &= d6 < 0.01

    ok = (not probs) and same and ok_order and err < 0.002 and worst < 0.5 \
        and ok_box and ok_6dof
    print()
    print("=" * 72)
    print(f"  {'PASS' if ok else 'FAIL'}")
    print("=" * 72)
    return 0 if ok else 1


# ══════════════════════════════════════════════════════════════════════

def main():
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default=DEFAULT, help="the model JSON")
    ap.add_argument("--template", action="store_true",
                    help="write a corner model to edit")
    ap.add_argument("--wizard", action="store_true",
                    help="answer questions instead of editing JSON")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--view", action="store_true")
    ap.add_argument("--save-view", default=None,
                    help="write the drawing to a PNG instead of showing it")
    ap.add_argument("--solve", metavar="IMAGE", nargs="?", const="",
                    help="mark one object on this photo, then project the "
                         "whole model onto it")
    ap.add_argument("--camera", nargs="?", const="0", metavar="SRC",
                    help="grab the frame from the camera instead of reading a "
                         "file — SPACE freezes it. Use this rather than a "
                         "phone photo: the calibration belongs to one camera "
                         "at one resolution, and a frame from that camera is "
                         "guaranteed to match it.")
    ap.add_argument("--export-rects", nargs="?", const="room_rects.json",
                    help="write the flat rectangles for rect_pnp.py --room")
    ap.add_argument("--out", default="room_model",
                    help="basename for what --solve writes")
    ap.add_argument("--no-refine", action="store_true")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()

    if args.selftest:
        return selftest()

    if args.template:
        if os.path.exists(args.model):
            print(f"  {args.model} already exists — not overwriting it.")
            print("  Delete it first, or pass --model somewhere-else.json")
            return 1
        RoomModel(json.loads(json.dumps(TEMPLATE))).save(args.model)
        print(f"  wrote {args.model}")
        print()
        print("  Open it and replace the numbers with your own. Read")
        print("  _how_to_measure at the top first — the one rule is that")
        print("  every u_m is measured from the origin corner.")
        print()
        print("  Then:  python3 room_model.py --check")
        print("         python3 room_model.py --view")
        print("         python3 room_model.py --solve photo.jpg")
        return 0

    if args.wizard:
        return wizard(args.model)

    if not os.path.exists(args.model):
        print(f"  no model at {args.model}")
        print("  Start with:  python3 room_model.py --template")
        print("           or:  python3 room_model.py --wizard")
        return 1

    model = RoomModel.load(args.model)

    if args.check:
        print()
        model.check()
        return 0

    if args.view or args.save_view:
        print(f"  {len(model.objects)} objects")
        view(model, save=args.save_view, show=not args.save_view)
        if args.save_view:
            print(f"  wrote {args.save_view}")
        return 0

    if args.export_rects:
        p, n = model.export_rects(os.path.join(HERE, args.export_rects))
        print(f"  wrote {p} — {n} rectangle(s)")
        if n < 2:
            print("  Only one rectangle: that is the weakly conditioned case.")
            print("  Add one on another wall.")
        return 0

    if args.solve is not None or args.camera:
        grabbed = None
        path = args.solve or ""
        if args.camera:
            import cv2
            sys.path.insert(0, HERE)
            from rect_pnp import grab_frame
            grabbed = grab_frame(args.camera)
            if grabbed is None:
                return 1
            # Keep the frame. The pose and the overlay are meaningless six
            # months later without the picture they came from, and a frame
            # that is only in memory cannot be re-marked when a measurement
            # turns out to have been wrong.
            path = os.path.join(HERE, args.out + "_frame.png")
            cv2.imwrite(path, grabbed)
            print(f"  saved the frame to {path}")
        elif not path:
            print("  --solve needs a photo. Either give it one:")
            print("      python3 room_model.py --solve myphoto.jpg")
            print("  or grab a frame from the camera you calibrated:")
            print("      python3 room_model.py --solve --camera 0")
            return 1
        return solve_on_photo(model, path, args.out,
                              refine=not args.no_refine, img=grabbed)

    print()
    model.check()
    print()
    print("  --view to draw it, --solve IMAGE to test it against a photo")
    return 0


if __name__ == "__main__":
    sys.exit(main())
