#!/usr/bin/env python3
"""
room_from_measures.py - build a box model of a room from HAND MEASUREMENTS.

No PLY, no scan, no scale guessing. You type the tape-measure numbers into a
small JSON file and this produces exactly what room_blockout.py produces from a
point cloud, except every number is right to the centimetre:

    <name>_model.json       boxes: centre / size / yaw, metres, room-corner origin
    <name>_model.obj        the same boxes as geometry (open in any 3D viewer)
    <name>_plan.png         floor plan, dimensioned
    <name>_elevation.png    side view
    <name>_iso.png          the "interior design" look - axonometric
    <name>_grid.json        (with --grid CELL) voxel occupancy on a CELL grid
    <name>_grid_plan.png    (with --grid CELL) the plan drawn as squares
    <name>_grid.obj         (with --grid CELL) one cube per occupied cell

Frame, fixed everywhere:
    x along the LONG wall, y along the SHORT wall, z up, origin at a corner.
    This is the same frame gaussian_tracker.py expects, so a pose solved
    against this model drops straight into the tracker.

Input format - see elhars_room.json. Each item gives
    size   = [width ALONG its wall, depth AWAY from its wall, height]
    wall   = x- | x+ | y- | y+   (which wall its back touches)
    offset = from that wall's low corner to the item's near edge
or, instead of wall/offset,
    centre = [x, y]   and optional  yaw  in degrees, for something free-standing.

Usage
    python room_from_measures.py elhars_room.json
    python room_from_measures.py elhars_room.json --grid 0.10
    python room_from_measures.py elhars_room.json --grid 0.05 --solid
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys

import numpy as np


# ───────────────────────────── model assembly ─────────────────────────────

WALLS = ("x-", "x+", "y-", "y+")


def place(item, L, W):
    """Turn {size, wall, offset} into an axis-aligned world box.

    Returns (centre[3], size[3], yaw_deg).  For a wall-mounted item the yaw is
    always a multiple of 90 deg, so the world box stays axis aligned and the
    size is just the item's own size with the right two axes swapped.
    """
    w, d, h = [float(q) for q in item["size"]]

    if "centre" in item:                       # free-standing, explicit
        cx, cy = [float(q) for q in item["centre"]]
        yaw = float(item.get("yaw", 0.0))
        if abs(yaw % 180.0) < 1e-6:
            sx, sy = w, d
        elif abs(yaw % 180.0 - 90.0) < 1e-6:
            sx, sy = d, w
        else:                                  # genuinely rotated: bound it
            a = math.radians(yaw)
            sx = abs(w * math.cos(a)) + abs(d * math.sin(a))
            sy = abs(w * math.sin(a)) + abs(d * math.cos(a))
        return [cx, cy, h / 2.0], [sx, sy, h], yaw

    wall = item.get("wall")
    if wall not in WALLS:
        raise SystemExit(f"item {item.get('name')!r}: wall must be one of {WALLS} "
                         f"(or give an explicit centre)")
    off = float(item.get("offset", 0.0))

    if wall in ("x-", "x+"):
        # back against a SHORT wall: the item's width runs along y, depth along x
        sx, sy = d, w
        cy = off + w / 2.0
        cx = d / 2.0 if wall == "x-" else L - d / 2.0
        yaw = 0.0 if wall == "x-" else 180.0
    else:
        # back against a LONG wall: width runs along x, depth along y
        sx, sy = w, d
        cx = off + w / 2.0
        cy = d / 2.0 if wall == "y-" else W - d / 2.0
        yaw = 90.0 if wall == "y-" else 270.0

    return [cx, cy, h / 2.0], [sx, sy, h], yaw


def opening_corners(o, L, W):
    """Four corners of a window/door, in order, on its wall plane."""
    w, h = [float(q) for q in o["size"]]
    off = float(o.get("offset", 0.0))
    z0 = float(o.get("sill", 0.0)); z1 = z0 + h
    wall = o["wall"]
    if wall in ("x-", "x+"):
        x = 0.0 if wall == "x-" else L
        a, b = off, off + w                       # along y
        P = [[x, a, z0], [x, b, z0], [x, b, z1], [x, a, z1]]
    elif wall in ("y-", "y+"):
        y = 0.0 if wall == "y-" else W
        a, b = off, off + w                       # along x
        P = [[a, y, z0], [b, y, z0], [b, y, z1], [a, y, z1]]
    else:
        raise SystemExit(f"opening {o.get('name')!r}: bad wall {wall!r}")
    return np.array(P, float)


def build(spec, verbose=True):
    r = spec["room"]
    L, W = float(r["length"]), float(r["width"])
    H = float(r.get("height", 2.55))

    boxes, warn = [], []
    for i, it in enumerate(spec.get("items", []), start=1):
        c, s, yaw = place(it, L, W)
        boxes.append({
            "id": i,
            "name": it.get("name", f"item{i}"),
            "centre": [round(q, 4) for q in c],
            "size":   [round(q, 4) for q in s],
            "yaw": round(yaw, 2),
            "colour": [float(q) for q in it.get("colour", (0.66, 0.66, 0.66))],
        })
        # sanity: does it fit, and does it stick out of the room?
        lo = [c[k] - s[k] / 2 for k in range(3)]
        hi = [c[k] + s[k] / 2 for k in range(3)]
        for k, (name, span) in enumerate((("x", L), ("y", W), ("z", H))):
            if lo[k] < -1e-6:
                warn.append(f"{it.get('name')}: sticks out past {name}=0 by "
                            f"{-lo[k]*100:.0f} cm")
            if hi[k] > span + 1e-6:
                warn.append(f"{it.get('name')}: sticks out past {name}={span:.2f} by "
                            f"{(hi[k]-span)*100:.0f} cm")

    # overlap check, pairwise, in plan
    for a in range(len(boxes)):
        for b in range(a + 1, len(boxes)):
            A, B = boxes[a], boxes[b]
            ov = []
            for k in range(2):
                lo = max(A["centre"][k] - A["size"][k] / 2,
                         B["centre"][k] - B["size"][k] / 2)
                hi = min(A["centre"][k] + A["size"][k] / 2,
                         B["centre"][k] + B["size"][k] / 2)
                ov.append(hi - lo)
            if min(ov) > 0.02:
                warn.append(f"{A['name']} and {B['name']} overlap in plan by "
                            f"{ov[0]*100:.0f} x {ov[1]*100:.0f} cm")

    # panels: rectangles ON a face of a box - wardrobe doors, a drawer bank,
    # a headboard.  The camera sees these, not the box, so without them the
    # detector finds perfectly good rectangles and matches none of them.
    def panel_corners(b, pan):
        c, sz = b["centre"], b["size"]
        f = pan["face"]
        u0, v0 = float(pan["u"]), float(pan["v"])
        pw, phh = float(pan["w"]), float(pan["h"])
        z0 = c[2] - sz[2]/2 + v0
        z1 = z0 + phh
        if f in ("x-", "x+"):
            x = c[0] - sz[0]/2 if f == "x-" else c[0] + sz[0]/2
            a = c[1] - sz[1]/2 + u0
            return [[x, a, z0], [x, a+pw, z0], [x, a+pw, z1], [x, a, z1]]
        if f in ("y-", "y+"):
            y = c[1] - sz[1]/2 if f == "y-" else c[1] + sz[1]/2
            a = c[0] - sz[0]/2 + u0
            return [[a, y, z0], [a+pw, y, z0], [a+pw, y, z1], [a, y, z1]]
        raise SystemExit(f"panel {pan.get('name')!r}: bad face {f!r}")

    for b, spec_item in zip(boxes, spec.get("items", [])):
        pans = []
        for q, pan in enumerate(spec_item.get("panels", []), start=1):
            C = panel_corners(b, pan)
            pans.append({
                "name": pan.get("name", f"{b['name']} panel {q}"),
                "face": pan["face"],
                "size": [round(float(pan["w"]), 4), round(float(pan["h"]), 4)],
                "corners": [[round(v, 4) for v in c] for c in C],
            })
        if pans:
            b["panels"] = pans

    opens = []
    for j, o in enumerate(spec.get("openings", []), start=1):
        C = opening_corners(o, L, W)
        w, h = [float(q) for q in o["size"]]
        off = float(o.get("offset", 0.0)); sill = float(o.get("sill", 0.0))
        span = W if o["wall"] in ("x-", "x+") else L
        if off < -1e-6 or off + w > span + 1e-6:
            warn.append(f"{o.get('name')}: {w:.2f} m wide at offset {off:.2f} does "
                        f"not fit the {span:.2f} m wall")
        if sill + h > H + 1e-6:
            warn.append(f"{o.get('name')}: top at {sill+h:.2f} m is above the "
                        f"{H:.2f} m ceiling")
        opens.append({
            "id": 200 + j,
            "name": o.get("name", f"opening{j}"),
            "wall": o["wall"],
            "size": [round(w, 4), round(h, 4)],
            "offset": round(off, 4),
            "sill": round(sill, 4),
            "corners": [[round(q, 4) for q in c] for c in C],
            "colour": [float(q) for q in o.get(
                "colour", (0.45, 0.62, 0.78) if h < 1.4 else (0.80, 0.78, 0.74))],
        })

    model = {
        "units": "metres",
        "source": "hand measurements",
        "room": {"length": round(L, 4), "width": round(W, 4),
                 "height": round(H, 4),
                 "note": "x along the long wall, y along the short wall, "
                         "z up; origin at the room corner"},
        "boxes": boxes,
        "openings": opens,
    }

    if verbose:
        print(f"room     {L:.2f} x {W:.2f} x {H:.2f} m   "
              f"floor area {L*W:.2f} m2")
        for b in boxes:
            print(f"  {b['id']}  {b['name']:<12s} "
                  f"{b['size'][0]:.2f} x {b['size'][1]:.2f} x {b['size'][2]:.2f} m "
                  f"at ({b['centre'][0]:.2f}, {b['centre'][1]:.2f})  yaw {b['yaw']:.0f}")
        for o in opens:
            print(f"  {o['id']}  {o['name']:<12s} "
                  f"{o['size'][0]:.2f} x {o['size'][1]:.2f} m on wall {o['wall']} "
                  f"at {o['offset']:.2f}, sill {o['sill']:.2f}")
        for b in boxes:
            for q in b.get("panels", []):
                print(f"       panel  {q['name']:<16s} "
                      f"{q['size'][0]:.2f} x {q['size'][1]:.2f} m "
                      f"on face {q['face']}   aspect {q['size'][0]/q['size'][1]:.3f}")
        free = L * W - sum(b["size"][0] * b["size"][1] for b in boxes)
        print(f"  free floor {free:.2f} m2 "
              f"({100*free/(L*W):.0f}% of the room)")
        # the wardrobe-shortens-the-room number, stated out loud
        for b in boxes:
            if abs(b["yaw"] % 180.0) < 1e-6 and b["size"][2] > 1.5:
                print(f"  {b['name']} leaves {L - b['size'][0]:.2f} m of the "
                      f"{L:.2f} m length clear")
        if warn:
            print("\n  CHECK:")
            for w in warn:
                print(f"    - {w}")
    model["warnings"] = warn
    return model


# ───────────────────────────── voxel grid ─────────────────────────────

def voxelise(model, cell, solid=False, walls=True, verbose=True):
    """Rasterise the model onto a CELL-metre grid.

    solid=False (default) keeps only the SURFACE cells of each box - that is
    what a camera can see and what shape fitting matches against, and it is
    ~10x smaller.  solid=True fills the volume.
    """
    r = model["room"]
    L, W, H = r["length"], r["width"], r["height"]
    nx = int(math.ceil(L / cell))
    ny = int(math.ceil(W / cell))
    nz = int(math.ceil(H / cell))

    occ = np.zeros((nx, ny, nz), np.uint8)      # 0 empty, else label
    label = {}

    def rng(lo, hi, n):
        a = max(0, int(math.floor(lo / cell + 1e-9)))
        b = min(n, int(math.ceil(hi / cell - 1e-9)))
        return a, max(b, a + 1)

    for b in model["boxes"]:
        c, s = b["centre"], b["size"]
        ax, bx = rng(c[0] - s[0]/2, c[0] + s[0]/2, nx)
        ay, by = rng(c[1] - s[1]/2, c[1] + s[1]/2, ny)
        az, bz = rng(c[2] - s[2]/2, c[2] + s[2]/2, nz)
        blk = np.zeros((bx-ax, by-ay, bz-az), bool)
        blk[:] = True
        if not solid and min(blk.shape) > 2:
            inner = blk.copy()
            inner[0, :, :] = inner[-1, :, :] = False
            inner[:, 0, :] = inner[:, -1, :] = False
            inner[:, :, 0] = inner[:, :, -1] = False
            blk &= ~inner
        occ[ax:bx, ay:by, az:bz][blk] = b["id"]
        label[b["id"]] = b["name"]

    if walls:
        SHELL = 100                              # ids 100+ are the room shell
        occ[:, :, 0][occ[:, :, 0] == 0] = SHELL          # floor
        occ[:, :, nz-1][occ[:, :, nz-1] == 0] = SHELL+1  # ceiling
        occ[0, :, :][occ[0, :, :] == 0] = SHELL+2
        occ[nx-1, :, :][occ[nx-1, :, :] == 0] = SHELL+3
        occ[:, 0, :][occ[:, 0, :] == 0] = SHELL+4
        occ[:, ny-1, :][occ[:, ny-1, :] == 0] = SHELL+5
        label.update({SHELL: "floor", SHELL+1: "ceiling", SHELL+2: "wall x-",
                      SHELL+3: "wall x+", SHELL+4: "wall y-", SHELL+5: "wall y+"})

        def wrng(lo, hi, n):
            """Like rng, but an opening on the x=L or y=W wall is a plane AT the
            boundary: floor(L/cell) is one past the last cell, so clamp it back
            onto the shell instead of writing an empty slice (which silently
            dropped the door)."""
            a, b = rng(lo, hi, n)
            if a >= n:
                a, b = n - 1, n
            return a, b

        for o in model.get("openings", []):
            C = np.array(o["corners"], float)
            ax, bx = wrng(C[:, 0].min(), C[:, 0].max(), nx)
            ay, by = wrng(C[:, 1].min(), C[:, 1].max(), ny)
            az, bz = wrng(C[:, 2].min(), C[:, 2].max(), nz)
            occ[ax:bx, ay:by, az:bz] = o["id"]
            label[o["id"]] = o["name"]

    idx = np.argwhere(occ > 0)
    cells = [{"ijk": [int(i), int(j), int(k)], "id": int(occ[i, j, k])}
             for i, j, k in idx]

    if verbose:
        print(f"\ngrid     cell {cell*100:.0f} cm   "
              f"{nx} x {ny} x {nz} = {nx*ny*nz:,} cells in the room box")
        print(f"         {len(cells):,} occupied "
              f"({'solid' if solid else 'surface only'})")
        for i in sorted(label):
            n = int((occ == i).sum())
            if n:
                print(f"           {label[i]:<12s} {n:>7,} cells")
    return {
        "units": "metres", "cell": cell, "solid": bool(solid),
        "dims": [nx, ny, nz],
        "origin": [0.0, 0.0, 0.0],
        "note": "cell (i,j,k) spans x=[i*cell,(i+1)*cell] etc; id maps to labels",
        "labels": {str(k): v for k, v in label.items()},
        "cells": cells,
    }, occ, label


# ───────────────────────────── output: geometry ─────────────────────────────

QUADS = [(0,1,3,2),(4,6,7,5),(0,4,5,1),(2,3,7,6),(0,2,6,4),(1,5,7,3)]


def _cuboid(c, s):
    cx, cy, cz = c; sx, sy, sz = [q/2 for q in s]
    return [(cx+dx*sx, cy+dy*sy, cz+dz*sz)
            for dx in (-1, 1) for dy in (-1, 1) for dz in (-1, 1)]


def write_obj(model, path):
    V, lines = [], []
    r = model["room"]
    items = [("room", [r["length"]/2, r["width"]/2, r["height"]/2],
              [r["length"], r["width"], r["height"]])]
    items += [(f"{b['id']}_{b['name']}", b["centre"], b["size"])
              for b in model["boxes"]]
    for name, c, s in items:
        base = len(V) + 1
        V += _cuboid(c, s)
        lines.append(f"g {name}")
        for q in QUADS:
            lines.append("f " + " ".join(str(base + i) for i in q))
    for o in model.get("openings", []):
        base = len(V) + 1
        V += [tuple(c) for c in o["corners"]]
        lines.append(f"g {o['id']}_{o['name']}")
        lines.append(f"f {base} {base+1} {base+2} {base+3}")
    with open(path, "w") as f:
        f.write("# room from hand measurements, metres\n")
        for v in V:
            f.write(f"v {v[0]:.4f} {v[1]:.4f} {v[2]:.4f}\n")
        f.write("\n".join(lines) + "\n")


def write_grid_obj(grid, path, max_cells=200_000):
    cell = grid["cell"]
    cs = grid["cells"][:max_cells]
    with open(path, "w") as f:
        f.write(f"# voxel grid, cell {cell} m\n")
        for c in cs:
            i, j, k = c["ijk"]
            for v in _cuboid([(i+.5)*cell, (j+.5)*cell, (k+.5)*cell],
                             [cell, cell, cell]):
                f.write(f"v {v[0]:.4f} {v[1]:.4f} {v[2]:.4f}\n")
        for n in range(len(cs)):
            base = n*8 + 1
            f.write(f"g c{n}\n")
            for q in QUADS:
                f.write("f " + " ".join(str(base+i) for i in q) + "\n")
    if len(grid["cells"]) > max_cells:
        print(f"         (obj truncated to {max_cells:,} cells)")


# ───────────────────────────── output: pictures ─────────────────────────────

INK = (52, 44, 36)
FAINT = (232, 228, 222)


def _canvas(px, ph):
    return np.full((ph, px, 3), 252, np.uint8)


def draw_plan(model, path, px=1200, margin=100, dims=True):
    import cv2
    r = model["room"]; L, W = r["length"], r["width"]
    sc = (px - 2*margin) / L
    ph = int(W*sc) + 2*margin
    img = _canvas(px, ph)
    def P(x, y):
        return int(margin + x*sc), int(ph - margin - y*sc)

    g = 0.0
    while g <= L + 1e-6:
        cv2.line(img, P(g, 0), P(g, W), FAINT, 1); g += 0.5
    g = 0.0
    while g <= W + 1e-6:
        cv2.line(img, P(0, g), P(L, g), FAINT, 1); g += 0.5
    cv2.rectangle(img, P(0, W), P(L, 0), INK, 3)

    for b in model["boxes"]:
        cx, cy, _ = b["centre"]; sx, sy, sz = b["size"]
        col = tuple(int(255*c) for c in b["colour"][::-1])
        p1, p2 = P(cx-sx/2, cy+sy/2), P(cx+sx/2, cy-sy/2)
        cv2.rectangle(img, p1, p2, col, -1)
        cv2.rectangle(img, p1, p2, INK, 2)
        cv2.putText(img, f"{b['id']} {b['name']}", (p1[0]+8, p1[1]+24),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.58, INK, 2)
        cv2.putText(img, f"{sx:.2f} x {sy:.2f} x {sz:.2f} m",
                    (p1[0]+8, p1[1]+46),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.44, (80, 72, 64), 1)

    for o in model.get("openings", []):
        C = np.array(o["corners"], float)
        col = tuple(int(255*c) for c in o["colour"][::-1])
        x0, y0 = float(C[:, 0].min()), float(C[:, 1].min())
        x1, y1 = float(C[:, 0].max()), float(C[:, 1].max())
        cv2.line(img, P(x0, y0), P(x1, y1), col, 9)
        mx, my = P((x0+x1)/2, (y0+y1)/2)
        off = (-64, -14) if o["wall"] == "y-" else (-64, 26) if o["wall"] == "y+" \
              else (16, 0) if o["wall"] == "x-" else (-150, 0)
        cv2.putText(img, f"{o['name']} {o['size'][0]:.2f}", (mx+off[0], my+off[1]),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.46, (250,250,250), 4)
        cv2.putText(img, f"{o['name']} {o['size'][0]:.2f}", (mx+off[0], my+off[1]),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.46, INK, 1)

    if dims:
        y = ph - margin + 34
        cv2.arrowedLine(img, (margin, y), (px-margin, y), INK, 1, tipLength=0.012)
        cv2.arrowedLine(img, (px-margin, y), (margin, y), INK, 1, tipLength=0.012)
        cv2.putText(img, f"{L:.2f} m", (px//2 - 34, y - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.56, INK, 2)
        x = margin - 30
        cv2.arrowedLine(img, (x, margin), (x, ph-margin), INK, 1, tipLength=0.012)
        cv2.arrowedLine(img, (x, ph-margin), (x, margin), INK, 1, tipLength=0.012)
        lab = np.full((30, 92, 3), 252, np.uint8)
        cv2.putText(lab, f"{W:.2f} m", (2, 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.56, INK, 2)
        lab = cv2.rotate(lab, cv2.ROTATE_90_COUNTERCLOCKWISE)
        y0 = ph//2 - lab.shape[0]//2
        img[y0:y0+lab.shape[0], 4:4+lab.shape[1]] = lab

    cv2.putText(img, "floor plan   from hand measurements   grid = 0.5 m",
                (margin, 44), cv2.FONT_HERSHEY_SIMPLEX, 0.6, INK, 2)
    cv2.imwrite(path, img)


def draw_grid_plan(grid, model, path, px=1300, margin=90):
    """Plan drawn as the actual squares - the 'משבצות' view."""
    import cv2
    cell = grid["cell"]; nx, ny, nz = grid["dims"]
    sc = (px - 2*margin) / (nx*cell)
    ph = int(ny*cell*sc) + 2*margin
    img = _canvas(px, ph)
    def P(x, y):
        return int(margin + x*sc), int(ph - margin - y*sc)

    # flatten: for each column, the tallest non-shell id wins, else floor
    occ = np.zeros((nx, ny), np.int32)
    for c in grid["cells"]:
        i, j, k = c["ijk"]
        if c["id"] < 100:
            occ[i, j] = c["id"]
    colmap = {b["id"]: tuple(int(255*q) for q in b["colour"][::-1])
              for b in model["boxes"]}

    for i in range(nx):
        for j in range(ny):
            p1, p2 = P(i*cell, (j+1)*cell), P((i+1)*cell, j*cell)
            if occ[i, j]:
                cv2.rectangle(img, p1, p2, colmap.get(occ[i, j], (180,180,180)), -1)
                cv2.rectangle(img, p1, p2, (150, 142, 134), 1)
            else:
                cv2.rectangle(img, p1, p2, (238, 236, 232), 1)
    cv2.rectangle(img, P(0, ny*cell), P(nx*cell, 0), INK, 3)

    for b in model["boxes"]:
        cx, cy, _ = b["centre"]
        n = int((occ == b["id"]).sum())
        p = P(cx, cy)
        cv2.putText(img, f"{b['name']} ({n} cells)", (p[0]-58, p[1]),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, INK, 2)

    cv2.putText(img, f"grid plan   cell = {cell*100:.0f} cm   "
                     f"{nx} x {ny} squares on the floor   "
                     f"{len(grid['cells']):,} occupied cells in 3D",
                (margin, 44), cv2.FONT_HERSHEY_SIMPLEX, 0.55, INK, 2)
    cv2.imwrite(path, img)


def draw_elevation(model, path, px=1200, margin=90):
    import cv2
    r = model["room"]; L, H = r["length"], r["height"]
    sc = (px - 2*margin) / L
    ph = int(H*sc) + 2*margin
    img = _canvas(px, ph)
    def P(x, z):
        return int(margin + x*sc), int(ph - margin - z*sc)
    g = 0.0
    while g <= L + 1e-6:
        cv2.line(img, P(g, 0), P(g, H), FAINT, 1); g += 0.5
    g = 0.0
    while g <= H + 1e-6:
        cv2.line(img, P(0, g), P(L, g), FAINT, 1); g += 0.5
    cv2.rectangle(img, P(0, H), P(L, 0), INK, 3)
    for b in sorted(model["boxes"], key=lambda b: -b["centre"][1]):
        cx, _, cz = b["centre"]; sx, _, sz = b["size"]
        col = tuple(int(255*c) for c in b["colour"][::-1])
        p1, p2 = P(cx-sx/2, cz+sz/2), P(cx+sx/2, cz-sz/2)
        cv2.rectangle(img, p1, p2, col, -1)
        cv2.rectangle(img, p1, p2, INK, 2)
        cv2.putText(img, f"{b['name']} h={sz:.2f}", (p1[0]+8, p1[1]+24),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.52, INK, 2)
    cv2.putText(img, f"elevation   ceiling {H:.2f} m   grid = 0.5 m",
                (margin, 44), cv2.FONT_HERSHEY_SIMPLEX, 0.6, INK, 2)
    cv2.imwrite(path, img)


def draw_wall_elevations(model, path, px=1500, pad=60):
    """All four walls unfolded, seen from inside the room.

    Axis convention, derived not guessed: the viewer looks at the wall with z
    up, so the horizontal axis is  right = view_direction x up .
        wall x- : right = +y      wall x+ : right = -y
        wall y- : right = -x      wall y+ : right = +x
    Getting one of these backwards mirrors that wall, which is exactly the bug
    that put every box against the wrong wall in the point-cloud version.
    """
    import cv2
    r = model["room"]; L, W, H = r["length"], r["width"], r["height"]
    order = ["y-", "x+", "y+", "x-"]
    span = {"x-": W, "x+": W, "y-": L, "y+": L}
    title = {"y-": "wall y=0  (bottom of the plan)",
             "x+": f"wall x={L:.2f}  (right of the plan)",
             "y+": f"wall y={W:.2f}  (top of the plan)",
             "x-": "wall x=0  (left of the plan)"}

    cw = (px - 3*pad) // 2
    sc = min(cw / max(span.values()), 190.0)
    ch = int(H*sc) + 54
    ph = 2*ch + 3*pad + 30
    img = _canvas(px, ph)

    def horiz(wall, x, y):
        if wall == "x-": return y
        if wall == "x+": return W - y
        if wall == "y-": return L - x
        return x

    for n, wall in enumerate(order):
        ox = pad + (n % 2) * (cw + pad)
        oy = pad + 30 + (n // 2) * (ch + pad)
        S = span[wall]
        def Q(u, z, ox=ox, oy=oy):
            return int(ox + u*sc), int(oy + (H - z)*sc)

        cv2.putText(img, title[wall], (ox, oy - 12),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, INK, 1)
        g = 0.0
        while g <= S + 1e-6:
            cv2.line(img, Q(g, 0), Q(g, H), FAINT, 1); g += 0.5
        g = 0.0
        while g <= H + 1e-6:
            cv2.line(img, Q(0, g), Q(S, g), FAINT, 1); g += 0.5
        cv2.rectangle(img, Q(0, H), Q(S, 0), INK, 2)

        # furniture: farthest from this wall drawn first
        def dist(b):
            c = b["centre"]
            return {"x-": c[0], "x+": L - c[0], "y-": c[1], "y+": W - c[1]}[wall]
        for b in sorted(model["boxes"], key=dist, reverse=True):
            c, sz = b["centre"], b["size"]
            u0 = horiz(wall, c[0]-sz[0]/2, c[1]-sz[1]/2)
            u1 = horiz(wall, c[0]+sz[0]/2, c[1]+sz[1]/2)
            u0, u1 = min(u0, u1), max(u0, u1)
            z0, z1 = c[2]-sz[2]/2, c[2]+sz[2]/2
            near = dist(b) < 0.05
            col = tuple(int(255*q*(1.0 if near else 0.90)) for q in b["colour"][::-1])
            cv2.rectangle(img, Q(u0, z1), Q(u1, z0), col, -1)
            cv2.rectangle(img, Q(u0, z1), Q(u1, z0), INK if near else (150,146,140),
                          2 if near else 1)
            tx, ty = Q(u0, z1)
            cv2.putText(img, b["name"], (tx+6, ty+18),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.42, INK, 1)

        for o in model.get("openings", []):
            if o["wall"] != wall:
                continue
            C = np.array(o["corners"], float)
            u = sorted(horiz(wall, c[0], c[1]) for c in C)
            z0, z1 = float(C[:, 2].min()), float(C[:, 2].max())
            col = tuple(int(255*q) for q in o["colour"][::-1])
            cv2.rectangle(img, Q(u[0], z1), Q(u[-1], z0), col, -1)
            cv2.rectangle(img, Q(u[0], z1), Q(u[-1], z0), (30, 34, 40), 3)
            tx, ty = Q(u[0], z1)
            t = f"{o['name']} {o['size'][0]:.2f}x{o['size'][1]:.2f} sill {o['sill']:.2f}"
            cv2.putText(img, t, (tx+6, ty-8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.42, (250,250,250), 4)
            cv2.putText(img, t, (tx+6, ty-8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.42, INK, 1)

    cv2.putText(img, f"wall elevations, seen from inside   ceiling {H:.2f} m   "
                     f"grid = 0.5 m   faded = furniture not touching that wall",
                (pad, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.55, INK, 2)
    cv2.imwrite(path, img)


def draw_iso(model, path, view=("x+", "y-"), px=1300, margin=110):
    """Axonometric - the 'interior design' picture.

    `view` names the two walls that should be at the BACK, i.e. the two walls
    you are looking at.  Default ("x+", "y-") puts the wardrobe wall and the
    window wall at the back, which is the view you get sitting on the bed.

    How it works: the projection below always puts X=0 and Y=0 at the back, so
    instead of rewriting the projection per viewpoint we FLIP the coordinates
    into a local (X, Y) frame where the chosen walls are at zero.  Everything -
    walls, faces, sort order - is then done in that frame.

        u = (X - Y)cos30 ,  v = (X + Y)sin30 - z ,  screen y grows downward

    The projection direction is (1,1,1), so the viewer sits at large X+Y+z:
    near = large X+Y, and the visible faces of any box are +X, +Y and the top.
    Two earlier versions of this function got that backwards and drew every
    object inside out.
    """
    import cv2
    r = model["room"]; L, W, H = r["length"], r["width"], r["height"]
    fx = view[0] == "x+"           # flip x so that x=L lands at X=0
    fy = view[1] == "y+"
    def TX(x): return (L - x) if fx else x
    def TY(y): return (W - y) if fy else y
    back_x, back_y = view[0], view[1]
    near_x = "x-" if fx else "x+"
    near_y = "y-" if fy else "y+"

    a = math.radians(30.0)
    ca, sa = math.cos(a), math.sin(a)

    def raw(X, Y, z):
        return ((X - Y) * ca, (X + Y) * sa - z)

    pts = [raw(X, Y, z) for X in (0, L) for Y in (0, W) for z in (0, H)]
    xs = [q[0] for q in pts]; ys = [q[1] for q in pts]
    sc = (px - 2*margin) / (max(xs) - min(xs))
    ph = int((max(ys) - min(ys)) * sc) + 2*margin
    img = _canvas(px, ph)
    x0, y0 = min(xs), min(ys)

    def P(X, Y, z):
        u, v = raw(X, Y, z)
        return int(margin + (u - x0) * sc), int(margin + (v - y0) * sc)

    def PW(x, y, z):                       # world coords -> screen
        return P(TX(x), TY(y), z)

    def poly(*p3):
        return np.array([P(*q) for q in p3], np.int32)

    # stage: floor plus the two walls at X=0 and Y=0
    cv2.fillPoly(img, [poly((0,0,0),(L,0,0),(L,W,0),(0,W,0))], (236, 232, 226))
    cv2.fillPoly(img, [poly((0,0,0),(L,0,0),(L,0,H),(0,0,H))], (247, 245, 241))
    cv2.fillPoly(img, [poly((0,0,0),(0,W,0),(0,W,H),(0,0,H))], (242, 239, 234))
    g = 0.0
    while g <= L + 1e-6:
        cv2.line(img, P(g,0,0), P(g,W,0), (219, 214, 207), 1); g += 0.5
    g = 0.0
    while g <= W + 1e-6:
        cv2.line(img, P(0,g,0), P(L,g,0), (219, 214, 207), 1); g += 0.5
    for e in (((0,0,0),(0,0,H)), ((L,0,0),(L,0,H)), ((0,W,0),(0,W,H)),
              ((0,0,H),(L,0,H)), ((0,0,H),(0,W,H)),
              ((0,0,0),(L,0,0)), ((0,0,0),(0,W,0)),
              ((L,0,0),(L,W,0)), ((0,W,0),(L,W,0))):
        cv2.line(img, P(*e[0]), P(*e[1]), (176, 170, 162), 2)

    # openings on the two BACK walls, painted with the walls so that furniture
    # in front of them covers them correctly
    hidden = []
    for o in model.get("openings", []):
        if o["wall"] not in (back_x, back_y):
            hidden.append(o["name"])
            continue
        pg = np.array([PW(*c) for c in o["corners"]], np.int32)
        cv2.fillPoly(img, [pg], tuple(int(255*q) for q in o["colour"][::-1]))
        cv2.polylines(img, [pg], True, (30, 34, 40), 3)
        m = pg.mean(0).astype(int)
        t = f"{o['name']} {o['size'][0]:.2f}x{o['size'][1]:.2f}"
        for col, th in (((250,250,250), 4), (INK, 1)):
            cv2.putText(img, t, (m[0]-46, m[1]), cv2.FONT_HERSHEY_SIMPLEX,
                        0.46, col, th)

    def shade(col, f):
        return tuple(int(max(0, min(255, 255*c*f))) for c in col[::-1])

    labels = []
    for b in sorted(model["boxes"],
                    key=lambda b: TX(b["centre"][0]) + TY(b["centre"][1])):
        cx, cy, cz = b["centre"]; sx, sy, sz = b["size"]
        Xa, Xb = sorted((TX(cx-sx/2), TX(cx+sx/2)))
        Ya, Yb = sorted((TY(cy-sy/2), TY(cy+sy/2)))
        zl, zh = cz-sz/2, cz+sz/2
        col = b["colour"]
        faces = [
            (poly((Xa,Ya,zh),(Xb,Ya,zh),(Xb,Yb,zh),(Xa,Yb,zh)), 1.00),   # top
            (poly((Xb,Ya,zl),(Xb,Yb,zl),(Xb,Yb,zh),(Xb,Ya,zh)), 0.80),   # +X
            (poly((Xa,Yb,zl),(Xb,Yb,zl),(Xb,Yb,zh),(Xa,Yb,zh)), 0.64),   # +Y
        ]
        for pg, f in faces:
            cv2.fillPoly(img, [pg], shade(col, f))
            cv2.polylines(img, [pg], True, INK, 2)
        labels.append((P(Xa, Yb, zh), b))

    for (lx, ly), b in labels:
        sx, sy, sz = b["size"]
        for txt, dy, fs, th, col in ((b["name"], -30, 0.58, 2, INK),
                                     (f"{sx:.2f} x {sy:.2f} x {sz:.2f} m",
                                      -10, 0.44, 1, (86, 78, 70))):
            cv2.putText(img, txt, (lx-10, ly+dy), cv2.FONT_HERSHEY_SIMPLEX,
                        fs, (250,250,250), 5)
            cv2.putText(img, txt, (lx-10, ly+dy), cv2.FONT_HERSHEY_SIMPLEX,
                        fs, col, th)

    cv2.putText(img, f"room {L:.2f} x {W:.2f} x {H:.2f} m   looking at walls "
                     f"{back_x} and {back_y}   floor grid = 0.5 m",
                (margin, 46), cv2.FONT_HERSHEY_SIMPLEX, 0.58, INK, 2)
    if hidden:
        cv2.putText(img, f"behind the viewer, not drawn: "
                         f"{', '.join(hidden)} (on walls {near_x} / {near_y})",
                    (margin, ph - 26), cv2.FONT_HERSHEY_SIMPLEX, 0.46,
                    (110, 104, 98), 1)
    cv2.imwrite(path, img)


# ───────────────────────────── main ─────────────────────────────

def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("spec", help="measurements JSON")
    ap.add_argument("--out", default=None, help="output prefix (default: spec name)")
    ap.add_argument("--grid", type=float, default=None,
                    help="also build a voxel grid with this cell size in metres "
                         "(e.g. 0.10 for 10 cm squares)")
    ap.add_argument("--solid", action="store_true",
                    help="fill box volumes in the grid instead of surfaces only")
    ap.add_argument("--no-walls", action="store_true",
                    help="grid: leave out the floor/ceiling/wall shell")
    ap.add_argument("--no-grid-obj", action="store_true")
    ap.add_argument("--view", nargs=2, default=["x+", "y-"],
                    metavar=("WALL", "WALL"),
                    help="the two walls the 3D view looks AT "
                         "(default: x+ y- = the view from the bed)")
    args = ap.parse_args()

    with open(args.spec) as f:
        spec = json.load(f)
    pref = args.out or os.path.splitext(os.path.basename(args.spec))[0]
    d = os.path.dirname(os.path.abspath(args.spec))
    out = lambda suf: os.path.join(d, pref + suf)

    model = build(spec)
    with open(out("_model.json"), "w") as f:
        json.dump(model, f, indent=2)
    write_obj(model, out("_model.obj"))
    draw_plan(model, out("_plan.png"))
    draw_elevation(model, out("_elevation.png"))
    draw_wall_elevations(model, out("_walls.png"))
    draw_iso(model, out("_iso.png"), view=tuple(args.view))
    made = ["_model.json", "_model.obj", "_plan.png", "_elevation.png",
            "_walls.png", "_iso.png"]

    if args.grid:
        grid, occ, label = voxelise(model, args.grid, solid=args.solid,
                                    walls=not args.no_walls)
        with open(out("_grid.json"), "w") as f:
            json.dump(grid, f)
        draw_grid_plan(grid, model, out("_grid_plan.png"))
        made += ["_grid.json", "_grid_plan.png"]
        if not args.no_grid_obj:
            write_grid_obj(grid, out("_grid.obj"))
            made.append("_grid.obj")

    print("\nwrote:")
    for s in made:
        p = out(s)
        print(f"  {os.path.basename(p):<28s} {os.path.getsize(p):>9,} bytes")


if __name__ == "__main__":
    main()
