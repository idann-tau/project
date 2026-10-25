#!/usr/bin/env python3
"""
to_room_json.py - convert elhars_room_model.json into the `to send` package's
room.json format, so room_model.py / mark_edges.py / edge_fit.py run on
Elhar's room instead of the room they were developed in.

The two schemas line up almost exactly, which is lucky and also dangerous:

    mine                        theirs
    room.length / width / height    room_m = [L, W, H]
    wall "x-" "x+" "y-" "y+"        on = "x0" "xL" "y0" "yW"
    opening.offset                  u_m    (both measured from the origin
                                            corner: +y on an x wall, +x on a
                                            y wall)
    opening.sill                    z_m
    box centre, size                at_m = centre - size/2 , size_m

A near-identical schema is exactly where a mirrored wall mapping slips
through: it produces a model that looks right in a viewer and reprojects
perfectly onto the wrong side of the room.  So this script does not just emit
the file, it RE-DERIVES every corner using their wall_axes / rect_corners /
box_corners logic, vendored verbatim below, and checks it against the corners
my model already stores.  Any mismatch over a millimetre stops the conversion.

Wardrobe doors and the drawer bank are not on a room wall, so they cannot use
`on` + `u_m`.  They go in through `corners_m`, which their rect_corners
accepts as an override.

    python to_room_json.py elhars_room_model.json -o room_elhars.json
    python to_room_json.py elhars_room_model.json --no-panels
"""
from __future__ import annotations
import argparse, json, math
import numpy as np

WALL = {"x-": "x0", "x+": "xL", "y-": "y0", "y+": "yW"}


# ── vendored from to send/code/room_model.py, for the cross-check only ──

def their_wall_axes(on, room):
    L, W, H = room
    if on == "x0": return np.array([0.,0,0]), np.array([0.,1,0]), np.array([0.,0,1])
    if on == "xL": return np.array([L,0.,0]), np.array([0.,-1,0]), np.array([0.,0,1])
    if on == "y0": return np.array([0.,0,0]), np.array([-1.,0,0]), np.array([0.,0,1])
    if on == "yW": return np.array([0.,W,0.]), np.array([1.,0,0]), np.array([0.,0,1])
    raise ValueError(on)

def their_u_axis(on):
    return {"x0": np.array([0.,1,0]), "xL": np.array([0.,1,0]),
            "y0": np.array([1.,0,0]), "yW": np.array([1.,0,0])}[on]

def their_rect_corners(obj, room):
    if "corners_m" in obj:
        return np.asarray(obj["corners_m"], float).reshape(4, 3)
    on = obj["on"]
    o, right, up = their_wall_axes(on, room)
    uax = their_u_axis(on)
    u, w = float(obj["u_m"]), float(obj["w_m"])
    z, h = float(obj["z_m"]), float(obj["h_m"])
    base = o + u * uax + z * up
    p0, p1 = base, base + w * uax
    top0, top1 = p0 + h * up, p1 + h * up
    if float(right @ uax) > 0:
        return np.array([top0, top1, p1, p0])
    return np.array([top1, top0, p0, p1])

def their_box_corners(obj):
    at = np.asarray(obj["at_m"], float)
    sx, sy, sz = [float(v) for v in obj["size_m"]]
    c = np.array([[0,0,0],[sx,0,0],[sx,sy,0],[0,sy,0],
                  [0,0,sz],[sx,0,sz],[sx,sy,sz],[0,sy,sz]], float)
    yaw = math.radians(float(obj.get("yaw_deg", 0.0)))
    if yaw:
        ca, sa = math.cos(yaw), math.sin(yaw)
        c = c @ np.array([[ca,-sa,0],[sa,ca,0],[0,0,1.]]).T
    return c + at


def same_points(A, B, tol=1e-3):
    """Order-independent comparison of two point sets."""
    A = np.round(np.asarray(A, float), 6)
    B = np.round(np.asarray(B, float), 6)
    if A.shape != B.shape:
        return False, 1e9
    ka = A[np.lexsort((A[:, 2], A[:, 1], A[:, 0]))]
    kb = B[np.lexsort((B[:, 2], B[:, 1], B[:, 0]))]
    d = float(np.abs(ka - kb).max())
    return d <= tol, d


def convert(model, panels=True):
    r = model["room"]
    room_m = [round(r["length"], 4), round(r["width"], 4), round(r["height"], 4)]
    objs, checks = [], []

    for o in model.get("openings", []):
        ob = {"name": o["name"], "kind": "rect", "on": WALL[o["wall"]],
              "u_m": round(float(o["offset"]), 4),
              "z_m": round(float(o["sill"]), 4),
              "w_m": round(float(o["size"][0]), 4),
              "h_m": round(float(o["size"][1]), 4)}
        objs.append(ob)
        checks.append((o["name"], np.array(o["corners"], float),
                       their_rect_corners(ob, room_m)))

    for b in model.get("boxes", []):
        c = np.array(b["centre"], float); s = np.array(b["size"], float)
        ob = {"name": b["name"], "kind": "box",
              "at_m": [round(v, 4) for v in (c - s / 2.0)],
              "size_m": [round(v, 4) for v in s],
              "yaw_deg": 0.0}
        objs.append(ob)
        # my box is axis aligned and centred; theirs is corner + size
        mine = np.array([[c[0]+dx*s[0]/2, c[1]+dy*s[1]/2, c[2]+dz*s[2]/2]
                         for dx in (-1,1) for dy in (-1,1) for dz in (-1,1)])
        checks.append((b["name"], mine, their_box_corners(ob)))

        if panels:
            for p in b.get("panels", []):
                ob = {"name": p["name"], "kind": "rect",
                      "corners_m": [[round(v, 4) for v in q] for q in p["corners"]],
                      "_note": "on a furniture face, not a room wall - "
                               "corners_m bypasses the wall frame"}
                objs.append(ob)
                checks.append((p["name"], np.array(p["corners"], float),
                               their_rect_corners(ob, room_m)))

    bad = []
    print("cross-check: my corners vs theirs, re-derived from the emitted file")
    for name, mine, theirs in checks:
        ok, d = same_points(mine, theirs)
        print(f"   {name:<22s} {'ok' if ok else 'MISMATCH'}   max diff "
              f"{d*1000:7.3f} mm")
        if not ok:
            bad.append(name)
    if bad:
        raise SystemExit(f"\nSTOP: {', '.join(bad)} do not agree. "
                         f"The wall mapping is wrong; do not use this file.")

    n_edge = sum(12 if o["kind"] == "box" else 4 for o in objs)
    print(f"\n{len(objs)} objects, {n_edge} model edges")
    return {
        "_from": "converted from elhars_room_model.json by to_room_json.py",
        "_frame": "x along the 3.70 wall, y along the 2.70 wall, z up; "
                  "origin at the corner by the bed's head on the window side",
        "room_m": room_m,
        "objects": objs,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model", nargs="?", default="elhars_room_model.json")
    ap.add_argument("-o", "--out", default="room_elhars.json")
    ap.add_argument("--no-panels", action="store_true",
                    help="leave out the wardrobe doors and drawer bank, so you "
                         "can measure what they are actually worth")
    a = ap.parse_args()
    out = convert(json.load(open(a.model)), panels=not a.no_panels)
    with open(a.out, "w") as f:
        json.dump(out, f, indent=2)
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
