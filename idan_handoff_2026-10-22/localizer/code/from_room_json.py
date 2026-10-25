#!/usr/bin/env python3
"""
from_room_json.py - convert a `to send`-style room.json into the model format
detect_rects.py reads.  The mirror image of to_room_json.py.

Their format places a rectangle by wall and distance-along-wall; the detector
wants explicit 3D corners and a catalogue of real-world sizes.  Two details
that are easy to miss:

  offset_m   a displacement perpendicular to the wall, along the inward
             normal.  The club's door leaf sits at -0.107, recessed behind the
             frame; ignoring it would put the leaf and the frame on one plane
             and claim a depth step that is not there.
  nulls      an object whose dimensions were never filled in is SKIPPED and
             listed, not silently dropped - a model that quietly loses half its
             objects is worse than one that refuses to build.
"""
from __future__ import annotations
import argparse, json, itertools, math
import numpy as np


def axes(on, L, W):
    if on == "x0":   return np.zeros(3), np.array([0,1,0.]), np.array([0,0,1.]), np.array([1,0,0.])
    if on == "xL":   return np.array([L,0,0.]), np.array([0,1,0.]), np.array([0,0,1.]), np.array([-1,0,0.])
    if on == "y0":   return np.zeros(3), np.array([1,0,0.]), np.array([0,0,1.]), np.array([0,1,0.])
    if on == "yW":   return np.array([0,W,0.]), np.array([1,0,0.]), np.array([0,0,1.]), np.array([0,-1,0.])
    raise SystemExit(f"unknown wall {on!r}")


def convert(M, verbose=True, skip=()):
    L, W, H = M["room_m"]
    openings, boxes, skipped = [], [], []
    oid = 200
    for o in M["objects"]:
        name = o.get("name", "?")
        if name in skip:
            skipped.append((name, "excluded on the command line")); continue
        if o["kind"] == "rect" and o.get("corners_m") is not None:
            # a panel on a piece of furniture: placed by its corners, not by a
            # wall. Width and height come straight from the corner spacing.
            C = np.asarray(o["corners_m"], float).reshape(4, 3)
            w = float(np.linalg.norm(C[1] - C[0])); h = float(np.linalg.norm(C[2] - C[1]))
            oid += 1
            openings.append({"id": oid, "name": name, "wall": "panel",
                             "size": [round(w,4), round(h,4)], "offset": 0.0, "sill": 0.0,
                             "corners": [[round(float(q),4) for q in c] for c in C],
                             "colour": [0.45,0.62,0.78]})
            continue
        if o["kind"] == "rect":
            vals = [o.get(k) for k in ("u_m", "z_m", "w_m", "h_m")]
            if any(v is None for v in vals):
                skipped.append((name, "dimensions not filled in")); continue
            u, z, w, h = [float(v) for v in vals]
            span = W if o["on"] in ("x0", "xL") else L
            if u < -1e-6 or u + w > span + 1e-6:
                skipped.append((name, f"u_m={u:.3f} with width {w:.3f} does not "
                                      f"fit the {span:.3f} m wall")); continue
            org, ua, up, nrm = axes(o["on"], L, W)
            org = org + nrm * float(o.get("offset_m", 0.0))
            p = org + ua * u + up * z
            C = [p, p + ua*w, p + ua*w + up*h, p + up*h]
            oid += 1
            openings.append({"id": oid, "name": name, "wall": o["on"],
                             "size": [round(w,4), round(h,4)],
                             "offset": round(u,4), "sill": round(z,4),
                             "corners": [[round(float(q),4) for q in c] for c in C],
                             "colour": [0.45,0.62,0.78]})
        else:
            if o.get("at_m") is None or o.get("size_m") is None or \
               any(v is None for v in list(o["at_m"]) + list(o["size_m"])):
                skipped.append((name, "dimensions not filled in")); continue
            a = np.array(o["at_m"], float); s = np.array(o["size_m"], float)
            if abs(float(o.get("yaw_deg", 0.0))) > 1e-6:
                skipped.append((name, "yaw not supported by this converter")); continue
            boxes.append({"id": len(boxes)+1, "name": name,
                          "centre": [round(float(q),4) for q in (a + s/2.0)],
                          "size": [round(float(q),4) for q in s],
                          "yaw": 0.0, "colour": [0.70,0.66,0.58]})
    model = {"units": "metres",
             "source": "converted from a to-send room.json by from_room_json.py",
             "room": {"length": round(L,4), "width": round(W,4),
                      "height": round(H,4),
                      "note": "x along the y=0 wall, y along the x=0 wall, z up"},
             "boxes": boxes, "openings": openings}
    if verbose:
        print(f"room {L:.3f} x {W:.3f} x {H:.3f} m")
        print(f"\nconverted {len(boxes)} boxes and {len(openings)} rectangles:")
        for b in boxes:
            print(f"   box   {b['name']:<18s} {b['size'][0]:.2f} x "
                  f"{b['size'][1]:.2f} x {b['size'][2]:.2f} m")
        for o in openings:
            w,h=o["size"]
            print(f"   rect  {o['name']:<18s} {w:.3f} x {h:.3f} m   "
                  f"aspect {w/h:.3f}   on {o['wall']}")
        if skipped:
            print(f"\nSKIPPED {len(skipped)} - fill these in and convert again:")
            for n, why in skipped:
                print(f"   {n:<18s} {why}")
    return model, skipped


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src"); ap.add_argument("-o", "--out", required=True)
    ap.add_argument("--skip", nargs="*", default=[],
                    help="object names to leave out. Use it on rectangles that "
                         "are nearly the same shape as another one - shape is "
                         "the only thing the matcher has, so two objects within "
                         "a few percent of each other just cancel out.")
    a = ap.parse_args()
    m, _ = convert(json.load(open(a.src)), skip=set(a.skip))
    json.dump(m, open(a.out, "w"), indent=2)
    print(f"\nwrote {a.out}")


if __name__ == "__main__":
    main()
