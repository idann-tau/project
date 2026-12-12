#!/usr/bin/env python3
"""
ply_loader.py — read any of the three PLY flavours this project produces.

Deliberately has NO open3d dependency so it can be tested headlessly.

The three files in this project are genuinely different animals:

  room_model.ply                  raw Luma Gaussian splat.
                                  1,080,998 verts, spherical-harmonic
                                  properties (f_dc_*, f_rest_*), a
                                  misspelled 'nxx' normal property, NO
                                  red/green/blue, and a background shell
                                  reaching +-100 units.

  Student_Lounge_point_cloud.ply  cleaned point cloud, 1,570,391 verts,
                                  double xyz + uchar rgb. Room only.

  Student_Lounge_full_mesh.ply    cleaned mesh, 1,545,871 verts,
                                  3,071,726 faces, vertex colours.

Two things bite you on the raw splat and are handled here:

  1. Colour lives in f_dc_0..2 as spherical-harmonic DC coefficients, not
     in red/green/blue. Code that checks for a 'red' property finds nothing
     and renders the room untextured. The conversion is
         c = 0.5 + 0.28209479177387814 * f_dc
     (0.2820947... is the l=0 SH basis constant.)

  2. The background shell at radius ~100 wrecks the view: it swallows the
     room, and it pushes the renderer's near/far planes so far apart that
     the room itself z-fights. Dropping points past a radius percentile
     removes it.
"""

from __future__ import annotations

import numpy as np

SH_C0 = 0.28209479177387814

_NP_TYPE = {
    "float": "<f4", "float32": "<f4",
    "double": "<f8", "float64": "<f8",
    "uchar": "u1", "uint8": "u1", "char": "i1", "int8": "i1",
    "ushort": "<u2", "uint16": "<u2", "short": "<i2", "int16": "<i2",
    "uint": "<u4", "uint32": "<u4", "int": "<i4", "int32": "<i4",
}


def read_header(path):
    """Parse a PLY header. Returns (elements, data_offset, fmt)."""
    elements = []
    fmt = None
    with open(path, "rb") as f:
        line = f.readline().decode("ascii", "replace").strip()
        if line != "ply":
            raise ValueError(f"{path} is not a PLY file")
        while True:
            raw = f.readline()
            if not raw:
                raise ValueError("unexpected end of header")
            line = raw.decode("ascii", "replace").strip()
            if line.startswith("format"):
                fmt = line.split()[1]
            elif line.startswith("element"):
                _, name, count = line.split()[:3]
                elements.append({"name": name, "count": int(count), "props": []})
            elif line.startswith("property list"):
                parts = line.split()
                elements[-1]["props"].append(
                    {"list": True, "count_type": parts[2],
                     "item_type": parts[3], "name": parts[4]})
            elif line.startswith("property"):
                parts = line.split()
                elements[-1]["props"].append(
                    {"list": False, "type": parts[1], "name": parts[2]})
            elif line == "end_header":
                return elements, f.tell(), fmt


def _vertex_dtype(props):
    fields = []
    for i, p in enumerate(props):
        if p["list"]:
            raise ValueError("list property inside vertex element")
        t = _NP_TYPE.get(p["type"])
        if t is None:
            raise ValueError(f"unsupported property type {p['type']}")
        fields.append((p["name"] or f"p{i}", t))
    # PLY allows duplicate names in malformed files; make them unique.
    seen, out = {}, []
    for name, t in fields:
        if name in seen:
            seen[name] += 1
            name = f"{name}_{seen[name]}"
        else:
            seen[name] = 0
        out.append((name, t))
    return np.dtype(out)


def load_ply(path, shell_percentile=99.0, max_radius=None, max_points=None,
             want_faces=True, verbose=True):
    """
    Read a PLY and return a dict:

        points        (N,3) float64
        colors        (N,3) float64 in [0,1], or None
        faces         (F,3) int32, or None
        kind          'splat' | 'pointcloud' | 'mesh'
        n_dropped     points removed as background shell

    shell_percentile: drop points whose distance from the median centre
    exceeds this percentile. Set to None to keep everything. Only applied
    when there are no faces (dropping mesh vertices would break indices).
    """
    elements, offset, fmt = read_header(path)
    if fmt != "binary_little_endian":
        raise ValueError(f"only binary_little_endian supported, got {fmt}")

    vert = next((e for e in elements if e["name"] == "vertex"), None)
    if vert is None:
        raise ValueError("no vertex element")
    face = next((e for e in elements if e["name"] == "face"), None)

    dt = _vertex_dtype(vert["props"])
    with open(path, "rb") as f:
        f.seek(offset)
        varr = np.fromfile(f, dtype=dt, count=vert["count"])
        face_start = f.tell()

    names = set(dt.names)
    points = np.stack([varr["x"], varr["y"], varr["z"]], axis=1).astype(np.float64)

    # ---- colour ------------------------------------------------------
    colors = None
    if {"red", "green", "blue"} <= names:
        colors = np.stack([varr["red"], varr["green"], varr["blue"]],
                          axis=1).astype(np.float64)
        if colors.max() > 1.0:
            colors /= 255.0
        kind = "mesh" if face is not None else "pointcloud"
    elif {"f_dc_0", "f_dc_1", "f_dc_2"} <= names:
        # Gaussian splat: decode the SH DC term.
        colors = 0.5 + SH_C0 * np.stack(
            [varr["f_dc_0"], varr["f_dc_1"], varr["f_dc_2"]], axis=1
        ).astype(np.float64)
        np.clip(colors, 0.0, 1.0, out=colors)
        kind = "splat"
    else:
        kind = "mesh" if face is not None else "pointcloud"

    # ---- faces -------------------------------------------------------
    faces = None
    if face is not None and want_faces and face["count"] > 0:
        lp = face["props"][0]
        ct = np.dtype(_NP_TYPE[lp["count_type"]]).itemsize
        it = np.dtype(_NP_TYPE[lp["item_type"]])
        # Fast path: every face is a triangle, so the record is fixed size.
        rec = np.dtype([("n", _NP_TYPE[lp["count_type"]]), ("v", it, 3)])
        with open(path, "rb") as f:
            f.seek(face_start)
            farr = np.fromfile(f, dtype=rec, count=face["count"])
        if farr.size and np.all(farr["n"] == 3):
            faces = farr["v"].astype(np.int32)
        elif verbose:
            print("  [ply] non-triangular faces present; ignoring mesh topology")

    # ---- background shell -------------------------------------------
    n_dropped = 0
    if faces is None and len(points) > 100 and (shell_percentile is not None
                                                or max_radius is not None):
        centre = np.median(points, axis=0)
        r = np.linalg.norm(points - centre, axis=1)
        cutoffs = []
        if shell_percentile is not None:
            cutoffs.append(np.percentile(r, shell_percentile))
        if max_radius is not None:
            cutoffs.append(float(max_radius))
        keep = r <= min(cutoffs)
        n_dropped = int((~keep).sum())
        if n_dropped:
            points = points[keep]
            if colors is not None:
                colors = colors[keep]

    # ---- optional subsample -----------------------------------------
    if max_points is not None and len(points) > max_points:
        idx = np.linspace(0, len(points) - 1, max_points).astype(np.int64)
        points = points[idx]
        if colors is not None:
            colors = colors[idx]
        faces = None  # indices no longer valid

    if verbose:
        extent = points.max(axis=0) - points.min(axis=0)
        print(f"  [ply] {path}")
        print(f"        kind={kind}  points={len(points):,}"
              + (f"  faces={len(faces):,}" if faces is not None else "")
              + (f"  colour={'yes' if colors is not None else 'NO'}"))
        print(f"        extent={np.round(extent, 2)}"
              + (f"  dropped {n_dropped:,} shell points" if n_dropped else ""))

    return {"points": points, "colors": colors, "faces": faces,
            "kind": kind, "n_dropped": n_dropped}


if __name__ == "__main__":
    import sys
    paths = sys.argv[1:] or ["room_model.ply",
                             "Student_Lounge_point_cloud.ply",
                             "Student_Lounge_full_mesh.ply"]
    for p in paths:
        try:
            load_ply(p)
        except Exception as exc:
            print(f"  [ply] {p}: FAILED — {exc}")
        print()
