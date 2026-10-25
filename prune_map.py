#!/usr/bin/env python3
"""
prune_map.py — drop features that are not in the room.

Luma wraps every capture in an environment shell tens of metres out. If the
map was built before that shell was culled, a large share of its 3D points
sit on that sphere: measured on splat_feature_map.npz built from
gs_Idan_room_4.ply, the radius from the map's own median went p50 = 1.39 m,
p90 = 25.42 m -- 40% of the map was sky.

Those features can never help. Their 3D is metres outside the room, so any
match to one is an outlier by construction, and they crowd the descriptor
index that the good features have to compete in.

Pruning by radius is safe because the shell is separated from the room by an
order of magnitude, not by a judgement call.

    python3 prune_map.py --map splat_feature_map.npz --room-radius 4
"""
from __future__ import annotations
import argparse, os, sys
import numpy as np


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--map", default="splat_feature_map.npz")
    ap.add_argument("--room-radius", type=float, default=4.0,
                    help="metres from the map's median; anything beyond is "
                         "shell. A 3 m room fits inside 4 m with room to spare")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    d = np.load(a.map, allow_pickle=False)
    P = d["points"].astype(np.float64)
    c = np.median(P, axis=0)
    r = np.linalg.norm(P - c, axis=1)
    keep = r <= a.room_radius
    print(f"  {len(P):,} features")
    print(f"  radius from median: p50 {np.percentile(r,50):.2f}  "
          f"p90 {np.percentile(r,90):.2f}  max {r.max():.2f} m")
    print(f"  keeping {keep.sum():,} within {a.room_radius:.1f} m "
          f"({keep.mean()*100:.0f}%), dropping {(~keep).sum():,} as shell")
    if keep.sum() < 1000:
        print("  refusing: that would leave almost nothing. Check --room-radius.")
        return 1

    out = a.out or a.map
    # Materialise everything BEFORE writing.
    #
    # np.load on an .npz is lazy: it holds the file open and pulls each array
    # on first access. Writing to that same path mid-read truncates the file
    # you are reading, and the result is a corrupt zip -- which is exactly
    # what happened the first two times. Read it all, close it, then write
    # via a temp file so an interrupted write cannot destroy the original.
    fields = {k: np.array(d[k]) for k in d.files}
    d.close()
    fields["points"] = fields["points"][keep]
    fields["descriptors"] = fields["descriptors"][keep]
    # Uncompressed on purpose. Compressing 250k x 128 float32 descriptors
    # takes minutes and the only saving is disk; a half-written .npz from an
    # interrupted compression is a corrupt zip, which is a worse outcome than
    # a larger file.
    tmp = out + ".tmp.npz"
    np.savez(tmp, **fields)
    os.replace(tmp, out)
    # Read from the materialised copy, not from `d` -- it was closed above,
    # and touching it here crashed AFTER the new map had already been written
    # correctly, which made a successful run look like a failure.
    Pk = P[keep]
    up = np.asarray(fields["up"], float) if "up" in fields else None
    if up is not None:
        up = up / np.linalg.norm(up)
        h = Pk @ up
        print(f"  height span now {np.percentile(h,99)-np.percentile(h,1):.2f} m")
    print(f"  wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
