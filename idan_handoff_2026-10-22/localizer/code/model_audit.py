#!/usr/bin/env python3
"""
model_audit.py - which measured object in room.json is wrong, and by how much.

The test for one object is: let every OTHER object decide where the camera is,
then look at where this one lands in the picture. A correctly measured object
lands on its own lines. A mismeasured one lands beside them, by the same amount
and in the same direction from every viewpoint - which is what separates a
measurement error from noise.

For each object and frame this reports
    miss   how far its edges land from the image lines, in px and in cm
    pull   how far the camera moves when the object is left out

An object with a large miss AND a large pull is dragging every answer towards
its own wrong position. That is the one to re-measure first.

    python model_audit.py --source video/check2.MP4 --model room.json \
        --detector-model ../blockout/partner_room_model.json \
        --calib camera_calibration_neo.npz --solver "code/new solver"
"""
from __future__ import annotations
import argparse, json, os, sys
import numpy as np, cv2
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import detect_rects as D
from auto_bootstrap import load_their
import localize as LZ


def sub(rm, their, keep):
    return rm.RoomModel({"room_m": list(map(float, their.room)),
                         "objects": [o for o in their.objects if o.get("name") in keep]})


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", nargs="+", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--detector-model", default=None,
                    help="optional; derived from --model when left out")
    ap.add_argument("--detector-skip", nargs="*", default=[])
    ap.add_argument("--calib", required=True)
    ap.add_argument("--solver", required=True)
    ap.add_argument("--frames", type=int, default=8, help="frames per clip")
    ap.add_argument("--scale", type=float, default=0.5)
    a = ap.parse_args()

    rm, ef = load_their(a.solver)
    their = rm.RoomModel.load(a.model)
    names = [o["name"] for o in their.objects if not rm.missing_fields(their, o)]
    cal = np.load(a.calib)
    K0 = np.array(cal["K"], float).reshape(3, 3); dist = np.array(cal["dist"]).ravel()
    cw, ch = int(cal["width"]), int(cal["height"])
    if a.detector_model:
        dm = json.load(open(a.detector_model, encoding="utf-8"))
    else:   # derive it from the model, so the two can never disagree
        import from_room_json
        dm, _ = from_room_json.convert(json.load(open(a.model, encoding="utf-8")),
                                       verbose=False, skip=set(a.detector_skip))
    cat = D.catalogue(dm); room = dm["room"]

    class _A: pass
    A_ = _A(); A_.orth, A_.aspect_tol, A_.same_shape = 0.10, 0.12, 0.035
    A_.min_area, A_.max_area, A_.angle_tol, A_.border = 0.004, 0.55, 30.0, 6
    class _G: pass
    g = _G(); g.min_len, g.wall_margin, g.min_edges, g.max_px = 20.0, 0.05, 6, 4.0

    rows = {n: [] for n in names}
    used = 0
    for src in a.source:
        cap = cv2.VideoCapture(src)
        N = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        for fi in np.linspace(0, N - 2, a.frames).astype(int):
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(fi)); ok, f = cap.read()
            if not ok: continue
            f = cv2.resize(f, None, fx=a.scale, fy=a.scale, interpolation=cv2.INTER_AREA)
            H, W = f.shape[:2]; K = D.scale_K(K0, (cw, ch), (W, H))
            segs = LZ.segments(f, ef, 20.0)
            b, _named = LZ.search(f, segs, their, ef, cat, room, K, dist, g)
            if b is None: continue
            used += 1
            for n in names:
                others = sub(rm, their, [m for m in names if m != n])
                only = sub(rm, their, [n])
                try:
                    R2, t2, _ = ef.refine(others, b["R"], b["t"], K, dist, segs, W, H,
                                          verbose=False)
                except Exception:
                    continue
                t2 = np.asarray(t2).ravel(); C2 = -R2.T @ t2
                try:
                    px, sup = ef.agreement(only, R2, t2, K, dist, segs, W, H)
                except Exception:
                    continue
                if px is None or not np.isfinite(px) or len(sup) < 2:
                    continue
                o = next(o for o in their.objects if o.get("name") == n)
                P = np.asarray(rm.box_corners(o) if o.get("kind") == "box"
                               else rm.rect_corners(o, their.room), float)
                depth = float(np.median((R2 @ P.T).T[:, 2] + t2[2]))
                rows[n].append((float(px), float(px) * depth / K[0, 0] * 100,
                                float(np.linalg.norm(C2 - b["C"]) * 100), len(sup)))
        cap.release()

    print(f"\n{used} frames with a from-scratch fix\n")
    print(f"  {'object':<12s} {'frames':>6s} {'miss px':>8s} {'miss cm':>8s} "
          f"{'pull cm':>8s}   verdict")
    order = sorted(rows, key=lambda n: -(np.median([r[1] for r in rows[n]]) if rows[n] else -1))
    for n in order:
        r = np.array(rows[n]) if rows[n] else None
        if r is None or len(r) == 0:
            print(f"  {n:<12s} {0:6d}        -        -        -   never seen well enough")
            continue
        mp, mc, pc = np.median(r[:, 0]), np.median(r[:, 1]), np.median(r[:, 2])
        v = ("RE-MEASURE" if mc > 3.0 and pc > 3.0 else
             "suspect" if mc > 2.0 else "consistent")
        print(f"  {n:<12s} {len(r):6d} {mp:8.2f} {mc:8.2f} {pc:8.2f}   {v}")


if __name__ == "__main__":
    main()
