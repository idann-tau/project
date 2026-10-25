#!/usr/bin/env python3
"""
auto_bootstrap.py - start the partner's tracker without clicking anything.

Today someone marks six edges by hand on the first frame. Their automatic
initialiser cannot replace that in this room, and their README says exactly
why: the model is a handful of axis-aligned rectangles and the room is full of
other axis-aligned rectangles, so geometry alone cannot say which is which.
Three attempts passed every numerical test and were still wrong.

The missing constraint is a NAME, and that is what detect_rects.py produces:
it recovers a rectangle's true aspect ratio from its projection, which
identifies it, and a named rectangle has known 3D corners.

The division of labour here is the whole idea:

    detect_rects  ->  proposes WHICH object each rectangle is
    their solver  ->  decides WHETHER that proposal explains the picture

A wrong label, or the wrong one of the two planar-PnP branches, does not just
misplace one rectangle - it swings the whole model. Their `agreement()` scores
every model edge against the real image lines, so it sees that immediately.
That is the adjudicator the detector cannot be on its own, and it is why this
does not need the detector to be right every time. It only needs it to be
right sometimes, and wrong in ways that look wrong.

    python auto_bootstrap.py \
        --source video/drone_test.mp4 \
        --their-model room.json \
        --model partner_room_model.json \
        --calib camera_calibration_neo.npz \
        --solver "code/new solver" \
        -o auto_boot.npz

Then their tracker takes it from there, unchanged:

    python "code/new solver/live_track.py" --source video/drone_test.mp4 \
        --model room.json --calib camera_calibration_neo.npz \
        --bootstrap auto_boot.npz
"""
from __future__ import annotations
import argparse, json, math, os, sys
import numpy as np, cv2

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import detect_rects as D


def load_their(solver_dir):
    """Import the partner's modules. Their folder name contains a space, and
    room_model sits one level above the solver, so both go on the path."""
    sd = os.path.abspath(solver_dir)
    for p in (sd, os.path.dirname(sd)):
        if p not in sys.path:
            sys.path.insert(0, p)
    import room_model as rm
    import edge_fit as ef
    return rm, ef


def pose_candidates(quad, corners3d, K, dist, room, max_roll_deg=25.0,
                    wall_margin=0.05):
    """Every pose this rectangle could imply, with no attempt to choose.

    Four corner orderings times the two solutions planar PnP always returns.
    Only the physically impossible are dropped here - inside the room, and not
    upside down. Choosing between what survives is the solver's job, not ours:
    picking by reprojection error is meaningless for four coplanar points,
    which fit exactly whatever the answer.

    The in-room test has to be strict. Planar PnP returns two solutions that
    project the rectangle identically, so `agreement` cannot separate them -
    on the first frame of drone_test it preferred a camera at x = -0.05, five
    centimetres BEHIND the wall, over the one that matches their laser-anchored
    bootstrap to a centimetre. A camera cannot be inside a wall, and that fact
    is worth more here than any score.
    """
    P = np.asarray(corners3d, float)
    L, W, H = room["length"], room["width"], room["height"]
    out = []
    for roll in range(4):
        for flip in (False, True):
            obj = np.roll(P, roll, axis=0)
            if flip:
                obj = obj[::-1].copy()
            try:
                ok, rvs, tvs, _ = cv2.solvePnPGeneric(
                    obj, quad.astype(np.float64), K, dist,
                    flags=cv2.SOLVEPNP_IPPE)
            except cv2.error:
                continue
            if not ok:
                continue
            for rv, tv in zip(rvs, tvs):
                R, _ = cv2.Rodrigues(rv)
                C = -R.T @ tv.ravel()
                m = wall_margin
                if not (m <= C[0] <= L-m and m <= C[1] <= W-m
                        and m <= C[2] <= H-m):
                    continue
                # camera's own down axis should point roughly with gravity
                if float(R[1] @ np.array([0, 0, 1.0])) > -math.cos(
                        math.radians(90.0 - max_roll_deg)):
                    continue
                out.append((R, tv.ravel(), C))
    return out


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", required=True)
    ap.add_argument("--their-model", required=True, help="their room.json")
    ap.add_argument("--model", required=True, help="detector-format model json")
    ap.add_argument("--calib", required=True, help="their *.npz calibration")
    ap.add_argument("--solver", required=True, help="their 'new solver' folder")
    ap.add_argument("-o", "--out", default="auto_boot.npz")
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--max-frames", type=int, default=600)
    ap.add_argument("--every", type=int, default=6)
    ap.add_argument("--accept", type=float, default=4.0,
                    help="stop once agreement is this good, in px")
    ap.add_argument("--min-len", type=float, default=30.0)
    ap.add_argument("--wall-margin", type=float, default=0.05,
                    help="how far inside every wall the camera must be, in "
                         "metres. This is what separates the two planar-PnP "
                         "solutions; agreement cannot.")
    ap.add_argument("--no-refine", action="store_true")
    args = ap.parse_args()

    rm, ef = load_their(args.solver)
    their = rm.RoomModel.load(args.their_model)
    cal = np.load(args.calib)
    K_full = np.array(cal["K"], float).reshape(3, 3)
    dist = np.array(cal["dist"], float).ravel()
    cw, ch = int(cal["width"]), int(cal["height"])

    mine = json.load(open(args.model))
    cat = D.catalogue(mine); room = mine["room"]
    by_name = {c["name"]: c for c in cat}
    print(f"their model: {len(their.objects)} objects   "
          f"detector catalogue: {len(cat)} rectangles")
    print(f"calibration {cw}x{ch}, fx {K_full[0,0]:.1f}\n")

    class A: pass
    a = A()
    a.orth, a.aspect_tol, a.same_shape = 0.10, 0.12, 0.035
    a.min_area, a.max_area, a.angle_tol, a.border = 0.004, 0.55, 30.0, 6
    a.pose, a.max_reproj, a.max_hits, a.fast = False, 6.0, 8, True

    cap = cv2.VideoCapture(args.source)
    if not cap.isOpened():
        sys.exit(f"cannot open {args.source}")
    cap.set(cv2.CAP_PROP_POS_FRAMES, args.start)

    best, n, tested = None, 0, 0
    while n < args.max_frames:
        ok, frame = cap.read()
        if not ok: break
        n += 1
        if (n - 1) % args.every: continue
        Hh, Ww = frame.shape[:2]
        K = D.scale_K(K_full, (cw, ch), (Ww, Hh))
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        quads = D.find_quads(gray, min_area_frac=a.min_area,
                             max_area_frac=a.max_area,
                             angle_tol_deg=a.angle_tol, border_px=a.border,
                             fast=True)
        props = []
        for q in quads:
            okr, aspect, orth = D.rectangle_test(q, K)
            if not okr or orth > a.orth:
                continue
            cands, _ = D.match_aspect(aspect, cat, tol=a.aspect_tol,
                                      same=a.same_shape)
            if not cands:
                continue
            for it, fl in cands:
                props.append((q, it))
        if not props:
            continue

        # detect_segments returns (segments, how) - taking the tuple's length
        # gives 2 every time, which silently rejected every frame.
        res = ef.detect_segments(frame, min_len=args.min_len)
        segs, how = res if isinstance(res, tuple) else (res, "?")
        if segs is None or len(segs) < 8:
            continue
        if tested == 0:
            print(f"  line segments via {how}: {len(segs)} on the first frame")
        tested += 1
        for q, it in props:
            for R, t, C in pose_candidates(q, it["corners"], K, dist, room,
                                           wall_margin=args.wall_margin):
                try:
                    ag = ef.agreement(their, R, t, K, dist, segs, Ww, Hh)
                except Exception:
                    continue
                score = ag[0] if isinstance(ag, (tuple, list)) else ag
                if score is None or not np.isfinite(score):
                    continue
                if best is None or score < best["agree"]:
                    best = {"agree": float(score), "R": R, "t": t, "C": C,
                            "frame": args.start + n, "object": it["name"],
                            "segs": segs, "size": (Ww, Hh), "K": K}
                    print(f"  frame {best['frame']:4d}  via {it['name']:<12s} "
                          f"agreement {score:6.2f} px   camera "
                          f"({C[0]:.2f}, {C[1]:.2f}, {C[2]:.2f}) m")
        if best and best["agree"] <= args.accept:
            print(f"\n  good enough ({best['agree']:.2f} px) - stopping the search")
            break
    cap.release()

    if best is None:
        sys.exit(f"\nno candidate explained the picture ({tested} frames had "
                 f"both a labelled rectangle and enough line segments)")

    R, t = best["R"], best["t"]
    if not args.no_refine:
        print(f"\nrefining with their ICP from agreement {best['agree']:.2f} px")
        try:
            R2, t2, rep = ef.refine(their, R, t, best["K"], dist, best["segs"],
                                    best["size"][0], best["size"][1],
                                    verbose=False)
            ag2 = ef.agreement(their, R2, t2, best["K"], dist, best["segs"],
                               best["size"][0], best["size"][1])
            s2 = ag2[0] if isinstance(ag2, (tuple, list)) else ag2
            C2 = -R2.T @ t2
            print(f"  after refine: agreement {s2:.2f} px   camera "
                  f"({C2[0]:.2f}, {C2[1]:.2f}, {C2[2]:.2f}) m")
            if np.isfinite(s2) and s2 < best["agree"]:
                R, t, best["C"] = R2, t2, C2
                best["agree"] = float(s2)
            else:
                print("  refine did not improve agreement - keeping the seed")
        except Exception as e:
            print(f"  refine unavailable ({e}) - keeping the seed")

    np.savez(args.out, R=R, t=t, K=best["K"], dist=dist,
             rms=best["agree"], frame=best["frame"],
             objects=np.array([best["object"]]))
    C = best["C"]
    print(f"\nwrote {args.out}")
    print(f"  frame {best['frame']}, seeded from '{best['object']}', "
          f"agreement {best['agree']:.2f} px")
    print(f"  camera ({C[0]:.3f}, {C[1]:.3f}, {C[2]:.3f}) m")


if __name__ == "__main__":
    main()
