#!/usr/bin/env python3
"""
compare.py - how good was a run?  Reads the CSV that localize.py writes (--log).

  python code/compare.py results/drone_test.csv
  python code/compare.py results/check3.csv --truth 1.556 1.534 0.584
  python code/compare.py results/a.csv results/b.csv          (side by side)

Prints, per run:
  position   % of processed frames that got a position
  jumps      steps of more than 10 cm between consecutive processed frames.
             A hand-held camera moves a few cm per frame, so a big jump is
             almost always an error - this needs no ground truth at all.
  vs Idan    distance to Idan's own tracker (results/reference). NOT ground
             truth: where the two disagree, the image sides with neither or
             with us about as often as with him. Use it to spot differences.
  vs laser   only with --truth, for the static check videos. This IS truth.
"""
import argparse, csv, os, numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REF = os.path.join(HERE, "..", "results", "reference", "idan_drone_tracked.csv")


def P(r):
    return np.array([float(r["x"]), float(r["y"]), float(r["z"])])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--truth", type=float, nargs=3)
    ap.add_argument("--ref", default=REF, help="reference track (Idan's), only meaningful for drone_test")
    a = ap.parse_args()
    ref = {}
    if a.ref and os.path.exists(a.ref):
        ref = {int(r["frame"]): P(r) for r in csv.DictReader(open(a.ref))
               if r.get("accepted") == "1" and r.get("lost") == "0"}
    for p in a.runs:
        rows = list(csv.DictReader(open(p)))
        ok = [r for r in rows if r["mode"] != "LOST"]
        steps, prev = [], None
        for r in rows:
            if r["mode"] == "LOST":
                prev = None; continue
            c = P(r)
            if prev is not None:
                steps.append(np.linalg.norm(c - prev) * 100)
            prev = c
        st = np.array(steps) if steps else np.zeros(1)
        print(f"\n{os.path.basename(p)}   {len(rows)} frames processed")
        print(f"  position  {100 * len(ok) / max(1, len(rows)):5.1f}%")
        print(f"  jumps     {int((st > 10).sum())} steps over 10 cm   (95% of steps under {np.percentile(st, 95):.1f} cm)")
        modes = sorted({r["mode"] for r in ok})
        print("  modes     " + "   ".join(f"{m}: {sum(r['mode'] == m for r in ok)}" for m in modes))
        shared = [r for r in ok if int(r["frame"]) in ref]
        if a.truth is None and shared and len(shared) > 0.2 * len(ok):
            e = np.array([np.linalg.norm(P(r) - ref[int(r["frame"])]) * 100 for r in shared])
            print(f"  vs Idan   median {np.median(e):.1f} cm   p90 {np.percentile(e, 90):.1f} cm   "
                  f"within 15 cm {100 * np.mean(e < 15):.0f}%   ({len(e)} frames both have)")
        if a.truth:
            e = np.array([np.linalg.norm(P(r) - np.array(a.truth)) * 100 for r in ok])
            if len(e):
                print(f"  vs laser  median {np.median(e):.1f} cm   p90 {np.percentile(e, 90):.1f} cm")


if __name__ == "__main__":
    main()
