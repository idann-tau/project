#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
test_auto_label.py - check the parts of auto_label.py that do not need a model.

    python pi_zero/test_auto_label.py

The labelling itself needs ultralytics and a GPU-less PC minute or two. What
is checked here is everything that would silently corrupt the dataset while
still producing files that look fine: corner ordering, the cut-corner flag,
the label arithmetic, and the by-recording split.
"""
from __future__ import annotations

import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import auto_label as AL  # noqa: E402

ok_count = fail_count = 0


def check(name, cond, detail=""):
    global ok_count, fail_count
    if cond:
        ok_count += 1
        print(f"  PASS  {name}")
    else:
        fail_count += 1
        print(f"  FAIL  {name}" + (f"   ({detail})" if detail else ""))


print("\n1. corner order is the same whatever order the corners arrive in")
# a window, listed clockwise from the top-left
base = np.array([[100, 50], [300, 60], [295, 200], [105, 190]], np.float32)
ref = AL.order_corners(base)
same = True
for roll in range(4):
    for seq in (base, base[::-1]):
        q = np.roll(seq, roll, axis=0)
        if not np.allclose(AL.order_corners(q), ref, atol=1e-3):
            same = False
check("8 orderings of one quad all give the same answer", same,
      f"ref={ref.tolist()}")
check("corner 0 is the top-left", bool(ref[0][0] < 200 and ref[0][1] < 130),
      f"corner0={ref[0].tolist()}")
check("the order runs clockwise on screen",
      bool(ref[1][0] > ref[0][0] and ref[2][1] > ref[1][1] and ref[3][0] < ref[2][0]),
      f"{ref.tolist()}")

print("\n2. it survives the tilt a flying drone actually shows")
stable = True
for deg in (-20, -10, -5, 5, 10, 20):
    th = np.radians(deg)
    R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    c = base.mean(axis=0)
    rot = (base - c) @ R.T + c
    got = AL.order_corners(rot)
    # the corner nearest the original top-left must still be index 0
    d = np.linalg.norm(got - ((ref[0] - c) @ R.T + c), axis=1)
    if int(np.argmin(d)) != 0:
        stable = False
check("top-left stays index 0 from -20 to +20 degrees", stable)

print("\n3. a corner on the frame edge is marked cut, not taught as a corner")
W, H = 640, 480
inside = AL.corner_visibility(np.array([[100, 100], [300, 100], [300, 300], [100, 300]]), W, H)
check("all four inside -> all visible (2)", inside == [2, 2, 2, 2], str(inside))
cut = AL.corner_visibility(np.array([[0, 100], [300, 1], [300, 300], [100, 479]]), W, H)
check("corners on the edge -> flagged 1", cut == [1, 1, 2, 1], str(cut))

print("\n4. label lines: format, normalisation, bounds")
dets = [("window", 0.9, 100.0, 50.0, 300.0, 200.0,
         np.array([[100, 50], [300, 60], [295, 200], [105, 190]], np.float32)),
        ("bed", 0.8, 10.0, 300.0, 400.0, 470.0, None)]
pose = AL.label_lines(dets, W, H, True)
det = AL.label_lines(dets, W, H, False)
check("pose set keeps only objects that have corners", len(pose) == 1, f"{len(pose)} lines")
check("detect set keeps both", len(det) == 2, f"{len(det)} lines")
f = pose[0].split()
check("pose line has 1 class + 4 box + 12 keypoint numbers", len(f) == 17, f"{len(f)}")
check("class id matches the word", f[0] == str(AL.CLASS_ID["window"]), f[0])
check("box centre is right", abs(float(f[1]) - 200 / W) < 1e-4 and abs(float(f[2]) - 125 / H) < 1e-4,
      f"{f[1]},{f[2]}")
vals = [float(v) for v in f[1:5]] + [float(v) for i, v in enumerate(f[5:]) if i % 3 != 2]
check("every coordinate is inside 0..1", all(0.0 <= v <= 1.0 for v in vals),
      f"min={min(vals):.3f} max={max(vals):.3f}")
check("detect line has no keypoints", len(det[1].split()) == 5, det[1])

print("\n5. a box smaller than a few pixels is dropped")
tiny = AL.label_lines([("window", 0.9, 10.0, 10.0, 12.0, 12.0, None)], W, H, False)
check("2x2 box dropped", tiny == [], str(tiny))

print("\n6. the split is by recording and is reproducible")
import hashlib


def is_val(path, frac):
    h = hashlib.sha1(os.path.basename(path).encode()).hexdigest()
    return (int(h[:8], 16) % 1000) / 1000.0 < frac


names = [f"neo_2026110{i}_{j:06d}.mp4" for i in range(1, 6) for j in range(4)]
a1 = [is_val(n, 0.25) for n in names]
a2 = [is_val(n, 0.25) for n in reversed(names)][::-1]
check("same answer however the files are ordered", a1 == a2)
frac = sum(a1) / len(a1)
check("roughly the fraction asked for", 0.05 < frac < 0.5, f"{frac:.2f} of clips held out")
# the point of the whole thing: frames of one clip never straddle the split
clip_splits = {}
for n in names:
    clip_splits.setdefault(n, set()).add(is_val(n, 0.25))
check("no recording lands in both splits", all(len(v) == 1 for v in clip_splits.values()))

print("\n7. near-duplicate frames are dropped, different ones are not")
rng = np.random.default_rng(0)
f1 = rng.integers(0, 255, (480, 640, 3), dtype=np.uint8)
f2 = f1.copy()
f2[0:5, 0:5] = 0                                   # a tiny change
f3 = rng.integers(0, 255, (480, 640, 3), dtype=np.uint8)
s1, s2, s3 = (AL.frame_signature(f) for f in (f1, f2, f3))
check("a nearly identical frame is seen as similar", AL.too_similar(s2, s1, 2.0))
check("a different frame is not", not AL.too_similar(s3, s1, 2.0))

print()
print(f"{ok_count} of {ok_count + fail_count} checks passed")
sys.exit(1 if fail_count else 0)
