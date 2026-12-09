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

print("\n7b. --conf-word lowers the bar for one word without lowering it for all")


class FakeBox:
    def __init__(self, cls, conf):
        self.cls, self.conf, self.xyxy = [cls], [conf], [[10.0, 10.0, 90.0, 90.0]]


class FakeResult:
    """Stands in for an ultralytics Result. The model must be asked at the
    LOWEST threshold in play, or a per-word override below --conf can never
    see the detection it was meant to rescue."""
    asked_at = None

    def __init__(self, boxes):
        self.boxes, self.names, self.masks = boxes, {0: "window", 1: "picture frame"}, None


class FakeModel:
    def predict(self, frame, imgsz=None, conf=None, verbose=None):
        FakeResult.asked_at = conf
        return [FakeResult([FakeBox(0, 0.30), FakeBox(1, 0.30), FakeBox(1, 0.20)])]


got = AL.detect_one(FakeModel(), None, 416, 0.40, {"picture frame": 0.25})
words = sorted(d[0] for d in got)
check("the model is queried at the lowest threshold in play",
      abs((FakeResult.asked_at or 0) - 0.25) < 1e-9, str(FakeResult.asked_at))
check("the overridden word is kept at 0.30", words == ["picture frame"], str(words))
check("the word below even its own override is dropped",
      sum(1 for d in got if d[0] == "picture frame") == 1, str(got))
check("a word with no override still obeys --conf (0.30 < 0.40, so dropped)",
      "window" not in words, str(words))
plain = AL.detect_one(FakeModel(), None, 416, 0.25, None)
check("with no overrides, one threshold applies to everything", len(plain) == 2, str(len(plain)))
check("parse_conf_words reads WORD=VALUE", AL.parse_conf_words(["picture frame=0.25"])
      == {"picture frame": 0.25})

print("\n8. --keep-classes / --box-classes build the dataset they claim to")
# A fake dataset on disk, small enough to reason about by hand: three words
# with corners, one (bed) that only ever has a box.
import json
import shutil
import tempfile

import train_tiny as TT  # noqa: E402  (imports ultralytics only inside functions)

tmp = tempfile.mkdtemp()
try:
    ALL = ["window", "picture frame", "wardrobe", "bed"]
    json.dump({"classes": ALL, "labelled_by": "test", "clips": {},
               "settings": {"conf": 0.4, "every": 5, "imgsz": 416,
                            "dedup": 2.0, "val_frac": 0.15, "max_per_clip": 800}},
              open(os.path.join(tmp, "manifest.json"), "w"))
    quad = "0.500000 0.500000 0.200000 0.300000 " + \
           "0.400000 0.350000 2 0.600000 0.350000 2 0.600000 0.650000 2 0.400000 0.650000 1"
    for task, rows in (("pose", {"a": ["0 " + quad], "b": ["2 " + quad]}),
                       ("detect", {"a": ["0 0.5 0.5 0.2 0.3", "3 0.5 0.8 0.9 0.3"],
                                   "b": ["2 0.5 0.5 0.2 0.3"],
                                   "c": ["3 0.5 0.8 0.9 0.3"]})):
        for split in ("train", "val"):
            os.makedirs(os.path.join(tmp, task, "images", split))
            os.makedirs(os.path.join(tmp, task, "labels", split))
            for stem, lines in rows.items():
                open(os.path.join(tmp, task, "labels", split, stem + ".txt"), "w").write(
                    "\n".join(lines) + "\n")
                open(os.path.join(tmp, task, "images", split, stem + ".jpg"), "wb").write(b"x")

    # mirror what main() does: settle the final name first, build into it
    final, done = TT.reuse_or_clear(tmp, "pose", ["window", "wardrobe"], ["bed"])
    check("a dataset that was never built is not reported as reusable", not done)
    TT.filter_classes(tmp, "pose", ["window", "wardrobe"], final)
    final = TT.add_box_classes(tmp, final, ["bed"], "pose")
    check("it is built under its final name, with no rename",
          os.path.isdir(final) and not os.path.isdir(os.path.join(tmp, "pose_2cls")),
          os.listdir(tmp))

    names = TT.read_yaml_names(final)
    check("the kept words keep their original ids", names[:2] == ["window", "wardrobe"], str(names))
    check("the box word is APPENDED, so old ids still mean the same thing",
          names == ["window", "wardrobe", "bed"], str(names))
    check("the folder is named for the final class count",
          os.path.basename(final) == "pose_3cls", os.path.basename(final))

    lines = {}
    for split in ("train", "val"):
        for f in sorted(os.listdir(os.path.join(final, "labels", split))):
            lines[f"{split}/{f}"] = [ln.split() for ln in
                                     open(os.path.join(final, "labels", split, f)).read().split("\n") if ln.strip()]
    bed = [p for v in lines.values() for p in v if p[0] == "2"]
    check("every line in a pose set is 17 fields, bed included",
          all(len(p) == 17 for v in lines.values() for p in v),
          str({k: [len(p) for p in v] for k, v in lines.items()}))
    # the fixture puts a bed in frames "a" and "c" of each split: 2 per split, 4 in all
    per_split = {s: sum(1 for k, v in lines.items() if k.startswith(s) for p in v if p[0] == "2")
                 for s in ("train", "val")}
    check("bed arrived, in both splits, once per frame that had one",
          len(bed) == 4 and per_split == {"train": 2, "val": 2},
          f"{len(bed)} bed lines, {per_split}")
    check("bed keeps its box", bed and bed[0][1:5] == ["0.5", "0.8", "0.9", "0.3"],
          str(bed[0][1:5]) if bed else "none")
    check("all four bed corners are marked not-visible",
          all(p[7::3] == ["0", "0", "0", "0"] for p in bed),
          str(bed[0][7::3]) if bed else "none")
    check("a corner word keeps its real visibility flags",
          any(p[7::3] == ["2", "2", "2", "1"] for v in lines.values() for p in v if p[0] != "2"))
    check("a frame that has ONLY a bed is pulled in, with its image",
          "train/c.txt" in lines and os.path.isfile(os.path.join(final, "images", "train", "c.jpg")))
    check("a frame with a bed AND a window gets one file with both",
          len(lines.get("train/a.txt", [])) == 2,
          str(lines.get("train/a.txt")))
    check("the word that was filtered out stayed out",
          not any(p[0] not in ("0", "1", "2") for v in lines.values() for p in v))

    # and the reader has to agree with the writer, or --check lies
    ok = TT.check_dataset(tmp, os.path.basename(final), "pose")
    check("check_dataset finds no structural problem in it", ok)

    print("\n9. running it twice does not add a second copy of every bed")
    # The hazard this guards: building is slow on a mounted drive, so a
    # finished subset is reused - and reusing a HALF-built one, or appending
    # to an already-finished one, would double the boxes while every file
    # still looked well-formed.
    import subprocess
    shutil.rmtree(final)
    cmd = [sys.executable, "-I", os.path.join(HERE, "train_tiny.py"),
           "--dataset", tmp, "--design", "femto_pose", "--check",
           "--keep-classes", "window,wardrobe", "--box-classes", "bed"]
    r1 = subprocess.run(cmd, capture_output=True, text=True)
    r2 = subprocess.run(cmd, capture_output=True, text=True)

    def bed_lines(root):
        n = 0
        for split in ("train", "val"):
            d = os.path.join(root, "labels", split)
            for f in os.listdir(d):
                n += sum(1 for ln in open(os.path.join(d, f)) if ln.split()[:1] == ["2"])
        return n

    built = os.path.join(tmp, "pose_3cls")
    check("first run builds it", r1.returncode == 0 and os.path.isdir(built), r1.stderr[-200:])
    check("second run reuses instead of rebuilding", "reusing" in r2.stdout, r2.stdout[-200:])
    check("the bed count is the same after both runs", bed_lines(built) == 4,
          f"{bed_lines(built)} bed lines after two runs")

    # a different word list must NOT be served the old directory
    other = [sys.executable, "-I", os.path.join(HERE, "train_tiny.py"),
             "--dataset", tmp, "--design", "femto_pose", "--check",
             "--keep-classes", "window", "--box-classes", "bed"]
    r3 = subprocess.run(other, capture_output=True, text=True)
    check("asking for different words rebuilds rather than reuses",
          "reusing" not in r3.stdout, r3.stdout[-200:])
finally:
    shutil.rmtree(tmp, ignore_errors=True)

print("\n9b. the pretraining transfer is judged on names AND shapes")
# The whole point of --init is that a backbone trained on Open Images reaches
# the model. The failure that must never pass silently is a checkpoint of a
# DIFFERENT width: every name matches, no shape does, nothing transfers, and
# training quietly starts from random weights.
backbone = {f"model.{i}.conv.weight": (16, 16, 3, 3) for i in range(23)}
same = dict(backbone, **{"model.23.detect.weight": (5, 16)})
pose = dict(backbone, **{"model.23.pose.weight": (12, 16)})
r = TT.transfer_report(same, pose)
check("a same-width checkpoint transfers the backbone",
      len(r["matched"]) == 23 and r["fraction"] > 0.9, f"{r['fraction']:.2f}")
check("the head is not transferred onto a different head",
      r["not_in_model"] == ["model.23.detect.weight"], str(r["not_in_model"]))

wider = {k: (64, 64, 3, 3) for k in backbone}          # yolo11n-sized, not femto
r2 = TT.transfer_report(wider, pose)
check("a wider checkpoint transfers NOTHING", len(r2["matched"]) == 0, str(r2["fraction"]))
check("and it is reported as a shape mismatch, not as absent",
      len(r2["shape_mismatch"]) == 23 and r2["not_in_model"] == [],
      f"{len(r2['shape_mismatch'])} / {len(r2['not_in_model'])}")
check("the fraction is measured against the MODEL, not the checkpoint",
      TT.transfer_report({list(backbone)[0]: (16, 16, 3, 3)}, pose)["model_tensors"] == 24,
      str(TT.transfer_report({list(backbone)[0]: (16, 16, 3, 3)}, pose)["model_tensors"]))

print("\n10. a manifest that disagrees with the files on disk is reported")
tmp2 = tempfile.mkdtemp()
try:
    ALL = ["window", "bed"]
    for split in ("train", "val"):
        os.makedirs(os.path.join(tmp2, "detect", "images", split))
        os.makedirs(os.path.join(tmp2, "detect", "labels", split))
        open(os.path.join(tmp2, "detect", "labels", split, "a.txt"), "w").write(
            "0 0.5 0.5 0.2 0.3\n")
        open(os.path.join(tmp2, "detect", "images", split, "a.jpg"), "wb").write(b"x")

    def write_manifest(window_train):
        json.dump({"classes": ALL, "labelled_by": "test", "clips": {},
                   "settings": {"conf": 0.4, "every": 5, "imgsz": 416,
                                "dedup": 2.0, "val_frac": 0.15, "max_per_clip": 800},
                   "instances": {"detect": {"train": {"window": window_train, "bed": 0},
                                            "val": {"window": 1, "bed": 0}}}},
                  open(os.path.join(tmp2, "manifest.json"), "w"))

    write_manifest(1)       # the truth: one window line in train
    check("an honest manifest raises nothing", TT.check_dataset(tmp2, "detect", "detect"))
    write_manifest(196)     # the real bug: counts from one run, files from two
    check("a manifest that under-reports is caught",
          not TT.check_dataset(tmp2, "detect", "detect"))
finally:
    shutil.rmtree(tmp2, ignore_errors=True)

print()
print(f"{ok_count} of {ok_count + fail_count} checks passed")
sys.exit(1 if fail_count else 0)
