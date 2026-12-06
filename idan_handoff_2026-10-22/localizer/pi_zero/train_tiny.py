#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
train_tiny.py - (on the PC) train one of the tiny designs on the
auto-labelled set, and export it in the form the Pi can read.

    python pi_zero/train_tiny.py --check                       # dataset only, no training
    python pi_zero/train_tiny.py --design pico_pose --epochs 120
    python pi_zero/train_tiny.py --design femto_det --size 160x96

The designs come from make_models.py, so there is one definition of what
"femto" means, not two. --check runs without ultralytics and is worth running
first: it reads the dataset auto_label.py wrote and reports what is actually
in it, which is the part most likely to be wrong.

What the numbers at the end mean, and do not mean
-------------------------------------------------
The labels were written by YOLOE, not by a person. So mAP here measures how
well the tiny model copies YOLOE on clips YOLOE was not run on during
training - it is agreement with the teacher, not accuracy against the room.
A tiny model that scores 0.95 has learnt to imitate; whether that is good
enough to FLY is decided by two other things, in this order:

  1. speed on the Pi            - pi_zero/tiny_bench.py, must be <= ~0.5 s
  2. the pose its corners give  - run the corners through the existing PnP
                                  and compare with the laser positions
                                  (check1-3: 6.2 cm is the number to beat)

Neither of those is measured here. Do not report a training score as the
project's accuracy.

Needs: pip install ultralytics
"""
from __future__ import annotations

import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)


# ─────────────────────────── dataset check ─────────────────────────────────

def read_manifest(ds):
    p = os.path.join(ds, "manifest.json")
    return json.load(open(p, encoding="utf-8")) if os.path.isfile(p) else None


def check_dataset(ds, task):
    """Read the dataset and say what is in it. No model, no ultralytics."""
    root = os.path.join(ds, task)
    if not os.path.isdir(root):
        sys.exit(f"{root} does not exist - run auto_label.py first")
    problems, totals = [], {}
    kpt = 4 if task == "pose" else 0
    for split in ("train", "val"):
        imd = os.path.join(root, "images", split)
        lbd = os.path.join(root, "labels", split)
        imgs = sorted(f for f in os.listdir(imd)) if os.path.isdir(imd) else []
        lbls = sorted(f for f in os.listdir(lbd)) if os.path.isdir(lbd) else []
        stem_i = {os.path.splitext(f)[0] for f in imgs}
        stem_l = {os.path.splitext(f)[0] for f in lbls}
        if stem_i - stem_l:
            problems.append(f"{split}: {len(stem_i - stem_l)} images with no label file")
        if stem_l - stem_i:
            problems.append(f"{split}: {len(stem_l - stem_i)} labels with no image")
        inst = bad = 0
        per_class = {}
        for f in lbls:
            for ln in open(os.path.join(lbd, f), encoding="utf-8"):
                p = ln.split()
                if not p:
                    continue
                inst += 1
                want = 5 + kpt * 3
                if len(p) != want:
                    bad += 1
                    continue
                nums = [float(v) for v in p[1:5]] + \
                       [float(v) for i, v in enumerate(p[5:]) if i % 3 != 2]
                if any(v < -1e-6 or v > 1 + 1e-6 for v in nums):
                    bad += 1
                per_class[int(p[0])] = per_class.get(int(p[0]), 0) + 1
        totals[split] = {"images": len(imgs), "instances": inst, "malformed": bad,
                         "per_class": per_class}
        if bad:
            problems.append(f"{split}: {bad} malformed label lines")
        if not imgs:
            problems.append(f"{split}: no images at all")

    man = read_manifest(ds)
    names = man["classes"] if man else [str(i) for i in range(8)]
    print(f"\ndataset: {root}   task={task}")
    for split in ("train", "val"):
        t = totals[split]
        print(f"  {split:5s}  {t['images']:5d} images  {t['instances']:6d} instances"
              f"  {t['malformed']} malformed")
    print("\n  instances per word:")
    for i, n in enumerate(names):
        tr = totals["train"]["per_class"].get(i, 0)
        va = totals["val"]["per_class"].get(i, 0)
        flag = ""
        if tr + va == 0:
            flag = "   <- absent; drop it or record it"
        elif tr < 40:
            flag = "   <- too few to learn"
        elif va == 0:
            flag = "   <- never appears in val; its score will be meaningless"
        print(f"    {i} {n:16s} train {tr:5d}   val {va:5d}{flag}")

    if man:
        print(f"\n  labelled by {man['labelled_by']} at conf {man['settings']['conf']}, "
              f"every {man['settings']['every']}th frame")
        print(f"  split by recording: {sum(1 for c in man['clips'].values() if c['split']=='train')}"
              f" train / {sum(1 for c in man['clips'].values() if c['split']=='val')} val clips")
    if problems:
        print("\n  PROBLEMS:")
        for p in problems:
            print(f"    - {p}")
    else:
        print("\n  no structural problems found")
    return not problems


# ───────────────────────────── training ────────────────────────────────────

def build_cfg(design, work):
    """The same design table make_models.py uses - imported, not copied."""
    import yaml
    import ultralytics
    sys.path.insert(0, HERE)
    from make_models import TINY
    if design not in TINY:
        sys.exit(f"unknown design {design!r}. Have: {', '.join(TINY)}")
    base, scale, kpt = TINY[design]
    cfgdir = os.path.join(os.path.dirname(ultralytics.__file__), "cfg", "models", "11")
    d = yaml.safe_load(open(os.path.join(cfgdir, base), encoding="utf-8"))
    d["nc"] = 8
    d["scales"] = {"x": scale}
    if kpt:
        d["kpt_shape"] = kpt
    os.makedirs(work, exist_ok=True)
    out = os.path.join(work, f"{design}-x.yaml")
    yaml.safe_dump(d, open(out, "w", encoding="utf-8"))
    return out, (kpt is not None)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", default=os.path.join(HERE, "dataset"))
    ap.add_argument("--design", default="pico_pose",
                    help="femto_det | pico_det | pico_pose | nano_det")
    ap.add_argument("--size", default="160x96", help="WxH, as in make_models.py")
    ap.add_argument("--epochs", type=int, default=120)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--check", action="store_true", help="inspect the dataset and stop")
    ap.add_argument("--out", default=os.path.join(HERE, "models"))
    a = ap.parse_args()

    task = "pose" if a.design.endswith("_pose") else "detect"
    if a.check:
        sys.exit(0 if check_dataset(a.dataset, task) else 1)
    check_dataset(a.dataset, task)

    w, h = (int(v) for v in a.size.lower().split("x"))
    work = os.path.join(HERE, "_work")
    cfg, is_pose = build_cfg(a.design, work)

    from ultralytics import YOLO
    model = YOLO(cfg, task=task)
    data = os.path.join(a.dataset, task, "data.yaml")
    print(f"\ntraining {a.design} ({task}) at {w}x{h} for {a.epochs} epochs on {data}")
    model.train(
        data=data, epochs=a.epochs, imgsz=max(w, h), rect=True, batch=a.batch,
        project=os.path.join(HERE, "runs"), name=f"{a.design}_{w}x{h}", exist_ok=True,
        # our pictures come from one room and one camera: flipping left-right
        # is the one augmentation that genuinely adds a view we might see,
        # and rotation is not - a drone keeps the horizon roughly level.
        fliplr=0.5, flipud=0.0, degrees=0.0, mosaic=0.5, scale=0.3, translate=0.1,
        hsv_v=0.4,          # the room is sometimes dim, sometimes lit
        patience=30, verbose=True,
    )

    os.makedirs(a.out, exist_ok=True)
    best = os.path.join(HERE, "runs", f"{a.design}_{w}x{h}", "weights", "best.pt")
    print(f"\nexporting {best} to ONNX opset 12 (what OpenCV dnn on the Pi reads)")
    onnx = YOLO(best).export(format="onnx", imgsz=[h, w], opset=12, simplify=True, dynamic=False)
    dest = os.path.join(a.out, f"{a.design}_trained_{w}x{h}.onnx")
    os.replace(onnx, dest)
    print(f"  -> {dest}")
    print("\nnext, in this order:")
    print(f"  1. speed on the Pi:   scp {dest} pi:~/pi_zero/models/ ; "
          f"python3 tiny_bench.py")
    print( "  2. pose from it:      feed its corners to the existing PnP and compare")
    print( "     with the laser positions. 6.2 cm on check3 is the number to beat.")
    print( "  The score printed above is agreement with YOLOE, not room accuracy.")


if __name__ == "__main__":
    main()
