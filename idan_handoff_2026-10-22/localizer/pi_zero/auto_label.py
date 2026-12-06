#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
auto_label.py - (on the PC) label our own flight recordings with the big
YOLOE, so a tiny model can be trained on them without labelling by hand.

    python pi_zero/auto_label.py --sources "results/live/*.mp4" --out pi_zero/dataset
    python pi_zero/auto_label.py --sources "results/live/*.mp4" "../*.MP4" \
                                 --out pi_zero/dataset --every 10 --conf 0.40

The plan (pi_zero/README.md): YOLOE at 5.5 GFLOPs needs 59 s a frame on the
Zero W, which is ~100x too slow to fly. A tiny model with only our 8 words
might fit the budget - but it has to be trained, and hand-labelling thousands
of frames is not going to happen. So the big model labels them: it runs once,
here, on a PC, and its boxes and mask corners become the training set.

Output is the Ultralytics layout, written twice from one pass:

    <out>/pose/{images,labels}/{train,val}/     box + 4 corners per object
    <out>/detect/{images,labels}/{train,val}/   box only
    <out>/pose/data.yaml, <out>/detect/data.yaml
    <out>/manifest.json                         counts, settings, provenance

`pose` is for pico_pose (kpt_shape [4,3] in make_models.py), whose corners
feed the same PnP the project already uses. `detect` is for femto/pico/nano.

Four things this does that a naive labeller would not, each of which would
otherwise produce a model that scores well and is useless:

1. The train/val split is BY RECORDING, never by frame. Frames 40 ms apart
   are the same picture; split them randomly and the validation score is
   measuring memorisation.
2. Corners are put in a fixed order (top-left, top-right, bottom-right,
   bottom-left). Unordered corners cannot be learnt - the same physical
   corner would be target 1 in one frame and target 3 in the next.
3. A corner lying on the edge of the frame is where the object was CUT, not
   a corner of the object. Those are marked not-visible rather than taught
   as real corners (the same reasoning as the note in yolo_room.draw).
4. Near-duplicate frames are dropped, so 4000 frames of a hovering drone do
   not become 4000 near-identical training examples.

Needs: pip install ultralytics   (PC only - never on the Pi)
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import sys
import time

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "code"))

import yolo_room as YR  # noqa: E402  (WORDS, FLAT, corners_of - one definition, not two)

CLASSES = list(YR.WORDS)                      # the 8 words, in a fixed order
CLASS_ID = {w: i for i, w in enumerate(CLASSES)}


def set_classes(keep):
    """Narrow the label set, and renumber from 0.

    Fewer classes is not only a cleaner dataset: it is fewer output channels,
    a smaller head and a faster net on the Pi, which is the whole point. A
    word with no examples cannot be learnt and only makes the metrics worse.
    """
    global CLASSES, CLASS_ID
    unknown = [w for w in keep if w not in YR.WORDS]
    if unknown:
        sys.exit(f"not room words: {', '.join(unknown)}\n  have: {', '.join(YR.WORDS)}")
    CLASSES = [w for w in YR.WORDS if w in keep]     # keep the canonical order
    CLASS_ID = {w: i for i, w in enumerate(CLASSES)}


# ───────────────────────────── labels ──────────────────────────────────────

def order_corners(q):
    """Fixed order: top-left, top-right, bottom-right, bottom-left.

    cv2.approxPolyDP returns the hull's corners in whatever order it walked
    them, which differs between frames of the same window. A keypoint model
    learns "corner 1", so corner 1 has to BE the same corner every time.
    Sorting by angle about the centroid is stable under rotation up to about
    45 degrees, which is far more tilt than a flying drone shows.
    """
    q = np.asarray(q, np.float32).reshape(4, 2)
    c = q.mean(axis=0)
    ang = np.arctan2(q[:, 1] - c[1], q[:, 0] - c[0])      # y grows downwards
    # start from the top-left-most corner and go clockwise on screen
    order = np.argsort(ang)
    q = q[order]
    start = int(np.argmin(q[:, 0] + q[:, 1]))             # smallest x+y = top-left
    return np.roll(q, -start, axis=0)


def corner_visibility(q, W, H, edge=4):
    """2 = a real corner we can see, 1 = the object was cut by the frame here.

    Never 0: the point still has a position worth regressing, it just is not
    a corner of the object, and the loss should not be told it is exact.
    """
    v = []
    for x, y in q:
        cut = x < edge or y < edge or x > W - 1 - edge or y > H - 1 - edge
        v.append(1 if cut else 2)
    return v


def label_lines(dets, W, H, want_corners):
    """One Ultralytics label line per detection, normalised to 0..1."""
    out = []
    for word, conf, x1, y1, x2, y2, q in dets:
        if word not in CLASS_ID:
            continue
        x1, y1 = max(0.0, x1), max(0.0, y1)
        x2, y2 = min(float(W), x2), min(float(H), y2)
        bw, bh = x2 - x1, y2 - y1
        if bw < 4 or bh < 4:
            continue
        cx, cy = (x1 + x2) / 2.0 / W, (y1 + y2) / 2.0 / H
        nw, nh = bw / W, bh / H
        parts = [str(CLASS_ID[word]), f"{cx:.6f}", f"{cy:.6f}", f"{nw:.6f}", f"{nh:.6f}"]
        if want_corners:
            if q is None:
                continue          # a pose set only wants objects whose corners we have
            qq = order_corners(q)
            vis = corner_visibility(qq, W, H)
            for (px, py), v in zip(qq, vis):
                parts += [f"{min(max(px / W, 0.0), 1.0):.6f}",
                          f"{min(max(py / H, 0.0), 1.0):.6f}", str(v)]
        out.append(" ".join(parts))
    return out


# ───────────────────────── frame selection ─────────────────────────────────

def frame_signature(frame):
    """A cheap fingerprint, for dropping frames that show the same thing."""
    g = cv2.cvtColor(cv2.resize(frame, (32, 18)), cv2.COLOR_BGR2GRAY)
    return g.astype(np.int16)


def too_similar(sig, prev, thresh):
    return prev is not None and float(np.abs(sig - prev).mean()) < thresh


# ──────────────────────────── the pass ─────────────────────────────────────

def detect_one(model, frame, imgsz, conf, per_word=None):
    """Same shape as yolo_room.Detector: (word, conf, x1,y1,x2,y2, corners).

    `per_word` lowers (or raises) the threshold for named words only. One
    global threshold has to be set for the worst word, and that is what cost
    us the posters: at conf 0.40 YOLOE wrote only 39 "picture frame"
    instances across the whole set, while the posters are the landmark the
    line pipeline locks onto most reliably. A word that is nearly always
    right at 0.25 should not be held to the threshold a word that lies at
    0.39 needs.
    """
    floor = min([conf] + list((per_word or {}).values()))
    r = model.predict(frame, imgsz=imgsz, conf=floor, verbose=False)[0]
    names = r.names
    polys = r.masks.xy if getattr(r, "masks", None) is not None else None
    dets = []
    for i, b in enumerate(r.boxes):
        w = str(names[int(b.cls[0])])
        c = float(b.conf[0])
        if c < (per_word or {}).get(w, conf):
            continue
        x1, y1, x2, y2 = (float(v) for v in b.xyxy[0])
        q = YR.corners_of(polys[i]) if polys is not None and w in YR.FLAT else None
        dets.append((w, c, x1, y1, x2, y2, q))
    return dets


def parse_conf_words(items):
    """--conf-word "picture frame=0.25" --conf-word "door=0.55" -> dict"""
    out = {}
    for s in items or []:
        if "=" not in s:
            sys.exit(f"--conf-word wants WORD=VALUE, got {s!r}")
        w, v = s.rsplit("=", 1)
        w = w.strip()
        if w not in YR.WORDS:
            sys.exit(f"not a room word: {w!r}\n  have: {', '.join(YR.WORDS)}")
        out[w] = float(v)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sources", nargs="+", required=True,
                    help="globs of RAW recordings, e.g. \"results/live/*.mp4\". "
                         "Name the files - do not sweep a folder: see the warning below")
    ap.add_argument("--out", default=os.path.join(HERE, "dataset"))
    ap.add_argument("--model", default=os.path.join(ROOT, "code", "yoloe_room.pt"))
    ap.add_argument("--imgsz", type=int, default=416, help="the LABELLER's size; be generous, it runs once")
    ap.add_argument("--conf", type=float, default=0.40,
                    help="a wrong label is worse than a missing one, so keep this high")
    ap.add_argument("--conf-word", action="append", default=[], metavar="WORD=VALUE",
                    help="override --conf for one word, e.g. --conf-word \"picture frame=0.25\". "
                         "Repeatable")
    ap.add_argument("--every", type=int, default=10, help="look at every Nth frame")
    ap.add_argument("--dedup", type=float, default=2.0,
                    help="drop a frame this close to the last kept one (0 = keep all)")
    ap.add_argument("--val-frac", type=float, default=0.25,
                    help="fraction of RECORDINGS (not frames) held out")
    ap.add_argument("--max-per-clip", type=int, default=400)
    ap.add_argument("--limit", type=int, default=0, help="stop after N kept frames (a dry run)")
    ap.add_argument("--keep-classes", default=None,
                    help="comma-separated words to keep, e.g. "
                         "\"window,door,television,wardrobe\". Default: all 8")
    ap.add_argument("--allow-suspect", action="store_true",
                    help="label anyway, even files that look like annotated renders")
    ap.add_argument("--count-only", action="store_true",
                    help="no model, no files: just say how many frames each recording "
                         "would contribute. Useful before installing anything, and the "
                         "only part of this that runs without ultralytics")
    a = ap.parse_args()

    if a.keep_classes:
        set_classes([w.strip() for w in a.keep_classes.split(",") if w.strip()])
        print(f"labelling {len(CLASSES)} of {len(YR.WORDS)} words: {', '.join(CLASSES)}")

    conf_word = parse_conf_words(a.conf_word)
    if conf_word:
        print("  per-word confidence: "
              + ", ".join(f"{w} {v}" for w, v in sorted(conf_word.items()))
              + f"   (everything else {a.conf})")

    files = []
    for g in a.sources:
        files += sorted(glob.glob(g if os.path.isabs(g) else os.path.join(ROOT, g)))
    files = [f for f in files if os.path.isfile(f)]
    if not files:
        sys.exit(f"no recordings matched {a.sources}")

    # ONLY raw camera footage belongs here. An annotated render - anything
    # this project wrote with the model drawn over it - would teach the net
    # to find OUR GREEN LINES. It would then score brilliantly, because the
    # validation clips carry the same overlay, and be worthless in the air.
    # Same for an outside view OF the drone, and for calibration footage.
    SUSPECT = ("_run", "tracked", "_side_by_side", "demo_", "vid_", "chess",
               "img_", "fly_ewa", "sift_", "replay", "_annotated", "out.mp4")
    flagged = [f for f in files
               if any(k in os.path.basename(f).lower() for k in SUSPECT)]
    if flagged:
        print("\n  WARNING - these look like renders, composites or calibration clips,")
        print("  not raw camera footage. Training on an overlay teaches the net to")
        print("  find the overlay:")
        for f in flagged:
            print(f"    {os.path.basename(f)}")
        if not a.count_only:
            print("\n  Remove them from --sources, or re-run with --allow-suspect.")
            if not a.allow_suspect:
                sys.exit(1)

    # Split by RECORDING. Hashing the name makes the split reproducible and
    # independent of the order the files happen to come back in.
    def is_val(path):
        h = hashlib.sha1(os.path.basename(path).encode()).hexdigest()
        return (int(h[:8], 16) % 1000) / 1000.0 < a.val_frac

    val_files = [f for f in files if is_val(f)]
    if not val_files and len(files) > 1:          # never end up with an empty val set
        val_files = [files[-1]]
    print(f"{len(files)} recordings: {len(files) - len(val_files)} train, {len(val_files)} val")
    for f in files:
        print(f"   {'val  ' if f in val_files else 'train'}  {os.path.relpath(f, ROOT)}")

    if a.count_only:
        total = 0
        print(f"\n{'recording':44s} {'split':6s} {'read':>7s} {'sampled':>8s} {'kept':>6s}")
        for path in files:
            cap = cv2.VideoCapture(path)
            if not cap.isOpened():
                print(f"  cannot open {path}")
                continue
            n = sampled = kept = 0
            prev = None
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                n += 1
                if (n - 1) % a.every:
                    continue
                sampled += 1
                if kept >= a.max_per_clip:
                    continue
                sig = frame_signature(frame)
                if a.dedup > 0 and too_similar(sig, prev, a.dedup):
                    continue
                prev = sig
                kept += 1
            cap.release()
            total += kept
            print(f"  {os.path.basename(path):42s} {'val' if path in val_files else 'train':6s}"
                  f" {n:7d} {sampled:8d} {kept:6d}")
        print(f"\n  {total} frames would be offered to the labeller "
              f"(every {a.every}th, dedup {a.dedup}, cap {a.max_per_clip}/clip)")
        print( "  How many SURVIVE depends on the model: a frame where nothing is")
        print( "  recognised is dropped, so the dataset will be smaller than this.")
        return

    model = YR.load_model(a.model, YR.WORDS, a.imgsz, custom_words=False)

    dirs = {}
    for task in ("pose", "detect"):
        for kind in ("images", "labels"):
            for split in ("train", "val"):
                d = os.path.join(a.out, task, kind, split)
                os.makedirs(d, exist_ok=True)
                dirs[(task, kind, split)] = d

    counts = {t: {s: {c: 0 for c in CLASSES} for s in ("train", "val")} for t in ("pose", "detect")}
    frames_kept = {"train": 0, "val": 0}
    per_clip = {}
    t0 = time.time()

    for path in files:
        split = "val" if path in val_files else "train"
        cap = cv2.VideoCapture(path)
        if not cap.isOpened():
            print(f"  cannot open {path} - skipped")
            continue
        stem = os.path.splitext(os.path.basename(path))[0]
        n = kept = 0
        prev = None
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            n += 1
            if (n - 1) % a.every:
                continue
            if kept >= a.max_per_clip:
                break
            sig = frame_signature(frame)
            if a.dedup > 0 and too_similar(sig, prev, a.dedup):
                continue
            dets = detect_one(model, frame, a.imgsz, a.conf, conf_word)
            pose_lines = label_lines(dets, frame.shape[1], frame.shape[0], True)
            det_lines = label_lines(dets, frame.shape[1], frame.shape[0], False)
            if not det_lines:
                continue                      # nothing recognised: not a useful example
            prev = sig
            kept += 1
            frames_kept[split] += 1
            name = f"{stem}_{n:06d}"
            for task, lines in (("pose", pose_lines), ("detect", det_lines)):
                if not lines:
                    continue
                cv2.imwrite(os.path.join(dirs[(task, "images", split)], name + ".jpg"), frame,
                            [cv2.IMWRITE_JPEG_QUALITY, 90])
                with open(os.path.join(dirs[(task, "labels", split)], name + ".txt"),
                          "w", encoding="utf-8") as fh:
                    fh.write("\n".join(lines) + "\n")
                for ln in lines:
                    counts[task][split][CLASSES[int(ln.split()[0])]] += 1
            if a.limit and sum(frames_kept.values()) >= a.limit:
                break
        cap.release()
        per_clip[os.path.basename(path)] = {"split": split, "frames_read": n, "frames_kept": kept}
        print(f"  {os.path.basename(path):42s} {split:5s}  {kept:4d} frames kept of {n}")
        if a.limit and sum(frames_kept.values()) >= a.limit:
            print("  --limit reached, stopping")
            break

    for task in ("pose", "detect"):
        y = {"path": os.path.abspath(os.path.join(a.out, task)),
             "train": "images/train", "val": "images/val",
             "nc": len(CLASSES), "names": {i: c for i, c in enumerate(CLASSES)}}
        if task == "pose":
            y["kpt_shape"] = [4, 3]
            y["flip_idx"] = [1, 0, 3, 2]       # a mirrored quad swaps left and right
        with open(os.path.join(a.out, task, "data.yaml"), "w", encoding="utf-8") as fh:
            fh.write("# written by auto_label.py - do not edit by hand\n")
            for k, v in y.items():
                fh.write(f"{k}: {json.dumps(v) if isinstance(v, (dict, list)) else v}\n")

    manifest = {
        "written": time.strftime("%Y-%m-%d %H:%M:%S"),
        "labelled_by": os.path.basename(a.model),
        "settings": {k: getattr(a, k) for k in
                     ("imgsz", "conf", "every", "dedup", "val_frac", "max_per_clip")},
        "conf_word": conf_word,
        "classes": CLASSES,
        "frames": frames_kept,
        "instances": counts,
        "clips": per_clip,
        "note": "labels are machine-generated by YOLOE; they are not ground truth. "
                "The split is by recording, so val frames come from clips the model "
                "never trained on.",
    }
    with open(os.path.join(a.out, "manifest.json"), "w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=2, ensure_ascii=False)

    print(f"\n{sum(frames_kept.values())} frames in {time.time() - t0:.0f} s "
          f"-> {a.out}")
    print(f"  train {frames_kept['train']}   val {frames_kept['val']}")
    print("\n  instances per word (pose / detect):")
    for c in CLASSES:
        p = counts["pose"]["train"][c] + counts["pose"]["val"][c]
        d = counts["detect"]["train"][c] + counts["detect"]["val"][c]
        flag = "" if d >= 50 else "   <- too few to learn"
        print(f"    {c:16s} {p:6d} / {d:6d}{flag}")
    thin = [c for c in CLASSES if counts["detect"]["train"][c] + counts["detect"]["val"][c] < 50]
    if thin:
        print(f"\n  {len(thin)} word(s) have almost no examples. Either record more of "
              f"them,\n  or drop them from CLASSES before training - a class with 5 "
              f"examples\n  teaches the model nothing and makes the metrics look worse "
              f"than they are.")


if __name__ == "__main__":
    main()
