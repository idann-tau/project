#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
pi_infer.py - run the TRAINED tiny model with numpy + OpenCV only.

This is the piece that lets the Pi use the model at all. train_tiny.py exports
an ONNX; ultralytics would normally decode it, but ultralytics does not install
on a Zero W. So the decode and the NMS are written out here by hand, against
nothing but cv2.dnn and numpy - exactly what setup_pi.sh installs.

    python3 pi_infer.py --model models/pico_pose_trained_160x96.onnx --image f.jpg
    python3 pi_infer.py --model models/pico_pose_trained_160x96.onnx --video clip.mp4
    python3 pi_infer.py --model models/pico_pose_trained_160x96.onnx \
        --check dataset/pose_4cls          # accuracy of THIS decoder vs the labels

--check is the one to run after any change in here. It does not re-measure the
model; it measures whether this file is reading the model's output correctly,
by comparing the corners it produces against the label files. A decoder bug
shows up there as a corner error of tens of pixels while every box still looks
plausible on screen - which is the failure that would otherwise reach PnP as a
quietly wrong pose.

THE OUTPUT TENSOR (verified, 4-class pose model at 160x96):

    (1, 20, 315)
     20 channels = 4 box (cx, cy, w, h, in INPUT pixels)
                 + 4 class scores (already sigmoid, one per word)
                 + 12 keypoints (x, y, conf) x 4 corners, in INPUT pixels
    315 anchors = 20*12 + 10*6 + 5*3   (strides 8, 16, 32 over 160x96)

Change the number of classes or of corners and only the slice boundaries move;
they are computed from the tensor, not hard-coded, so a 8-class model works too.
"""
from __future__ import annotations

import argparse
import glob
import os
import time

import cv2
import numpy as np

NKPT = 4  # corners per object


# ───────────────────────────────────────────────────────────────────────────
# letterbox
#
# train_tiny.py trains with rect=True, so ultralytics scales the long side to
# imgsz and pads the short side up to the stride - it does NOT stretch. Feeding
# a stretched frame at inference puts every corner out, upwards at the top of
# the frame and downwards at the bottom. Measured with --check over the
# validation frames: median corner error 37.7 px letterboxed against 42.8 px
# stretched, on a 1920-wide frame. So letterbox is better, but by much less
# than I expected before measuring - most of those 37.7 px are the model, not
# the mapping. Letterbox stays the default because it is what the model was
# trained on; the small gap is not licence to stretch.
# ───────────────────────────────────────────────────────────────────────────
def letterbox(frame, w, h):
    """Return (blob_input, scale, pad_x, pad_y) preserving aspect ratio."""
    fh, fw = frame.shape[:2]
    s = min(w / fw, h / fh)
    nw, nh = int(round(fw * s)), int(round(fh * s))
    out = np.full((h, w, 3), 114, np.uint8)
    px, py = (w - nw) // 2, (h - nh) // 2
    out[py:py + nh, px:px + nw] = cv2.resize(frame, (nw, nh), interpolation=cv2.INTER_LINEAR)
    return out, s, px, py


def stretched(frame, w, h):
    return cv2.resize(frame, (w, h), interpolation=cv2.INTER_LINEAR), None, 0, 0


def size_from_name(path):
    """models/pico_pose_trained_160x96.onnx -> (160, 96)"""
    stem = os.path.basename(path).rsplit(".", 1)[0]
    w, h = stem.rsplit("_", 1)[1].split("x")
    return int(w), int(h)


def load(path):
    net = cv2.dnn.readNetFromONNX(path)
    return net, size_from_name(path)


# ───────────────────────────────────────────────────────────────────────────
# decode
# ───────────────────────────────────────────────────────────────────────────
def nms(boxes, scores, thresh=0.45):
    """boxes as x1,y1,x2,y2. Plain numpy - cv2.dnn.NMSBoxes is fine too but
    this keeps the whole decode in one place and one dtype."""
    order = np.argsort(-scores)
    area = np.maximum(0, boxes[:, 2] - boxes[:, 0]) * np.maximum(0, boxes[:, 3] - boxes[:, 1])
    keep = []
    while order.size:
        i = order[0]
        keep.append(i)
        if order.size == 1:
            break
        rest = order[1:]
        xx1 = np.maximum(boxes[i, 0], boxes[rest, 0])
        yy1 = np.maximum(boxes[i, 1], boxes[rest, 1])
        xx2 = np.minimum(boxes[i, 2], boxes[rest, 2])
        yy2 = np.minimum(boxes[i, 3], boxes[rest, 3])
        inter = np.maximum(0, xx2 - xx1) * np.maximum(0, yy2 - yy1)
        iou = inter / np.maximum(1e-9, area[i] + area[rest] - inter)
        order = rest[iou < thresh]
    return keep


def infer(net, frame, wh, conf=0.25, iou=0.45, stretch=False):
    """-> list of dicts: cls, score, box (x1,y1,x2,y2), corners (4,2), kconf (4,)
    All coordinates are in the ORIGINAL frame's pixels."""
    w, h = wh
    inp, s, px, py = (stretched if stretch else letterbox)(frame, w, h)
    net.setInput(cv2.dnn.blobFromImage(inp, 1 / 255.0, (w, h), swapRB=True, crop=False))
    y = net.forward()[0]                      # (4 + nc + 3*NKPT, A)

    nc = y.shape[0] - 4 - 3 * NKPT
    box, cls, kpt = y[:4], y[4:4 + nc], y[4 + nc:]

    best = cls.max(axis=0)
    cid = cls.argmax(axis=0)
    sel = np.nonzero(best >= conf)[0]
    if sel.size == 0:
        return []

    cx, cy, bw, bh = box[:, sel]
    xy = np.stack([cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2], axis=1)
    scores, cids = best[sel], cid[sel]
    k = kpt[:, sel].T.reshape(-1, NKPT, 3)

    # NMS per class: a window and a door that overlap are two objects, and
    # suppressing one because of the other loses a correspondence PnP needs.
    out = []
    for c in np.unique(cids):
        m = np.nonzero(cids == c)[0]
        for j in m[nms(xy[m], scores[m], iou)]:
            out.append((int(c), float(scores[j]), xy[j], k[j]))

    # back to original pixels
    fh, fw = frame.shape[:2]
    if stretch:
        sx, sy = fw / w, fh / h

        def un(p):
            return np.stack([p[..., 0] * sx, p[..., 1] * sy], axis=-1)
    else:
        def un(p):
            return np.stack([(p[..., 0] - px) / s, (p[..., 1] - py) / s], axis=-1)

    dets = []
    for c, sc, b, kk in sorted(out, key=lambda r: -r[1]):
        corners = un(kk[:, :2])
        p1, p2 = un(b.reshape(2, 2))
        dets.append(dict(cls=c, score=sc,
                         box=np.concatenate([p1, p2]).astype(np.float32),
                         corners=corners.astype(np.float32),
                         kconf=kk[:, 2].astype(np.float32)))
    return dets


# ───────────────────────────────────────────────────────────────────────────
# --check : is this decoder reading the model right?
# ───────────────────────────────────────────────────────────────────────────
def names_of(data_yaml):
    for line in open(data_yaml, encoding="utf-8"):
        if line.startswith("names:"):
            body = line.split(":", 1)[1].strip().strip("{}")
            out = {}
            for part in body.split(","):
                k, v = part.split(":", 1)
                out[int(k.strip().strip('"\''))] = v.strip().strip('"\'')
            return [out[i] for i in sorted(out)]
    return []


def check(net, wh, dataset, conf, limit):
    names = names_of(os.path.join(dataset, "data.yaml"))
    imgs = sorted(glob.glob(os.path.join(dataset, "images", "val", "*.jpg")))[:limit]
    if not imgs:
        print(f"no validation images under {dataset}/images/val")
        return 1

    print(f"{len(imgs)} validation frames, classes {names}\n")
    report = {}
    for stretch in (False, True):
        cerr, found, total, right = [], 0, 0, 0
        t0 = time.time()
        for ip in imgs:
            frame = cv2.imread(ip)
            fh, fw = frame.shape[:2]
            lp = ip.replace(os.sep + "images" + os.sep, os.sep + "labels" + os.sep)[:-4] + ".txt"
            labels = []
            for line in open(lp, encoding="utf-8").read().split("\n"):
                f = line.split()
                if len(f) == 5 + 3 * NKPT:
                    q = np.array(f[5:], np.float32).reshape(NKPT, 3)
                    labels.append((int(f[0]),
                                   np.stack([q[:, 0] * fw, q[:, 1] * fh], 1),
                                   q[:, 2]))
            dets = infer(net, frame, wh, conf=conf, stretch=stretch)
            total += len(labels)
            for c, q, vis in labels:
                # nearest detection by box centre, whatever class it claims:
                # the decoder is what is on trial here, not the classifier
                if not dets:
                    continue
                d = min(dets, key=lambda d: np.linalg.norm(d["corners"].mean(0) - q.mean(0)))
                if np.linalg.norm(d["corners"].mean(0) - q.mean(0)) > 0.25 * max(fw, fh):
                    continue
                found += 1
                right += int(d["cls"] == c)
                keep = vis > 1.5           # corners that were really corners
                if keep.any():
                    cerr += list(np.linalg.norm(d["corners"][keep] - q[keep], axis=1))
        dt = (time.time() - t0) / max(1, len(imgs))
        report["stretch" if stretch else "letterbox"] = (
            np.median(cerr) if cerr else float("nan"),
            np.percentile(cerr, 90) if cerr else float("nan"),
            found, total, right, dt)

    fw = cv2.imread(imgs[0]).shape[1]
    # A 160-wide network cannot place a corner better than about one of its own
    # pixels, and one of its pixels is fw/160 of the original frame. Quoting the
    # error only in original pixels makes an at-the-limit model look broken, so
    # print both; the right-hand column is the one that says whether there is
    # anything left to win by training longer.
    unit = fw / wh[0]
    print(f"{'input mapping':14s}  corner error, median / p90         "
          f" matched   class ok   s/frame")
    for k, (med, p90, found, total, right, dt) in report.items():
        print(f"  {k:12s} {med:6.1f} / {p90:6.1f} px of {fw}  "
              f"= {med / unit:4.1f} / {p90 / unit:4.1f} px of {wh[0]}   "
              f"{found}/{total}    {right}/{max(1, found)}   {dt:5.3f}")
    print("""
How to read this. The corner error is this decoder against the labels YOLOE
wrote, in pixels of the full frame - so it mixes the model's own error with any
mistake in here, and only the DIFFERENCE between the two rows is about this
file. Letterbox should be the better row; if stretch ever wins by more than the
spread, train_tiny.py stopped passing rect=True and the default in infer() has
to follow it. In the right-hand units a median of ~3 px means the model is at
the resolution limit of a 160-wide input, so the way to better corners is a
bigger input, not more epochs - and a bigger input costs Pi time linearly.

"class ok" came out 348/365 = 95%, which looks at odds with the 0.17 precision
training reported on door - and is not. This loop walks the LABELS and asks
what the nearest detection called each one, so it measures recall and naming.
Precision is about the opposite direction: extra detections that match no
label at all, which this column cannot see. Both matter to PnP for different
reasons - a missed object costs a correspondence, an invented one poisons the
fit - so raise --conf for flying and read the training precision, not this
column, for the invented ones.""")
    return 0


# ───────────────────────────────────────────────────────────────────────────
def draw(frame, dets, names):
    for d in dets:
        x1, y1, x2, y2 = d["box"].astype(int)
        cv2.rectangle(frame, (x1, y1), (x2, y2), (60, 220, 60), 2)
        q = d["corners"].astype(int)
        for i in range(NKPT):
            cv2.line(frame, tuple(q[i]), tuple(q[(i + 1) % NKPT]), (40, 160, 255), 2)
            cv2.circle(frame, tuple(q[i]), 4, (255, 255, 255), -1)
            cv2.putText(frame, str(i), tuple(q[i] + 6), cv2.FONT_HERSHEY_SIMPLEX,
                        0.5, (255, 255, 255), 1)
        lab = names[d["cls"]] if d["cls"] < len(names) else str(d["cls"])
        cv2.putText(frame, f"{lab} {d['score']:.2f}", (x1, max(14, y1 - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (60, 220, 60), 2)
    return frame


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="no default on purpose - say which one")
    ap.add_argument("--image")
    ap.add_argument("--video")
    ap.add_argument("--check", metavar="DATASET_DIR")
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--iou", type=float, default=0.45)
    ap.add_argument("--stretch", action="store_true", help="resize without keeping aspect (worse; see --check)")
    ap.add_argument("--limit", type=int, default=200)
    ap.add_argument("--out", help="write the annotated image/video here")
    # ids 0-3 are the same in the 4-class pico and the 5-class femto, which is
    # why bed was appended rather than inserted: naming a 4-class model with
    # this list is harmless, and an ONNX swap needs no other change.
    ap.add_argument("--names", default="window,wardrobe,door,television,bed")
    a = ap.parse_args()

    net, wh = load(a.model)
    print(f"{os.path.basename(a.model)}  input {wh[0]}x{wh[1]}")

    if a.check:
        raise SystemExit(check(net, wh, a.check, a.conf, a.limit))

    names = a.names.split(",")
    if a.image:
        frame = cv2.imread(a.image)
        if frame is None:
            raise SystemExit(f"cannot read {a.image}")
        t = time.time()
        dets = infer(net, frame, wh, a.conf, a.iou, a.stretch)
        print(f"{len(dets)} objects in {time.time() - t:.3f} s")
        for d in dets:
            print(f"  {names[d['cls']]:12s} {d['score']:.2f}  corners "
                  + " ".join(f"({x:.0f},{y:.0f})" for x, y in d["corners"]))
        if a.out:
            cv2.imwrite(a.out, draw(frame, dets, names))
            print(f"wrote {a.out}")
        return

    if a.video:
        cap = cv2.VideoCapture(a.video)
        vw = None
        ts, n = [], 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            t = time.time()
            dets = infer(net, frame, wh, a.conf, a.iou, a.stretch)
            ts.append(time.time() - t)
            n += 1
            if a.out:
                if vw is None:
                    vw = cv2.VideoWriter(a.out, cv2.VideoWriter_fourcc(*"mp4v"),
                                         cap.get(cv2.CAP_PROP_FPS) or 30,
                                         (frame.shape[1], frame.shape[0]))
                vw.write(draw(frame, dets, names))
            if n % 25 == 0:
                print(f"  {n} frames, {np.median(ts):.3f} s/frame, last had {len(dets)}", flush=True)
            if n >= a.limit:
                break
        if vw:
            vw.release()
            print(f"wrote {a.out}")
        print(f"\n{n} frames, median {np.median(ts):.3f} s/frame "
              f"({1 / max(1e-9, np.median(ts)):.1f} per second)")
        return

    raise SystemExit("nothing to do: pass --image, --video or --check")


if __name__ == "__main__":
    main()
