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


def read_yaml_names(root):
    """names: {0: window, ...} out of a data.yaml, without needing pyyaml."""
    p = os.path.join(root, "data.yaml")
    if not os.path.isfile(p):
        return None
    for ln in open(p, encoding="utf-8"):
        if ln.startswith("names:"):
            try:
                d = json.loads(ln.split(":", 1)[1].strip())
                return [d[k] for k in sorted(d, key=lambda x: int(x))]
            except Exception:
                return None
    return None


def check_dataset(ds, subdir, kind=None):
    """Read the dataset and say what is in it. No model, no ultralytics.

    `subdir` is the folder (pose, detect, pose_4cls...), `kind` is what it
    IS (pose or detect). They are not the same once --keep-classes has
    written a filtered copy, and conflating them made this report call every
    perfectly good keypoint line malformed.
    """
    root = os.path.join(ds, subdir)
    kind = kind or ("pose" if "pose" in subdir else "detect")
    if not os.path.isdir(root):
        sys.exit(f"{root} does not exist - run auto_label.py first")
    problems, totals = [], {}
    kpt = 4 if kind == "pose" else 0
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
        per_class, boxonly = {}, {}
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
                cid = int(p[0])
                per_class[cid] = per_class.get(cid, 0) + 1
                # all four corners v=0 means the object was carried in as a box
                # on purpose (--box-classes). Counting these separately keeps
                # anyone from reading a legitimate bed as a corrupt window.
                if kpt and not any(float(v) > 0 for v in p[7::3]):
                    boxonly[cid] = boxonly.get(cid, 0) + 1
        totals[split] = {"images": len(imgs), "instances": inst, "malformed": bad,
                         "per_class": per_class, "boxonly": boxonly}
        if bad:
            problems.append(f"{split}: {bad} malformed label lines")
        if not imgs:
            problems.append(f"{split}: no images at all")

    # the FILTERED copy's own data.yaml is the truth about its classes;
    # the manifest still describes the full 8-word set it came from, and is
    # read unconditionally because the provenance lines below want it either way
    man = read_manifest(ds)
    names = read_yaml_names(root)
    if names is None:
        names = man["classes"] if man else [str(i) for i in range(8)]
    print(f"\ndataset: {root}   kind={kind}   {len(names)} classes")
    for split in ("train", "val"):
        t = totals[split]
        print(f"  {split:5s}  {t['images']:5d} images  {t['instances']:6d} instances"
              f"  {t['malformed']} malformed")
    print("\n  instances per word:")
    for i, n in enumerate(names):
        tr = totals["train"]["per_class"].get(i, 0)
        va = totals["val"]["per_class"].get(i, 0)
        bo = totals["train"]["boxonly"].get(i, 0) + totals["val"]["boxonly"].get(i, 0)
        flag = ""
        if tr + va == 0:
            flag = "   <- absent; drop it or record it"
        elif bo == tr + va:
            flag = "   <- box only, no corners (--box-classes). Will not feed PnP"
        elif tr < 40:
            flag = "   <- too few to learn"
        elif va == 0:
            flag = "   <- never appears in val; its score will be meaningless"
        elif bo:
            flag = f"   <- {bo} of these have no corners"
        print(f"    {i} {n:16s} train {tr:5d}   val {va:5d}{flag}")

    # The manifest is rewritten whole on every auto_label run, so a second run
    # over extra clips once left counts describing only that run - it said 196
    # windows in val where the files held 254. The files are the truth; this
    # says so out loud rather than letting the two drift again.
    if man and subdir in ("pose", "detect"):
        claimed = man.get("instances", {}).get(subdir, {})
        off = []
        for split in ("train", "val"):
            for i, n in enumerate(man["classes"]):
                c = claimed.get(split, {}).get(n)
                real = totals[split]["per_class"].get(i, 0)
                if c is not None and c != real:
                    off.append(f"{n} {split}: manifest {c}, files {real}")
        if off:
            problems.append("manifest.json disagrees with the labels on disk - "
                            "trust the files: " + "; ".join(off[:4])
                            + (f" (+{len(off) - 4} more)" if len(off) > 4 else ""))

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


def filter_classes(ds, task, keep, dst=None):
    """Write a copy of the dataset with only `keep`, renumbered from 0.

    Re-labelling to drop a class would mean another pass of YOLOE over every
    recording. The labels are already on disk, so the subset is a text edit:
    read, drop, renumber, and drop any image left with nothing on it. Fewer
    classes means a smaller head and a faster net, which is the whole point
    of the exercise.
    """
    import shutil
    man = read_manifest(ds)
    names = man["classes"] if man else None
    if names is None:
        sys.exit("no manifest.json - cannot tell which class id is which word")
    unknown = [w for w in keep if w not in names]
    if unknown:
        sys.exit(f"not in this dataset: {', '.join(unknown)}\n  have: {', '.join(names)}")
    new_names = [w for w in names if w in keep]          # keep the original order
    remap = {names.index(w): i for i, w in enumerate(new_names)}

    src = os.path.join(ds, task)
    # The caller passes the FINAL directory name, including any box-only words
    # still to be added. Building under one name and renaming afterwards is
    # what WinError 5 is: Windows refuses to rename a directory while an
    # indexer or a virus scanner still holds a handle on what was just written
    # into it. Nothing needs the intermediate name, so there is no rename.
    dst = dst or os.path.join(ds, f"{task}_{len(new_names)}cls")
    if os.path.isdir(dst):
        shutil.rmtree(dst)
    kept_img = dropped_img = kept_inst = 0
    for split in ("train", "val"):
        os.makedirs(os.path.join(dst, "images", split), exist_ok=True)
        os.makedirs(os.path.join(dst, "labels", split), exist_ok=True)
        lbd = os.path.join(src, "labels", split)
        for f in sorted(os.listdir(lbd)):
            out = []
            for ln in open(os.path.join(lbd, f), encoding="utf-8"):
                p_ = ln.split()
                if p_ and int(p_[0]) in remap:
                    out.append(" ".join([str(remap[int(p_[0])])] + p_[1:]))
            stem = os.path.splitext(f)[0]
            img = os.path.join(src, "images", split, stem + ".jpg")
            if not out:
                dropped_img += 1
                continue
            kept_img += 1
            kept_inst += len(out)
            place(img, os.path.join(dst, "images", split, stem + ".jpg"))
            with open(os.path.join(dst, "labels", split, f), "w", encoding="utf-8") as fh:
                fh.write("\n".join(out) + "\n")

    y = {"path": os.path.abspath(dst), "train": "images/train", "val": "images/val",
         "nc": len(new_names), "names": {i: n for i, n in enumerate(new_names)}}
    if task == "pose":
        y["kpt_shape"] = [4, 3]
        y["flip_idx"] = [1, 0, 3, 2]
    with open(os.path.join(dst, "data.yaml"), "w", encoding="utf-8") as fh:
        fh.write("# written by train_tiny.py --keep-classes\n")
        for k, v in y.items():
            fh.write(f"{k}: {json.dumps(v) if isinstance(v, (dict, list)) else v}\n")
    print(f"\n  {len(new_names)} classes: {', '.join(new_names)}")
    print(f"  {kept_img} images kept, {dropped_img} dropped (nothing left on them), "
          f"{kept_inst} instances -> {dst}")
    return dst


MARK = ".build.json"


def build_marker(d):
    p = os.path.join(d, MARK)
    try:
        return json.load(open(p, encoding="utf-8"))
    except Exception:
        return None


def reuse_or_clear(ds, kind, keep, box):
    """Return a finished subset to reuse, or clear the way to rebuild one.

    Building the subset means one filesystem operation per image, and on a
    network or VM-mounted drive that is ~60 ms each - minutes, repeated on
    every run, for a result that never changes. So a finished subset records
    what it is and is reused when it matches.

    A subset that does NOT match - different words, or a run interrupted
    half-way, which leaves no marker - is deleted rather than continued.
    Continuing is what would silently append a second copy of every bed.
    """
    import shutil
    want = {"keep": list(keep), "box": list(box or []), "kind": kind}
    n = len(want["keep"]) + len(want["box"])
    final = os.path.join(ds, f"{kind}_{n}cls")
    if build_marker(final) == want:
        print(f"\n  reusing {final} (same words as last time; delete it to force a rebuild)")
        return final, True
    for stale in (final, os.path.join(ds, f"{kind}_{len(want['keep'])}cls")):
        if os.path.isdir(stale):
            print(f"  clearing {stale}")
            shutil.rmtree(stale, ignore_errors=True)
    return final, False


def place(src_img, dst_img):
    """Get the image into the filtered copy without copying its bytes.

    Hard link first: same bytes, one more directory entry. It fails with
    EXDEV whenever the dataset sits on a mount (a VM share, a network drive),
    and the old fallback was shutil.copy - which turned building a 1,282-image
    subset into copying 400 MB of JPEG and took longer than the training. A
    symlink costs nothing and ultralytics follows it, so it goes in between,
    and the copy stays only for Windows without symlink privileges.
    """
    import shutil
    for attempt in (os.link, os.symlink):
        try:
            attempt(os.path.abspath(src_img) if attempt is os.symlink else src_img, dst_img)
            return
        except (OSError, AttributeError, NotImplementedError):
            continue
    shutil.copy(src_img, dst_img)


def add_box_classes(ds, dst, box_words, kind="pose"):
    """Bring words that have NO corners into a pose set, as boxes only.

    The bed is the case this exists for. YOLOE sees it in 1319 training
    frames, but its mask is never a quadrilateral, so auto_label.py writes it
    to the detect set and leaves it out of the pose set entirely - and a pose
    model can only be trained on one set. The fix is not to invent corners.
    It is to carry the box across with all four keypoints marked v=0.

    v=0 is not padding: ultralytics masks keypoints with v=0 out of the
    keypoint regression loss, and uses the mask as the target for the
    keypoint-confidence channel. So the model learns "this is a bed, and it
    has no corners worth reading" - which is exactly true, and which
    pi_infer.py surfaces as a near-zero kconf. The bed then helps the way we
    want it to: it is a large, unmistakable landmark that tells the net what
    the rest of the room is not, without ever feeding PnP a corner.

    New words are APPENDED, so ids 0..n-1 keep their meaning and an ONNX
    swap stays a drop-in for code already written against the old ids.

    Call this straight after filter_classes, on the copy it made - never on
    the dataset auto_label.py wrote, which this would mutate in place.
    """
    man = read_manifest(ds)
    if not man:
        sys.exit("no manifest.json - cannot tell which class id is which word")
    all_names = man["classes"]
    have = read_yaml_names(dst) or []
    unknown = [w for w in box_words if w not in all_names]
    if unknown:
        sys.exit(f"not in this dataset: {', '.join(unknown)}\n  have: {', '.join(all_names)}")
    dup = [w for w in box_words if w in have]
    if dup:
        sys.exit(f"already a class with corners: {', '.join(dup)} - do not also add it as a box")

    src = os.path.join(ds, "detect")
    if not os.path.isdir(src):
        sys.exit(f"{src} does not exist - the boxes come from the detect set")
    new_ids = {all_names.index(w): len(have) + i for i, w in enumerate(box_words)}
    blank = " ".join(["0.000000 0.000000 0"] * 4)      # four corners, none of them read

    added_inst = added_img = appended = 0
    for split in ("train", "val"):
        lbd_dst = os.path.join(dst, "labels", split)
        imd_dst = os.path.join(dst, "images", split)
        lbd_src = os.path.join(src, "labels", split)
        if not os.path.isdir(lbd_src):
            continue
        os.makedirs(lbd_dst, exist_ok=True)
        os.makedirs(imd_dst, exist_ok=True)
        for f in sorted(os.listdir(lbd_src)):
            lines = []
            for ln in open(os.path.join(lbd_src, f), encoding="utf-8"):
                p_ = ln.split()
                if len(p_) == 5 and int(p_[0]) in new_ids:
                    lines.append(f"{new_ids[int(p_[0])]} " + " ".join(p_[1:5]) + " " + blank)
            if not lines:
                continue
            stem = os.path.splitext(f)[0]
            out_lbl = os.path.join(lbd_dst, f)
            if os.path.isfile(out_lbl):
                appended += 1
                with open(out_lbl, "a", encoding="utf-8") as fh:
                    fh.write("\n".join(lines) + "\n")
            else:
                # a frame with a bed and nothing else: worth having, both for
                # the bed and as a frame where the other words are absent
                img = os.path.join(src, "images", split, stem + ".jpg")
                if not os.path.isfile(img):
                    continue
                place(img, os.path.join(imd_dst, stem + ".jpg"))
                with open(out_lbl, "w", encoding="utf-8") as fh:
                    fh.write("\n".join(lines) + "\n")
                added_img += 1
            added_inst += len(lines)

    names = have + list(box_words)
    y = {"path": "", "train": "images/train", "val": "images/val",
         "nc": len(names), "names": {i: n for i, n in enumerate(names)}}
    if kind == "pose":
        y["kpt_shape"] = [4, 3]
        y["flip_idx"] = [1, 0, 3, 2]

    final = dst                      # already built under its final name
    y["path"] = os.path.abspath(final)
    with open(os.path.join(final, "data.yaml"), "w", encoding="utf-8") as fh:
        fh.write("# written by train_tiny.py --keep-classes/--box-classes\n")
        for k, v in y.items():
            fh.write(f"{k}: {json.dumps(v) if isinstance(v, (dict, list)) else v}\n")

    print(f"  + box-only: {', '.join(box_words)} as id "
          f"{', '.join(str(i) for i in range(len(have), len(names)))}, "
          f"{added_inst} instances ({appended} frames extended, {added_img} frames added)")
    print(f"  {len(names)} classes: {', '.join(names)} -> {final}")
    return final


# ───────────────────────────── training ────────────────────────────────────

def transfer_report(src_shapes, dst_shapes):
    """Which tensors of a pretrained checkpoint fit the model being built.

    Pure dict-in, dict-out so the decision can be tested without torch. A
    layer transfers only if the name AND the shape match, which is exactly
    ultralytics' own rule.

    This exists because of the one failure mode that makes pretraining
    worthless without saying so: load a checkpoint whose widths differ, nothing
    matches, training proceeds from random initialisation, and the only
    evidence is a line of log nobody read. Hence `fraction` and a hard floor
    at the call site.
    """
    matched = [k for k, v in src_shapes.items()
               if k in dst_shapes and tuple(dst_shapes[k]) == tuple(v)]
    skipped_shape = [k for k, v in src_shapes.items()
                     if k in dst_shapes and tuple(dst_shapes[k]) != tuple(v)]
    absent = [k for k in src_shapes if k not in dst_shapes]
    return {"matched": sorted(matched), "shape_mismatch": sorted(skipped_shape),
            "not_in_model": sorted(absent), "model_tensors": len(dst_shapes),
            "fraction": len(matched) / max(1, len(dst_shapes))}


def load_pretrained(model, weights, floor=0.25):
    """Put a pretrained backbone under a fresh head, loudly."""
    import torch
    ckpt = torch.load(weights, map_location="cpu", weights_only=False)
    net = ckpt.get("model", ckpt) if isinstance(ckpt, dict) else ckpt
    src = {k: tuple(v.shape) for k, v in net.float().state_dict().items()}
    dst = {k: tuple(v.shape) for k, v in model.model.state_dict().items()}
    r = transfer_report(src, dst)
    print(f"\n  pretrained: {os.path.basename(weights)}")
    print(f"    {len(r['matched'])} of {r['model_tensors']} model tensors "
          f"reused ({100 * r['fraction']:.0f}%)")
    print(f"    {len(r['shape_mismatch'])} skipped on shape, "
          f"{len(r['not_in_model'])} not present in this design")
    if r["fraction"] < floor:
        sys.exit(
            f"\n  only {100 * r['fraction']:.0f}% transferred - that is not pretraining,\n"
            "  that is a random start with extra steps. Almost always the two models\n"
            "  were built at different widths: a checkpoint from yolo11n (width 0.25)\n"
            "  cannot seed a femto (0.0625). Pretrain the SAME design, or drop --init.")
    model.load(weights)
    return r


def require_ultralytics():
    """Fail loudly on the wrong interpreter, before an hour of training.

    This machine has more than one Python, and `python3` is not the one with
    the current ultralytics - it resolves to a 3.7 carrying 8.0.x, which
    predates YOLOE and the pose training path we rely on. An old version does
    not always refuse: it can train something, slightly differently, and the
    only sign is a worse number nobody can explain. So the version is checked
    here, and the message names the interpreter that is actually running.
    """
    try:
        import ultralytics
    except ImportError:
        sys.exit(f"no ultralytics for {sys.executable}\n"
                 f"  install it there:  \"{sys.executable}\" -m pip install -U ultralytics")
    v = getattr(ultralytics, "__version__", "0")
    parts = []
    for p in str(v).split(".")[:2]:
        parts.append(int("".join(c for c in p if c.isdigit()) or 0))
    if parts < [8, 3]:
        sys.exit(
            f"ultralytics {v} is too old for this (need >= 8.3)\n"
            f"  interpreter: {sys.executable}  (python {sys.version.split()[0]})\n"
            f"  on this machine `python3` is an older install than `python` - try:\n"
            f"      python pi_zero/train_tiny.py ...   (the same arguments)\n"
            f"  or upgrade this one: \"{sys.executable}\" -m pip install -U ultralytics")
    print(f"  ultralytics {v} on python {sys.version.split()[0]}")
    return ultralytics


def build_cfg(design, work):
    """The same design table make_models.py uses - imported, not copied."""
    import yaml
    ultralytics = require_ultralytics()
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
    ap.add_argument("--keep-classes", default=None,
                    help="train on a subset, e.g. \"window,television,door,wardrobe\". "
                         "Filters the labels already on disk - no re-labelling")
    ap.add_argument("--box-classes", default=None,
                    help="words to add to a pose set as boxes with no corners, e.g. "
                         "\"bed\". Appended after --keep-classes, so existing ids do "
                         "not move. Needs --keep-classes")
    ap.add_argument("--patience", type=int, default=30,
                    help="epochs without improvement before stopping. pico stopped at "
                         "86 of 120 with 30; a smaller net plateaus later, so raise it "
                         "rather than only raising --epochs")
    ap.add_argument("--init", default=None, metavar="WEIGHTS.pt",
                    help="start from a checkpoint of the SAME design, e.g. a femto_det "
                         "pretrained on Open Images (see openimages_prep.py). Reports how "
                         "much actually transferred and refuses a near-empty transfer")
    ap.add_argument("--data", default=None, metavar="DATA.yaml",
                    help="train on an arbitrary ultralytics data.yaml instead of the "
                         "auto-labelled dataset - used for the pretraining stage")
    ap.add_argument("--run", default=None, metavar="NAME",
                    help="name of the run folder under runs/ (default: <design>_<size>). "
                         "Use a different one for throwaway runs")
    ap.add_argument("--overwrite", action="store_true",
                    help="allow a run to replace an existing one of the same name")
    ap.add_argument("--check", action="store_true", help="inspect the dataset and stop")
    ap.add_argument("--out", default=os.path.join(HERE, "models"))
    a = ap.parse_args()

    # TWO different things, and mixing them up has now broken this three
    # times: `kind` is what ultralytics calls the task (pose / detect), and
    # `subdir` is the folder the data sits in, which --keep-classes renames
    # to things like pose_4cls. Never pass subdir to ultralytics.
    kind = "pose" if a.design.endswith("_pose") else "detect"
    subdir = kind
    if a.data and (a.keep_classes or a.box_classes):
        sys.exit("--data replaces the auto-labelled dataset, so --keep-classes and "
                 "--box-classes do not apply to it.")
    if a.box_classes and not a.keep_classes:
        sys.exit("--box-classes needs --keep-classes: without it there is no filtered "
                 "copy to add to, and adding in place would corrupt the dataset "
                 "auto_label.py wrote.")
    if a.keep_classes:
        keep = [w.strip() for w in a.keep_classes.split(",") if w.strip()]
        box = [w.strip() for w in (a.box_classes or "").split(",") if w.strip()]
        if box and kind != "pose":
            sys.exit("--box-classes only means anything for a pose design; a detect "
                     "set already has every word as a box.")
        dst, done = reuse_or_clear(a.dataset, kind, keep, box)
        if not done:
            filter_classes(a.dataset, kind, keep, dst)
            if box:
                add_box_classes(a.dataset, dst, box, kind)
            json.dump({"keep": keep, "box": box, "kind": kind},
                      open(os.path.join(dst, MARK), "w", encoding="utf-8"))
        subdir = os.path.basename(dst)
    if a.data:
        if not os.path.isfile(a.data):
            sys.exit(f"no such data.yaml: {a.data}")
        print(f"\ntraining on {a.data} (the auto-labelled dataset is not used)")
    elif a.check:
        sys.exit(0 if check_dataset(a.dataset, subdir, kind) else 1)
    else:
        check_dataset(a.dataset, subdir, kind)
    if a.check and a.data:
        sys.exit(0)

    w, h = (int(v) for v in a.size.lower().split("x"))
    run = a.run or f"{a.design}_{w}x{h}"
    # A 1-epoch smoke test once overwrote a 179-epoch model and the ONNX
    # exported from it, because the run name is derived from the design and
    # ultralytics was told exist_ok=True. Only git had the good weights. A run
    # now refuses to land on top of another one.
    prev = os.path.join(HERE, "runs", run, "weights", "best.pt")
    if os.path.exists(prev) and not a.overwrite:
        sys.exit(f"\nruns/{run} already holds a trained model:\n  {prev}\n"
                 f"Training would replace it, and the exported ONNX with it.\n"
                 f"  --run {run}_v2      to keep both\n"
                 f"  --overwrite         to replace it on purpose")
    work = os.path.join(HERE, "_work")
    cfg, is_pose = build_cfg(a.design, work)

    from ultralytics import YOLO
    model = YOLO(cfg, task=kind)
    if a.init:
        if not os.path.isfile(a.init):
            sys.exit(f"no such checkpoint: {a.init}")
        load_pretrained(model, a.init)
    data = a.data or os.path.join(a.dataset, subdir, "data.yaml")
    print(f"\ntraining {a.design} ({kind}) at {w}x{h} for {a.epochs} epochs on {data}")
    model.train(
        data=data, epochs=a.epochs, imgsz=max(w, h), rect=True, batch=a.batch,
        project=os.path.join(HERE, "runs"), name=run, exist_ok=True,
        # our pictures come from one room and one camera: flipping left-right
        # is the one augmentation that genuinely adds a view we might see,
        # and rotation is not - a drone keeps the horizon roughly level.
        fliplr=0.5, flipud=0.0, degrees=0.0, mosaic=0.5, scale=0.3, translate=0.1,
        hsv_v=0.4,          # the room is sometimes dim, sometimes lit
        patience=a.patience, verbose=True,
    )

    os.makedirs(a.out, exist_ok=True)
    best = os.path.join(HERE, "runs", run, "weights", "best.pt")
    print(f"\nexporting {best} to ONNX opset 12 (what OpenCV dnn on the Pi reads)")
    onnx = YOLO(best).export(format="onnx", imgsz=[h, w], opset=12, simplify=True, dynamic=False)
    dest = os.path.join(a.out, f"{run.replace('_' + f'{w}x{h}', '')}_trained_{w}x{h}.onnx")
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
