#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
openimages_prep.py - (on the PC) pull a class-filtered slice of Open Images
and write it in the layout train_tiny.py already reads.

    python pi_zero/openimages_prep.py --check          # verify, download NOTHING
    python pi_zero/openimages_prep.py --max-per-class 3000

WHY THIS EXISTS

femto_pose was trained from random initialisation on 1,923 frames of one
room. That is the worst case for generalising to a different room: the net had
to learn what an edge is, what a rectangle is, and what Idan's particular
window looks like, all at once, from one room's worth of pixels.

The fix is the ordinary one - start from weights that already know what a
window is in general - and it cannot be done with ultralytics' own pretrained
checkpoints, because our design is 0.0625 width where yolo11n is 0.25. The
shapes do not match, so nothing would transfer. The way to get pretrained
weights for OUR architecture is to pretrain OUR architecture, and Open Images
is where the pictures are.

WHAT THIS CANNOT GIVE US

Corners. Nobody annotates the four corners of a window in a public dataset;
that is ours alone and it comes from YOLOE's masks. So this is strictly stage
one of two:

    1. this script  -> femto_det on Open Images  -> a backbone that knows rooms
    2. train_tiny.py --design femto_pose --init <that backbone's best.pt>
       -> the corner head is learnt on our own data, on top of it

Stage 2's --init prints how many layers actually transferred and refuses to
train if the answer is ~none, which is the failure this whole exercise would
otherwise hide.

NEEDS, on the PC only:  pip install fiftyone
"""
from __future__ import annotations

import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))

# Our room words, in the order train_tiny.py uses, mapped to what Open Images
# calls them. The right-hand side is NOT guessed: --check validates every one
# against fiftyone's own class list and suggests near matches, because a
# misspelt class name here is a silent empty download.
# Open Images name -> our room word. Only the PLANAR ones can ever feed PnP:
# a pose comes from four corners of a flat rectangle, and a chair has no such
# face in the picture. The rest are landmarks - they tell the net what a room
# looks like and what the window is NOT, which is worth real accuracy on the
# window, but they never produce a position themselves.
PLANAR = {"Window", "Door", "Television", "Picture frame", "Mirror", "Poster"}
WORD_OF = {
    "Window": "window",
    "Door": "door",
    "Television": "television",
    "Picture frame": "picture frame",
    "Mirror": "mirror",
    "Poster": "picture frame",
    "Wardrobe": "wardrobe",
    "Cupboard": "wardrobe",
    "Bed": "bed",
    "Couch": "couch",
    "Table": "table",
    "Desk": "table",
    "Chair": "chair",
    "Nightstand": "nightstand",
    "Shelf": "shelf",
}
# Planar first - those are the ones that pay off twice.
DEFAULT = ("Window,Door,Television,Picture frame,"
           "Bed,Couch,Table,Chair,Cupboard,Shelf")


def oi_classes():
    """The class names Open Images actually has, via fiftyone."""
    try:
        import fiftyone.utils.openimages as fouo
    except ImportError:
        sys.exit("fiftyone is not installed for this interpreter.\n"
                 f'  "{sys.executable}" -m pip install fiftyone')
    for fn in ("get_classes", "get_boxable_classes", "get_segmentation_classes"):
        if hasattr(fouo, fn):
            try:
                names = list(getattr(fouo, fn)())
                if names:
                    return names, fn
            except Exception:
                continue
    sys.exit("fiftyone is installed but exposes no class list - check its version")


def near(name, names, n=6):
    import difflib
    return difflib.get_close_matches(name, names, n=n, cutoff=0.5) or \
        [c for c in names if name.lower() in c.lower()][:n]


def validate(wanted):
    names, via = oi_classes()
    print(f"Open Images exposes {len(names)} classes (via {via})\n")
    ok, bad = [], []
    for w in wanted:
        if w in names:
            ok.append(w)
            tag = "corners -> PnP" if w in PLANAR else "landmark only"
            print(f"  OK       {w:16s} -> '{WORD_OF.get(w, w.lower())}'   ({tag})")
        else:
            bad.append(w)
            print(f"  MISSING  {w:14s}   did you mean: {', '.join(near(w, names)) or '(nothing close)'}")
    return ok, bad


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--classes", default=DEFAULT,
                    help=f"Open Images class names, comma separated. Default: {DEFAULT}")
    ap.add_argument("--max-per-class", type=int, default=3000,
                    help="cap per class. 3000 x 4 classes is a few GB and a few hours "
                         "of training; start smaller to prove the pipeline")
    ap.add_argument("--max-per-image", type=int, default=6,
                    help="drop an image if any ONE class appears more than this many "
                         "times in it. Measured on the first pull: 79%% of all Window "
                         "boxes came from 319 photographs of building facades, up to 378 "
                         "windows in one picture. Those teach a window seen from the "
                         "street, and we need one seen from inside a room. 0 disables")
    ap.add_argument("--split", default="train", choices=("train", "validation", "test"))
    ap.add_argument("--out", default=os.path.join(HERE, "dataset_oi"))
    ap.add_argument("--check", action="store_true",
                    help="validate the class names and stop. Downloads nothing")
    a = ap.parse_args()

    wanted = [c.strip() for c in a.classes.split(",") if c.strip()]
    ok, bad = validate(wanted)
    if bad:
        sys.exit(f"\n{len(bad)} class name(s) not in Open Images - fix them and re-run. "
                 "Nothing was downloaded.")
    if a.check:
        n = a.max_per_class * len(ok)
        flat = [w for w in ok if w in PLANAR]
        print(f"\nAll {len(ok)} class names are valid. A real run would fetch up to "
              f"{n} images\ninto {a.out} - expect several GB. Nothing downloaded now.")
        print(f"\n{len(flat)} of them are planar and can feed PnP: {', '.join(flat)}")
        print(f"{len(ok) - len(flat)} are landmarks only - they improve recognition of the "
              "room,\nnot the pose. That is still worth having: most false windows are\n"
              "furniture, and a net that knows what a couch is stops calling it a window.")
        return

    import fiftyone as fo
    import fiftyone.zoo as foz

    print(f"\nfetching up to {a.max_per_class} images per class from the "
          f"'{a.split}' split ...")
    ds = foz.load_zoo_dataset(
        "open-images-v7",
        split=a.split,
        label_types=["detections"],
        classes=ok,
        max_samples=a.max_per_class * len(ok),
        only_matching=True,          # keep just the labels we asked for
        dataset_name=f"oi_{'_'.join(ok)[:40]}_{a.max_per_class}",
    )
    print(f"  {len(ds)} images")

    if a.max_per_image > 0:
        # Done with plain .select() over ids we counted ourselves, not with a
        # view expression: the split bug in this file was a view expression
        # that matched nothing and was silently taken as "everything".
        keep, dropped, lost = [], 0, 0
        for smp in ds.select_fields("ground_truth"):
            det = (smp["ground_truth"].detections if smp["ground_truth"] else []) or []
            per = {}
            for x in det:
                per[x.label] = per.get(x.label, 0) + 1
            if per and max(per.values()) > a.max_per_image:
                dropped += 1
                lost += len(det)
            else:
                keep.append(smp.id)
        ds = ds.select(keep)
        print(f"  crowded images dropped: {dropped} (more than {a.max_per_image} of one "
              f"class), {lost} boxes with them")
        print(f"  {len(ds)} images left")
        if len(ds) < 50:
            sys.exit("almost nothing survived the --max-per-image filter - raise it")

    # Export in the same layout auto_label.py writes, so train_tiny.py needs no
    # special case. The class ORDER here is the order of `ok`, and it does not
    # have to match our room words: stage 2 discards this head entirely.
    out = os.path.abspath(a.out)
    if os.path.isdir(out):
        import shutil
        print(f"  clearing {out} (a merged export is how train and val overlap)")
        shutil.rmtree(out)

    # Disjoint split, by SLICING a shuffled view. The previous version matched
    # on sample ids with a ViewField expression; it silently matched nothing,
    # so val came out as the whole dataset - 3000 of 3000, every training
    # image included. A validation set that contains the training set reports
    # memorisation as accuracy, which is the one number nobody can sanity-check
    # by eye. Slicing cannot do that: the two views are halves of one order.
    shuffled = ds.shuffle(seed=51)
    cut = int(len(shuffled) * 0.9)
    view_train, view_val = shuffled[:cut], shuffled[cut:]

    ids_t = set(view_train.values("id"))
    ids_v = set(view_val.values("id"))
    overlap = ids_t & ids_v
    if overlap or not ids_v:
        sys.exit(f"split is wrong: {len(ids_t)} train, {len(ids_v)} val, "
                 f"{len(overlap)} in BOTH - refusing to write it")

    for name, view in (("train", view_train), ("val", view_val)):
        view.export(
            export_dir=out,
            dataset_type=fo.types.YOLOv5Dataset,
            label_field="ground_truth",
            split=name,
            classes=ok,
        )
        print(f"  {name}: {len(view)} images")
    print(f"  split checked: {len(ids_t)} + {len(ids_v)} = {len(ids_t) + len(ids_v)}, "
          f"no image in both")

    print(f"\nwrote {out}")
    print("\nstage 1 - pretrain the backbone on it:")
    print(f'  python pi_zero/train_tiny.py --design femto_det \\\n'
          f'      --data "{os.path.join(out, "dataset.yaml")}" --epochs 60 --size 160x96')
    print("\nstage 2 - put the corner head on top, on our own room data:")
    print('  python pi_zero/train_tiny.py --design femto_pose --size 160x96 \\\n'
          '      --keep-classes "window,wardrobe,door,television" --box-classes "bed" \\\n'
          '      --epochs 300 --patience 60 \\\n'
          f'      --init pi_zero/runs/femto_det_160x96/weights/best.pt')
    print("\nStage 2 will print how many layers transferred. If that number is "
          "small,\nstop - the pretraining did not reach the model and the run is "
          "pointless.")


if __name__ == "__main__":
    main()
