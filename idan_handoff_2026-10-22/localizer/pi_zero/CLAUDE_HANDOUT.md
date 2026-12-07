# Handout for the assistant working with Elhar — tiny YOLO on a Pi Zero W

Written 6.12.2026 by the assistant working with Idan, for the one working with
Elhar. Everything referenced is in `origin/main` under
`idan_handoff_2026-10-22/localizer/pi_zero/`. The human version of this is
`README_FOR_ELHAR.md`; this file is the part that is about not repeating my
mistakes.

## Project in two paragraphs

Project 3446, 6-DoF localisation of a DJI Neo against a hand-measured model of
a room. The verified path is PnL — line detection, then Levenberg–Marquardt on
point-to-line residuals — and the number that defines "working" is **6.2 cm
position error on the `check3` clip against laser measurements**. Coverage, not
accuracy, is the binding constraint: 98% of frames get a fix on `drone_test`,
17–18% on real flights.

The supervisor now requires everything to run on a **Raspberry Pi Zero W**
carried by the drone. Elhar measured YOLOE at **59 s/frame** there and a rate
of **~11 s per GFLOP**. So we trained a tiny model of our own, labelled
automatically by YOLOE.

**Measured on the Zero, 6.12 (Elhar):** trained `pico_pose` 160×96 =
**0.83 s/frame** including decode, over the 0.5 s budget. Untrained
`femto_pose` at the same size = **0.46 s**, inside it. Video decode: 720p
5.4 fps, 640×360 26.8 fps — the phone stream will be requested at 640×360.
Detections on the Zero match the PC exactly (window above the bed, conf
0.80/0.84, same corners), so the numpy decoder is correct on ARMv6 too.

That settles the design: **femto_pose is the one to train.** It also corrects
my own arithmetic — I extrapolated 1.1 s/frame from 0.1 GFLOPs × 11 s/GFLOP
and the real figure was 0.83, so the linear rule overstates by ~30% at this
size. Treat it as an upper bound, not an estimate.

## What is in the repo now

- `auto_label.py` — YOLOE over recordings → ultralytics pose/detect datasets.
- `test_auto_label.py` — 19 checks, all passing. Run before trusting any edit.
- `train_tiny.py` — trains, exports ONNX opset 12. `--check` works without
  ultralytics installed.
- `pi_infer.py` — **decodes the trained ONNX with numpy + cv2 only.** This is
  the only way to use the model on the Zero; ultralytics does not install there.
- `models/femto_pose_trained_160x96.onnx` — 763 KB, 152,335 params. **The one
  to use**: it is the only trained model inside the Pi's time budget.
- `models/pico_pose_trained_160x96.onnx` — 1.3 MB, 297,608 params, 0.1 GFLOPs.
  More accurate, but 0.83 s/frame on the Zero against a 0.5 s budget. Kept as
  the accuracy reference, not as a candidate to fly.
- `dataset/manifest.json`, `runs/*/results.csv`.
- `dataset/` images are **deliberately not in git** (10,528 files, rebuildable
  in one command).

## The class list, and why it is short

Both models take 160×96. pico has four classes, femto five:
`0 window, 1 wardrobe, 2 door, 3 television`, and in femto `4 bed`. The first
four ids mean the same thing in both, which is what makes an ONNX swap a
drop-in. (Scroll down for femto's measured results; this section is about
where the class list came from.)

Neither knows anything about nightstand, headboard or picture frame, and pico
does not know the bed either. Not a choice: YOLOE returns masks, `auto_label` converts a mask to a quadrilateral
only when it really is one, and those four produced **zero** usable
quadrilaterals. They exist in `dataset/detect/` as boxes only, and a box cannot
give a pose.

Metrics at the exported epoch (86 of 116, early stop, 0.54 h):
mAP50 box 0.746, mAP50 pose 0.752, mAP50-95 pose 0.690,
**precision 0.522, recall 0.896**.
Per class: `window` mAP50 0.981 / pose mAP50-95 0.936; `television` 0.820/0.675;
`wardrobe` 0.649/0.606; `door` mAP50 0.560 at **precision 0.166**.

Output tensor, verified rather than assumed: `(1, 20, 315)`.
20 = 4 box (cx, cy, w, h in input px) + 4 class scores (already sigmoid) + 4
corners × (x, y, conf) in input px. 315 = 20·12 + 10·6 + 5·3 for strides
8/16/32. `pi_infer.py` derives the slice boundaries from the tensor, so an
8-class or 8-corner model still decodes.

## Five things that will bite you

**1. mAP here measures imitation of YOLOE, not accuracy in the room.** The
labels were written by YOLOE. A 0.75 means the small network copies the big one
well on clips it never saw. It says nothing about centimetres. Do not let a
training score be reported as project accuracy — the comparison that counts is
corners → the existing PnP → laser, against 6.2 cm on check3.

**2. Precision 0.52 against recall 0.90 is the problem, and the asymmetry
matters for us specifically.** A missed object costs one correspondence. An
*invented* object feeds a **false** correspondence into PnP, which then
converges neatly onto a wrong pose with nothing on screen looking wrong. Raise
`--conf` to 0.5+ for anything that flies. Consider dropping `door` entirely: 98
train / 8 val instances is not a class, and it is the one with precision 0.166.
Note that `pi_infer.py --check` reports "class ok" at 95%, which is *not* in
tension with 0.52 precision — that loop walks the labels, so it measures recall
and naming, and is structurally blind to detections that match no label.

**3. Letterbox, do not stretch.** `train_tiny.py` trains with `rect=True`,
preserving aspect ratio. `pi_infer.py` letterboxes to match and that is the
default. Measured over all 415 val frames, letterbox 30.5 px median corner
error vs stretch 32.2 px (on a 1920-wide frame). I had written "about 8×" into
a code comment before measuring it; it was wrong and the measurement replaced
it. Keep that habit — the margins in this project are small enough that guessed
factors do real damage.

**4. The corners are at the resolution limit, so training longer is not the
lever.** That 30.5 px is **2.5 px of a 160-wide input**. The network cannot
localise better than roughly its own pixel. Better corners require a larger
input, and a larger input costs Pi time linearly. The whole engineering
trade-off in this task is that line: 0.5 s/frame against centimetres of pose.

**5. Corner ordering is a correspondence trap, not a cosmetic one.** Image
corners are canonically ordered top-left, top-right, bottom-right, bottom-left
**on screen** (`auto_label.order_corners`, stable across 8 input orderings and
±20° tilt — tested). The room model's corners are ordered by the room. Once the
drone rolls or yaws, "top-left on screen" is not the same physical corner, and
a mismatched pairing yields a confident, wrong PnP. Start any PnP work from
`check3_bootstrap_marking.npz`, where the answer is known. This is the same
class of bug that already cost us on aspect-ratio rectangle naming: 26 of 26
face pairs were ambiguous, and `poster` vs `poster2` differ by 0.0057.

## femto_pose is trained (7.12) — what it is worth

`models/femto_pose_trained_160x96.onnx`, 763 KB, opset 12, 152,335 params,
output `(1, 21, 315)` — 5 classes. **ids 0–3 are unchanged**, bed is 4, so an
ONNX swap is a drop-in; `pi_infer.py` reads the class count off the tensor.
179 epochs, best at 119, 2.18 h.

| class | val inst | P | R | mAP50 | pose mAP50 | pose mAP50-95 |
|---|---|---|---|---|---|---|
| window | 254 | 0.685 | 0.839 | 0.856 | 0.858 | 0.777 |
| television | 127 | 0.640 | 0.671 | 0.547 | 0.581 | 0.367 |
| bed | 429 | 0.652 | 0.786 | 0.800 | 0 (by design) | 0 |
| wardrobe | 29 | 1.000 | 0.000 | 0.055 | 0.120 | 0.067 |
| door | 13 | 0.080 | 0.077 | 0.037 | 0.037 | 0.029 |
| all | 852 | 0.611 | 0.474 | 0.459 | 0.319 | 0.248 |

**Ignore class ids 1 and 2.** wardrobe at precision 1.0 / recall 0.0 means it
is essentially never predicted; door is noise on 13 instances. Idan was told
door could be dropped if it did not improve, and it did not — but dropping a
class at inference is free, so the model ships as trained rather than costing
another 2.2 h. Retraining on window + television + bed alone would free
capacity and probably help window; it is the obvious next training run.

**The bed behaved exactly as the v=0 design intends:** box mAP50 0.800, pose
mAP50 exactly zero. It is a landmark, never a PnP correspondence.

Against pico on the identical 254 windows, through the same decoder:

| model | conf | windows found | median corner error |
|---|---|---|---|
| pico | 0.50 | 72% | 29.9 px (2.5 px of the 160 input) |
| femto | 0.50 | 52% | 36.2 px (3.0) |
| femto | 0.25 | 72% | 39.5 px (3.3) |

Neither invented a window. At conf 0.25 femto matches pico's recall and pays
32% in corner precision — the operating point to start from.

**Two cautions that matter more than the table.** First, nobody has yet
measured what a 30 px corner error is worth in centimetres against the 6.2 cm
laser figure; the estimate is 7–10 cm and it is an estimate, not a result.
Second, every number here comes from clips of **Idan's** room. Elhar's room,
and Elhar's window, are different. These say the small net imitates YOLOE on
one room — not that it will fire in another. A model that finds nothing in a
new room is a training-set problem, not necessarily a bug.

## What was prepared before training, and the command that ran

It ran on Idan's Windows machine (ultralytics 8.4.228, python 3.11, CPU).
Note for anyone re-running it there: that machine's `python3` is a 3.7 with
ultralytics 8.0.x, and the current one is under `python`. train_tiny.py now
checks the version before building anything rather than failing an hour in.

```
python3 pi_zero/train_tiny.py --design femto_pose --size 160x96 \
    --keep-classes "window,wardrobe,door,television" --box-classes "bed" \
    --epochs 300 --patience 60
```

`--epochs 300 --patience 60` because pico stopped at 86 of 120 with patience
30, and a smaller network plateaus later — raising only `--epochs` would have
changed nothing. It stopped at 179, best at 119, so the larger patience was
the part that mattered.

**`--box-classes bed` is new and is the interesting part.** YOLOE sees the bed
in 1,357 training instances, but its mask is never a quadrilateral, so
`auto_label.py` writes it to the detect set and the pose set never had it.
Rather than invent corners, the box is carried across with all four keypoints
at **v=0**. That is not padding: ultralytics masks v=0 keypoints out of the
keypoint regression loss and uses the mask as the target for the
keypoint-confidence channel, so the model learns "bed, and its corners are not
worth reading" — true, and `pi_infer.py` surfaces it as a near-zero `kconf`.
**The bed must never reach PnP.**

The second-order effect may matter more than the bed itself: 1,173 of those
frames contained no corner-word at all and were therefore absent from the pose
set entirely. They are frames whose correct answer is "no window here" — which
is exactly what a model with precision 0.52 and recall 0.90 is short of.

| | pico (4 words) | femto + bed (5 words) |
|---|---|---|
| train frames | 750 | 1,923 |
| val frames | 415 | 800 |
| bed instances | — | 1,357 / 429 |

**Class ids did not move.** bed is appended as 4; `0 window, 1 wardrobe,
2 door, 3 television` are unchanged, so swapping the ONNX really is the only
change — `pi_infer.py` derives the class count from the tensor.

### What was deliberately not added

`picture frame` has 39 train / 9 val instances in the whole set. That is not a
class. It is also not a fact of nature: at the conf 0.40 YOLOE was run at, it
barely fires on the posters, which are the landmark the line pipeline locks
onto most reliably. `auto_label.py` now takes `--conf-word "picture frame=0.25"`
to lower the bar for one word without lowering it for all (the model is queried
at the lowest threshold in play, then filtered per word — tested). **Look at
the output before training on it:** if 0.25 starts labelling half a wall as a
picture, that is worse than not labelling it. If it holds, it is a bigger win
than the bed, because a poster is a quadrilateral and therefore does feed PnP.

### A correctness fix worth knowing about

`manifest.json` claimed 196 window instances in val where the files held 254.
`auto_label.py` rewrites the manifest whole on each run, so a second pass over
extra clips left counts describing only that pass. The manifest has been
recounted from the files, and `check_dataset` now compares the two and reports
a mismatch as a structural problem. The files are the truth.

Also: building a filtered subset used to fall back to `shutil.copy` whenever
`os.link` returned EXDEV, which is every mounted or network drive — 400 MB of
JPEG copying per run. It now tries hardlink → symlink → copy, and a finished
subset records its word list in `.build.json` and is reused. A subset with no
marker is **deleted and rebuilt, never continued**, because continuing is what
would append a second copy of every bed.

## The measurement that unblocks everything

```bash
cd ~/pi_zero && bash setup_pi.sh        # once
python3 tiny_bench.py                   # globs models/*.onnx, picks up the trained one
python3 pi_infer.py --model models/pico_pose_trained_160x96.onnx \
                    --image frames/<any>.jpg --out /tmp/check.jpg
```

This has now been run for pico (0.83 s, over budget) and for untrained femto
(0.46 s, inside it). Repeat it for the **trained** femto once it exists: a
trained net is the same graph as its untrained twin, so 0.46 s should hold,
but "should" is how the 1.1 s estimate happened.

If trained femto lands over budget: input 128×80 (−36% compute, paid for in
corner error, and the corners are already at the resolution limit — see below);
or ask whether a **Pi Zero 2 W** is acceptable — quad-core A53, 4–5× faster,
and PyTorch installs on it. `femto_det` is not a fallback: a box has no corners
and cannot feed PnP.

## Conventions in this repo that are not negotiable

- `python3`, never `python`. Idan's `python` is a 3.7 that broke an ultralytics
  install once already (8.0.145 predates YOLOE; you need ≥ 8.3).
- `--model` is always explicit. No default model path anywhere.
- Quote paths containing spaces — `"new solver"` exists.
- In `train_tiny.py`, `kind` is the ultralytics task (`pose`/`detect`) and
  `subdir` is the folder on disk (which `--keep-classes` renames to e.g.
  `pose_4cls`). Conflating them broke the script three separate times
  (`KeyError: 'pose_4cls'`, "772 malformed label lines", `UnboundLocalError`).
  Never pass `subdir` to ultralytics.
- The train/val split is **by recording**, never by frame. Frames 40 ms apart
  are the same image; a random split turns validation into a memorisation test.
- `auto_label.py` refuses source globs matching annotated renders, the external
  phone view or chessboard footage unless `--allow-suspect`. A broad
  `../../*.MP4` once swept in 65 files, most of them unusable.
- Don't commit `dataset/` images or `last.pt`; `.gitignore` handles it. Note
  that git never descends into an excluded **directory**, so the rules there
  end in `/*` — a `!` rule for a file under an ignored directory can never
  fire. That cost a round of debugging.

## State of the rest, so you don't re-derive it

Two mission systems exist and are **not** unified: `neo_fly.py` flies on PnL
over lines, `yolo_mission.py` on YOLO. Before the project book they need either
a measured comparison or a merge. The drone also has a weight problem: 135 g
aircraft, 45 g battery, and Pi + camera + power is roughly 35–100 g on top.
Neither is worth touching before there is a speed number from the Zero.
