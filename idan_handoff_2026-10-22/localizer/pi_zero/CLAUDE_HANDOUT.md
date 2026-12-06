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
automatically by YOLOE. That model exists and is committed. Its speed on the
Zero has **never been measured** — Idan has no Pi — and that measurement blocks
everything downstream.

## What is in the repo now

- `auto_label.py` — YOLOE over recordings → ultralytics pose/detect datasets.
- `test_auto_label.py` — 19 checks, all passing. Run before trusting any edit.
- `train_tiny.py` — trains, exports ONNX opset 12. `--check` works without
  ultralytics installed.
- `pi_infer.py` — **decodes the trained ONNX with numpy + cv2 only.** This is
  the only way to use the model on the Zero; ultralytics does not install there.
- `models/pico_pose_trained_160x96.onnx` — 1.3 MB, 297,608 params, 0.1 GFLOPs.
- `dataset/manifest.json`, `runs/pico_pose_160x96/results.csv`.
- `dataset/` images are **deliberately not in git** (10,528 files, rebuildable
  in one command).

## The trained model, precisely

Input 160×96. Classes, in this order and no others:
`0 window, 1 wardrobe, 2 door, 3 television`.

It knows nothing about bed, nightstand, headboard or picture frame. Not a
choice: YOLOE returns masks, `auto_label` converts a mask to a quadrilateral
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

## The measurement that unblocks everything

```bash
cd ~/pi_zero && bash setup_pi.sh        # once
python3 tiny_bench.py                   # globs models/*.onnx, picks up the trained one
python3 pi_infer.py --model models/pico_pose_trained_160x96.onnx \
                    --image frames/<any>.jpg --out /tmp/check.jpg
```

Expectation: 0.1 GFLOPs × 11 s/GFLOP ≈ **1.1 s/frame**, about 2× over the 0.5 s
budget. Treat that as a guess, not a result — the extrapolation is linear in
GFLOPs, and at this size memory traffic and the decode are a large share of the
time, so it could land either side. **The measurement decides.**

If it is over budget, in the order I would try: input 128×80 (−36% compute, and
pay for it in corner error); add a `femto_pose` design to `make_models.py`
(the existing `femto_det` gives boxes only, which cannot feed PnP); or ask
whether a **Pi Zero 2 W** is acceptable — quad-core A53, 4–5× faster, and
PyTorch installs on it. Worth asking before shrinking the network.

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
