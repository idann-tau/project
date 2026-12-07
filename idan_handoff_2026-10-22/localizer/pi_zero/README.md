# Raspberry Pi Zero W - what we measured (03-04.12.2026)

> **Update 7.12 — this page is the original speed survey; its tiny-model table
> is an ESTIMATE and has since been measured.** A trained model now exists:
> `models/femto_pose_trained_160x96.onnx`. Start from **`README_FOR_ELHAR.md`**
> (results, what to run, what not to trust), or **`CLAUDE_HANDOUT.md`** for an
> assistant. `pi_infer.py` is what runs the model without ultralytics.

The supervisor's requirement: everything runs on a **Raspberry Pi Zero W**
(1 GHz single-core ARM11, ARMv6 32-bit, 512 MB). PyTorch/Ultralytics do not
install on it, so models run through OpenCV's dnn (apt `python3-opencv`).

## Measured on the Zero (pi_bench.py)

| what | result |
|---|---|
| our room model `yoloe_room` at 256 px | **59 s per frame** (found bed + picture correctly) |
| decoding 720p video | 5.8 frames/s (of 30) |
| same model on a 2-core x86 PC | 0.06 s per frame |

So the current YOLOE (5.5 GFLOPs at 256 px) is ~100x too slow to fly
(need <= 0.5 s). Measured rate on the Zero: ~11 s per GFLOP.

## Next: a tiny YOLO of our own (tiny_bench.py, speed only)

Small designs with only our 8 room words, small wide input, no masks.
Estimated from 11 s/GFLOP - to be measured with `tiny_bench.py`:

| design | GFLOPs (160x96) | params | est. on Zero |
|---|---|---|---|
| nano_det | 0.25 | 2.6 M | ~2.6 s |
| pico_det | 0.06 | 0.29 M | ~0.7 s |
| pico_pose (4 corners per object) | 0.07 | 0.30 M | ~0.7 s |
| femto_det | 0.03 | 0.15 M | ~0.4 s |

Plan if one is fast enough: label thousands of frames from our recordings
automatically with the big YOLOE on the PC (boxes + corners), train the tiny
model on them (no hand labelling), and use its corners for the same PnP.

## Run

    python pi_zero/make_models.py          # PC, once: writes pi_zero/models/
    scp -r pi_zero <user>@<pi-ip>:~        # PC -> Pi
    bash setup_pi.sh                       # Pi, once (python3-opencv, ffmpeg, adb)
    python3 pi_bench.py --quick            # Pi: our room model
    python3 tiny_bench.py                  # Pi: tiny designs, speed only

`pi_bench.py` / `tiny_bench.py` also need `frames/*.jpg` and `clip_*.mp4`
(any frames / short clips from a flight; mp4 is not kept in git).
