# Swapping in a new scan

A new Luma export is not a drop-in replacement. Four things change with it,
and three of them are silent — the tracker will run, report positions, and be
wrong, without anything looking broken.

Run `check_scan.py` first. It measures all four and prints the command line to
use:

```bash
python3 check_scan.py --model <new>.ply \
    --room-width <metres> --room-length <metres> --room-height <metres>
```

---

## 1. Scale — the one you cannot get from the file

Photogrammetry recovers a scene only up to scale, and Luma assigns a different
one to every export. Two scans of the same room in this project came out 3.46
and 8.20 units tall, a factor of 2.4 apart.

So you need a **tape measure**. Measure the longer floor dimension wall to
wall and pass it as `--room-width`. Measure the shorter one too and pass it to
`check_scan.py` as `--room-length` — that second number is the only independent
check available, because it is not what set the scale. If the model cannot
reproduce it within a few percent, something is wrong (usually the up axis)
and tracking should not start.

Do **not** scale by height. The ceiling is normally not captured, so the top
of the model is a thin tail of stragglers rather than a surface. Measured on
the previous scan, scaling by height was 1.59× too big — and that factor
landed on every metric threshold in the system at once.

`--room-width` and `--room-height` are **not stored in the model**. The scale
is recomputed from those flags on every single run, so they belong in every
command line, forever, not just the first one.

## 2. The keyframe store is invalid

Its descriptors would work against anything; its **3D points would not**. They
were read out of the old model's depth buffer at the old scale.

This used to be unprotected. `load()` checked only `fx` and detector kind, so
a store built against one scan loaded silently into a session running another
— despite its own docstring claiming otherwise. Now the store carries a
fingerprint of the model **and the applied scale**, and refuses to load when
either differs:

```
[KEYFRAMES] keyframes.npz was built against a DIFFERENT model or scale
            (fd92c7e3… vs b9a3d134…) — ignoring it.
```

The same fingerprint catches a subtler case: the *same file* run at a
different `--room-width`. Different scale, different metric coordinates,
different map.

Your existing `keyframes.npz` predates the tagging, so its provenance cannot
be established and it is refused with a message saying so. That is correct —
it only held five clustered frames anyway.

**Consequence: the first session on a new scan needs `--align`.**

## 3. Up axis

Luma orients an export by the capture pose, so the vertical typically sits
13–32° off the nearest coordinate axis. `estimate_up` handles this
automatically and `check_scan.py` reports what it found and how far off-axis
it is. Only pass `--up` if the virtual view comes out visibly rotated.

One caveat worth knowing: `estimate_up` finds the direction of *smallest
extent*, which is "up" only for a room wider than it is tall. A long narrow
corridor can fool it. `check_scan.py` warns when the tilt is large enough to
be suspicious.

## 4. Ceiling coverage

The previous scan reached 1.86 m of a 2.65 m room — the top 30% simply absent,
which is why looking up lost tracking (2% usable views at +45° pitch).

`check_scan.py` reports the new scan's coverage and compares it against that
benchmark, so "did the rescan actually help?" is answerable with a number
rather than an impression.

If coverage is still poor, rescan holding the phone higher and angled up.
HANDOFF.md §8 lists this as the single cheapest change with the widest effect,
because it lifts coverage, initialisation and relocalisation together.

---

## The sequence

```bash
# 1. Qualify the scan.
python3 check_scan.py --model <new>.ply \
    --room-width <W> --room-length <L> --room-height <H>

# 2. Retire the old store (the new guard refuses it anyway).
mv keyframes.npz keyframes.old.npz

# 3. First session on the new model: align by hand, walk the whole room,
#    look in every direction, quit with 'q' — NOT the window X.
python3 gaussian_tracker.py \
    --model <new>.ply \
    --camera http://127.0.0.1:8080/video \
    --align --room-width <W> --room-height <H>

# 4. Later sessions: drop --align, keep everything else.
```

If you also changed camera, recalibrate first — see RUN_WITH_PHONE.md.
