# Project 3446 — localising a camera against a hand-measured room model

**This file is written for an AI assistant helping Elhar. It assumes you can
read the code in `code/`. Everything stated as a number here was measured, and
where it was not, it says so.**

Supervisor: Prof. Dan Feldman. Partner who built this half: Idan.

---

## 1. What the project does, and why this way

Given a photograph or video frame from inside a room, recover the camera's six
degrees of freedom — three position, three orientation — in metres from a
corner of that room.

The approach is **shape fitting against a hand-measured model**, not feature
matching. The room is described as a handful of rectangles and boxes measured
with a tape and a laser rangefinder (`room.json`). The method finds straight
line segments in the image, decides which image line corresponds to which model
edge, and solves for the pose that makes the model's projection land on them.

This is a deliberate move away from the earlier SIFT / Gaussian-splatting work.
Danny's instruction was explicit: **shapes, not details** — "לא נסתמך בעיקר על
פוסטרים". A poster is close to a texture patch, which is the kind of evidence
this approach exists to avoid leaning on. (We did not fully live up to this;
see §6.)

The method sits in a well-established lineage: Harris's RAPiD and the
model-based edge trackers that followed it, of which ViSP's
`vpMbGenericTracker::EDGE_TRACKER` is the standard open-source implementation.
Our `edge_fit.refine` is structurally the same loop. Knowing this is useful for
the write-up: the approach is mainstream, and the project's contribution is the
measurement discipline around it (§5), not the tracker itself.

---

## 2. The pieces, in dependency order

All code is under `code/`; run the commands from the folder that contains this file, so that `room.json` and the calibration files resolve. **The folder `new solver` contains a space —
quote it in every command.** The user runs `python3`, never `python`.

| file | what it is |
|---|---|
| `room_model.py` | the model: load/check/draw `room.json`, 3D and plan views, overlay on a photo, `pose_6dof` |
| `rect_pnp.py` | PnP foundations, calibration loading, the accuracy budget |
| `new solver/pnl.py` | **P**erspective-n-**L**ine: pose from 2D–3D *line* correspondences by Levenberg–Marquardt |
| `new solver/edge_fit.py` | LSD detection, matching image segments to model edges, ICP-style `refine`, the `agreement` health metric |
| `new solver/mark_edges.py` | the marking UI (click edges, never corners) and `solve_from_edges` |
| `new solver/live_track.py` | the real-time tracker — bootstrap, per-frame loop, gate, recovery |
| `new solver/vp_init.py` | vanishing-point initialisation (works for rotation, not for the whole pose — §6) |
| `new solver/auto_init.py` | correspondence-free chamfer search (**does not work** — kept as a documented negative result) |
| `calibrate_camera.py` | chessboard calibration, `--from FOLDER` for video frames |

Entry points worth knowing:

```python
# pose from marked lines
R, t, rms, how = solve_from_edges(model_edges(m), idx, lines, K, dist, m.room)

# one ICP refinement step against detected segments
R, t, rep = edge_fit.refine(m, R, t, K, dist, segs, W, H)

# health: (median px over SUPPORTED edges, list of those edges)
ag, sup = edge_fit.agreement(m, R, t, K, dist, segs, W, H)
```

Every module has a `--selftest`. They all pass. Run them before trusting
anything after a change.

---

## 3. The model format

`room.json` holds `room_m: [L, W, H]` and a list of objects. Two kinds:

```json
{"name": "window", "kind": "rect", "on": "x0", "u_m": 1.06, "v_m": 1.06,
 "w_m": 1.07, "h_m": 0.97}
{"name": "mattress", "kind": "box", "at_m": [0.0, 0.0, 0.173],
 "size_m": [0.92, 1.92, 0.185], "yaw_deg": 0.0}
```

The origin is a corner you can stand in. `at_m` for a box is the corner nearest
the origin — the one you can actually reach with a tape. `run room_model.py
--model room.json` draws a 3D view and a plan; `pictures/model_now.png` is the
current room.

The bedroom model has 36 edges over five objects: `poster` and `window` on the
x=0 wall, `poster2` on the y=0 wall, `bed` (the wooden frame) and `mattress`
stacked in the origin corner.

---

## 4. How to run it

```bash
# track a recorded clip, marking the first frame by hand
python3 "code/new solver/live_track.py" --source video/drone_test.mp4 \
        --model room.json --calib camera_calibration_neo.npz \
        --bootstrap-click --display-width 1280 --log out.csv

# or start from a pose that is already solved and verified
python3 "code/new solver/live_track.py" --source video/drone_test.mp4 \
        --model room.json --calib camera_calibration_neo.npz \
        --bootstrap results/drone_bootstrap_pose.npz --log out.csv
```

During marking: click **six or more edges spread over at least three different
objects and pointing in different directions**. Six edges on one box are worth
less than four spread out. The code refuses a bad marking rather than
absorbing it, and will tell you why.

Keys while tracking: `q` quit, `r` re-mark, `s` save a frame.

`--calib`: `camera_calibration_neo.npz` for the DJI Neo clips,
`camera_calibration.npz` for the phone. **They are not interchangeable** and
nothing downstream can detect the mistake.

---

## 5. What has been measured

Against a laser rangefinder, three static positions per camera, solved through
the ordinary code path:

| | mean error |
|---|---|
| phone, 3 positions | 11.4 cm |
| DJI Neo drone, 3 positions | **11.0 cm** |
| all six, after removing a common offset | 9.2 cm |

The common offset is (−5.4, 0.0, +4.7) cm, and its x and z components agree
between the two cameras to about 1 cm. Two different lenses cannot share a
lens-geometry error, so it is a procedural offset — where the laser is aimed on
the body, or where the model places its origin — and is correctable.

Other measurements, all on real frames unless noted:

- **Repeatability** 7 mm (two independent hand-markings of one frame), 0.1° in angle.
- **Throughput** 16.3 fps at 1920×1080 with detection at half scale. Longest
  unbroken lock on the drone clip: 245 frames (8.2 s).
- **Convergence basin** of `refine`: 5 cm of translation, 4° of rotation.
  Bounded by the *period of the floor texture*, not by the detector — for an
  edge parallel to a periodic texture there is always a plank within half a
  spacing, so no gate can separate them on position alone.
- **Lines beat corners** by 4.3×; **a box beats a flat rectangle** by 2.3×.
- **Edge count** (synthetic, 1 px noise): 3 edges → 3.3 cm (unusable),
  4 → 0.55 cm, 6 → 0.20 cm, 10 → 0.13 cm.
- **Detection scale**: half resolution costs nothing measurable (13.1 cm either
  way over 15 trials) and runs 2.3× faster. Below ~600 px working width it
  collapses, and the gate correctly refuses rather than lying.
- **Failure detection** 19× (good marking ≈ 8 px residual, a marking with one
  object swapped 159.9 px).

---

## 6. Things that do not work, and why — read this before trying them again

**Correspondence-free initialisation fails in this room.** Three separate
recoveries passed every numeric check — 3.9 px over 7 edges, 3.0 px over 12
edges, 2.6 px over 11 — and all three were wrong when the overlay was rendered
and inspected. One drew the bed box neatly over the window frame. No threshold
fixes this: the model is a few axis-aligned rectangles in a room containing
other axis-aligned rectangles, and a box of roughly the right aspect ratio
explains a window frame as well as it explains a bed. More edges did not help;
the wrong answer simply collected more of them. `auto_init.py` and the search
half of `live_track.reacquire` are kept, documented and **off by default**.

**Blind six-degree search is arithmetically out.** The basin is 5 cm, so a grid
must be finer than ~10 cm: about 113,000 poses for this bedroom with rotation,
far more for a larger room.

**Vanishing points solve the rotation and only the rotation.** `vp_init.py`
recovers the camera rotation to 0.96–3.86° on the three laser-checked frames,
comfortably inside the 4° basin, with no correspondence at all. The translation
sweep that follows still lands in the wrong place for the reason above.

**`agreement` is not accuracy, and it has preferred the wrong pose repeatedly.**
A pose 85 cm wrong once scored 0.9 px because it had only seven edges to
satisfy. On a static clip, refining a good hand marking improved agreement from
1.13 px to 0.52 px while doubling the error from 8.2 cm to 17.5 cm. Always read
agreement together with the number of supported edges, and prefer the overlay
over both.

**Refinement helps a rough prior and hurts a good one.** Measured both ways. A
human-verified bootstrap is a good prior, so for static measurements report the
marking; for tracking a moving camera the prior degrades between frames and
refinement is necessary.

---

## 7. The open problem, and where your detector fits

Everything above points at one gap: **nothing in the system can say which
rectangle is which.** Geometry alone cannot, and that is not a tuning failure,
it is what the measurements show.

The literature closes exactly this gap with semantics — SCORE relocalizes in
*semantic* line maps, and semantic-line graph matching is used for
relocalization in weakly textured indoor scenes.

This is where the rectangle detector Elhar wrote belongs, and it is a better
role for it than replacing the solver. Concretely, what would help:

1. For each detected rectangle in the frame, a **label** — "window", "poster",
   "mattress face" — and its four corners or four edge lines.
2. Nothing else. The geometry stays with PnL, which is accurate and already
   validated.

With that, `solve_from_edges` can be called with the correspondence filled in
automatically, which removes the manual marking, makes recovery after loss
possible, and turns the one real limitation of the system into a solved
problem.

Note for the YOLO question if it comes up: the YOLO-6D family predicts the 2D
projections of a 3D bounding box and then **runs PnP on nine points** — it
replaces finding the points, not solving the pose. It is also trained per
object, on the order of a thousand annotated real images or tens of thousands
of rendered ones. Labelling rectangles is the cheap and useful part.

---

## 8. Traps that cost us time — do not re-discover these

- **`cv2.VideoCapture.set(CAP_PROP_POS_FRAMES, n)` returns the wrong frame on
  these HEVC files.** Mean absolute difference of 32 grey levels against the
  frame reached by reading sequentially. Several hours of analysis were done on
  the wrong images before this was noticed. Read sequentially.
- **A fixed output filename overwrote a marking** that had taken minutes of
  careful clicking on a laser-measured position. Marking files are now named
  after the source clip.
- **`solve_from_edges` used to return poses made of NaN**, silently, when the
  marked edges were nearly coplanar. The self-test had been reporting `nan` for
  the 6- and 8-edge cases and nobody looked. Fixed; check for finite output.
- **One mis-clicked edge is not a small error.** It moves the whole solve and
  looks exactly like a bad calibration — on one marking, re-solving with the
  focal length changed from 1224 to 1600 took the residual from 22.0 px to
  4.9 px, which was entirely misleading. Leave-one-out found the single bad
  edge; the calibration was fine.
- **Bad clicks come in groups.** Dropping one edge at a time cannot unwind three
  bad clicks on the same object. Dropping a whole object's edges together took
  one measurement from 22.2 cm to 8.8 cm.
- **The phone pre-corrects lens distortion in software; the drone does not.**
  Zeroing distortion took the phone from 34.9 cm to 11.4 cm, and took the drone
  from 16.0 cm to 27.8 cm. Per camera, measured, never assumed.
- **A pose can be outside the room and still fit the lines.** The camera-inside-
  the-room test is free and catches it.
- **Judging a refinement by how far it moved is wrong** — it warns loudest when
  the prior was bad and the correction right.

---

## 9. What is left

1. A moving clip that starts and ends at the same marked spot, so the closure
   error measures drift directly.
2. The semantic labelling above.
3. Optional: a proper RANSAC over line correspondences, which is the textbook
   answer to outliers in PnL and would replace the leave-one-out heuristic.

The contents of `results/` are the artefacts behind §5: the markings, the
verified drone bootstrap pose, and a full per-frame log of a 1434-frame drone
run. `NIGHT_REPORT.md` has the full code audit and the literature placement.
