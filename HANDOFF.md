# להקת רחפנים — Handoff

Real-time 6-DoF camera localisation inside a room, using only a 3D Gaussian
Splatting model of that room. No fiducial markers. Supervisor: Prof. Dan
Feldman, Tel Aviv University. Mid-project presentation: September 2026.

This document is written to be read by a person **and** by a coding assistant
picking the project up cold. It states what works, what does not, and the
measured numbers behind both claims — including the parts that do not work,
because those are where the remaining effort has to go.

---

## 1. The task and the constraints

Given a Gaussian Splat of a room (exported from Luma AI) and a live camera
feed from inside that room, report the camera's position and orientation in
real time.

Constraints set by the supervisor, all of which the current code respects:

1. **No ArUco / fiducial markers** in the final version.
2. **Do not run SIFT on the splat.** Gaussian Splatting smooths the image, so
   corner detectors behave badly on rendered splat imagery. The prescribed
   approach is instead: approximate the *camera* image with 2D Gaussians,
   take their peaks, and match those against the model's 3D Gaussians via PnP.
   *(Note: SIFT on real camera photographs matched against other real camera
   photographs is a different thing and is used — see §5.)*
3. **Solve the reduction**: *Let A, B, C ∈ ℝ³ˣ³. Reduce Perspective-n-Point to
   minimising ‖Ax + By + Cz‖ over [x, y, z] ∈ SO(3).* — **Solved**, see §3.

---

## 2. How to run

Everything is run with `python3`, never `python`.

```bash
# 1. Identify the camera. Lists every index under every backend.
python3 gaussian_tracker.py --list-cameras

# 2. Calibrate, at the resolution you will actually run at.
python3 main.py calib

# 3. Track. First session needs one manual alignment.
python3 gaussian_tracker.py \
    --model gs_Idan_room_updated2.ply \
    --camera <idx> --camera-backend <dshow|msmf> \
    --align --room-width 2.927 --room-height 2.65
```

### Flags added for offline work

| flag | what it does |
|---|---|
| `--print-pose N` | print estimated xyz + roll/pitch/yaw every N frames |
| `--save-poses F.npz` | log the pose for EVERY frame, including unsolved ones |
| `--record F.mp4` | save the on-screen panel (camera + model + 6-DoF readout) |
| `--headless` | no window; needed to record where there is no display |
| `--map-cache F.pkl` | pickle the built map; skips ~30 s per run |
| `--prior-from T.npz` | start from a known pose, bypassing initialisation |
| `--max-frames N` | stop after N frames |

`--save-poses` logs unsolved frames as NaN on purpose. A run that solves 20
frames of 200 and one that solves all 200 can show the same median error, and
dropping the gaps makes them indistinguishable.

`--prior-from` measures TRACKING separately from INITIALISATION. Say so when
reporting any result that used it — §6 documents initialisation as unsolved.

Manual alignment keys (`--align`): `wasd` move left/right/up/down, `q`/`e`
roll, arrow keys look around, `ijkl` move up/down/forward/back, `[`/`]` change
step size, `ENTER` start tracking, `ESC` quit.

After a session with `--align`, keyframes are written to `keyframes.npz` and
**later runs can start without aligning by hand** — drop `--align`.

### Two flags that are not optional

- `--room-width` / `--room-height`. A splat has **no absolute scale** and
  every export has a different one — our two scans of the same room came out
  3.46 and 8.20 units tall, a factor of 2.4 apart. Without a real measurement
  every distance in the system is wrong by that factor. See §6.
- `--camera` plus `--camera-backend`. DirectShow and Media Foundation
  enumerate cameras differently, so index 0 is a different physical device
  under each. `--camera N` is strict and will not silently fall back to the
  laptop's built-in webcam.

`--camera` now takes three kinds of source, not one:

| form | example | notes |
|---|---|---|
| device index | `--camera 1` | unchanged, still strict |
| stream URL | `--camera http://127.0.0.1:8080/video` | a phone; see RUN_WITH_PHONE.md |
| **video file** | `--camera test1.mp4` | replays a recording |

The file case is what makes `test1.mp4` … `test9.mp4` usable as inputs rather
than only as screen recordings to read a status strip off. Replay is not live:
frames arrive as fast as they decode, so timing-dependent behaviour differs.
The liveness probe used to eat the first frames of a clip (measured: 83 of 90);
a file source is now rewound to frame 0 after the probe.

---

## 3. The solved reduction (Danny's question)

`pnp_reduction.py`.

For two image rays `u_i`, `u_j` and their world points `P_i`, `P_j`, set
`w_ij = u_i × u_j`. Then rotation `R` must satisfy

```
w_ijᵀ R (P_i − P_j) = 0
```

Stacking these gives `‖Ax + By + Cz‖² = uᵀGu` with `G = WᵀW`, `W = [A|B|C]`,
where `x, y, z` are the columns of `R`. Minimising over SO(3) recovers the
rotation; translation follows linearly (`recover_translation`).

Verified to residual **1.36e-15**.

The polynomial system is solved by `wedge_action.py`, which replaced the
original subprocess-per-call solver:

| stage | time | note |
|---|---|---|
| original `wedge_pnp_solver.py` | 953.85 ms | new msolve subprocess every call |
| `wedge_fast.py` (stage 1) | 1.42 ms | 514× — templated coefficients |
| `wedge_action.py` (stage 2) | 5.8 ms | 165× overall, median residual 2.2e-16 |

`check_solution_count.py` is the correctness gate: quotient ring dimension 40,
20/20 structurally invariant.

---

## 4. Architecture

```
main.py                 entry point; stages all/info/check/map/track/calib/...
gaussian_tracker.py     THE MAIN PROGRAM. Map, tracking loop, UI, 6-DoF display.
  ├── GaussianMap       loads the splat, finds "up", scales to metres
  ├── FlowTracker       Lucas-Kanade odometry with forward-backward check
  ├── seed_from_pose()  turns a trusted pose into flow correspondences
  └── depth_buffer()    model depth per pixel — how 3D gets attached to 2D
gaussian_features.py    landmark selection, 2D Gaussian blob detection, culling
render_compare.py       render-and-compare: PhotoInitializer, HealthMonitor
keyframe_reloc.py       KeyframeStore — relocalisation against real photographs
pnp_reduction.py        the A,B,C reduction + RANSAC PnP  ← Danny's question
wedge_fast.py           templated coefficient generation (stage 1)
wedge_action.py         action-matrix polynomial solver (stage 2)
check_solution_count.py correctness gate for the solver
build_feature_map.py    estimate_up(), floor plane, free-space sampling
calibrate_camera.py     chessboard calibration
o3d_camera.py           renderers (Open3D legacy Visualizer is unreliable — see §7)
main_tracker.py         camera opening, calibration loading, ArUco path (legacy)

check_scan.py           qualify a new scan before trusting it  (§10)
make_flythrough.py      render a camera walk FROM the model, with ground truth
score_flythrough.py     grade a run against that ground truth
```

### The per-frame pipeline

```
frame
  ├─ flow alive?  ── yes ─→ LK step → PnP on carried correspondences → pose
  │                          (odometry: independent of the pose being solved)
  └─ no  ─────────────────→ match model Gaussians → PnP → pose, re-seed flow

every 3rd frame: HealthMonitor renders the model from the reported pose and
                 correlates it against the camera frame
  └─ health collapsed for 3 checks?
        ├─ keyframes available → KeyframeStore.relocalize() → jump  (fast, accurate)
        └─ otherwise           → PhotoInitializer over a 1.2 m ball  (slow, weak)
```

---

## 5. What works, with numbers

**Flow odometry + trusted seeding.** `seed_from_pose` round-trips exactly
(6/6 trials, zero error). Optical flow carries 72 of 84 points through a pan
and correctly drops everything on a hard cut.

**Drift detection** (`HealthMonitor`). Correlating a render of the reported
pose against the camera frame. Measured falloff:

| drift | health | triggers relocalisation |
|---|---|---|
| 0.00 m | +0.32 | no |
| 0.20 m / 6° | +0.22 | no |
| **0.30 m / 10°** | +0.13 | **yes** |
| 0.80 m / 30° | +0.04 | yes |

**Keyframe relocalisation** (`keyframe_reloc.py`) — the most promising
component, and the current focus. SIFT on a camera photograph, matched against other camera
photographs whose poses were verified; 3D inherited from the model's depth
buffer at those poses; then PnP. On 10 held-out poses:

- **6 of 10 placed**, median error **0.083 m and 4.05°**, median 1.7 s
- with per-keyframe (non-pooled) matching: 8 of 10 at 0.024 m / 1.10°, but 10 s
- persists to disk; refuses to load a store built with a different `fx`
- **and now refuses a store built against a different MODEL or SCALE.** The
  docstring always claimed this; the code only ever checked `fx` and detector
  kind, so a store built on one scan loaded silently into a session running
  another, placing every 3D point confidently in the wrong room. The store now
  carries a fingerprint of the model file plus the applied scale — which also
  catches the subtler case of the SAME file run at a different `--room-width`,
  since that is a different metric map. Stores written before this change are
  untagged, cannot be vouched for, and are refused with a message saying so.

**Live behaviour is NOT yet as good as these offline numbers.** Idan's first
live session produced a store of only **5 keyframes**, far too few to
relocalise from — the collection gate required health to stay above a ratio
of a running reference, and once health sagged it could never qualify again.
The gate is now absolute (`health > 0.12` and not currently drifting) and the
reference also rises when the view agrees better than it did. **This change
has not yet been validated live.** Characterising live behaviour — how many
keyframes a normal session collects, and how often relocalisation fires and
succeeds — is the first thing to measure.

**Camera calibration** exposed a −16.6% focal length error against the
previously assumed value.

---

## 6. What does NOT work — read this before changing anything

### Automatic initialisation from a single frame is unsolved

`PhotoInitializer` renders the model from candidate poses and correlates.
Its **scoring function is strong**: with the true pose in the candidate set it
ranks it **1st of 433** (the earlier blob/colour scorer managed ~10th of 156).

But **end to end it solves 1 pose in 13 correctly.** Measured, with the model
correctly scaled, on 13 held-out poses. The one correct answer scored +0.624
with a margin of +0.279; the twelve wrong answers topped out at +0.545 and
+0.162. Thresholds are set so it accepts the good one and refuses all twelve —
**it refuses far more often than it answers, and that is deliberate**: a
confident wrong initialisation poisons every subsequent frame.

The failures are overwhelmingly **heading errors near 180°**. A 2.65 × 2.93 m
room with similar walls is genuinely ambiguous from one frame. This is not a
threshold-tuning problem. The plausible fixes are (a) accumulate evidence over
several frames while the camera moves, or (b) rely on keyframes from a
previous session, which is what the code now does.

### Model scale is arbitrary and was wrong for a long time

Photogrammetry recovers a scene only up to scale. Luma's units differ per
export. Scaling by the captured *height* gave 0.3635 m/unit; scaling by the
floor plan gave 0.2293 — the height reference was **1.59× too big**, and every
metric threshold with it (step limits, clearance, near plane, the "apparent
size at 2 m" landmark filter).

The floor plan is the reliable reference because the floor and walls are
captured and the ceiling is not. Cross-check that it is right: scaled by
`--room-width 2.927`, the model reads **2.65 × 2.93 m** against 2.696 × 2.927
measured by hand, and the two horizontal axes agree with each other to 1.6%.

### The scan is missing the top of the room

At correct scale the model reaches only **1.86 m of a 2.65 m room** — the top
~30% is absent. Consequences, measured:

| pitch | usable views |
|---|---|
| −30° (down) | 80% |
| 0° | 77% |
| +20° | 59% |
| +30° | 33% |
| +45° | 2% |

So: keep the camera level or angled slightly down, and expect nothing looking
up. A rescan that captures the ceiling would help every component.

### `verify` almost never validates

In test8 and test9 the model-matching path returned verify values of 0.0071,
−0.0100, −0.0129 — at or below chance. The system runs on flow odometry in
practice. This is the deepest open problem: matching detected image blobs to
individual 3D Gaussians may be **structurally ill-posed**, because a rendered
splat image is a *sum* of overlapping Gaussians, so a bright blob has no
unique parent Gaussian. Worth raising with Danny directly.

---

## 7. Traps that cost days

- **Open3D legacy `Visualizer` silently ignores extrinsics** (0.17). It accepts
  the matrix, round-trips it, and renders the default view. Use
  `RaycastingScene` / `PointSplatRenderer` in `o3d_camera.py`.
- **`estimate_up` must not snap to a coordinate axis.** Luma tilts exports by
  the capture pose; our three scans sit 13–32° off the nearest axis.
- **Landmark selection was once backwards** — it selected the *smallest*
  Gaussians (median 1.9 px, 53% sub-2-pixel). It must select *resolvable*
  ones (2.5–25 px at 2 m) that are isolated from their neighbours.
- **Never rescale `fx` and `fy` by different factors.** A change of aspect
  ratio means a different sensor crop, not a stretch. `main_tracker.py` now
  refuses and warns.
- **`--up -y` fails in argparse** (`-y` parses as a flag). Use `--up=-y` or
  `y-`; `GaussianMap.parse_up` accepts both.
- **`cv2.waitKeyEx`**, not `waitKey & 0xFF`, or the arrow keys are lost.
- Camera-position sampling must use a **3D** occupancy test. A 2D plan test
  once returned 38 copies of the same corner.
- **sympy is optional at runtime** and absent from the deployment venv; the
  solver has a numpy-only path. Keep it that way.
- **scipy is not installed.** `render_compare._Refiner` is a hand-written
  compass search for that reason.

---

## 8. Suggested next steps, in priority order

0b. **Fix `verify`, against the offline regression test.** §9 reproduces the
   §6 failure repeatably with no room and no camera: 0.81 m median with the
   true start pose handed to it. That is now a number to move, not a
   description. This is the deepest problem and it no longer needs hardware.

0. **Measure the keyframe path live.** Run a session, count the
   `[KEYFRAMES] +1` lines, confirm the store saves on `q`, then run again
   without `--align` and see whether it places itself. Offline it does 6/10
   at 0.08 m; live it has not been characterised. Everything below assumes
   this is understood first.
1. **Rescan the room including the ceiling.** Cheapest change with the widest
   effect — it lifts coverage, initialisation and relocalisation together.
2. **Multi-frame initialisation.** Keep the top-K hypotheses from
   `PhotoInitializer` and score them across several seconds of motion. The
   correct one stays consistent; the 180° twin does not survive a small
   rotation. This is the principled fix for §6.
3. **Ask Danny about the blob↔Gaussian correspondence.** If a splat image is
   a sum of overlapping Gaussians, is peak-to-Gaussian matching well posed at
   all? The measured `verify` values suggest not.
4. **Make the wedge solver the PnP engine everywhere.** `gaussian_tracker.py`
   uses it via `pnp_reduction`; `markerless_tracker.py` and `main_tracker.py`
   still call `cv2.solvePnP`.

---

## 9. Working without the room  (added)

Live tracking needs a camera inside the room the model was scanned from. When
that room is unreachable, the whole system becomes untestable for a reason
that has nothing to do with the algorithm. Two ways around it.

**Replay a recording.** `--camera <file>.mp4`, as above.

**Render the camera path from the model itself.**

```bash
python3 make_flythrough.py --model <model>.ply --frames 240 --use-calibration
python3 gaussian_tracker.py --model <model>.ply --camera flythrough.mp4 \
    --save-poses est.npz --record replay.mp4 --prior-from flythrough_truth.npz
python3 score_flythrough.py --truth flythrough_truth.npz --est est.npz
```

The truth file carries the exact pose of every frame, so a run produces
numbers rather than an impression: solve rate first, then median and p90
position and rotation error, a plan view, and error against frame number.

Two cautions, both load-bearing:

- The renderer draws POINTS, not surfaces. Its defaults (350k points, 2 px
  splat) fill 51% of pixels and look like confetti; `--splat 4 --max-points
  1200000` fills 89% and looks like a room. `make_flythrough.py` uses the
  denser values.
- **Numbers from renders are optimistic.** No motion blur, no rolling shutter,
  no exposure drift, no sensor noise. If the tracker cannot solve its own
  renders it certainly cannot solve a phone; the converse does not follow.

Measured on `room_model.ply`, 45 frames, seeded with the TRUE starting pose so
initialisation was bypassed entirely:

| | |
|---|---|
| solved | 45/45 |
| within 0.25 m / 5° | 6/45 |
| position error | median 0.81 m, p90 0.90 m |
| rotation error | median 14.8°, p90 42.4° |
| first half → second half | 0.39 m → 0.88 m |

35 of 45 frames ran on `FLOW` (odometry) and only 5 on `LOCKED`. The rejections
read `verify -0.0111 < 0.0053`, `verify 0.0032 < 0.0053` — §6's "verify almost
never validates", reproduced offline and repeatably. **This is now a regression
test for that open problem: the number to beat is 0.81 m median.**

## 10. Qualifying a new scan  (added)

`python3 check_scan.py --model <new>.ply --room-width W --room-length L
--room-height H`

Every Luma export gets a different scale, so a new model with the old flags is
wrong by a factor nobody measured — and it does not look wrong, it looks like
drift. The script reports the up axis and its tilt, the scale implied by your
hand measurement, whether the model reproduces the OTHER floor dimension you
did not scale by (the only independent check available), and how much of the
room height was captured against the previous scan's 70%.

`--room-width` and `--room-height` are not stored in the model. The scale is
recomputed from them on every run, so they belong in every command line.

## 11. Notes for a coding assistant

- Run everything with **`python3`**.
- The room is **2.696 × 2.927 × 2.65 m**, measured by hand. Any change to
  scaling must still reproduce that from the model.
- Current model: `gs_Idan_room_updated2.ply`. Older scans have different
  scales and different coverage; results are not comparable across them.
- `test1.mp4` … `test9.mp4` are screen recordings of live runs. The on-screen
  status line is the primary diagnostic — sampling frames with `ffmpeg` and
  reading the status strip is how most of the bugs above were found.
- **Verify claims with measurements, not reasoning.** Several confident
  hypotheses in this project were wrong and were only caught by running the
  numbers — including "the up axis is broken" (it was the scale) and
  "render-and-compare works" (it ranks well but does not solve).
- Prefer refusing to answer over answering wrongly. A wrong pose is inherited
  by every later frame; a refusal is recoverable.

---

## 12. The splat rasteriser, and a splat-native map  (added)

`splat_render.py`, `build_splat_map.py`.

**Nothing in this project had ever rendered the Gaussian splat.** Every
"render" drew each Gaussian as one pixel at its centre, ignoring the
covariance, the opacity and the footprint. Measured at 320x240 on
`gs_Idan_room_updated2.ply`:

| | point renderer | EWA rasteriser |
|---|---|---|
| pixel coverage | 0.032 | **0.882** |
| SIFT keypoints | 10 | **~1400** |

`splat_render.py` does EWA properly: covariance through the perspective
Jacobian to an oriented ellipse, the 0.3 px antialiasing term the reference
3DGS implementation uses (our Gaussians are ~3 mm, which is SUB-PIXEL at 2 m,
so without it the render is scattered dots), bilinear deposit, and a two-pass
z-buffer so walls do not bleed through. ~900 ms per 320x240 frame on 1.09M
Gaussians.

**This made Danny's SIFT objection testable for the first time.** It was never
tested before, because ten keypoints on a 97%-empty field says nothing about
Gaussian Splatting. `build_splat_map.py` builds a feature map from splat
renders only -- no mesh, no ArUco, no Open3D -- reading each keypoint's depth
out of the render's own z-buffer. Held out, solved through the reduction:

- 128/128 views usable, 73,969 features
- **8/10 placed, median 0.79 cm and 0.301 deg**
- match quality 355 inliers of 366 -- the cleanest ratio anywhere in this
  project

Live, against a real camera, it locks on textured surfaces with ~28 inliers.
That crosses the camera-to-render domain gap, which had been the open question.

### The n-point reduction, and the hybrid solver

`build_ABC_n`, `refine_rotation`, `translation_n` in `pnp_reduction.py`.

`build_ABC` takes exactly three points because three points give three pairs.
Nothing in the derivation requires that: every PAIR contributes a row, so n
points give n(n-1)/2 rows and A, B, C become (m,3). Refitting on all inliers
took our solver from 1.80 cm to 0.44 cm.

`markerless_tracker.py --pnp hybrid` (default) is the shape that works live:
**cv2 rejects outliers, OUR reduction computes the reported pose** from every
inlier. RANSAC's inner loop is a hypothesis generator whose output is thrown
away; running our solver there cost 420 ms of a 640 ms frame.

| mode | time | position | angle |
|---|---|---|---|
| hybrid | 13 ms | 0.62 cm | 0.069 deg |
| wedge inside RANSAC | 240 ms | 0.75 cm | 0.069 deg |
| cv2 throughout | 11 ms | 0.22 cm | 0.033 deg |

Note the solver template costs ~5 s to build on the FIRST call. That is
one-time, not per frame.

## 13. Current baseline on the flythrough benchmark  (added)

`make_flythrough.py --ewa` renders the ground-truth path with the real
rasteriser rather than the point renderer, which is the honest input for a
benchmark. On `gs_Idan_room_updated2.ply`, 40 frames, seeded with the TRUE
start pose so initialisation was bypassed:

| | |
|---|---|
| solved | 33/33 |
| within 0.25 m / 5 deg | **2/33** |
| position error | median **1.043 m**, p90 1.295 m |
| rotation error | median 64.7 deg |
| first half -> second half | 0.730 m -> 1.238 m |

Rejections read `verify -0.0036 < 0.0107`, `verify -0.0451 < 0.0040`.

**This matters for a reason that is easy to miss.** The video the tracker was
given is now a faithful render, so the failure can no longer be blamed on the
input looking nothing like the model. It is the tracker's INTERNAL matching
that fails -- and note that `HealthMonitor` and `PhotoInitializer` still use
the point renderer inside `render_compare.py`, not the EWA one.

### That was tried, and it did not work  (tested)

`render_compare.py` now has an EWA backend (`SplatSource`, `splat=` on both
`HealthMonitor` and `PhotoInitializer`). Switching the initialiser to it was
predicted to fix the 1-in-13. **It did not.** On five held-out poses against a
degraded held-out EWA render:

| renderer | correct |
|---|---|
| point | 0/10 |
| EWA, 25k Gaussians | **0/5** |

The failures are heading errors -- 159.5, 179.9, 108.9, 94.6, 45.4 degrees --
with position often within a metre. That is the 180-degree ambiguity of a
2.65 x 2.93 m room with similar walls, and it is not a rendering problem.

Two corrections to earlier claims in this document, both mine:

- **"97% empty" was measured at 320x240.** These components run at 64x40,
  where the point renderer fills 35%, not 3%. It degrades with resolution.
  Bad, but not the catastrophe the number implied.
- **The renderer was not the cause of the initialiser's failure.** The cause
  is the one identified in section 6: single-frame global localisation in this
  room is ambiguous.

There was also a real bug found on the way: `splat_render.render` takes K at
face value while `PositionView.render` rescales it internally, so passing a
full-resolution K into a 64x40 render produced a zoomed-in crop that looked
like a coverage problem and scored like a bad pose. `SplatSource.render` now
rescales. Anyone adding a third renderer should check this first.

**Do not spend more on single-frame render-based initialisation.** The
keyframe and splat-map paths (sections 5 and 12) are what work. The number to
beat on this benchmark is still 1.043 m.
