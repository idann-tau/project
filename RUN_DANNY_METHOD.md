# Danny's method, working — what to run

Everything below is Danny's chain: fit the camera image with 2D Gaussians,
take the peaks, compare them to the model's 3D Gaussians with PnP via the
`||Ax+By+Cz||` reduction. No SIFT, no markers.

## The one thing that had to be built

Danny's chain says to match each 2D peak to a 3D Gaussian. Measured on this
model, that specific step cannot work: a peak in a splat render is a blend of
**10.7** Gaussians and the largest single contributor supplies only **17.4%**
of its light, so no peak identifies a Gaussian.

But the peaks themselves are stable. Measured directly (`peak_repeatability.py`):

| camera moved | peaks recurring within 2 cm | within 5 cm |
|---|---|---|
| 2 cm  | 56.5% | 88.7% |
| 20 cm | 35.7% | 78.1% |
| 10°   | 44.5% | 74.8% |

That is ordinary detector-grade repeatability. So the match target became a
**landmark** — a place in the room that reliably produces a peak, with its 3D
position read from the renderer's own z-buffer. Still the model's Gaussians,
still PnP, but now identifiable.

## Already built the map? Skip to step 2.

`peak_landmark_map.npz` with ~26,000 landmarks is what you want. Check with
`python3 gaussian_peak_map.py --stats`.

## Step 1 — build the landmark map (once per scan)

The map is what makes the method work without a prior. Build it at the
density the measurements call for: 15° between headings, 12° between pitches,
~25 cm between positions.

```
python3 gaussian_peak_map.py --model gs_Idan_room_4.ply ^
    --room-width 2.927 --room-height 2.65 ^
    --positions 64 --heights 1.1 1.5 ^
    --yaws 24 --pitches -30 -18 -6 6 ^
    --components 500 --min-views 3 ^
    --scene-cache scene_cache.npz
```

That is 24 spots x 2 heights x 24 headings x 4 pitches = **4,608 views** at
about 1.3 s each, so roughly **100 minutes**. It only has to happen once.

If it gets interrupted, **just run the same command again** — it checkpoints
into `peak_landmark_map.npz.shards/` and resumes where it stopped. To cap a
single pass, add `--budget-sec 600`.

For a quicker first look, `--positions 36 --yaws 16` is about 30 minutes and
still usable, just with a wider capture range.

Check what you got:

```
python3 gaussian_peak_map.py --stats
```

## Step 2 — run the tracker

```
python3 gaussian_tracker.py --model gs_Idan_room_4.ply --camera 0 ^
    --room-width 2.927 --room-height 2.65 ^
    --scene-cache scene_cache.npz
```

It picks up `peak_landmark_map.npz` automatically, initialises with no manual
alignment, and re-localises the same way whenever tracking is lost.
`--no-peak-init` turns it off and falls back to the old behaviour.

## What was measured

Held-out poses against the finished whole-room map (26,681 landmarks):

| | result |
|---|---|
| accuracy when it places | median **4.4 cm**, 1.16° (best 3.4 cm) |
| placed | 3 of 6 attempts |
| failures | PnP declines — it returns nothing, not a wrong pose |
| prior needed | only 40 cm / 15° accurate |

For contrast, the previous free-running result on this model was **1.035 m**.

### The candidate pool has to be local

Matching against the whole map does not work, and this was measured rather
than assumed:

| candidate pool | inliers |
|---|---|
| whole map (80,000 rows) | ~7% |
| view frustum (~18,000 rows) | **26.6%** |

So a coarse pose is used to restrict candidates to landmarks the camera
could see. It only has to be roughly right — 20 cm/8° gives 21.8%, 40 cm/15°
gives 20.9%. The tracker gets that prior from the previous frame, or from the
render-and-compare search on a cold start.

This is **not** the circular association that failed before. Landmarks are
selected by *visibility only*, never by where the prior predicts a particular
peak should land, so the correspondences still come from image content and a
prior wrong by tens of centimetres is corrected rather than confirmed.

### The photometric gate

A wrong answer is rare rather than silent. Correct poses scored
+0.573..+0.749; wrong ones +0.219..+0.289. The threshold sits at 0.45,
between them. It renders the candidate and compares whole images, so it does
not share a failure mode with the descriptor that produced the pose.

### Honest limitations

- It places on roughly half of attempts. At 30 fps that is fine for
  initialising and for recovering from drift — you get many attempts per
  second — but it is not a per-frame algorithm. Flow carries the frames in
  between.
- Each attempt takes a few seconds.
- Everything above was measured on renders of the model. Real camera frames
  produce the same number of matches against the map (61-74, versus 34-51 for
  renders), so the descriptor transfers, but the end-to-end accuracy on
  camera footage has no ground truth here to check against.

## The files

| file | what it does |
|---|---|
| `image_gaussians.py` | fits the image with 2D Gaussians (Danny's step 1-2) |
| `peak_repeatability.py` | measures whether peaks recur across viewpoints |
| `peak_descriptor.py` | describes a peak by its neighbourhood, log-polar |
| `gaussian_peak_map.py` | builds and stores the 3D landmark map |
| `peak_localizer.py` | fit -> describe -> match -> PnP -> verify |
| `pnp_reduction.py` | the `||Ax+By+Cz||` reduction and the solver |
| `splat_render.py` | the EWA splat rasteriser everything renders through |

Each of the first five has a `--selftest` that reproduces its numbers.

## Two things worth knowing

**Speed.** Localisation takes a few seconds per attempt, because 13-20% match
precision needs thousands of RANSAC draws. That is fine for initialising and
for recovering from drift; frame-to-frame motion is carried by optical flow.
It is not a per-frame algorithm.

**Calibration.** Reprojection error is currently 3.56 px. Run
`python3 main.py calib` at the resolution you actually record at. This is the
one error source that will also be present in Danny's lab test, and it is
independent of everything above.
