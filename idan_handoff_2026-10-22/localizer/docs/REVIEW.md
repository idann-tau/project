# Review of `to send`, and how to proceed

## What is in it

A complete, independently validated 6-DoF localiser built on a shape model.
No SIFT, no splatting, no learned model. Measurements and photographs only.

Validated against a laser against three independent positions: **17.8 / 7.0 /
9.6 cm, mean 11.4 cm**, plus 7 mm repeatability and a ×19 separation between a
good marking and a deliberately broken one. That last number matters more than
it looks: a system that can tell when it has failed is a system you can fly.

Two design decisions in it are correct and worth defending to the supervisor:

* **Edges, not corners.** A guessed corner is worse than a missing one — it
  pulls the solution and looks to the solver like a good observation. A hidden
  corner is recovered by intersecting the two edges that meet there. Their own
  simulation puts this at ×4.3.
* **Boxes, not flat rectangles.** Corners spanning three planes instead of one
  removes the pose ambiguity outright. ×2.3 in their measurement, and it is
  the same effect I measured separately: four coplanar points are a badly
  conditioned PnP.

## The best thing in the package

Zeroing the distortion coefficients took the error from **34.9 cm to 11.4 cm**.
The first calibration had produced `k2 = −1.75, k3 = +4.12` — not physical,
and enough to move a point at the frame edge by 144 px. The phone had already
corrected distortion in software, so the model was fitting noise.

And the part worth remembering: **calibration RMS said the opposite.** The bad
calibration reported 1.03 px and the good one 1.66. Judged on RMS you would
keep the bad one. Judged on ground truth, 33.6 cm against 11.4.

Three suspects were measured and ruled out before the real one was found. That
is the right way to debug and it should go in the report.

---

## Three things to check

### 1. The posters

`room.json`'s own documentation says to leave posters out, and gives the reason:
"a poster is close to being a texture patch, which is the kind of detail this
whole approach exists to stop leaning on."

The model then contains two posters, and 8 of its 24 edges are poster edges.
Frame 08 was solved from 8 edges.

So the headline number may rest partly on exactly what the method claims to
avoid. This is the first question a supervisor will ask, and it is cheap to
answer: re-solve frames 06, 07 and 08 with the posters removed from the model
and report what the error does. Either it holds up, which is a strong result,
or it does not, which you need to know before you present it.

### 2. The X bias

`(−5.1, +1.9, +4.2) cm` systematic, with only **1.3 cm** scatter in X across
three frames. A consistent offset that stable is almost certainly a reference
mismatch, not an algorithm error — most likely the lens position against
whatever the laser was zeroed on. Measure that offset once with a ruler. If it
explains the bias, subtract it and the mean error falls well below 11.4 cm.

### 3. Do not carry "zero distortion" over to the Neo

The finding is specific to a phone that dewarps in software. The Neo also
dewarps, but at **117.6°** the residual after DJI's correction is an empirical
question, not something to assume. Repeat their own experiment on Neo footage:
solve with and without distortion, compare against ground truth. **Not against
RMS** — RMS is precisely what misled them the first time.

---

## Known limits, and which one to attack

The package is honest about three:

1. It **refines, it does not search**. Needs an initial pose good to ~3 cm.
2. **Only 4–10 of 24 edges** are supported in a typical frame. Named as the
   current limiting factor.
3. The model covers **one corner** of the room.

Limit 2 is a field-of-view question, so I measured it on their own `room.json`
(`edge_support.py`, 4000 random viewpoints inside the room, an edge counting as
supported when at least half of it lands in frame and it is longer than 25 px):

| camera | HFOV | median edges | frames with ≥4 | with ≥6 |
|---|---|---|---|---|
| their phone, 1280×720, fx 954 | 68° | 1.0 | 32% | 21% |
| **DJI Neo, fx 737** | **105°** | **4.0** | **54%** | **44%** |

Their own simulation says 3 edges is unusable at 3.3 cm, 4 edges gives 0.55 cm
and 6 gives 0.21 cm. So this is the difference between a typical frame being
unusable and a typical frame being solvable.

Note resolution does **not** change the edge count — 1080p and 4K give the same
105° and the same counts. Field of view buys coverage; resolution buys
precision. You want 4K for both reasons, but for different ones.

---

## How the two halves fit together

The package is precise and needs a human: one click per edge, and a starting
pose already good to 3 cm. `detect_rects.py` is the opposite — it finds
rectangles with no clicks and no prior, from shape alone, but coarsely.

They are the two halves of one system.

```
detect_rects.py          rectangles, no prior, no clicks
    -> aspect match against the model      -> which object is it
    -> PnP on four corners                 -> a pose, roughly
    -> edge_fit.refine(model, R, t, ...)   -> the package's precision
```

`edge_fit.refine()` already takes an initial `(R, t)`. That is the hook; nothing
needs rewriting.

Whether the seed is good enough is a number, not an opinion. My simulation on
Elhar's room, furniture plus window and door, at Neo intrinsics and 2 px corner
noise: **1.1 cm median, p90 5.3 cm, 93% of viewpoints under 10 cm**. The
requirement is 3 cm. It is close enough to be worth testing immediately and not
close enough to assume.

---

## Two rooms, two formats

`to send/model/room.json` is a different room from `blockout/elhars_room.json`
— 2.93 × 2.69 × 2.64 with a 15 cm bed frame and two posters, against Elhar's
3.70 × 2.70 × 2.55 with a wardrobe, window and door.

The formats differ too: theirs places rectangles by wall and `u_m`, boxes by
their origin-nearest corner; mine places items by wall and offset, with panels
on box faces. Neither is better. Pick one room as the demo room and convert,
rather than maintaining both.

Elhar's room is the better demo: a 2.37 m wardrobe, a window and a door on
opposite walls give the geometry that the measurements say matters, and the
openings on two different planes are what killed the error tail.

---

## Order of work

1. Re-solve 06/07/08 without the posters. One number, answers the main
   question about the result.
2. Measure the lens-to-laser offset. One ruler, removes most of the bias.
3. Calibrate the Neo. Same video mode as the flight. Judge it against ground
   truth, not RMS.
4. Record a Neo pass of Elhar's room and run `detect_rects.py` on it offline.
5. Feed the detector's pose into `edge_fit.refine()` and see whether the seed
   holds. That is the whole system.
