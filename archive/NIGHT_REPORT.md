# Report — 10/11 October

## 0. The headline: the drone is validated against a laser

Three static positions, measured with the laser, solved from a hand-marked
bootstrap through the ordinary code path.

| clip | solved (m) | measured (m) | error | per-axis (cm) |
|---|---|---|---|---|
| check1 | (0.943, 2.189, 0.871) | (1.080, 2.240, 0.807) | 16.0 cm | (−13.7, −5.1, +6.4) |
| check2 | (1.303, 1.711, 1.337) | (1.380, 1.690, 1.320) | **8.2 cm** | (−7.7, +2.1, +1.7) |
| check3 | (1.599, 1.510, 0.657) | (1.556, 1.534, 0.584) | **8.8 cm** | (+4.3, −2.4, +7.3) |
| | | | **mean 11.0 cm** | |

The phone, measured the same way on three other positions, gave 11.4 cm. Two
different cameras, two different sessions, the same accuracy — which is the
strongest statement available that the number is a property of the method and
not of one lucky setup.

**A systematic offset, and it is not the camera's.** Over all six positions the
mean error is (−5.4, 0.0, +4.7) cm, and the x and z components agree between
the phone and the drone to within about 1 cm. Two different lenses cannot share
a lens-geometry error, so what they share is the procedure — where the laser is
aimed on the body, or where the model places its origin. Removing that common
offset takes the six positions from 11.2 cm to **9.2 cm**, so roughly half the
remaining error is a correctable reference offset rather than solver noise.

**Two measurements were wrong and the method caught both.** check3 first solved
22 cm from the tape; five independent subsets of the marked edges all agreed on
y ≈ 1.51 against a measured 1.734, and the overlay rendered at the measured
position put the poster outline clearly off the poster. Re-measuring gave 1.534.
Separately, a marking with three mis-clicked edges was refused outright rather
than quietly absorbed. Neither of these is the solver being clever; both are
the consequence of having a residual, a per-object breakdown and an overlay to
look at.

---

# Overnight report — 10 October

Three things were done while you were asleep: the drone run was analysed, every
file was read and audited (seven real defects found and fixed), and the method
was placed against the literature. Everything below is measured unless it says
otherwise.

---

## 1. The drone run

`drone_tracked2.csv`, 1434 frames, 1920×1080 at scale 0.5.

| | |
|---|---|
| throughput | **16.3 fps** on your machine — real time |
| accepted | 629 of 1434 (44%) |
| agreement when accepted | median **1.5 px**, 90th 3.2 px |
| longest unbroken lock | **245 frames (8.2 s)**, then 192 frames (6.4 s) |
| path covered | x 0.24–2.45 m, y 0.00–2.74 m, z 0.13–1.54 m |

The two long stretches are the real content and they are clean: 192 frames at a
median of 10 supported edges and 1.1 px, and 245 frames at 11 edges and 1.8 px,
both confined to a tight and physically sensible region (x 1.25–1.76,
y 1.20–2.09, z 0.78–1.23). That is 14.6 seconds of continuous six-degree-of-freedom
tracking of a hand-carried drone, with no clicking after the first frame.

**One number I reported earlier was misleading and is withdrawn.** I quoted a
"maximum step of 160 cm between accepted frames". Those pairs are 100+ frames
apart — separate lock episodes with a long gap between them, not a teleport
inside a continuous track. The per-frame step, which is the number that matters,
has a median of 1.2 cm and a 90th percentile of 7.5 cm.

After the fixes in section 2, the same clip (first 520 frames) runs at **79%
accepted**, with four automatic recoveries.

---

## 2. Code audit

Every file was read end to end. Seven defects, all now fixed; the two marked
**(serious)** could have changed a result rather than just a display.

### (serious) `solve_from_edges` returned poses made of NaN

`mark_edges.py`. If the marked edges all lie on one or two stacked boxes — the
bed and the mattress, say — their virtual corners are nearly coplanar, and the
PnP on them returns a pose of NaNs instead of failing. Nothing checked, so the
NaNs were returned as a pose and every stage downstream accepted them.

The self-test had been reporting this for some time and it was not noticed: with
6 or 8 edges the reported error was literally `nan`, while 4 edges gave 1.5–2.0 cm.
More evidence appeared to break the solver, which should have been alarming.

Fixed by checking that the initialisation is finite, falling back to the grid
search when it is not, and refusing to return a non-finite pose at all. The
self-test now reads:

```
   pick      | edges | init by intersections | final err
   connected |    4  |          0%           |   1.96 cm
   connected |    6  |         72%           |   0.48 cm
   connected |    8  |         88%           |   0.30 cm
```

This is on the live path. Your own test run marked four edges all on the bed and
the mattress, which is exactly the configuration that triggers it.

### (serious) two poses compared edge-against-wrong-edge

`edge_fit.py`. When I changed `agreement` to average only over *supported*
edges, I broke a comparison elsewhere that zipped two result lists positionally.
That was safe only while the lists always held every visible edge in model
order. Afterwards the lists could differ in length and membership, so the
"edges improved / worsened" tally was silently comparing the window against the
bed. Now keyed by label, with only shared labels counted.

### `candidate_rotations` advertised two filters and applied neither

`vp_init.py` took `max_roll_deg` and `max_pitch_deg`, computed roll and pitch,
and then tested `abs(roll) > 180` — which `arctan2` can never satisfy. Every
upright-ish candidate survived. One wrong recovery that got through the whole
gate had a roll of 47° on a visibly level frame; this filter is what should have
stopped it. Now applied. The true rotation still survives on all three
laser-checked frames (0.96°, 2.81°, 3.86°), the candidate count drops from 20 to
8–16, and the known-bad recovery is now refused.

### weak evidence could resurrect a dead track

`live_track.py`. A frame with few edges may be accepted if it agrees well *and
barely moves the pose*. The movement is measured against the prediction — and
while lost, the prediction is frozen, so a thin frame could "barely move" from a
pose that was already wrong and confirm it. Now restricted to `misses == 0`:
weak evidence may extend a live track, never revive a dead one.

### the status bar's transparency was a no-op

`sub` was a *view* of the strip; the rectangle then painted that same memory
black; blending black with black gives black. Copy first, then blend.

### the recording was written at a hard-coded 20 fps

A 30 fps drone clip came out 1.5× slow. Now taken from the source.

### the plan view drew a path through predictions

Coasted positions were plotted exactly like measured ones. Only accepted poses
go on the plan now.

### Self-tests

All pass: `rect_pnp`, `room_model`, `pnl`, `edge_fit`, `mark_edges`, `live_track`.

`edge_fit`'s self-test had been failing on a criterion that counted an
intermediate rather than an outcome — at most one floor plank accepted. Three
are now accepted and the pose still lands 0.24 cm from truth, because the band
scoring gives them little weight rather than excluding them. Rather than simply
relax it, the error bound was **tightened** (1.0 → 0.5 cm) and the plank test
rescaled to a share of accepted segments (fails above 15%, currently 6%).

---

## 3. Where this sits in the literature

### The method is mainstream, which is good news for the write-up

Fitting a projected CAD model's edges to image edges is the RAPiD lineage, one
of the first markerless real-time model-based trackers, and it is still the
standard approach for textureless objects. There is a mature open-source
implementation in [ViSP](https://visp-doc.inria.fr/doxygen/visp-daily/tutorial-tracking-mb-generic.html),
whose `vpMbGenericTracker::EDGE_TRACKER` samples projected model contours,
searches along their normals for image edges, and solves the pose by robust
virtual visual servoing — structurally the same loop as `edge_fit.refine`.
[Valença et al. (VISIGRAPP 2021)](https://www.scitepress.org/Papers/2021/103487/103487.pdf)
report this class of method running on one CPU thread with no GPU, which matches
what we measure. The known weakness in that literature — difficulty under heavy
occlusion and in cluttered backgrounds — is exactly the failure we spent the week
measuring, and [Huang et al. (CGF 2020)](https://onlinelibrary.wiley.com/doi/10.1111/cgf.14154)
attack it with per-edge confidence, which is a reasonable future direction for
our matcher.

### Pose from lines

Our `pnl.py` solves pose from 2D–3D line correspondences by Levenberg–Marquardt
on the point-to-line residual. The literature's non-iterative alternatives are
[Plücker-coordinate linear solvers](https://arxiv.org/html/1608.02824v1), which
report an order-of-magnitude speed advantage over Mirzaei–Roumeliotis and Zhang
at comparable accuracy, and need roughly 25 lines to match the state of the art.
We work with 4–12, where the iterative route with a decent initialisation is the
better fit; our measured 0.20 cm at 6 edges under 1 px noise is consistent with
that.

The more important point from this literature is about outliers: most PnL
solvers assume clean correspondences, and handling mismatches is usually
delegated to a RANSAC wrapper. We do not have one. Our leave-one-out outlier
drop in the bootstrap is a cheap stand-in that happens to work at our line
counts — it found the single mis-clicked `mattress[7]` and took the residual from
22.0 to 4.0 px — but a principled RANSAC over line correspondences is the
textbook answer and is the obvious hardening if the project continues.

### Why automatic initialisation failed, and what the field does about it

We measured that correspondence-free initialisation does not work in this room:
three recoveries passed every numeric gate at 7, 11 and 12 supported edges, and
all three were wrong when the overlay was rendered and looked at. The diagnosis —
a handful of axis-aligned rectangles among other axis-aligned rectangles, so
geometry alone cannot say which is which — is precisely the gap the field closes
with **semantics**. [SCORE (arXiv 2503.03254)](https://arxiv.org/pdf/2503.03254)
does relocalization in *semantic* line maps; a
[semantic-line graph matching method](https://www.sciencedirect.com/science/article/pii/S1569843224001985)
targets loop closure and relocalization specifically in weakly textured indoor
scenes. Both say the same thing: a label attached to a line is what makes the
correspondence decidable.

That is also the honest answer to the YOLO question, and it is a better one than
"YOLO instead of PnP". The [YOLO-6D family](https://openaccess.thecvf.com/content_cvpr_2018/papers/Tekin_Real-Time_Seamless_Single_CVPR_2018_paper.pdf)
predicts the 2D projections of a 3D bounding box and then **runs PnP** on nine
points, so it replaces finding the points, not solving the pose. Its accuracy is
good (92–96% ADD(-S) on LINEMOD for the successors) but it is trained per object:
[EfficientPose](https://arxiv.org/pdf/2011.04307) used about 1200 annotated real
images per object, and the synthetic-data route renders 20k images per object and
augments to ~300k. Methods exist that need
[8–16 cluttered images](https://ar5iv.labs.arxiv.org/html/2203.09836) or
[as few as twenty real images](https://arxiv.org/pdf/2203.09836), but all of them
still need a renderable textured 3D model. None of that is reachable by Monday,
and it would also abandon the premise, since a CNN learns appearance.

The useful role for a detector here is the one the literature above points at and
the one your partner already built: **label the rectangles, do not regress the
pose.** "That rectangle is the window" is the missing constraint, and PnL still
does the geometry.

### Manhattan structure and floor plans

Using the room's three orthogonal directions to get rotation for free is standard
in indoor work, with
[real-time Manhattan vanishing-point estimation](https://doi.org/10.1109/tpami.2016.2582162)
established in the literature. Our `vp_init.py` recovers rotation to 0.96–3.86°
on the laser-checked frames, inside refine's measured 4° basin — the technique
works; what failed was the translation search that follows, for the reason above.

The closest current analogue to the whole problem is
[GALoc](https://arxiv.org/html/2609.08385), monocular floor-plan localization
using gravity-aligned wireframes. Localizing against a known CAD or BIM model is
otherwise dominated by LiDAR work, which notes that
[CAD/BIM models are often already available](https://arxiv.org/pdf/2205.00816)
and that mapping-free localization is an alternative to costly pre-mapping —
the same argument for hand-measuring a room that this project makes.

### What is ours

Not the tracker: that is RAPiD/ViSP. Not PnL. Not vanishing points. What this
project contributes is the **measurement discipline around them** in a room too
sparse for the usual assumptions:

- the convergence basin measured separately for translation and rotation
  (5 cm, 4°), and the observation that it is bounded by the floor texture's
  period, not by the detector;
- a health metric that is two numbers, not one, after the discovery that a pose
  85 cm wrong scored 0.9 px by having only seven edges to satisfy;
- an acceptance gate calibrated from the view rather than from a constant, after
  a fixed threshold of 10 refused an entire recording whose best frame supported 9;
- a negative result on correspondence-free relocalization in a low-feature room,
  with three documented failures and the reason they cannot be fixed by tuning.

The last one is worth presenting as a result rather than hiding as a gap. It is
the kind of thing Danny's emphasis on method rewards, and it is quantified.

---

## 4. State of play, and what is left

**Working and measured:** phone and drone video both track in real time
(16.3 fps on the drone clip) from one manual marking, with automatic
per-frame detection, matching, fitting and a live 6-DoF readout; automatic
recovery when the camera returns to the marked view; a bootstrap that refuses
bad markings and drops a single mis-clicked edge by itself.

**The binding constraint is the recording, not the code.** Lock holds for as long
as the modelled corner is in view and ends when it leaves. The drone clip's two
long stretches are the proof, and the gaps between them are the camera looking
at unmodelled wall.

### Addendum: the Neo's distortion is undecided, and it costs 3.7 cm

I argued yesterday that the Neo's distortion must be kept, because the fitted
model displaces a corner pixel by 27 px. Tracking the clip both ways does not
support that:

| distortion | accepted | agreement (median) |
|---|---|---|
| as calibrated | 82% | 1.35 px |
| zeroed | **100%** | **1.24 px** |

Over the 410 frames both accept, the two answers differ by a median of **3.7 cm**
— the right order for a 27 px corner displacement at this range, so the two
measurements are consistent with each other.

A higher accept rate is not accuracy, so this does not show that zeroing is
right either. It shows that the choice moves the answer by 3.7 cm and that
nothing in the data settles it. That is now the strongest argument for the laser
measurement below: it is not only the headline accuracy number, it is the only
thing that can decide a systematic offset already known to be there.

**Left for you:**

1. One laser measurement of where the drone was in a single identifiable frame.
   Everything else is self-consistent; this is what turns "agreement 1.3 px" into
   "accurate to X cm" for the write-up, and it settles the 3.7 cm distortion
   question above. It is the only missing number.
2. A clip, phone or drone, that keeps the corner in frame throughout. Fifteen
   seconds is plenty, and start and end at the same spot so closure error is
   measurable without a laser.

**Not done, deliberately:** re-enabling the chamfer search for re-acquisition. It
stays behind `--reacquire` and off by default, because a confident wrong pose is
worse than an honest "LOST".
