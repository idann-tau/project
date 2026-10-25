# Danny's method — working

Fit the camera image with 2D Gaussians, take the peaks, compare them to the
model's 3D geometry, solve PnP by minimising `||Ax+By+Cz||` over SO(3).
No markers. No SIFT detector. Gaussian Splatting model, not a mesh.

## Run it

```
python3 main.py calib                                   # once, at your recording resolution
python3 gaussian_locator.py --build-map --calibration camera_calibration.npz
python3 run_locator.py --camera 0
```

The map build takes about 2 minutes. Starting the tracker takes ~25 s, then
it finds itself with no start pose and no manual alignment.

## Measured

End to end on a 58 cm flythrough with known ground truth, 90 frames:

| | |
|---|---|
| frames given a pose | 89 / 90 |
| median error | **3.0 cm** |
| 90th percentile | 15.4 cm |
| worst | 18.0 cm |

Localising from a single frame, no prior at all: 6 of 10 attempts place, all
of them correct, median 5.7 cm and 1.78 degrees, about 1 second each.

## What had to change, and why

**A peak is not a Gaussian.** Danny's step 3 assumes each image peak
corresponds to one 3D Gaussian. Measured, the largest contributor to a peak
supplies 15.7% of its light out of 36 contributors, and merging the model
28-fold only reaches 25.8%:

| merge | Gaussians | largest contributor | contributors per peak |
|---|---|---|---|
| none | 959,541 | 15.7% | 36.5 |
| 4 cm | 93,826 | 19.8% | 18.5 |
| 8 cm | 34,112 | 25.8% | 12.0 |

Splatting represents a smooth surface as many overlapping Gaussians on
purpose, so the image's peaks belong to the surface texture, which the
Gaussians encode collectively. The peaks are therefore matched to 3D
landmarks read from the model's own z-buffer -- still the model's geometry,
still his PnP -- without a one-to-one assumption the model cannot support.

**The descriptor was the whole problem.** Describing a peak by the
arrangement of Gaussians around it, versus a plain 7x7 normalised colour
patch on exactly the same peaks:

| viewpoint change | patch | constellation |
|---|---|---|
| 15 cm | 84.4% / 111 | 49.3% / 42 |
| 30 cm | 70.4% / 65 | 23.3% / 34 |
| 20 deg | 78.4% / 63 | 36.6% / 34 |
| 15 cm + 10 deg | **73.2% / 77** | 35.1% / 34 |

Three times the precision. Every earlier failure traced back to this.

The detector is still Danny's -- the peaks of a 2D Gaussian fit. His
objection to SIFT was that Gaussian Splatting smooths the image so a corner
detector has nothing to grip, which is about detection. Only the description
is photometric, and it is a raw patch, not a gradient-orientation histogram.

## Things that bite

- **Field of view.** The locator tolerates being 35 cm off the map's grid and
  30 cm lower, but a different lens breaks it completely (0/6 placed). Build
  the map with `--calibration` so it matches your camera.
- **Aspect ratio.** Scale fx and fy by the same factor. Stretching them
  independently builds the map through a camera no real lens can reproduce,
  and every real frame then fails with "no consistent pose" while the
  selftest passes, because the selftest is stretched the same way.
- **Flow alone drifts** -- 25 cm over a 58 cm walk. Re-anchoring every 25
  frames holds it at 3 cm.
- **Blank walls.** About 23% of this scan is near-white wall, and one 90
  degree sector reconstructed almost not at all. Views facing it produce too
  few matches to place.
