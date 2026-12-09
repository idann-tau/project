# tiny model -> PnP, measured (09.12.2026)

Recording `results/live/neo_20261014_000855.mp4` (Elhar's room, hand-held Neo),
every 10th frame. Reference: the line tracker (PnL) re-run on it with today's
room model - `ref_000855.json` (config) -> `ref_neo_20261014_000855.csv`.
Not laser truth; the line tracker is the verified pipeline (6.2 cm on check3).
Position = `tiny_replay.py` (the mission's logic: bed under the window, or the
gyro heading, names the window).

| detections | positions | vs line tracker, median | 80% | heading |
|---|---|---|---|---|
| YOLOE (yoloe_room.pt) | 126 | 32 cm | 75 cm | 5.5 deg |
| pico, corners as they come | 107 | 101 cm | 149 cm | 26 deg |
| **pico + corner sharpening** | **111** | **10 cm** | **19 cm** | **1.1 deg** |
| femto conf 0.25 | 21 | 69 cm | 95 cm | 14 deg |
| femto conf 0.25 + sharpening | 11 | 66 cm | 88 cm | 5.6 deg |

femto's window corners collapse to a small square inside the window, and its
'bed' box fires on the window wall, so sharpening (any band 0.15-0.35) cannot
rescue it. pico + sharpening is the one that works - but costs 0.83 s/frame on
the Zero.

`tiny_track.py`: run the network only when needed, follow the corners between
(sharpen the last corners against the new frame). Same 10 cm median; 133
positions, 124 of them from following - the network is needed mainly while
nothing is in view. On the Pi a followed frame costs decode + sharpening +
PnP; the sharpening time on the Zero is the open number (pi_zero_refine).
