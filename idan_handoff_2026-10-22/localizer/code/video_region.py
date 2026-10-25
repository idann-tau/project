#!/usr/bin/env python3
"""
video_region.py - find the live video inside a screen capture, automatically.

Mirroring a phone gives you the whole screen: the camera feed plus whatever
the app has drawn around it.  On the DJI Fly home screen the feed is a strip
of about 425 rows out of 2340 - 18% of the frame - and everything else is
buttons.  Cropping by hand means re-measuring every time the app changes
layout, rotates, or shows a different banner.

So find it by what makes video video: it CHANGES.  Buttons, labels and the
status bar are identical frame to frame; a camera feed never is, even pointed
at a blank wall, because of sensor noise.  Accumulate the absolute difference
between consecutive frames for a couple of seconds and the live region is the
only part that lights up.

This is robust to layout, rotation and theme, and it needs nothing from the
user.  It does need the scene to not be frozen - if the app has paused the
feed there is genuinely nothing moving and the caller is told so.
"""
from __future__ import annotations

import time

import cv2
import numpy as np


def find_region(read, seconds=2.5, min_frac=0.02, thresh=6.0, verbose=True):
    """`read()` returns (ok, frame). Returns (x, y, w, h) or None.

    min_frac guards against locking on to a blinking icon: a region smaller
    than this fraction of the frame is not a video feed.
    """
    acc, n, prev, t0 = None, 0, None, time.time()
    H = W = 0
    while time.time() - t0 < seconds:
        ok, f = read()
        if not ok or f is None:
            break
        g = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)
        H, W = g.shape
        if prev is not None:
            d = cv2.absdiff(g, prev).astype(np.float32)
            acc = d if acc is None else acc + d
            n += 1
        prev = g
    if acc is None or n < 3:
        if verbose:
            print("  autocrop: not enough frames")
        return None

    m = acc / n
    mask = (m > thresh).astype(np.uint8)
    # close small gaps: a feed on a flat wall has quiet patches
    k = max(3, (min(H, W) // 120) | 1)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE,
                            cv2.getStructuringElement(cv2.MORPH_RECT, (k, k)))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN,
                            cv2.getStructuringElement(cv2.MORPH_RECT, (k, k)))
    nlab, lab, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    if nlab <= 1:
        if verbose:
            print("  autocrop: nothing is moving - is the feed frozen?")
        return None
    i = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    x, y, w, h, area = stats[i]
    if area < min_frac * H * W:
        if verbose:
            print(f"  autocrop: the moving region is only "
                  f"{100*area/(H*W):.1f}% of the frame - too small to be the "
                  f"feed, ignoring")
        return None
    # tighten to the bounding box of that component only
    ys, xs = np.where(lab == i)
    x0, x1 = int(xs.min()), int(xs.max())
    y0, y1 = int(ys.min()), int(ys.max())
    w, h = x1 - x0 + 1, y1 - y0 + 1
    if verbose:
        print(f"  autocrop: live video at x {x0}..{x1}, y {y0}..{y1}  "
              f"({w}x{h}, {100.0*w*h/(W*H):.0f}% of the {W}x{H} screen)")
    return (x0, y0, w, h)


def crop(frame, box):
    if box is None:
        return frame
    x, y, w, h = box
    return frame[y:y + h, x:x + w]


def selftest():
    """A static UI with a noisy band in it - can we find the band?"""
    rng = np.random.default_rng(0)
    H, W = 2340, 1080
    truth = (0, 760, 1080, 430)
    ok_all = True
    frames = []
    ui = np.full((H, W, 3), 240, np.uint8)
    cv2.rectangle(ui, (100, 1600), (980, 1900), (60, 200, 120), -1)
    for _ in range(20):
        f = ui.copy()
        x, y, w, h = truth
        f[y:y+h, x:x+w] = rng.integers(40, 210, (h, w, 3), dtype=np.uint8)
        frames.append(f)
    it = iter(frames)

    def read():
        try:
            return True, next(it)
        except StopIteration:
            return False, None

    box = find_region(read, seconds=99, verbose=True)
    if box is None:
        print("  FAIL: found nothing")
        return 1
    err = max(abs(box[i] - truth[i]) for i in range(4))
    print(f"  truth {truth}   found {box}   worst edge error {err} px")
    ok_all = err <= 12
    print(f"  {'PASS' if ok_all else 'FAIL'}")
    return 0 if ok_all else 1


if __name__ == "__main__":
    import sys
    sys.exit(selftest())
