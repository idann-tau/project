#!/usr/bin/env python3
"""
peak_repeatability.py — the gating measurement for Danny's method.

The question
-----------
Danny's chain is: fit the camera image with 2D Gaussians, take the peaks,
match the peaks to the model's 3D Gaussians, solve PnP. Everything after
"take the peaks" depends on one unstated assumption:

    the peaks must be REPEATABLE — the same physical point in the room has
    to come out as a peak from a different camera position.

If it does not, there is nothing to match. No descriptor, however clever, can
associate a peak seen from here with a peak seen from there, because the two
are not looking at the same thing. The failure of `gaussian_descriptors.py`
(matches near-random) is consistent with either explanation: a bad descriptor,
or peaks that were never repeatable to begin with. Those need separating
before more time goes into descriptors.

How this measures it
--------------------
Renders the splat from a reference pose and from a set of displaced poses.
Both renders are fit with `image_gaussians.fit_image_gaussians` — Danny's
step, unchanged. Each 2D peak is lifted to a 3D world point through the
render's own z-buffer, which is exact (the same z-buffer the splat map is
built from). Two peaks from two views are then "the same physical point" if
their 3D positions agree to within a tolerance in metres.

That comparison is done in the world frame, so it is completely independent
of the pose being solved for — which is the flaw in `match_to_projection`
that this whole exercise exists to route around.

Reported per displacement:

  repeat@2cm   fraction of reference peaks that reappear within 2 cm
  repeat@5cm   ... within 5 cm
  n_ref/n_new  how many peaks each view produced

For scale: a classical detector on a textured scene repeats at 40-70% under
a 10 cm baseline. Below roughly 15% there are not enough shared points to
feed RANSAC, and matching is not the bottleneck — detection is.

    python3 peak_repeatability.py --model gs_Idan_room_4.ply
"""

from __future__ import annotations

import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def lift_peaks(uv, zbuf, mask, K, R, t, min_z=0.2):
    """2D peaks -> 3D world points, through the render's own z-buffer."""
    H, W = zbuf.shape
    xi = np.clip(uv[:, 0].astype(int), 0, W - 1)
    yi = np.clip(uv[:, 1].astype(int), 0, H - 1)
    z = zbuf[yi, xi]
    ok = mask[yi, xi] & (z > min_z) & np.isfinite(z)
    if not ok.any():
        return np.zeros((0, 3)), ok
    u, v, z = uv[ok, 0], uv[ok, 1], z[ok]
    cam = np.stack([(u - K[0, 2]) / K[0, 0] * z,
                    (v - K[1, 2]) / K[1, 1] * z, z], 1)
    return (cam - t) @ R, ok          # R^T (p_cam - t)


def _nearest(a, b):
    """Distance from each row of `a` to the closest row of `b`."""
    if not len(a) or not len(b):
        return np.full(len(a), np.inf)
    out = np.empty(len(a))
    step = max(1, 2_000_000 // max(len(b), 1))
    for i in range(0, len(a), step):
        j = min(i + step, len(a))
        d = np.linalg.norm(a[i:j, None, :] - b[None, :, :], axis=2)
        out[i:j] = d.min(axis=1)
    return out


def run(model="gs_Idan_room_4.ply", room_width=2.927, room_height=2.65,
        components=500, width=320, height=240, shifts=(0.02, 0.05, 0.10, 0.20),
        yaw_shifts=(2.0, 5.0, 10.0), n_ref=4, seed=7):
    import cv2
    from gaussian_tracker import GaussianMap
    from gaussian_features import load_gaussians, covariances
    from render_compare import pose_looking
    from image_gaussians import fit_image_gaussians
    import splat_render as SR

    gm = GaussianMap(model, verbose=False, room_width=room_width,
                     room_height=room_height)
    g = load_gaussians(model, verbose=False)
    s = gm.scale
    c0 = np.median(g["means"], axis=0)
    r = np.linalg.norm(g["means"] - c0, axis=1)
    core = r <= np.percentile(r, 90.0)
    gg = {k: v[core] for k, v in g.items()}
    gg["means"] = gg["means"] * s
    gg["scales"] = gg["scales"] * s
    cov3 = covariances(gg, None)

    K = np.array([[0.75 * width, 0, width / 2],
                  [0, 0.75 * width, height / 2], [0, 0, 1.0]])
    spots = gm.free_positions(n_pos=25)
    rng = np.random.default_rng(seed)

    def peaks3d(R, t):
        col, mask, z = SR.render_u8(gg["means"], cov3, gg["colors"],
                                    gg["opacity"], R, t, K, width, height,
                                    gray=False)
        if col is None or mask.mean() < 0.2:
            return None
        gray = cv2.cvtColor(col, cv2.COLOR_BGR2GRAY)
        f = fit_image_gaussians(gray, max_components=components)
        if len(f["uv"]) < 20:
            return None
        p3, _ = lift_peaks(f["uv"], z, mask, K, R, t)
        return p3

    print(f"[peaks] {model}, {components} components, {width}x{height}")
    print("\n  displacement |  n_ref |  n_new | repeat@2cm | repeat@5cm")
    print("  " + "-" * 60)

    cases = [("%.0f cm" % (d * 100), d, 0.0) for d in shifts] + \
            [("%.0f deg" % a, 0.0, a) for a in yaw_shifts]

    summary = {}
    for label, dist, dyaw in cases:
        r2, r5, nr, nn = [], [], [], []
        for i in range(n_ref):
            p = spots[rng.integers(len(spots))]
            yaw = float(rng.uniform(0, 360))
            R0, t0 = pose_looking(p, gm.up, yaw, -8.0)
            a3 = peaks3d(R0, t0)
            if a3 is None or len(a3) < 20:
                continue
            if dist > 0:
                # move sideways in the camera's own right direction
                right = R0.T @ np.array([1.0, 0.0, 0.0])
                p2 = p + right * dist
            else:
                p2 = p
            R1, t1 = pose_looking(p2, gm.up, yaw + dyaw, -8.0)
            b3 = peaks3d(R1, t1)
            if b3 is None or len(b3) < 20:
                continue
            d = _nearest(a3, b3)
            r2.append(float((d < 0.02).mean()))
            r5.append(float((d < 0.05).mean()))
            nr.append(len(a3))
            nn.append(len(b3))
        if not r2:
            print(f"  {label:>12} |  (no usable pairs)")
            continue
        summary[label] = (np.mean(r2), np.mean(r5))
        print(f"  {label:>12} | {np.mean(nr):6.0f} | {np.mean(nn):6.0f} | "
              f"{np.mean(r2)*100:9.1f}% | {np.mean(r5)*100:9.1f}%", flush=True)

    # Control: the same pose twice. The fit is deterministic, so this must be
    # 100%. If it is not, the measurement itself is broken and the numbers
    # above mean nothing.
    p = spots[0]
    R0, t0 = pose_looking(p, gm.up, 30.0, -8.0)
    a3 = peaks3d(R0, t0)
    b3 = peaks3d(R0, t0)
    if a3 is not None and b3 is not None:
        d = _nearest(a3, b3)
        print(f"\n  control (identical pose): {float((d < 0.02).mean())*100:.1f}% "
              f"@2cm  <- must be 100%")
    return summary


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="gs_Idan_room_4.ply")
    ap.add_argument("--room-width", type=float, default=2.927)
    ap.add_argument("--room-height", type=float, default=2.65)
    ap.add_argument("--components", type=int, default=500)
    ap.add_argument("--width", type=int, default=320)
    ap.add_argument("--height", type=int, default=240)
    ap.add_argument("--refs", type=int, default=4)
    a = ap.parse_args()
    run(a.model, a.room_width, a.room_height, a.components,
        a.width, a.height, n_ref=a.refs)
    return 0


if __name__ == "__main__":
    sys.exit(main())
