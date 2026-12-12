#!/usr/bin/env python3
"""
o3d_camera.py — make Open3D's legacy camera control behave, and complain
loudly when it does not.

THE PROBLEM
-----------
Visualizer.get_view_control().convert_from_pinhole_camera_parameters() fails
SILENTLY. If the intrinsic resolution does not exactly match the render
surface, Open3D ignores the call and leaves the camera wherever it was. You
get no exception and no message -- just a view that never moves, or a set of
renders that are all the identical default fit-to-geometry shot.

The usual cause on Windows is display scaling. Ask for a 800x600 window at
150% DPI and the actual framebuffer can come back 1200x900, so intrinsics
built from the requested size never match.

THE FIX
-------
Do not trust the size you asked for. Create the window, render once, capture
the framebuffer, and read the real dimensions off the captured array. Build
intrinsics from THAT. Then verify every camera update round-trips, and say so
when it does not.

    python o3d_camera.py --model Student_Lounge_full_mesh.ply

runs a self-check that reports the requested vs actual size and whether pose
setting works at all.
"""

from __future__ import annotations

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def make_visualizer(geometry, width=800, height=600, window_name="render",
                    visible=True, background=(0.0, 0.0, 0.0), point_size=3.0,
                    verbose=True):
    """
    Create a visualiser and discover its REAL framebuffer size.

    Returns (vis, actual_width, actual_height). The actual size may differ
    from what you requested; always build intrinsics from the returned values.
    """
    import open3d as o3d

    vis = o3d.visualization.Visualizer()
    vis.create_window(window_name=window_name, width=width, height=height,
                      visible=visible)
    vis.add_geometry(geometry)

    ro = vis.get_render_option()
    ro.background_color = np.asarray(background, dtype=float)
    if isinstance(geometry, o3d.geometry.PointCloud):
        ro.point_size = point_size

    # The framebuffer is not valid until at least one render has happened.
    for _ in range(3):
        vis.poll_events()
        vis.update_renderer()

    buf = np.asarray(vis.capture_screen_float_buffer(do_render=True))
    aH, aW = buf.shape[0], buf.shape[1]

    if verbose:
        if (aW, aH) != (width, height):
            print(f"  [o3d] requested {width}x{height} but the framebuffer is "
                  f"{aW}x{aH}")
            print(f"  [o3d] (display scaling — using the real size, which is "
                  f"what matters)")
        else:
            print(f"  [o3d] framebuffer {aW}x{aH}")

    return vis, aW, aH


def make_intrinsic(width, height, fov_scale=0.9):
    """Pinhole intrinsics Open3D will accept, plus the matching K."""
    import open3d as o3d
    f = fov_scale * width
    cx, cy = (width - 1) / 2.0, (height - 1) / 2.0
    K = np.array([[f, 0.0, cx], [0.0, f, cy], [0.0, 0.0, 1.0]])
    intr = o3d.camera.PinholeCameraIntrinsic(width, height, f, f, cx, cy)
    return intr, K


def intrinsic_from_K(K, width, height):
    import open3d as o3d
    return o3d.camera.PinholeCameraIntrinsic(
        width, height, K[0, 0], K[1, 1], (width - 1) / 2.0, (height - 1) / 2.0)


def set_camera(vis, intrinsic, extrinsic, verify=True, tol=1e-4):
    """
    Apply a world->camera extrinsic. Returns True if it actually took effect.

    Open3D will not tell you when it ignores the request, so we read the
    parameters back and compare.
    """
    ctr = vis.get_view_control()
    cam = ctr.convert_to_pinhole_camera_parameters()
    cam.intrinsic = intrinsic
    cam.extrinsic = np.asarray(extrinsic, dtype=float)
    try:
        ctr.convert_from_pinhole_camera_parameters(cam, allow_arbitrary=True)
    except TypeError:            # Open3D < 0.16
        ctr.convert_from_pinhole_camera_parameters(cam)

    if not verify:
        return True

    got = np.asarray(
        ctr.convert_to_pinhole_camera_parameters().extrinsic, dtype=float)
    return bool(np.max(np.abs(got - np.asarray(extrinsic, float))) < tol)


class RaycastRenderer:
    """
    Render by ray casting instead of rasterising.

    The legacy Visualizer accepts an extrinsic, round-trips it correctly, and
    then renders from the default viewpoint anyway -- observed on Open3D
    0.17 with a 936-view map that came out as 936 identical images. There is
    no way to detect that from the API, because the parameters read back
    exactly as set.

    RaycastingScene takes the camera matrices as direct arguments to
    create_rays_pinhole, so the pose cannot be quietly ignored. It also
    returns the 3D hit point for every pixel, which is strictly better than
    back-projecting a depth buffer: no depth-encoding convention to get
    wrong, no near/far planes, no window that has to stay visible.

    Colour comes from barycentric interpolation of the mesh's vertex colours,
    which is what Luma bakes the appearance into anyway.
    """

    def __init__(self, points, faces, colors, width, height, fov_scale=0.9,
                 verbose=True):
        import open3d as o3d
        if faces is None:
            raise ValueError("ray casting needs a mesh (faces), not a point cloud")

        self.W, self.H = int(width), int(height)
        self.points = np.asarray(points, dtype=np.float64)
        self.faces = np.asarray(faces, dtype=np.int64)
        self.colors = (np.asarray(colors, dtype=np.float64)
                       if colors is not None else None)

        f = fov_scale * self.W
        self.K = np.array([[f, 0.0, (self.W - 1) / 2.0],
                           [0.0, f, (self.H - 1) / 2.0],
                           [0.0, 0.0, 1.0]])

        self.scene = o3d.t.geometry.RaycastingScene()
        self.scene.add_triangles(
            o3d.core.Tensor(self.points.astype(np.float32)),
            o3d.core.Tensor(self.faces.astype(np.uint32)))
        if verbose:
            print(f"  [raycast] BVH over {len(self.faces):,} triangles, "
                  f"{self.W}x{self.H}")

    def render(self, extrinsic):
        """Returns (bgr uint8, points_world (H,W,3), hit mask (H,W))."""
        import open3d as o3d
        rays = self.scene.create_rays_pinhole(
            intrinsic_matrix=o3d.core.Tensor(self.K),
            extrinsic_matrix=o3d.core.Tensor(np.asarray(extrinsic, np.float64)),
            width_px=self.W, height_px=self.H)
        ans = self.scene.cast_rays(rays)

        t_hit = ans["t_hit"].numpy()
        hit = np.isfinite(t_hit)

        r = rays.numpy()
        origin, direction = r[..., :3], r[..., 3:6]
        pts = np.full(origin.shape, np.nan)
        if hit.any():
            pts[hit] = origin[hit] + t_hit[hit][:, None] * direction[hit]

        img = np.zeros((self.H, self.W, 3), np.float64)
        if self.colors is not None and hit.any():
            prim = ans["primitive_ids"].numpy()[hit].astype(np.int64)
            uv = ans["primitive_uvs"].numpy()[hit].astype(np.float64)
            tri = self.faces[prim]
            w1, w2 = uv[:, 0], uv[:, 1]
            w0 = 1.0 - w1 - w2
            img[hit] = (w0[:, None] * self.colors[tri[:, 0]]
                        + w1[:, None] * self.colors[tri[:, 1]]
                        + w2[:, None] * self.colors[tri[:, 2]])

        import cv2
        bgr = cv2.cvtColor((np.clip(img, 0, 1) * 255).astype(np.uint8),
                           cv2.COLOR_RGB2BGR)
        return bgr, pts, hit

    def close(self):
        pass


class PointSplatRenderer:
    """
    Pure-numpy fallback for models with no faces.

    Projects points with a z-buffer and a small square splat. Cruder than ray
    casting, but it needs no Open3D at all and is fast enough for a live view
    once the cloud is subsampled.
    """

    def __init__(self, points, colors, width, height, fov_scale=0.9,
                 max_points=350000, splat=2, verbose=True):
        self.W, self.H = int(width), int(height)
        self.splat = int(splat)
        pts = np.asarray(points, dtype=np.float64)
        cols = (np.asarray(colors, dtype=np.float64)
                if colors is not None else np.ones((len(pts), 3)) * 0.7)
        if len(pts) > max_points:
            idx = np.linspace(0, len(pts) - 1, max_points).astype(np.int64)
            pts, cols = pts[idx], cols[idx]
        self.points = pts
        self.colors = (np.clip(cols, 0, 1) * 255).astype(np.uint8)[:, ::-1]  # BGR
        f = fov_scale * self.W
        self.K = np.array([[f, 0.0, (self.W - 1) / 2.0],
                           [0.0, f, (self.H - 1) / 2.0],
                           [0.0, 0.0, 1.0]])
        if verbose:
            print(f"  [splat] {len(self.points):,} points, {self.W}x{self.H}")

    def render(self, extrinsic):
        T = np.asarray(extrinsic, float)
        cam = self.points @ T[:3, :3].T + T[:3, 3]
        z = cam[:, 2]
        m = z > 0.15
        if not m.any():
            return np.zeros((self.H, self.W, 3), np.uint8), None, None
        u = self.K[0, 0] * cam[m, 0] / z[m] + self.K[0, 2]
        v = self.K[1, 1] * cam[m, 1] / z[m] + self.K[1, 2]
        zz, cc = z[m], self.colors[m]
        inb = (u >= 0) & (u < self.W) & (v >= 0) & (v < self.H)
        u, v, zz, cc = u[inb].astype(int), v[inb].astype(int), zz[inb], cc[inb]
        order = np.argsort(-zz)          # far first so near overwrites
        u, v, cc = u[order], v[order], cc[order]
        img = np.zeros((self.H, self.W, 3), np.uint8)
        s = self.splat
        for dy in range(-s, s + 1):
            for dx in range(-s, s + 1):
                img[np.clip(v + dy, 0, self.H - 1),
                    np.clip(u + dx, 0, self.W - 1)] = cc
        return img, None, None

    def close(self):
        pass


class VirtualView:
    """
    The virtual camera view, rendered without the legacy Open3D Visualizer.

    That class silently ignores the extrinsic on some builds -- it accepts the
    pose, reads it back correctly, and renders the default viewpoint anyway.
    Ray casting (or splatting, for point clouds) takes the camera matrices as
    explicit arguments, so what you ask for is what you get.

    Rendering into an image also means the whole UI can live in one OpenCV
    window, which fixes keyboard handling: cv2.waitKey only receives keys when
    an OpenCV window has focus, and an Open3D window steals it.
    """

    def __init__(self, points, faces, colors, width=400, height=300,
                 fov_scale=0.9, verbose=True):
        self.W, self.H = int(width), int(height)
        if faces is not None and len(faces):
            self.backend = "raycast"
            self.r = RaycastRenderer(points, faces, colors, self.W, self.H,
                                     fov_scale, verbose=verbose)
        else:
            self.backend = "splat"
            self.r = PointSplatRenderer(points, colors, self.W, self.H,
                                        fov_scale, verbose=verbose)
        self.K = self.r.K

    def render(self, extrinsic):
        out = self.r.render(extrinsic)
        return out[0] if isinstance(out, tuple) else out


def render_rgb_depth(vis):
    """Capture colour (BGR uint8) and depth (float32, model units)."""
    import cv2
    vis.poll_events()
    vis.update_renderer()
    colour = np.asarray(vis.capture_screen_float_buffer(do_render=True))
    depth = np.asarray(vis.capture_depth_float_buffer(do_render=True))
    bgr = cv2.cvtColor((np.clip(colour, 0, 1) * 255).astype(np.uint8),
                       cv2.COLOR_RGB2BGR)
    return bgr, depth.astype(np.float32)


# ══════════════════════════════════════════════════════════════════════
# Self-check
# ══════════════════════════════════════════════════════════════════════

def _self_check(model_path, width, height):
    import cv2
    from ply_loader import load_ply
    from build_feature_map import detect_up, look_at_extrinsic
    import open3d as o3d

    print("=" * 68)
    print("  OPEN3D CAMERA SELF-CHECK")
    print("=" * 68)
    print(f"  open3d version : {o3d.__version__}")

    data = load_ply(model_path, shell_percentile=None, want_faces=True,
                    verbose=True)
    if data["faces"] is not None:
        g = o3d.geometry.TriangleMesh()
        g.vertices = o3d.utility.Vector3dVector(data["points"])
        g.triangles = o3d.utility.Vector3iVector(data["faces"])
        if data["colors"] is not None:
            g.vertex_colors = o3d.utility.Vector3dVector(data["colors"])
        g.compute_vertex_normals()
    else:
        g = o3d.geometry.PointCloud()
        g.points = o3d.utility.Vector3dVector(data["points"])
        if data["colors"] is not None:
            g.colors = o3d.utility.Vector3dVector(data["colors"])

    P = data["points"]
    _d = detect_up(P)
    up_ax, up, floor, ceiling = _d["axis"], _d["up"], _d["floor"], _d["ceiling"]
    plan = [a for a in range(3) if a != up_ax]
    centre = np.zeros(3)
    centre[plan[0]] = np.percentile(P[:, plan[0]], 50)
    centre[plan[1]] = np.percentile(P[:, plan[1]], 50)
    centre[up_ax] = floor + _d["sign"] * 1.5

    print(f"  up axis        : {'XYZ'[up_ax]}  floor {floor:.2f} ceiling {ceiling:.2f}")
    print(f"  test position  : {np.round(centre, 2)}")
    print()

    directions = []
    for k in range(4):
        ang = 2 * np.pi * k / 4
        d = np.zeros(3)
        d[plan[0]] = np.cos(ang)
        d[plan[1]] = np.sin(ang)
        directions.append(d)

    # ---- ray casting (the backend we actually use) --------------------
    print("  --- ray casting ---")
    rc_shots, rc_cov, rc_depth = [], [], []
    rc_ok = True
    try:
        rr = RaycastRenderer(data["points"], data["faces"], data["colors"],
                             width, height)
        for k, d in enumerate(directions):
            T = look_at_extrinsic(centre, centre + d, up)
            bgr, pts, hit = rr.render(T)
            cov = float(hit.mean())
            if hit.any():
                cam_z = ((pts[hit] - centre) @ (d / np.linalg.norm(d)))
                med = float(np.median(cam_z))
            else:
                med = float("nan")
            rc_shots.append(bgr); rc_cov.append(cov); rc_depth.append(med)
            print(f"  view {k}: hit coverage = {100*cov:5.1f}%   "
                  f"median distance = {med:6.2f}")
    except Exception as exc:
        rc_ok = False
        print(f"  ray casting FAILED: {type(exc).__name__}: {exc}")

    out = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                       "o3d_selfcheck.jpg")
    if rc_shots:
        cv2.imwrite(out, np.hstack([cv2.resize(s, (320, 240)) for s in rc_shots]))
        print(f"  wrote {out}")
        diffs = [float(np.mean(np.abs(rc_shots[0].astype(int) - s.astype(int))))
                 for s in rc_shots[1:]]
        print(f"  mean pixel difference from view 0: {np.round(diffs, 1)}")
    else:
        diffs = [0.0]

    print()
    if not rc_ok:
        print("  VERDICT: ray casting unavailable — send me the error above.")
    elif max(diffs) < 2.0:
        print("  VERDICT: views are identical even with ray casting. That points")
        print("           at the camera positions, not the renderer. Send me the")
        print("           coverage numbers.")
    elif np.mean(rc_cov) < 0.2:
        print("  VERDICT: camera moves, but little geometry is in view. The")
        print("           sampled positions may sit outside the room shell.")
    else:
        print("  VERDICT: ray casting WORKS — views differ and geometry fills")
        print("           the frame. Run:")
        print("             python build_feature_map.py")
    print("=" * 68)


def main():
    import argparse
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default=os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        "Student_Lounge_full_mesh.ply"))
    ap.add_argument("--width", type=int, default=800)
    ap.add_argument("--height", type=int, default=600)
    args = ap.parse_args()
    _self_check(args.model, args.width, args.height)


if __name__ == "__main__":
    main()
