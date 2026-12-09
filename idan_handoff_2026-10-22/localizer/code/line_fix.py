#!/usr/bin/env python3
"""
line_fix.py - ONE step of the line tracker (Idan's PnL), from a prior pose.

On the Pi Zero the line tracker costs ~3-4 s per frame, so it cannot run every
frame. But when the window is out of view the mission still has a held
position and the visual gyro's rotation: that is exactly the prior the line
tracker's TRACK step starts from. LineFix.step(frame, R, C) fits ALL the
room's lines (wardrobe, picture, door, walls, the other window) around that
prior and returns a corrected pose, or None. Same code as localize.py - the
setup is copied from localize.main so nothing there changes.

    lf = LineFix("configs/elhar_live_mirror.json", calib="...npz", scale=0.5)
    fix = lf.step(frame_bgr, R_prior, C_prior)   # {"C","R","yaw","pitch","px","mode","edges"} or None
"""
from __future__ import annotations
import json, os, sys
import numpy as np, cv2

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import localize as LZ  # noqa: E402
import detect_rects as D  # noqa: E402
import from_room_json  # noqa: E402
import yolo_pose as YP  # noqa: E402


def _p(p):
    return p if os.path.isabs(p) else os.path.join(ROOT, p)


class LineFix:
    def __init__(self, config, calib=None, scale=0.5, extra=()):
        cfg = json.load(open(_p(config), encoding="utf-8"))
        model = _p(cfg["model"])
        det, _ = from_room_json.convert(json.load(open(model, encoding="utf-8")), verbose=False,
                                        skip=set(cfg.get("detector_skip", [])))
        cache = os.path.join(ROOT, "results", "cache"); os.makedirs(cache, exist_ok=True)
        det_path = os.path.join(cache, "line_fix_detector.json")
        json.dump(det, open(det_path, "w"), indent=2)
        argv = ["--source", "0", "--model", model, "--detector-model", det_path,
                "--calib", _p(calib or cfg["calib"]), "--solver", _p(cfg.get("solver", "code/idan"))]
        if cfg.get("edge_skip"):
            argv += ["--edge-skip"] + list(cfg["edge_skip"])
        for k, v in cfg.get("options", {}).items():
            flag = "--" + k.replace("_", "-")
            if v is True:
                argv.append(flag)
            elif v not in (False, None):
                argv += [flag, str(v)]
        argv += ["--scale", str(scale)] + list(extra)
        a = LZ.build_parser().parse_args(argv)
        a.expect = None
        rm, ef = LZ.load_their(a.solver) if hasattr(LZ, "load_their") else __import__("auto_bootstrap").load_their(a.solver)
        full = rm.RoomModel.load(a.model); their = rm.RoomModel.load(a.model)
        if a.edge_skip:
            keep = [o for o in their.objects if o["name"] not in a.edge_skip]
            their.data = dict(their.data, objects=keep); their.objects = keep
        # --- as in localize.main ---
        bp = []
        for o in full.objects:
            if o.get("appearance") == "brown" and full.kind(o) == "box":
                c = np.array(full.corners(o)); lo, hi = c.min(0), c.max(0)
                g = np.linspace(0.04, 0.96, 12)
                for ax in range(3):
                    for side in (lo[ax], hi[ax]):
                        o1, o2 = [k for k in range(3) if k != ax]
                        U, V = np.meshgrid(lo[o1] + g * (hi[o1] - lo[o1]), lo[o2] + g * (hi[o2] - lo[o2]))
                        P = np.zeros((U.size, 3)); P[:, ax] = side; P[:, o1] = U.ravel(); P[:, o2] = V.ravel()
                        bp.append(P)
        a._brown_pts = np.concatenate(bp) if bp else None
        a._brown_mask, a._brown_img = None, 0.0
        a._room_dims = tuple(float(v) for v in full.room)
        a._boxes = []
        for o in full.objects:
            if full.kind(o) == "box" and not rm.missing_fields(full, o):
                c = np.array(full.corners(o)); a._boxes.append((c.min(0), c.max(0)))
        a._A, a._B, a._lab = ef.model_edges(their)
        if a.room_edges:
            Lr, Wr, Hr = (float(v) for v in full.room)
            P = [(0, 0), (Lr, 0), (Lr, Wr), (0, Wr)]
            ra, rb = [], []
            for i in range(4):
                (x0, y0), (x1, y1) = P[i], P[(i + 1) % 4]
                ra.append([x0, y0, 0.0]); rb.append([x1, y1, 0.0])
                ra.append([x0, y0, 0.0]); rb.append([x0, y0, min(2.2, Hr - 0.2)])
            a._A = np.vstack([a._A, ra]); a._B = np.vstack([a._B, rb])
            a._lab = list(a._lab) + [f"room[{i}]" for i in range(len(ra))]
        a._need_ratio = a.ratio_floor
        a._expect_active = None
        a._gyro_ok = True
        a._banner = 0
        cal = np.load(a.calib, allow_pickle=True)
        self.K0 = np.array(cal["K"], float).reshape(3, 3)
        self.dist = np.array(cal["dist"], float).ravel()
        self.cw, self.ch = int(cal["width"]), int(cal["height"])
        dm = json.load(open(a.detector_model))
        self.room = dm["room"]
        self.a, self.ef, self.their = a, ef, their
        self.ms = []

    def _prep(self, frame):
        a = self.a
        if a.scale != 1.0:
            frame = cv2.resize(frame, None, fx=a.scale, fy=a.scale, interpolation=cv2.INTER_AREA)
        H, W = frame.shape[:2]
        K = D.scale_K(self.K0, (self.cw, self.ch), (W, H)); a._K = K
        a._banner = LZ.banner_height(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))
        if a._banner:
            frame = LZ.hide_banner(frame, a._banner)
        if a._brown_pts is not None and a.colour:
            hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
            a._brown_mask = ((hsv[..., 0] >= 5) & (hsv[..., 0] <= 25) & (hsv[..., 1] >= a.brown_sat)
                             & (hsv[..., 2] >= 35)).astype(np.uint8)
            a._brown_img = float(a._brown_mask.mean())
        segs = LZ.segments(frame, self.ef, a.min_len)
        if a._banner and len(segs):
            segs = segs[np.minimum(segs[:, 1], segs[:, 3]) > a._banner + 6]
        return segs, K, W, H

    def _out(self, fix, mode):
        yaw, pitch = YP.pitch_yaw(fix["R"])
        return {"C": np.asarray(fix["C"], float).ravel(), "R": fix["R"], "yaw": yaw, "pitch": pitch,
                "px": fix["px"], "mode": mode, "edges": len(fix["sup"]), "obj": "lines", "lines": True}

    def step(self, frame, R_prior, C_prior):
        """TRACK: a few cm / degrees from the prior (the frame-to-frame case)."""
        import time
        t0 = time.time()
        a = self.a
        segs, K, W, H = self._prep(frame)
        R = np.asarray(R_prior, float); C = np.asarray(C_prior, float).ravel()
        hist = [{"R": R, "t": -R @ C, "C": C}]
        try:
            fix, mode = LZ.track(hist, segs, self.their, self.ef, self.room, K, self.dist, a, W, H)
        except Exception:
            fix, mode = None, None
        self.ms.append((time.time() - t0) * 1000)
        return None if fix is None else self._out(fix, mode)

    def relocate(self, frame, R_gyro, C_held):
        """Held position + gyro heading, both rough (tens of cm, ~10-25 deg):
        localize.relocalize looks around the gyro's heading from the held place
        and keeps the pose the lines clearly support."""
        import time
        t0 = time.time()
        a = self.a
        segs, K, W, H = self._prep(frame)
        C = np.asarray(C_held, float).ravel(); R = np.asarray(R_gyro, float)
        try:
            fix = LZ.relocalize({"R": R, "t": -R @ C, "C": C}, segs, self.their, self.ef, self.room,
                                K, self.dist, a, W, H, R_hint=R)
        except Exception:
            fix = None
        self.ms.append((time.time() - t0) * 1000)
        return None if fix is None else self._out(fix, "RELOCATE")
