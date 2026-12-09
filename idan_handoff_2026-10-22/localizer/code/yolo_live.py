#!/usr/bin/env python3
"""
yolo_live.py - EXPERIMENT: the drone's position from YOLO, live.

You fly the drone by hand from the phone; this only WATCHES. Nothing is sent
to the phone or the drone.

    python code\\yolo_live.py --repo ..\\DJI-Neo-to-PC-main

    # the same on a recording (to check before flying, or to replay a flight)
    python code\\yolo_live.py --source results\\live\\neo_20261014_000855.mp4

On screen: the camera picture with what YOLO found (boxes, corners), and a
map of the room from above with the drone (dot + heading), its trail, and
where the position came from:
    green   from a whole picture / window / door (best, ~15 cm in tests)
    yellow  from an object cut off at the picture's edge (rougher)
    grey    held: no new position, the last one is shown (up to --hold s)

Looser than yolo_pose.py on purpose (this is to SEE the position): corners may
fit within 8 px, the camera may tilt 40 deg, a cut object may be used for 5 s
after the last position.

Keys: q (or the key with / on it) / Esc / closing the window / Ctrl+C -
stop and save. Saves, in results\\yolo\\:
    live_<time>.mp4 + live_<time>_calib.npz   the raw picture (to replay)
    live_<time>_pose.csv                      every position, with where it came from
"""
from __future__ import annotations
import argparse, csv, json, math, os, signal, sys, threading, time
import numpy as np, cv2

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import yolo_room as YR
import yolo_pose as YP

YP.LIMITS.update(px=8.0, pitch=40.0)          # looser: we want to SEE positions
MAP_SCALE = 110                               # px per metre on the map


class Runner:
    """YOLO + position in the background on the newest frame."""

    def __init__(self, model, K, dist, cat, room, W, H, forget_s, imgsz=640):
        self.m, self.K, self.dist, self.cat, self.room, self.W, self.H = model, K, dist, cat, room, W, H
        self.imgsz = imgsz
        self.forget_s = forget_s
        self.lock = threading.Lock()
        self.job, self.out = None, None
        self.last_C = self.last_R = None
        self.t_last = -1e9
        self.pending = None
        self.ms = []
        self.stop = False
        self.busy = False
        self.cpu = 0.0
        # tiny model only (Pi Zero): follow the last corners instead of running
        # the network every frame; the gyro names the window (no 'bed' in pico)
        self.hint = None                 # callable -> gyro yaw or None (set by the mission)
        self.start_yaw = 180.0           # the mission starts facing the window above the bed
        self.follow, self.followed, self.max_follow = None, 0, 15
        self.rot = None                  # callable -> the gyro's camera rotation now, or None
        self.box = None                  # blackbox.BlackBox: every answer kept for afterwards
        self.mode = ""
        self.n_net = self.n_follow = self.n_pred = 0
        self.level = None                # gimbal pitch (deg): fit x, y, z, heading only (level_pose.py)
        self.prefer_position = False     # name a window by the last position before the gyro heading
        self.max_follow_turn = 8.0       # deg: turned more than this since the last fix -> do not follow
        threading.Thread(target=self._run, daemon=True).start()

    def _level(self, s):
        """Re-fit an answer with the camera level (pitch = self.level, roll 0)."""
        if s is None or self.level is None or "qi" not in s or "Pw" not in s:
            return s
        import level_pose as LV
        out = LV.solve_level(s["qi"], s["Pw"], self.K, self.dist, s["C"], s["yaw"], pitch=self.level)
        if out is None or out[3] > 8.0:
            return s
        C, R, yaw, rms = out
        if not YP.plausible(R, C, self.room):
            return s
        return dict(s, C=C, R=R, yaw=yaw, pitch=float(self.level), px=rms, level=True)

    def _tiny(self, f):
        dets, s = self._tiny_raw(f)
        return dets, self._level(s)

    def _tiny_raw(self, f):
        """tiny_track.py's rule, live: sharpen the last corners on this frame;
        only if that gives no position, run the network. Windows cut by the
        frame edge are not used (40-110 cm with the tiny model, 9 cm whole)."""
        import corner_refine as CR

        def sharpen(dets):
            return [(w, cf, x1, y1, x2, y2, CR.refine(f, YP.order_image(q)) if q is not None else None)
                    for (w, cf, x1, y1, x2, y2, q) in dets]
        s = None
        turning = False
        if callable(self.rot) and self.last_R is not None:
            Rn = self.rot()
            if Rn is not None:
                ang = math.degrees(math.acos(max(-1.0, min(1.0, (np.trace(Rn @ self.last_R.T) - 1) / 2))))
                turning = ang > self.max_follow_turn
        # 09.12 18:25: while turning, followed corners slid off the window onto the bare
        # wall (a false position at 40 s that then misled the gyro naming)
        if self.follow is not None and self.last_C is not None and self.followed < self.max_follow and not turning:
            dets = sharpen(self.follow)
            s = YP.frame_pose(dets, self.K, self.dist, self.cat, self.room, self.W, self.H, self.last_C, self.last_R)
            # 09.12 18:48: followed 0 times - the free fit (z ~0.7) was compared with the
            # LEVEL last position (z ~1.2) and always looked like a 0.5 m jump
            s = self._level(s)
            if s is not None and (s.get("partial") or np.linalg.norm(s["C"] - self.last_C) > 0.4):
                s = None
            if s is not None:
                self.followed += 1; self.n_follow += 1; self.follow = dets
                self.mode = "follow"
                return dets, s
        # nothing to follow: the gyro says where the window must be now (camera
        # held at the last position, turned by the visual gyro) - sharpen there
        R_now = self.rot() if callable(self.rot) else None
        if self.last_C is not None and R_now is not None:
            import tiny_track as TT
            for name, qp in TT.predict_quads(R_now, self.last_C, self.K, self.dist, self.cat, self.room, self.W, self.H):
                q = CR.refine(f, qp)
                d = [("window", 1.0, *q.min(0), *q.max(0), q)]
                s = YP.frame_pose(d, self.K, self.dist, self.cat, self.room, self.W, self.H, self.last_C, R_now,
                                  yaw_hint=YP.pitch_yaw(R_now)[0])
                s = self._level(s)
                if s is not None and not s.get("partial") and np.linalg.norm(s["C"] - self.last_C) < 0.4:
                    self.follow, self.followed = d, 1
                    self.n_pred += 1
                    self.mode = "gyro"
                    return d, s
        self.followed = 0; self.n_net += 1
        self.mode = "network"
        dets = sharpen(self.m.detect(f))
        h = self.hint() if callable(self.hint) else None
        if self.prefer_position and self.last_C is not None:
            h = None        # turning in place: the place is known; the heading may have drifted
        if h is None and self.last_C is None:
            h = self.start_yaw
        s = YP.frame_pose(dets, self.K, self.dist, self.cat, self.room, self.W, self.H,
                          self.last_C, self.last_R, yaw_hint=h)
        if s is not None and s.get("partial"):
            s = None
        self.follow = dets if s is not None else None
        return dets, s

    def give(self, n, f):
        with self.lock:
            self.job = (n, f)

    def take(self):
        with self.lock:
            return self.out

    def _run(self):
        c0 = time.thread_time()
        while not self.stop:
            self.cpu = time.thread_time() - c0
            with self.lock:
                job, self.job = self.job, None
            if job is None:
                time.sleep(0.003)
                continue
            n, f = job
            self.busy = True
            t0 = time.time()
            if time.time() - self.t_last > self.forget_s:
                self.last_C = self.last_R = None
                self.follow = None
            if hasattr(self.m, "detect"):
                dets, s = self._tiny(f)
            else:
                r = self.m.predict(f, imgsz=self.imgsz, conf=0.15, verbose=False)[0]
                polys = r.masks.xy if r.masks is not None else None
                dets = []
                for i, b in enumerate(r.boxes):
                    w = r.names[int(b.cls[0])]
                    x1, y1, x2, y2 = (float(v) for v in b.xyxy[0])
                    q = YR.corners_of(polys[i]) if polys is not None and w in YR.FLAT else None
                    dets.append((w, float(b.conf[0]), x1, y1, x2, y2, q))
                s = YP.frame_pose(dets, self.K, self.dist, self.cat, self.room, self.W, self.H,
                                  self.last_C, self.last_R)
            if s is not None and self.last_C is not None and np.linalg.norm(s["C"] - self.last_C) > 0.8:
                # a jump of more than 80 cm since the last position: believe it
                # only when the next answer agrees with it (no single-frame jumps)
                if self.pending is not None and np.linalg.norm(s["C"] - self.pending) < 0.3:
                    self.pending = None
                else:
                    self.pending, s = s["C"], None
            elif s is not None:
                self.pending = None
            if s is not None:
                self.last_C, self.last_R, self.t_last = s["C"], s["R"], time.time()
            self.ms.append((time.time() - t0) * 1000)
            if self.box is not None:
                try:
                    self.box.answer(n, f, dets, s, self.mode or "yoloe", self.ms[-1])
                except Exception as e:
                    print(f"  (black box: {e})")
            with self.lock:
                self.out = (n, dets, s, time.time())
            self.busy = False


def room_map(room_json, room, trail, cur, held):
    """The room from above: walls, the named objects, the trail, the drone."""
    L, W = room[0], room[1]
    m = 30
    img = np.full((int(W * MAP_SCALE) + 2 * m, int(L * MAP_SCALE) + 2 * m, 3), 24, np.uint8)

    def P(x, y):                              # x right, y up on the map
        return int(m + x * MAP_SCALE), int(m + (W - y) * MAP_SCALE)
    cv2.rectangle(img, P(0, W), P(L, 0), (200, 200, 200), 2)
    for o in room_json.get("objects", []):
        nm = o.get("name", "")
        if o.get("kind") == "box" and "at_m" in o:
            x, y = o["at_m"][0], o["at_m"][1]; sx, sy = o["size_m"][0], o["size_m"][1]
            cv2.rectangle(img, P(x, y + sy), P(x + sx, y), (90, 90, 90), 1)
            if nm in ("bed", "wardrobe"):
                cv2.putText(img, nm, P(x + 0.05, y + sy / 2), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (130, 130, 130), 1)
    for nm, col in (("window", (0, 160, 0)), ("window above bed", (0, 160, 0)), ("picture", (58, 96, 224)),
                    ("door", (0, 138, 184))):
        o = next((q for q in room_json.get("objects", []) if q.get("name") == nm), None)
        if o is None:
            continue
        if "corners_m" in o:
            c = np.array(o["corners_m"], float)
        else:
            u, w_ = o["u_m"], o["w_m"]
            wall = o["on"]
            c = {"x0": np.array([[0, u, 0], [0, u + w_, 0]]), "y0": np.array([[u, 0, 0], [u + w_, 0, 0]]),
                 "xL": np.array([[L, u, 0], [L, u + w_, 0]]), "yW": np.array([[u, W, 0], [u + w_, W, 0]])}[wall]
        a_, b_ = c[:, :2].min(0), c[:, :2].max(0)
        cv2.line(img, P(*a_), P(*b_), col, 5)
    for i in range(1, len(trail)):
        cv2.line(img, P(*trail[i - 1][:2]), P(*trail[i][:2]), (110, 110, 110), 1, cv2.LINE_AA)
    if cur is not None:
        C, yaw, src = cur
        col = (128, 128, 128) if held else ((0, 200, 255) if src == "cut" else (0, 220, 0))
        cv2.circle(img, P(C[0], C[1]), 7, col, -1, cv2.LINE_AA)
        e = (C[0] + 0.35 * math.cos(math.radians(yaw)), C[1] + 0.35 * math.sin(math.radians(yaw)))
        cv2.arrowedLine(img, P(C[0], C[1]), P(*e), col, 2, cv2.LINE_AA, tipLength=0.3)
    return img


def frames_video(path):
    cap = cv2.VideoCapture(path)
    n = 0
    while True:
        ok, f = cap.read()
        if not ok:
            return
        n += 1
        yield n, f
        time.sleep(1 / 30)                    # play at the recording's speed


def frames_phone(repo, device, rect, cut):
    from neo_live import Phone
    phone = Phone(repo, device)
    phone.wait_first()
    n = 0
    try:
        while True:
            f = phone.new_frame(2.0)
            if f is None:
                continue
            ux, uy, uw, uh = cut
            n += 1
            yield n, f[uy:uy + uh, ux:ux + uw].copy()
    finally:
        phone.close()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--repo", help="LIVE: the DJI-Neo-to-PC folder")
    src.add_argument("--source", help="a recording (its _calib.npz must be next to it)")
    ap.add_argument("--device", default=None)
    ap.add_argument("--video-rect", type=int, nargs=4, default=[0, 229, 1080, 608], metavar=("X", "Y", "W", "H"),
                    help="where the camera picture is on the phone screen (default: Elhar's phone, upright)")
    ap.add_argument("--base-calib", default=os.path.join(ROOT, "calib", "neo_phone_mirror_elhar.npz"))
    ap.add_argument("--model", default=os.path.join(ROOT, "models", "elhar_room", "room.json"))
    ap.add_argument("--hold", type=float, default=2.0, help="seconds to show the last position when there is no new one")
    ap.add_argument("--forget", type=float, default=5.0, help="seconds a position is used to read cut-off objects")
    ap.add_argument("--imgsz", type=int, default=640,
                    help="YOLO input size. 480: ~2x faster, misses some windows (tested: 16 vs 23 of 48 frames)")
    ap.add_argument("--no-record", action="store_true")
    a = ap.parse_args()

    cat, room = YP.load_room(a.model)
    room_json = json.load(open(a.model, encoding="utf-8"))
    stamp = time.strftime("%Y%m%d_%H%M%S")
    out_dir = os.path.join(ROOT, "results", "yolo")
    os.makedirs(out_dir, exist_ok=True)
    base_name = os.path.join(out_dir, f"live_{stamp}")

    if a.source:
        z = np.load(os.path.splitext(a.source)[0] + "_calib.npz")
        K, dist = np.array(z["K"], float), np.array(z["dist"], float).ravel()
        W, H = int(z["width"]), int(z["height"])
        frames = frames_video(a.source)
        a.no_record = True
        base_name = os.path.join(out_dir, "replay_" + os.path.splitext(os.path.basename(a.source))[0])
    else:
        from neo_live import derive_K
        base = dict(np.load(a.base_calib, allow_pickle=True))
        K, use, _s = derive_K(base, tuple(a.video_rect), (0.0, 0.12, 0.10, 0.02))   # same crop as neo_live
        dist = np.array(base["dist"], float).ravel()
        W, H = use[2], use[3]
        print(f"  camera picture {tuple(a.video_rect)}, used {use}, fx {K[0, 0]:.0f}")
        if not a.no_record:
            np.savez(base_name + "_calib.npz", K=K, dist=dist, width=W, height=H, rms=base.get("rms", np.nan),
                     note="yolo_live.py, same crop as neo_live.py")
        frames = frames_phone(a.repo, a.device, a.video_rect, use)

    model = YR.load_model("yoloe_room.pt", YR.WORDS, a.imgsz, custom_words=False)
    run = Runner(model, K, dist, cat, room, W, H, a.forget, a.imgsz)

    stop = [False]
    signal.signal(signal.SIGINT, lambda *_: stop.__setitem__(0, True))
    writer, rows, trail, last_out = None, [], [], None
    cur, t_cur = None, -1e9
    WIN = "YOLO position - EXPERIMENT (q to stop)"
    shown = False
    try:
        for n, f in frames:
            if stop[0]:
                break
            if not a.no_record:
                if writer is None:
                    writer = cv2.VideoWriter(base_name + ".mp4", cv2.VideoWriter_fourcc(*"mp4v"), 30.0,
                                             (f.shape[1], f.shape[0]))
                writer.write(f)
            run.give(n, f)
            out = run.take()
            dets = []
            if out is not None:
                rn, dets, s, t_s = out
                if out is not last_out:
                    last_out = out
                    if s is not None:
                        src_ = "cut" if s.get("partial") else "whole"
                        cur, t_cur = (s["C"], s["yaw"], src_), t_s
                        trail = (trail + [s["C"]])[-300:]
                        rows.append([rn, round(time.time(), 2), s["obj"], src_, *np.round(s["C"], 3),
                                     round(s["yaw"], 1), round(s["pitch"], 1), round(s["px"], 2)])
            held = time.time() - t_cur
            show = cur if held <= a.hold else None
            vis = f.copy()
            YR.draw(vis, dets, YR.WORDS, stale=False)
            if show is not None:
                C, yaw, src_ = show
                txt = f"x {C[0]:.2f}  y {C[1]:.2f}  z {C[2]:.2f} m   heading {yaw:.0f}"
                txt += f"   ({'held %.1f s' % held if held > 0.3 else src_})"
                col = (128, 128, 128) if held > 0.3 else ((0, 200, 255) if src_ == "cut" else (0, 220, 0))
            else:
                txt, col = "no position", (80, 80, 255)
            cv2.putText(vis, txt, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 0, 0), 4, cv2.LINE_AA)
            cv2.putText(vis, txt, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.75, col, 2, cv2.LINE_AA)
            ms = np.median(run.ms[-20:]) if run.ms else 0
            cv2.putText(vis, f"YOLO {ms:.0f} ms", (10, vis.shape[0] - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                        (255, 255, 255), 2, cv2.LINE_AA)
            mp = room_map(room_json, room, trail, show, held > 0.3)
            hh = max(vis.shape[0], mp.shape[0])
            canvas = np.full((hh, vis.shape[1] + mp.shape[1], 3), 18, np.uint8)
            canvas[:vis.shape[0], :vis.shape[1]] = vis
            canvas[:mp.shape[0], vis.shape[1]:] = mp
            cv2.imshow(WIN, canvas)
            shown = True
            k = cv2.waitKey(1)
            if k != -1 and (k & 0xFF) in (ord("q"), ord("Q"), ord("/"), 27):
                break
            try:
                if cv2.getWindowProperty(WIN, cv2.WND_PROP_VISIBLE) < 1:
                    break
            except cv2.error:
                break
    finally:
        run.stop = True
        if writer is not None:
            writer.release()
        if shown:
            cv2.destroyAllWindows()
        with open(base_name + "_pose.csv", "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["frame", "time", "object", "from", "x", "y", "z", "yaw", "pitch", "px"])
            w.writerows(rows)
        nw = sum(1 for r in rows if r[3] == "whole")
        print(f"\n  {len(run.ms)} YOLO runs (median {np.median(run.ms) if run.ms else 0:.0f} ms), "
              f"{len(rows)} positions ({nw} from whole objects, {len(rows) - nw} from cut ones)")
        print(f"  saved {base_name}_pose.csv" + ("" if a.no_record else f"\n        {base_name}.mp4 (+ _calib.npz)"))


if __name__ == "__main__":
    main()
