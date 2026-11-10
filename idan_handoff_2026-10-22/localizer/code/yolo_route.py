#!/usr/bin/env python3
"""
yolo_route.py - Elhar's route, flown by what YOLO recognises.

    python code\\yolo_route.py --repo ..\\DJI-Neo-to-PC-main --dry   # nothing sent
    python code\\yolo_route.py --repo ..\\DJI-Neo-to-PC-main

  t  take off (DJI's button), then 2.5 s of only UP
  g  straight ahead a little
     -> turn right until the PICTURE  -> half a metre towards it
     -> turn right until the WARDROBE -> half a metre towards it
     -> turn right until a WINDOW (the side one) -> half a metre towards it
     -> turn right until the WINDOW ABOVE THE BED (bed under it)
     -> half a metre towards it -> land on the bed
  "Half a metre" is measured by the YOLO position; it never comes closer than
  0.7 m to the picture / wardrobe / side window (1.2 m to the window above the
  bed, so it lands on the bed) by the position. Not moving: it pushes harder
  (up to 0.45).
  h  STOP (hover)     l  land here     q  quit

Turning is to the RIGHT in short steps with a still moment between them, so
YOLO gets a sharp picture; something counts as seen in 2 of the last 3
looks. Forward is in short pushes, keeping the thing in the middle of the
picture, and stops early when it fills the picture. No full turn finds it:
hover. Saves results\\yolo\\fly_<time>.mp4 (+ _calib.npz) and fly_<time>_log.csv.
"""
from __future__ import annotations
import argparse, csv, json, math, os, signal, sys, threading, time
import numpy as np, cv2

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import yolo_room as YR
import yolo_pose as YP
import yolo_live as YL

YP.LIMITS.update(px=8.0, pitch=40.0)

HEB = {"א": "t", "ע": "g", "י": "h", "ך": "l", "/": "q"}


def wrap(d):
    return (d + 180.0) % 360.0 - 180.0


class Heading:
    """YOLO heading (a few times a second, late by its own run time) carried
    forward by the visual gyro (every frame)."""

    def __init__(self):
        self.lock = threading.Lock()
        self.acc = np.eye(3)           # all gyro rotations since the start
        self.snap = {}                 # frame no -> acc when that frame went to YOLO
        self.R_base, self.acc_base = None, None
        self.gyro_seen = 0.0

    def add(self, Rd):
        with self.lock:
            if Rd is not None:
                self.acc = Rd @ self.acc
                self.gyro_seen = time.time()

    def mark(self, n):
        with self.lock:
            self.snap[n] = self.acc.copy()
            if len(self.snap) > 200:
                for k in sorted(self.snap)[:100]:
                    del self.snap[k]

    def fix(self, n, R):
        with self.lock:
            s = self.snap.get(n)
            # the camera turned since frame n went to YOLO: carry the answer forward
            self.R_base = (self.acc @ s.T @ R) if s is not None else R
            self.acc_base = self.acc.copy()

    def R(self):
        with self.lock:
            if self.R_base is None:
                return None
            return self.acc @ self.acc_base.T @ self.R_base

    def yaw(self):
        R = self.R()
        return None if R is None else YP.pitch_yaw(R)[0]


class Mission:
    """Elhar's route, by what YOLO NAMES (no positions needed):
      t: take off, then 2.5 s of only UP
      g: 1. straight ahead a little
         2. turn right until the PICTURE is seen  -> forward a little towards it
         3. turn right until the WARDROBE is seen -> forward a little
         4. turn right until a WINDOW is seen (the side one: the first window
            after the wardrobe)                   -> forward a little
         5. turn right until the WINDOW ABOVE THE BED (the bed under it)
                                                  -> forward a little -> land"""

    STAGES = [("picture frame", "the picture"), ("wardrobe", "the wardrobe"),
              ("window", "the side window"), ("window", "the window above the bed")]

    def __init__(self, sticks, head, speed=0.3, up_stick=0.12, up_s=2.5, straight_s=1.5, fwd_s=1.2, step_m=0.5):
        self.s, self.head = sticks, head
        self.speed, self.up_stick, self.up_s = speed, up_stick, up_s
        self.straight_s, self.fwd_s, self.step_m = straight_s, fwd_s, step_m
        self.lock = threading.Lock()
        self.state, self.msg = "IDLE", "on the ground / hovering. t take off, g go"
        self.dets, self.t_dets, self.W = [], 0.0, 950
        self.hits = []                  # recent (time, found box) for the object looked for
        self.C, self.t_C = None, 0.0
        self.scan = []
        self.cmd = (0.0, 0.0, 0.0)
        self.stop = False
        self.busy = None
        self.t_state = time.time()
        threading.Thread(target=self._loop, daemon=True).start()

    # ── input ──
    def on_position(self, C):
        now = time.time()
        with self.lock:
            self.buf = [(t, c) for t, c in getattr(self, "buf", []) if now - t < 1.0] + [(now, np.array(C, float))]
            self.C, self.t_C = np.median(np.array([c for _, c in self.buf]), axis=0), now

    def pos(self, age=1.0):
        """The position (median of the last second of YOLO answers), or None."""
        with self.lock:
            return None if self.C is None or time.time() - self.t_C > age else self.C.copy()

    def on_dets(self, dets, W):
        with self.lock:
            self.dets, self.t_dets, self.W = list(dets), time.time(), W

    def on_key(self, k):
        c = chr(k).lower() if 0 <= k < 0x110000 else ""
        c = HEB.get(c, c)
        if c not in ("t", "g", "h", "l", "q"):
            return
        print(f"  [fly] key {c}")
        if c == "h":
            self.set("IDLE", "STOP (h): hovering, sticks released")
        elif c == "t":
            if self.busy is not None and self.busy.is_alive():
                return
            self.set("IDLE", "taking off...")
            self.busy = threading.Thread(target=YL_bg, args=(self._takeoff,), daemon=True)
            self.busy.start()
        elif c == "g":
            self.set("GO", "go")
        elif c == "l":
            self.land("l pressed")
        elif c == "q":
            self.close()

    def set(self, state, msg):
        with self.lock:
            self.state, self.msg = state, msg
            self.t_state = time.time()
        if state == "IDLE":
            self.s.zero()
        print(f"  [fly] {state}: {msg}")

    def land(self, why):
        self.set("LAND", f"landing ({why}) - h stops it")
        threading.Thread(target=YL_bg, args=(self.s.land,), daemon=True).start()

    def close(self):
        self.stop = True
        try:
            self.s.zero()
        except Exception:
            pass

    def alive(self):
        with self.lock:
            return not self.stop and self.state == "GO"

    # ── actions ──
    def _takeoff(self):
        self.s.takeoff()
        waited = self.s.wait(4.0) if hasattr(self.s, "wait") else (time.sleep(4.0) or True)
        if waited:
            self.msg = f"up {self.up_s:.1f} s (stick {self.up_stick:.2f})"
            print(f"  [fly] {self.msg}")
            self.s.vertical(self.up_stick, self.up_s)
        self.msg = "in the air - g to go"
        print(f"  [fly] {self.msg}")

    def push(self, rcw=0.0, bf=0.0, secs=0.4):
        self.cmd = (rcw, 0.0, bf)
        self.s.move(rcw=rcw, bf=bf)
        time.sleep(secs)
        self.s.move(0, 0, 0, 0)
        self.cmd = (0.0, 0.0, 0.0)

    def find(self, word, side_window=None):
        """The best box of `word` in the newest YOLO answer (<0.6 s old), or None.
        side_window True: a window WITHOUT the bed under it; False: WITH it."""
        with self.lock:
            dets, t, W = self.dets, self.t_dets, self.W
        if time.time() - t > 0.6:
            return None
        best = None
        for d in dets:
            w, cf, x1, y1, x2, y2 = d[:6]
            if w != word or cf < (0.3 if word == "picture frame" else 0.18):
                continue
            if side_window is not None:
                under = YP.bed_under((x1, y1, x2, y2), dets)
                if side_window == under:
                    continue
            if best is None or cf > best[1]:
                best = d
        return best

    def gyro_now(self):
        with self.head.lock:
            return self.head.acc.copy()

    @staticmethod
    def step_deg(R_prev, R_now):
        """How far the camera turned between two gyro readings (degrees)."""
        R = R_now @ R_prev.T
        return abs(math.degrees(math.atan2(R[0, 2], R[2, 2])))

    def turn_until(self, word, label, side_window=None, min_turn=0.0):
        """Turn right in short steps (so YOLO gets a sharp picture between
        them) until `word` is seen in 2 of the last 3 looks. Gives up after
        a full turn and a bit (gyro) or 60 s."""
        t0 = time.time()
        R_prev, ang = self.gyro_now(), 0.0
        looks = []
        while self.alive():
            R_now = self.gyro_now()
            ang += self.step_deg(R_prev, R_now)
            R_prev = R_now
            box = self.find(word, side_window) if ang >= min_turn else None
            looks = (looks + [box is not None])[-3:]
            if sum(looks) >= 2 and box is not None:
                self.msg = f"{label} seen (turned {ang:.0f} deg)"
                print(f"  [fly] {self.msg}")
                return box
            if ang > 420 or time.time() - t0 > 60:
                self.set("IDLE", f"turned all the way around and did not see {label} - hovering")
                return None
            self.msg = f"turning right, looking for {label} (turned {ang:.0f} deg)"
            self.push(rcw=0.3, secs=0.35)
            time.sleep(0.45)                       # still: a sharp picture for YOLO
        return None

    # how close it may come to each thing, from its POSITION (metres to that
    # wall). The window above the bed: stop over the bed, not at the window.
    GAP = {"the picture": (lambda C: 2.7 - C[1], 0.7), "the wardrobe": (lambda C: 3.14 - C[0], 0.7),
           "the side window": (lambda C: C[1], 0.7), "the window above the bed": (lambda C: C[0], 1.2)}

    def towards(self, word, label, side_window=None):
        """About half a metre towards it (by the position), keeping it in the
        middle of the picture. Never closer than GAP to it by the position, and
        stops if it fills the picture. If the drone does not move, push harder."""
        gap_of, min_gap = self.GAP[label]
        start = self.pos()
        used, best_moved, stuck = 0.0, 0.0, 0
        while self.alive():
            C = self.pos()
            if C is not None:
                if gap_of(C) < min_gap:
                    self.msg = f"{label}: close enough by the position ({gap_of(C):.2f} m)"
                    print(f"  [fly] {self.msg}")
                    break
                if start is None:
                    start = C
                moved = float(np.hypot(*(C[:2] - start[:2])))
                if moved >= self.step_m:
                    self.msg = f"{label}: moved {moved:.2f} m"
                    print(f"  [fly] {self.msg}")
                    break
                if moved < best_moved + 0.03:
                    stuck += 1
                    if stuck >= 3 and self.speed < 0.45:
                        self.speed = round(min(0.45, self.speed + 0.05), 2)
                        stuck = 0
                        print(f"  [fly] not moving - forward stick up to {self.speed:.2f}")
                else:
                    best_moved, stuck = moved, 0
            if (start is None and used >= self.fwd_s) or used >= 8.0:
                self.msg = f"{label}: no position to measure by - {used:.1f} s forward"
                print(f"  [fly] {self.msg}")
                break
            box = self.find(word, side_window)
            rcw = 0.0
            if box is not None:
                with self.lock:
                    W = self.W
                cx, bw = (box[2] + box[4]) / 2, box[4] - box[2]
                if bw > 0.6 * W:
                    self.msg = f"{label} fills the picture - close enough"
                    print(f"  [fly] {self.msg}")
                    break
                off = (cx - W / 2) / (W / 2)               # -1 left .. +1 right
                rcw = float(np.clip(0.3 * off, -0.2, 0.2)) if abs(off) > 0.2 else 0.0
            self.msg = (f"forward towards {label}: " + ("no position" if C is None else
                        f"moved {float(np.hypot(*(C[:2] - start[:2]))):.2f}/{self.step_m} m, gap {gap_of(C):.2f} m")
                        + f"  (stick {self.speed:.2f})")
            self.push(rcw=rcw, bf=self.speed, secs=0.4)
            used += 0.4
            time.sleep(0.5)                       # a new position after the push
        return self.alive()

    def _loop(self):
        while not self.stop:
            time.sleep(0.1)
            with self.lock:
                st = self.state
            if st != "GO":
                continue
            try:
                self.route()
            except Exception as ex:
                print(f"  [fly] error {ex!r} - hovering")
                try:
                    self.s.zero()
                except Exception:
                    pass
                with self.lock:
                    self.state, self.msg = "IDLE", f"error: {ex}"

    def route(self):
        self.msg = "straight ahead"
        print(f"  [fly] straight ahead {self.straight_s:.1f} s")
        self.push(bf=self.speed, secs=self.straight_s)
        if not self.alive():
            return
        time.sleep(0.8)
        side = [None, None, True, False]
        min_turn = [0.0, 30.0, 30.0, 45.0]           # do not take the same thing twice
        for i, (word, label) in enumerate(self.STAGES):
            if not self.alive():
                return
            if self.turn_until(word, label, side[i], min_turn[i]) is None:
                return
            if not self.towards(word, label, side[i]):
                return
        if self.alive():
            self.land("over the bed")


def YL_bg(fn, *args):
    try:
        fn(*args)
    except Exception as e:
        print(f"  [fly] {getattr(fn, '__name__', 'action')} failed: {e!r}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--repo", help="the DJI-Neo-to-PC folder")
    src.add_argument("--source", help="TEST on a recording (always dry)")
    ap.add_argument("--dry", action="store_true", help="print the stick commands, send nothing")
    ap.add_argument("--device", default=None)
    ap.add_argument("--video-rect", type=int, nargs=4, default=[0, 229, 1080, 608])
    ap.add_argument("--base-calib", default=os.path.join(ROOT, "calib", "neo_phone_mirror_elhar.npz"))
    ap.add_argument("--model", default=os.path.join(ROOT, "models", "elhar_room", "room.json"))
    ap.add_argument("--imgsz", type=int, default=544, help="YOLO input size (544: ~1.7x faster than 640, tested)")
    ap.add_argument("--speed", type=float, default=0.3, help="stick push forward")
    ap.add_argument("--up-s", type=float, default=2.5, help="after t: seconds of only up")
    ap.add_argument("--up-stick", type=float, default=0.12,
                    help="how hard up (20.10: 0.4 for 1 s was ~1 m, so 0.12 for 2.5 s is about +0.75 m)")
    ap.add_argument("--straight-s", type=float, default=1.5, help="seconds straight ahead at the start")
    ap.add_argument("--step", type=float, default=0.5, help="metres towards each thing (by the position)")
    ap.add_argument("--forward-s", type=float, default=1.2, help="seconds forward when there is no position to measure by")
    a = ap.parse_args()

    import localize as LZ, detect_rects as D
    from neo_fly import Sticks, DrySticks
    cat, room = YP.load_room(a.model)
    room_json = json.load(open(a.model, encoding="utf-8"))
    stamp = time.strftime("%Y%m%d_%H%M%S")
    out = os.path.join(ROOT, "results", "yolo", f"fly_{stamp}")
    os.makedirs(os.path.dirname(out), exist_ok=True)

    head = Heading()
    if a.source:
        z = np.load(os.path.splitext(a.source)[0] + "_calib.npz")
        K, dist = np.array(z["K"], float), np.array(z["dist"], float).ravel()
        W, H = int(z["width"]), int(z["height"])
        vid = cv2.VideoCapture(a.source)
        cap = None
        sticks = DrySticks()
    else:
        from neo_live import Phone, NeoCapture, derive_K
        base = dict(np.load(a.base_calib, allow_pickle=True))
        K, use, _s = derive_K(base, tuple(a.video_rect), (0.0, 0.12, 0.10, 0.02))
        dist = np.array(base["dist"], float).ravel()
        W, H = use[2], use[3]
        np.savez(out + "_calib.npz", K=K, dist=dist, width=W, height=H, rms=base.get("rms", np.nan),
                 note="yolo_fly.py, same crop as neo_live.py")
        phone = Phone(a.repo, a.device)
        phone.wait_first()
        if a.dry:
            sticks = DrySticks()
        else:
            p = os.path.join(ROOT, "configs", "neo_sticks.json")
            if not os.path.exists(p):
                sys.exit("no stick positions yet - run once: python code\\neo_live.py --repo ..\\DJI-Neo-to-PC-main --stick-setup")
            cfg = json.load(open(p))
            f0 = phone.latest()
            if list(cfg.get("screen", [])) != [f0.shape[1], f0.shape[0]]:
                sys.exit(f"phone screen {f0.shape[1]}x{f0.shape[0]} but sticks set up on {cfg.get('screen')}")
            sticks = Sticks(phone.dev, cfg)
        cap = NeoCapture(phone, use, out + ".mp4")
        cap.gyro_K = D.scale_K(K, (W, H), (W // 4, H // 4))

    model = YR.load_model("yoloe_room.pt", YR.WORDS, a.imgsz, custom_words=False)
    run = YL.Runner(model, K, dist, cat, room, W, H, 5.0, a.imgsz)
    pilot = Mission(sticks, head, speed=a.speed, up_stick=a.up_stick, up_s=a.up_s,
                    straight_s=a.straight_s, fwd_s=a.forward_s, step_m=a.step)
    run.hint = head.yaw                             # the gyro tells the two windows apart
    LZ.HOOKS["key"] = pilot.on_key                  # keys typed in the terminal
    print(f"  {'DRY RUN - nothing is sent to the drone. ' if (a.dry or a.source) else ''}"
          "t take off, g mission, h STOP, l land, q quit")

    stop = [False]
    signal.signal(signal.SIGINT, lambda *_: stop.__setitem__(0, True))
    WIN = "YOLO ROUTE  (h = STOP)"
    trail, last_out, n = [], None, 0
    small_prev = None
    logw = open(out + "_log.csv", "w", newline="")
    lg = csv.writer(logw)
    lg.writerow(["time", "frame", "state", "x", "y", "z", "yolo_yaw", "heading", "pos_age", "rcw", "lr", "bf", "object", "msg"])
    try:
        while not stop[0] and not pilot.stop:
            if cap is not None:
                ok, f = cap.read()
                if not ok or getattr(cap, "stop_requested", False):
                    break
                head.add(cap.take_rotation())
            else:
                ok, f = vid.read()
                if not ok:
                    break
                g = cv2.resize(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY), (W // 4, H // 4), interpolation=cv2.INTER_AREA)
                if small_prev is not None:
                    try:
                        head.add(LZ.gyro_step(small_prev, g, D.scale_K(K, (W, H), (W // 4, H // 4))))
                    except Exception:
                        pass
                small_prev = g
                time.sleep(1 / 30)
            n += 1
            head.mark(n)
            run.give(n, f)
            o = run.take()
            dets, obj = [], ""
            if o is not None:
                rn, dets, s, _t = o
                if o is not last_out:
                    last_out = o
                    pilot.on_dets(dets, W)
                    if s is not None:
                        head.fix(rn, s["R"])
                        pilot.on_position(s["C"])
                        trail = (trail + [s["C"]])[-300:]
                        obj = s["obj"] + (" cut" if s.get("partial") else "")
            with pilot.lock:
                C, t_C, st, msg = pilot.C, pilot.t_C, pilot.state, pilot.msg
            yaw = head.yaw()
            age = time.time() - t_C if C is not None else None
            lg.writerow([round(time.time(), 2), n, st, *(np.round(C, 3) if C is not None else ["", "", ""]),
                         round(s["yaw"], 1) if (o is not None and o[2] is not None) else "",
                         "" if yaw is None else round(yaw, 1), "" if age is None else round(age, 2),
                         *[round(v, 2) for v in pilot.cmd], obj, msg])
            # ── screen ──
            vis = f.copy()
            YR.draw(vis, dets, YR.WORDS, stale=False)
            col = {"IDLE": (200, 200, 200), "LAND": (0, 200, 255)}.get(st, (0, 230, 0))
            for i, (txt, c_) in enumerate([(f"{st}: {msg}", col),
                                           (("no position" if C is None else
                                             f"x {C[0]:.2f}  y {C[1]:.2f}  z {C[2]:.2f}  ({age:.1f} s old)")
                                            + ("" if yaw is None else f"   heading {yaw:.0f}"), (255, 255, 255)),
                                           ("t take off   g mission   h STOP   l land   q quit", (170, 170, 170))]):
                cv2.putText(vis, txt, (10, 28 + 26 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 4, cv2.LINE_AA)
                cv2.putText(vis, txt, (10, 28 + 26 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.6, c_, 2, cv2.LINE_AA)
            cur = None if C is None or yaw is None else (C, yaw, "whole")
            mp = YL.room_map(room_json, room, trail, cur, age is not None and age > 0.8)
            P = lambda x, y: (int(30 + x * YL.MAP_SCALE), int(30 + (room[1] - y) * YL.MAP_SCALE))
            hh = max(vis.shape[0], mp.shape[0])
            canvas = np.full((hh, vis.shape[1] + mp.shape[1], 3), 18, np.uint8)
            canvas[:vis.shape[0], :vis.shape[1]] = vis
            canvas[:mp.shape[0], vis.shape[1]:] = mp
            cv2.imshow(WIN, canvas)
            k = cv2.waitKey(1)
            if k != -1:
                kk = k & 0xFF if k < 256 else k
                if 0xE0 <= kk <= 0xFA:
                    kk = ord(bytes([kk]).decode("cp1255"))
                pilot.on_key(kk)
                if HEB.get(chr(kk), chr(kk).lower() if kk < 0x110000 else "") in ("q",) or kk == 27:
                    break
            try:
                if cv2.getWindowProperty(WIN, cv2.WND_PROP_VISIBLE) < 1:
                    break
            except cv2.error:
                break
    finally:
        pilot.close()
        run.stop = True
        logw.close()
        if cap is not None:
            cap.stop = True
            cap.release()
        cv2.destroyAllWindows()
        print(f"\n  sticks released. saved {out}_log.csv" + ("" if a.source else f", {out}.mp4"))


if __name__ == "__main__":
    main()
