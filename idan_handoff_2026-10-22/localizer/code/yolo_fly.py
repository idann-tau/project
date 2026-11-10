#!/usr/bin/env python3
"""
yolo_fly.py - TEST FLIGHT flown by the YOLO position.

    python code\\yolo_fly.py --repo ..\\DJI-Neo-to-PC-main --dry     # nothing sent to the drone
    python code\\yolo_fly.py --repo ..\\DJI-Neo-to-PC-main           # flies

The mission (key g, once the drone is in the air):
  1. find the position (hover; if nothing is recognised for 3 s, turn slowly)
  2. measure which way the yaw stick turns (a short turn, read by the gyro)
  3. a square with a RIGHT turn at every corner (seen from above, x along
     the wardrobe side, y towards the door), start near A (2.6, 0.9):
        facing 180 (window above the bed) forward to B (1.9, 0.9)
        turn right, facing  90 (picture, door)  forward to C (1.9, 1.8)
        turn right, facing   0 (wardrobe)       forward to D (2.6, 1.8)
        turn right, facing -90 (side window)    forward to A (2.6, 0.9)
     Facing the wardrobe YOLO has nothing to read: the drone goes on by dead
     reckoning (last position + pulses x the speed learned so far), at most
     --blind m. --no-turns: slide around the square facing the window instead.
  4. turn to the window, over the bed (1.5, 1.3), then down until it lands

How it moves: short stick pulses (--pulse s, at most --max-stick), then it
stops and waits for a NEW position before the next pulse. No position for
2 s: it hovers and waits. Outside the safe box: it hovers and stops the
mission. Height is never changed (DJI holds it) - only when landing.

Heading between YOLO positions comes from the visual gyro (every frame).

Keys (window, or the terminal; Hebrew keyboard works too):
    t   take off (DJI Fly's take-off button)       g   start the mission
    h   STOP: hover, sticks released                l   land here (stick down)
    q   quit (sticks released first)
Saves results\\yolo\\fly_<time>.mp4 (+ _calib.npz) and fly_<time>_log.csv.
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

# (corner, heading on the way there). Headings: 180 = facing the window above
# the bed, 90 = the picture/door wall, 0 = the wardrobe, -90 = the side window.
# Each corner is a RIGHT turn (180 -> 90 -> 0 -> -90 -> 180).
# The blind leg (facing the wardrobe, x 3.14) ends at x 2.6: dead reckoning with
# the speed off by 1.5x still stops short of the wardrobe (simulated: 2.94 at worst).
LEGS_TURN = [((1.9, 0.9), 180.0), ((1.9, 1.8), 90.0), ((2.6, 1.8), 0.0), ((2.6, 0.9), -90.0)]
# --no-turns: the same square, the camera always facing the window above the bed
LEGS_SLIDE = [((1.9, 0.9), 180.0), ((1.9, 1.8), 180.0), ((2.6, 1.8), 180.0), ((2.6, 0.9), 180.0)]
SQUARE = [(2.6, 0.9)] + [c for c, _ in LEGS_TURN]
BED = (1.5, 1.3)
FENCE = (1.2, 3.05, 0.45, 2.3)                 # x0, x1, y0, y1: wardrobe at 3.14, walls, door side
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
    """Take-off -> find the position -> a square with RIGHT turns at the
    corners -> over the bed -> land.

    Each leg: turn in place to the leg's heading (gyro only), then fly
    FORWARD to the corner by the position. What the camera sees on each leg:
        A->B facing 180: the window above the bed (+ bed, picture on the right)
        B->C facing  90: the picture and the door
        C->D facing   0: the wardrobe - YOLO reads no position there
        D->A facing -90: the side window
    Without a position the drone keeps going on DEAD RECKONING: the last
    position + every stick pulse x the speed it learned on the earlier legs,
    at most --blind m and 20 s; then it hovers and waits."""

    def __init__(self, sticks, head, max_stick, pulse, blind_m=1.0, turns=True, climb=0.6):
        self.s, self.head = sticks, head
        self.climb = climb
        self.zs = []                    # recent heights from YOLO
        self.up_pulses = 0              # blind climbs used while looking for a position
        self.max, self.pulse, self.blind_m = max_stick, pulse, blind_m
        # the square, then a last "leg" to the bed (facing the window above it)
        self.legs = (LEGS_TURN if turns else LEGS_SLIDE) + [(BED, 180.0)]
        self.lock = threading.Lock()
        self.state, self.msg = "IDLE", "on the ground / hovering. t take off, g mission"
        self.C, self.t_C = None, 0.0
        self.yaw_sign = None
        self.leg, self.prog = 0, None
        self.cmd = (0.0, 0.0, 0.0)
        self.gain = 2.0                 # m/s per full stick (learned in flight)
        self.dr, self.dr_moved, self.dr_t0 = None, 0.0, 0.0
        self.src = "-"
        self.stop = False
        self.busy = None
        self.t_state = time.time()
        threading.Thread(target=self._loop, daemon=True).start()

    # ── input ──
    def on_position(self, C):
        with self.lock:
            self.C, self.t_C = np.array(C, float), time.time()
            self.zs = (self.zs + [float(C[2])])[-5:]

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
            self.leg, self.prog, self.dr = 0, None, None
            self.set("LOCATE", "mission: finding the position")
        elif c == "l":
            self.set("LAND", "landing (stick down) - h stops it")
            threading.Thread(target=YL_bg, args=(self.s.land,), daemon=True).start()
        elif c == "q":
            self.close()

    def _takeoff(self):
        """DJI's take-off stops low (20.10 / 08.11: 0.6-0.9 m, the window above
        the bed cut off at the top). Then climb --climb s at stick 0.4: 1.0 s
        took it from ~1.0 to ~2.0 m on 20.10, so 0.6 s is about +0.5 m."""
        self.s.takeoff()
        waited = self.s.wait(5.0) if hasattr(self.s, "wait") else (time.sleep(5.0) or True)
        if self.climb > 0 and waited:
            self.msg = f"climbing {self.climb:.1f} s"
            self.s.vertical(0.4, self.climb)
        self.msg = "in the air - g to start the mission"

    def height_ok(self):
        """Keep the height by YOLO (median of the last 5): 1.05-1.6 m. A short
        stick pulse up or down when outside. Returns False if it moved."""
        if len(self.zs) < 3:
            return True
        z = float(np.median(self.zs))
        if z < 1.05:
            self.msg = f"height {z:.2f} m - a little up"
            self.s.vertical(0.3, 0.3); self.zs = []
            return False
        if z > 1.6:
            self.msg = f"height {z:.2f} m - a little down"
            self.s.vertical(-0.3, 0.3); self.zs = []
            return False
        return True

    def set(self, state, msg):
        with self.lock:
            self.state, self.msg = state, msg
            self.t_state = time.time()
        if state == "IDLE":
            self.s.zero()
        print(f"  [fly] {state}: {msg}")

    def close(self):
        self.stop = True
        try:
            self.s.zero()
        except Exception:
            pass

    # ── helpers ──
    def pulse_move(self, rcw=0.0, lr=0.0, bf=0.0, yaw=None):
        self.cmd = (rcw, lr, bf)
        self.s.move(rcw=rcw, lr=lr, bf=bf)
        time.sleep(self.pulse)
        self.s.move(0, 0, 0, 0)
        self.cmd = (0.0, 0.0, 0.0)
        if yaw is not None and (lr or bf):
            ps = math.radians(yaw)
            f = np.array([math.cos(ps), math.sin(ps)]); r = np.array([math.sin(ps), -math.cos(ps)])
            step = (bf * f + lr * r) * self.pulse            # stick-seconds, in the room
            self.pushed = getattr(self, "pushed", np.zeros(2)) + step
            if self.dr is not None:
                d = self.gain * step
                self.dr = self.dr + np.array([d[0], d[1], 0.0])
                self.dr_moved += float(np.hypot(*d))
        return time.time()

    def learn(self, C_new):
        """Speed per stick, from how far the YOLO position moved for the
        pulses sent since the last position (only clear moves count)."""
        p = getattr(self, "pushed", np.zeros(2))
        if self.C_prev is not None and np.hypot(*p) > 0.05:
            moved = float(np.hypot(*(C_new[:2] - self.C_prev[:2])))
            g = moved / float(np.hypot(*p))
            if 0.3 < g < 8.0:
                self.gain = 0.65 * self.gain + 0.35 * g
        self.pushed = np.zeros(2)
        self.C_prev = C_new.copy()

    def where(self, t_last_cmd):
        """(position, 'yolo' / 'dead reckoning') or (None, why)."""
        with self.lock:
            C, t_C = self.C, self.t_C
        if C is not None and time.time() - t_C < 0.8 and t_C > t_last_cmd + 0.15:
            if self.src != "yolo" or not np.array_equal(C, getattr(self, "C_used", None)):
                self.learn(C)
                self.C_used = C
            self.dr, self.dr_moved, self.dr_t0 = C.copy(), 0.0, time.time()
            self.src = "yolo"
            return C, "yolo"
        if C is not None and time.time() - t_C < 0.8:
            return None, "waiting"                      # an answer from before the last pulse
        if self.dr is not None and self.dr_moved < self.blind_m and time.time() - self.dr_t0 < 20.0:
            self.src = "dead reckoning"
            return self.dr, "dead reckoning"
        return None, "lost"

    def _loop(self):
        t_last_cmd = 0.0
        self.C_prev = None
        while not self.stop:
            time.sleep(0.1)
            with self.lock:
                st = self.state
                C, t_C = self.C, self.t_C
            try:
                if st in ("IDLE", "LAND", "DONE"):
                    continue
                yaw = self.head.yaw()
                age = time.time() - t_C if C is not None else 1e9
                if st == "LOCATE":
                    if age < 0.8 and yaw is not None:
                        self.dr = C.copy()
                        self.set("PROBE", "position found - measuring which way the yaw stick turns")
                        continue
                    if time.time() - self.t_state > 3.0 and self.up_pulses < 3 and \
                            (len(self.zs) == 0 or np.median(self.zs) < 1.2):
                        # nothing recognised: most likely too low (the window cut
                        # off at the top) - up a little, at most 3 times (~0.6 m)
                        self.s.vertical(0.3, 0.3); self.up_pulses += 1
                        self.msg = f"no position - up a little ({self.up_pulses}/3)"
                        self.t_state = time.time() - 1.5
                        continue
                    if time.time() - self.t_state > 3.0:
                        self.s.move(rcw=0.12)            # look around slowly
                        self.msg = f"no position for {time.time() - self.t_state:.0f} s - turning slowly"
                        if time.time() - self.t_state > 30.0:
                            self.set("IDLE", "no position in 30 s - hovering. h / l")
                    continue
                if st == "PROBE":
                    y0 = self.head.yaw()
                    self.s.move(rcw=0.2); time.sleep(0.6); self.s.move(0, 0, 0, 0); time.sleep(0.5)
                    y1 = self.head.yaw()
                    d = wrap(y1 - y0) if (y0 is not None and y1 is not None) else 0.0
                    if abs(d) < 3.0:
                        self.set("IDLE", f"the drone did not turn ({d:+.1f} deg) - check the sticks. Hovering")
                        continue
                    self.yaw_sign = 1.0 if d > 0 else -1.0
                    self.leg = 0
                    self.set("TURN", f"yaw stick +0.2 turned {d:+.0f} deg. Leg 1: turning to {self.legs[0][1]:.0f}")
                    continue
                if yaw is None:
                    self.s.move(0, 0, 0, 0)
                    self.msg = "no heading - hovering"
                    continue
                target, head_to = self.legs[self.leg]
                last_leg = self.leg == len(self.legs) - 1
                herr = wrap(head_to - yaw)
                if st == "TURN":
                    # turning in place needs only the gyro
                    if abs(herr) <= 8:
                        self.set("LEG", f"{'to the bed' if last_leg else 'leg %d' % (self.leg + 1)}: facing {yaw:.0f} - flying to {target}")
                        continue
                    rcw = float(np.clip(self.yaw_sign * herr / 90.0, -0.25, 0.25))
                    if abs(rcw) < 0.08:
                        rcw = 0.08 * np.sign(rcw)
                    t_last_cmd = self.pulse_move(rcw=rcw)
                    time.sleep(0.15)
                    self.msg = f"turning to {head_to:.0f}: heading {yaw:.0f} ({herr:+.0f} to go)"
                    continue
                P, why = self.where(t_last_cmd)
                if P is None:
                    if why == "lost":
                        self.s.move(0, 0, 0, 0)
                        self.msg = "no position (and dead reckoning used up) - hovering, waiting"
                        if time.time() - max(t_C, self.dr_t0) > 25.0:
                            self.set("IDLE", "no position for 25 s - hovering. h / l")
                    continue
                if not (FENCE[0] - 0.3 < P[0] < FENCE[1] + 0.3 and FENCE[2] - 0.3 < P[1] < FENCE[3] + 0.3):
                    self.set("IDLE", f"OUTSIDE the safe box at ({P[0]:.2f}, {P[1]:.2f}) [{why}] - hovering, mission stopped")
                    continue
                e = np.array(target) - P[:2]
                dist = float(np.hypot(*e))
                if dist < 0.2:
                    if last_leg:
                        self.set("LAND", "over the bed - landing")
                        threading.Thread(target=YL_bg, args=(self.s.land,), daemon=True).start()
                    else:
                        self.leg += 1
                        nxt = "the bed" if self.leg == len(self.legs) - 1 else f"corner {self.leg + 1}"
                        self.set("TURN", f"reached ({why}) - turning to {self.legs[self.leg][1]:.0f} for {nxt}")
                    continue
                if why == "yolo" and not self.height_ok():
                    t_last_cmd = time.time()
                    continue
                if self.prog is None or self.prog[0] != (st, self.leg) or dist < self.prog[1] - 0.05:
                    self.prog = ((st, self.leg), dist, time.time())
                elif time.time() - self.prog[2] > 6.0:
                    # 08.11: pulses of 0.07-0.09 did not move it at all - DJI ignores
                    # small pushes. Not closer in 6 s: push harder, up to 0.4
                    if self.max < 0.4:
                        self.max = round(min(0.4, self.max + 0.05), 2)
                        self.prog = ((st, self.leg), dist, time.time())
                        print(f"  [fly] not getting closer - stick up to {self.max:.2f}")
                    elif time.time() - self.prog[2] > 15.0:
                        self.set("IDLE", f"not getting closer to {target} even at stick 0.4 - hovering")
                        continue
                ps = math.radians(yaw)
                f = np.array([math.cos(ps), math.sin(ps)]); r = np.array([math.sin(ps), -math.cos(ps)])
                v = e / max(dist, 1e-6) * float(np.clip(dist / 0.4, 0.6, 1.0))   # never below 60%: deadband
                k = self.max
                bf, lr = float(np.clip(k * (v @ f), -k, k)), float(np.clip(k * (v @ r), -k, k))
                rcw = float(np.clip(self.yaw_sign * herr / 90.0, -0.15, 0.15)) if abs(herr) > 8 else 0.0
                t_last_cmd = self.pulse_move(rcw=rcw, lr=lr, bf=bf, yaw=yaw)
                if why == "dead reckoning":
                    time.sleep(0.3)                    # nothing to wait for: settle, go on
                self.msg = (f"{'bed' if last_leg else 'leg %d' % (self.leg + 1)} to {target}: {dist:.2f} m [{why}]   "
                            f"fwd {bf:+.2f} side {lr:+.2f}  heading {yaw:.0f}  speed {self.gain:.1f}")
            except Exception as ex:
                print(f"  [fly] error {ex!r} - hovering")
                try:
                    self.s.zero()
                except Exception:
                    pass
                with self.lock:
                    self.state, self.msg = "IDLE", f"error: {ex}"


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
    ap.add_argument("--max-stick", type=float, default=0.20,
                    help="stick push for moving (grows by itself up to 0.4 if the drone does not get closer)")
    ap.add_argument("--pulse", type=float, default=0.4, help="seconds per stick pulse")
    ap.add_argument("--climb", type=float, default=0.6, help="after t: climb this many seconds at stick 0.4 (0 = off)")
    ap.add_argument("--blind", type=float, default=1.0, help="metres it may fly on dead reckoning (no position)")
    ap.add_argument("--no-turns", action="store_true", help="slide around the square facing the window instead")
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
    pilot = Mission(sticks, head, a.max_stick, a.pulse, a.blind, turns=not a.no_turns, climb=a.climb)
    run.hint = head.yaw                             # the gyro tells the two windows apart
    LZ.HOOKS["key"] = pilot.on_key                  # keys typed in the terminal
    print(f"  {'DRY RUN - nothing is sent to the drone. ' if (a.dry or a.source) else ''}"
          "t take off, g mission, h STOP, l land, q quit")

    stop = [False]
    signal.signal(signal.SIGINT, lambda *_: stop.__setitem__(0, True))
    WIN = "YOLO FLIGHT  (h = STOP)"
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
            cv2.rectangle(mp, P(FENCE[0], FENCE[3]), P(FENCE[1], FENCE[2]), (60, 60, 160), 1)
            for i in range(len(SQUARE) - 1):
                cv2.line(mp, P(*SQUARE[i]), P(*SQUARE[i + 1]), (200, 160, 60), 1, cv2.LINE_AA)
            cv2.circle(mp, P(*BED), 6, (200, 160, 60), 2)
            if st in ("TURN", "LEG"):
                cv2.circle(mp, P(*pilot.legs[pilot.leg][0]), 8, (0, 255, 255), 2)
            if pilot.dr is not None and pilot.src == "dead reckoning":
                cv2.circle(mp, P(pilot.dr[0], pilot.dr[1]), 6, (0, 160, 255), 2)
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
