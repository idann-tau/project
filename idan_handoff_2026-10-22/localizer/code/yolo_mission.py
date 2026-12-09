#!/usr/bin/env python3
"""
yolo_mission.py - take off, up, 1 m forward, land on the bed.

    python code\\yolo_mission.py --repo ..\\DJI-Neo-to-PC-main

  t  DJI's take-off; once YOLO sees the room (it is in the air), UP until the
     YOLO height is 1.25 m, or 3 s of pressing up (stick 0.35) in all
  g  straight forward (no turning) until the position says it is over the bed
     (x <= 1.85), then a turn in place to the RIGHT (counted by the visual
     gyro); after at least 270 deg, when the window above the bed (bed under
     it) is seen again: still over the bed (x <= 1.95)? land; else forward
     again first
     - start facing the bed: 1 m forward from the free floor ends over it
     - the 1 m is measured by the YOLO position when there is one; without
       one it pushes forward for 4 s at most
     - if it does not move, it pushes harder (up to 0.5)
  h  STOP (hover)     l  land here     q  quit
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

BED_X, BED_Y = 1.85, 1.3          # fly on until x <= 1.85 (the bed runs x 0-2.1, y 0.45-2.15)
BED_OK = 1.95                     # land only at x <= 1.95: still on the bed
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
    """t: take off, then 2.5 s straight UP, automatically.
    g: 1 m forward (straight, no turning), then land (on the bed)."""

    def __init__(self, sticks, head, speed=0.3, up_stick=0.35, up_s=3.0, dist=1.0, up_to=1.25, min_turn=270.0):
        self.s, self.head = sticks, head
        self.speed, self.up_stick, self.up_s, self.dist, self.up_to = speed, up_stick, up_s, dist, up_to
        self.min_turn = min_turn
        self.lock = threading.Lock()
        self.state, self.msg = "IDLE", "on the ground. t = take off + up to 1.1 m"
        self.buf, self.C, self.t_C, self.odd = [], None, 0.0, None
        self.dets, self.t_dets, self.W = [], 0.0, 950
        self.last_obj, self.t_obj = "", 0.0
        self.tiny = False                    # set by main(): the detector is the tiny model
        self.age = 0.7                       # a position older than this is "lost" (tiny on the Pi: 2.0)
        self.vmax = 0.3                      # brake above this speed (m/s)
        self.turn_stick, self.turn_push, self.turn_pause = 0.3, 0.35, 0.45
        self.wab_n = 0                       # positions taken from the window above the bed so far
        self.n_pos = 0                       # positions accepted so far
        self.pulse_s = 0.6                   # tiny model: one forward push, then wait for fresh positions
        self.land_x = 1.35                   # set from the room model's bed in main()
        self.latency = 1.8                   # s from a picture to its position, plus margin (Pi Zero)
        self.scan = []
        self.cmd = (0.0, 0.0, 0.0)
        self.stop = False
        self.busy = None
        threading.Thread(target=self._loop, daemon=True).start()

    def on_position(self, C):
        """Median of the last second. A new answer more than 0.3 m from that
        (sideways) is not believed until the next one agrees with it: at these
        sticks the drone moves ~0.25 m/s (10.11 13:15: one answer jumped from
        (2.41, 0.90) to (1.90, 0.39) in 0.25 s and stopped the flight early)."""
        now = time.time()
        C = np.array(C, float)
        if not 0.15 <= C[2] <= 1.9:
            return                                   # not where a flying Neo in this room can be
        with self.lock:
            if self.C is not None and now - self.t_C < 4.0 and np.hypot(*(C[:2] - self.C[:2])) > 0.3:
                if self.odd is None or np.hypot(*(C[:2] - self.odd[:2])) > 0.3:
                    self.odd = C                     # wait for a second opinion
                    return
            self.odd = None
            self.buf = [(t, c) for t, c in self.buf if now - t < (2.5 if self.tiny else 1.0)] + [(now, C)]
            self.n_pos += 1
            self.C, self.t_C = np.median(np.array([c for _, c in self.buf]), axis=0), now

    def height(self):
        """The height, only when 3 or more answers of the last second agree."""
        with self.lock:
            now = time.time()
            win, need = (2.5, 2) if self.tiny else (1.0, 3)
            zs = [c[2] for t, c in self.buf if now - t < win]
        if len(zs) < need or np.ptp(zs) > 0.25:
            return None
        return float(np.median(zs))

    def on_fix(self, obj):
        """Which object the newest position came from (the tiny model has no
        'bed': the window above the bed is then known from the position)."""
        with self.lock:
            self.last_obj, self.t_obj = obj, time.time()
            if obj.startswith("window above bed"):
                self.wab_n += 1

    def on_dets(self, dets, W):
        with self.lock:
            self.dets, self.t_dets, self.W = list(dets), time.time(), W

    def sees_room(self):
        with self.lock:
            dets, t = self.dets, self.t_dets
        return time.time() - t < self.age + 0.3 and any(d[0] in ("window", "bed", "picture frame", "television") and d[1] >= 0.3 for d in dets)

    def window_above_bed(self):
        """The window above the bed in the newest YOLO answer (<0.6 s old):
        a window with the bed under it."""
        with self.lock:
            dets, t = self.dets, self.t_dets
        if time.time() - t > 0.6:
            return None
        for d in dets:
            w, cf, x1, y1, x2, y2 = d[:6]
            if w == "window" and cf >= 0.18 and YP.bed_under((x1, y1, x2, y2), dets):
                return d
        if self.tiny:
            # no bed class: the window that just gave a position, named by the gyro
            with self.lock:
                obj, t_o = self.last_obj, self.t_obj
            if obj.startswith("window above bed") and time.time() - t_o < 0.8:
                return next((d for d in dets if d[0] == "window"), ("window", 1.0, 0, 0, 0, 0, None))
        return None

    def pos(self, age=1.0):
        with self.lock:
            return None if self.C is None or time.time() - self.t_C > age else self.C.copy()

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
                print("  [fly] already taking off - ignored")
                return
            self.set("TAKEOFF", "taking off")
            self.busy = threading.Thread(target=YL_bg, args=(self._takeoff,), daemon=True)
            self.busy.start()
        elif c == "g":
            with self.lock:
                if self.state in ("GO", "TAKEOFF", "LAND"):
                    print(f"  [fly] g ignored: {self.state} in progress")
                    return
            self.set("GO", f"forward until over the bed (x <= {BED_X}), turn in place, land at the window above the bed")
        elif c == "l":
            with self.lock:
                landing = self.state == "LAND"
            if landing:
                print("  [fly] already landing (left stick held down) - h stops it")
                return
            self.land("l pressed")
        elif c == "q":
            self.close()

    def set(self, state, msg):
        with self.lock:
            changed = self.state != state
            self.state, self.msg = state, msg
        if changed:
            print(f"\n  ##### STATE {state} #####")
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

    def alive(self, st):
        with self.lock:
            return not self.stop and self.state == st

    def _takeoff(self):
        """DJI's take-off button, then UP until the YOLO height says 1.15 m or
        more, or 4 s of pressing up in all. 10.11: stick 0.2 for 2.5 s climbed
        only 0.54 -> 0.69 m, so it presses hard (--up-stick 0.5) in 0.4 s
        pushes and looks at the height between them."""
        self.s.takeoff()
        # 10.11 13:15 and 13:26: the camera still saw the floor during the whole
        # climb - it was not in the air yet. Wait until YOLO sees the room
        # (window / bed / picture), up to 12 s, before pressing up.
        t0 = time.time()
        while self.alive("TAKEOFF") and time.time() - t0 < 12.0 and not self.sees_room():
            self.msg = f"waiting to be in the air ({time.time() - t0:.0f} s)"
            time.sleep(0.2)
        print(f"  [fly] {'in the air - YOLO sees the room' if self.sees_room() else 'no room in sight after 12 s'}")
        pressed = 0.0
        while self.alive("TAKEOFF") and pressed + 0.4 <= self.up_s + 1e-6:
            # 10.11 13:15: ONE stale answer said 1.61 m while the camera still saw
            # the floor, and the climb stopped after 2 s - now 3 agreeing answers
            z = self.height()
            if z is not None and z >= self.up_to:
                break
            self.msg = (f"UP (stick {self.up_stick:.2f}) {pressed:.1f}/{self.up_s:.1f} s, height "
                        + (f"{z:.2f} m" if z is not None else "unknown"))
            print(f"  [fly] {self.msg}")
            self.s.vertical(self.up_stick, 0.4)        # resets the stop flag itself
            pressed += 0.4
            time.sleep(0.35)                           # a fresh height after the push
        if self.alive("TAKEOFF"):
            z = self.height()
            self.set("AIR", f"in the air after {pressed:.1f} s up, height "
                     + (f"{z:.2f} m" if z is not None else "unknown") + " - g = forward, turn, land")

    def _loop(self):
        while not self.stop:
            time.sleep(0.1)
            with self.lock:
                st = self.state
            if st != "GO":
                continue
            try:
                self.forward_and_land()
            except Exception as ex:
                print(f"  [fly] error {ex!r} - hovering")
                try:
                    self.s.zero()
                except Exception:
                    pass
                with self.lock:
                    self.state, self.msg = "IDLE", f"error: {ex}"

    def forward_and_land(self):
        """Forward (facing the window above the bed) until the position says
        it is over the bed (x <= BED_X), turn in place until the window above
        the bed is seen again, check it is still over the bed (else forward
        again), land."""
        if not self.to_bed():
            return
        print(f"\n  ===== STOPPED. next: TURN in place until the window above the bed is seen again "
              f"(after {self.min_turn:.0f} deg) =====")
        self.s.move(0, 0, 0, 0)
        time.sleep(1.0)
        if not self.turn_until_window():
            return
        C = self.pos(2.5)
        if not self.tiny and C is not None and C[0] > BED_OK:
            print(f"  [fly] x {C[0]:.2f}: not over the bed - forward again")
            if not self.to_bed():
                return
        if self.alive("GO"):
            C = self.pos(2.5)
            self.land("over the bed" + (f" at ({C[0]:.2f}, {C[1]:.2f})" if C is not None else ""))

    def to_bed(self):
        if self.tiny:
            return self.to_bed_pulsed()
        return self.to_bed_continuous()

    def to_bed_pulsed(self):
        """For ~1 position a second (tiny model on the Pi Zero). 09.12 flight 2:
        pushing forward continuously on positions up to 2 s old, it did not
        stop. Now: ONE short push, let go (the Neo brakes by itself), wait for
        TWO new positions that arrive >= latency after letting go, look, decide. It never pushes
        on a position that is older than its last push. No new positions within
        3.5 s -> stop there and go on to the turn. And a distance cap: never
        more pushes than the planned metre needs, measured or not."""
        C0 = self.pos(self.age)
        t0 = time.time()
        while C0 is None and self.alive("GO") and time.time() - t0 < 6.0:
            # 09.12 18:48: g came 2 s after the last position and it skipped the forward
            # leg altogether. Hover and wait for one.
            self.msg = f"waiting for a position before going forward ({time.time() - t0:.0f} s)"
            time.sleep(0.2)
            C0 = self.pos(self.age)
        if C0 is None:
            print("  [fly] no position for 6 s - not going forward blind; turning to find the window")
            return True
        # 09.12 18:53: "1 m toward the window and STOP". About 1 m from where g was
        # pressed, onto the bed (the room model: the bed ends at x 2.1, so never
        # stop short of BED_X), and never more than 1.3 m in all.
        goal = min(C0[0] - self.dist, BED_X)
        far = C0[0] - 1.3
        print(f"\n  ===== FORWARD: from x {C0[0]:.2f} to x {goal:.2f} in pushes of {self.pulse_s:.1f} s "
              f"(stick {self.speed:.2f}); every push checked by a new position, none = STOP =====")
        pushes, last_x, stuck = 0, C0[0], 0
        C = C0
        while self.alive("GO"):
            if C[0] <= goal + 0.05:
                print(f"  [fly] reached x {C[0]:.2f} (goal {goal:.2f}) - STOP")
                return True
            if C[0] <= far or pushes >= 12:
                print(f"  [fly] {C0[0] - C[0]:.2f} m in {pushes} pushes - enough, STOP at x {C[0]:.2f}")
                return True
            self.msg = f"FORWARD push {pushes + 1}: x {C[0]:.2f} -> {goal:.2f} (stick {self.speed:.2f})"
            self.cmd = (0.0, 0.0, self.speed)
            self.s.move(bf=self.speed)
            time.sleep(self.pulse_s)
            self.s.move(0, 0, 0, 0); self.cmd = (0.0, 0.0, 0.0)
            pushes += 1
            with self.lock:
                n0 = self.n_pos
            t0 = time.time()
            fresh = 0
            while self.alive("GO") and time.time() - t0 < 4.0:
                self.msg = f"FORWARD: hovering after push {pushes}, waiting for a new position"
                with self.lock:
                    fresh = self.n_pos - n0
                # a position arrives ~1.2 s after its picture was taken: only answers
                # that arrive well after letting go show where the push ended
                if fresh >= 2 and time.time() - t0 >= self.latency:
                    break
                time.sleep(0.1)
            if not self.alive("GO"):
                break
            if fresh < 2:
                # 09.12 18:53: pushing on "by push length" without positions was the
                # sprint forward. No position = no more pushes.
                print(f"  [fly] no position after push {pushes} - STOP at about x {C[0]:.2f}")
                return True
            C = self.pos(self.age)
            if C is None:
                print(f"  [fly] position too old after push {pushes} - STOP")
                return True
            moved = last_x - C[0]
            print(f"  [fly] push {pushes}: x {last_x:.2f} -> {C[0]:.2f} ({moved:+.2f} m)")
            if moved > 0.25 and self.speed > 0.3:
                self.speed = round(self.speed - 0.05, 2)
                print(f"  [fly] {moved:.2f} m in one push - softer: stick {self.speed:.2f}")
                stuck = 0
            elif moved < 0.03:
                stuck += 1
                if stuck >= 2 and self.speed < 0.45:
                    self.speed = round(self.speed + 0.05, 2)
                    stuck = 0
                    print(f"  [fly] not getting closer - forward stick up to {self.speed:.2f}")
            else:
                stuck = 0
            last_x = C[0]
        self.s.move(0, 0, 0, 0); self.cmd = (0.0, 0.0, 0.0)
        return False

    def to_bed_continuous(self):
        """Forward until the position says over the bed (x <= BED_X).
        10.11 13:58: at stick 0.40 it suddenly sped up, the position was lost
        at x 2.3, and 4 BLIND pushes took it on towards the wall. So now:
        - NO blind pushes. Position lost: let go at once, wait 2 s for it;
          still lost -> land there (it was heading onto the bed anyway)
        - the stick grows only while it is NOT moving (max 0.4), and stays at
          the push that moves it
        - faster than 0.3 m/s between two positions: let go for 0.5 s (brake)"""
        used, stuck = 0.0, 0
        best_x, prev = None, None
        C0 = self.pos(1.5)
        goal = BED_X if C0 is None else max(1.0, min(BED_X, C0[0] - self.dist))
        print(f"  [fly] forward toward the window: x {'?' if C0 is None else f'{C0[0]:.2f}'} -> {goal:.2f}")
        while self.alive("GO"):
            C = self.pos(self.age)
            if C is None:
                self.s.move(0, 0, 0, 0); self.cmd = (0.0, 0.0, 0.0)
                self.msg = "position lost - stopped, waiting 2 s for it"
                t0 = time.time()
                while self.alive("GO") and time.time() - t0 < 2.0 and self.pos(self.age) is None:
                    time.sleep(0.1)
                if self.pos(self.age) is None:
                    if self.alive("GO"):
                        print("  [fly] position lost for 2 s - turning to find the window above the bed")
                    return True
                continue
            # ~1 position a second: stop a little early, the last second's travel still comes
            if C[0] <= goal + (0.15 if self.tiny else 0.0):
                print(f"  [fly] over the bed: x {C[0]:.2f}")
                return True
            now = time.time()
            if prev is not None and now - prev[1] > 0.15:
                v = (prev[0] - C[0]) / (now - prev[1])
                if v > self.vmax:
                    self.s.move(0, 0, 0, 0); self.cmd = (0.0, 0.0, 0.0)
                    self.msg = f"fast ({v:.2f} m/s) - braking"
                    time.sleep(0.5)
                    prev = (C[0], now)
                    continue
            prev = (C[0], now)
            if best_x is None or C[0] < best_x - 0.03:
                best_x, stuck = C[0], 0
            else:
                stuck += 1
                if stuck >= 6 and self.speed < 0.4:      # 1.5 s without 3 cm closer
                    self.speed = round(min(0.4, self.speed + 0.05), 2)
                    stuck = 0
                    print(f"  [fly] not getting closer - forward stick up to {self.speed:.2f}")
            if used >= 25.0:
                self.set("IDLE", f"25 s forward and still at x {C[0]:.2f} - hovering")
                return False
            self.msg = f"forward to the bed: x {C[0]:.2f} -> {goal:.2f}  (stick {self.speed:.2f}, {used:.1f} s)"
            self.cmd = (0.0, 0.0, self.speed)
            self.s.move(bf=self.speed)
            time.sleep(0.25)
            used += 0.25
        self.s.move(0, 0, 0, 0); self.cmd = (0.0, 0.0, 0.0)
        return False

    def turn_until_window(self):
        """In the landing area: turn RIGHT in place, in short steps (still
        moments between them so YOLO sees a sharp picture), the turn counted
        by the visual gyro. Land only when the window above the bed is seen
        again (2 of the last 3 looks) after at least 270 deg. Not seen by
        450 deg: hover."""
        with self.head.lock:
            R_prev = self.head.acc.copy()
        turned, looks, base_n = 0.0, [], None
        t_turn = time.time()
        while self.alive("GO"):
            with self.head.lock:
                R_now = self.head.acc.copy()
            Rr = R_now @ R_prev.T
            turned += abs(math.degrees(math.atan2(Rr[0, 2], Rr[2, 2])))
            R_prev = R_now
            seen = self.window_above_bed() is not None
            looks = (looks + [seen])[-3:]
            if self.tiny:
                # ~1 answer a second: "2 of the last 3 looks" can never happen. Count
                # positions taken from the window above the bed after min_turn instead.
                if turned >= self.min_turn and base_n is None:
                    base_n = self.wab_n
                again = base_n is not None and self.wab_n > base_n
                # close to the wall the window is cut and gives no position. The turn
                # started FACING that window, so: back at the start heading by the gyro
                # (within 35 deg of a full turn) + a window in a new answer = the same window
                if not again and turned >= self.min_turn and abs(turned % 360 - 180) > 145:
                    with self.lock:
                        dets, t_d = self.dets, self.t_dets
                    if t_d > t_turn and time.time() - t_d < 2.0 and any(d[0] == "window" and d[1] >= 0.4 for d in dets):
                        print(f"  [fly] a window at {turned:.0f} deg, the heading the turn started at (gyro)")
                        again = True
            else:
                again = sum(looks) >= 2
            if turned >= self.min_turn and again:
                print(f"\n  ===== TURN done: window above the bed seen again after {turned:.0f} deg (gyro). next: LAND =====")
                self.s.move(0, 0, 0, 0)
                time.sleep(1.0)                          # a fresh position before landing
                return True
            if turned > self.min_turn + 240:
                self.set("IDLE", f"turned {turned:.0f} deg and did not see the window above the bed - hovering")
                return False
            self.msg = f"TURN: {turned:.0f} deg (gyro)" + ("  - window above the bed in view" if seen else "")
            # the last part of the turn - where the window must come back - in small steps
            # with a pause long enough for one detector answer per view (09.12: ~1.5 s per
            # answer; the window went past between two answers)
            late = self.tiny and turned >= self.min_turn - 90
            push = 0.25 if late else self.turn_push
            pause = 1.8 if late else self.turn_pause
            self.cmd = (self.turn_stick, 0.0, 0.0)
            self.s.move(rcw=self.turn_stick)
            time.sleep(push)
            self.s.move(0, 0, 0, 0)
            self.cmd = (0.0, 0.0, 0.0)
            time.sleep(pause)
        return False


class TerminalKeys:
    """Single keys from the terminal on Linux (a Raspberry Pi over SSH), no
    Enter needed. Windows has its own (neo_live's msvcrt reader)."""

    def __init__(self, holder):
        import termios, tty
        self.holder, self.fd = holder, sys.stdin.fileno()
        self.old = termios.tcgetattr(self.fd)
        tty.setcbreak(self.fd)
        self.stop = False
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self):
        import select
        while not self.stop:
            r, _, _ = select.select([sys.stdin], [], [], 0.1)
            if r:
                ch = sys.stdin.read(1)
                fn = self.holder.get("on_key")
                if ch and fn is not None:
                    fn(ord(ch))

    def close(self):
        import termios
        self.stop = True
        termios.tcsetattr(self.fd, termios.TCSADRAIN, self.old)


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
    ap.add_argument("--yolo", default="yoloe_room.pt",
                    help="yoloe_room.pt, or an exported model from yolo_export.py (faster on a Raspberry Pi), "
                         "e.g. yoloe_room_416_ncnn_model")
    ap.add_argument("--no-show", action="store_true",
                    help="no window (Raspberry Pi over SSH): the keys are typed in the terminal")
    ap.add_argument("--pi-phone", action="store_true",
                    help="Raspberry Pi: a scaled-down phone stream (code/pi_phone.py) instead of the full screen")
    ap.add_argument("--max-size", type=int, default=864, help="--pi-phone: longest side of the streamed screen")
    ap.add_argument("--max-fps", type=int, default=3, help="--pi-phone: frames per second the phone sends")
    ap.add_argument("--bit-rate", type=int, default=600_000, help="--pi-phone: video bits per second (less = less USB work)")
    ap.add_argument("--no-record", action="store_true", help="do not record the flight video (saves CPU on a Pi)")
    ap.add_argument("--web", type=int, default=0, metavar="PORT",
                    help="live view in a browser on the PC: http://<pi-address>:PORT (one picture a second)")
    ap.add_argument("--speed", type=float, default=0.3, help="forward stick (grows to 0.5 if not moving)")
    ap.add_argument("--vmax", type=float, default=0.45, help="tiny model: brake above this speed (m/s)")
    ap.add_argument("--gimbal-pitch", type=float, default=0.0,
                    help="--pi-phone: the camera's pitch (deg) - positions are fitted with it fixed")
    ap.add_argument("--turn-stick", type=float, default=0.4, help="tiny model: turn stick in each turning step")
    ap.add_argument("--up-to", type=float, default=1.25, help="climb until the YOLO height is this (m)")
    ap.add_argument("--up-s", type=float, default=3.0, help="... or this many seconds of pressing up in all")
    ap.add_argument("--up-stick", type=float, default=0.35,
                    help="how hard up (10.11: 0.2 hardly climbed; 0.5 for 4 s went too high)")
    ap.add_argument("--dist", type=float, default=1.0, help="metres forward to the landing area")
    ap.add_argument("--min-turn", type=float, default=270.0,
                    help="degrees to turn in place (gyro) before the window above the bed counts")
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
        from neo_live import Phone, NeoCapture, derive_K, find_repo
        base = dict(np.load(a.base_calib, allow_pickle=True))
        phone, rect = None, tuple(a.video_rect)
        if a.pi_phone:
            # Raspberry Pi: the phone sends a scaled-down picture; the camera's
            # place on the screen (--video-rect, full-screen pixels) scales with it
            import pi_phone as PP
            # only the scrcpy server jar is needed from that folder (not the library)
            repo = a.repo if os.path.isdir(a.repo) else os.path.join(ROOT, a.repo)
            phone = PP.PiPhone(repo, a.device, max_size=a.max_size, max_fps=a.max_fps, bit_rate=a.bit_rate)
            phone.wait_first()
            rect = tuple(int(round(v * phone.scale)) for v in a.video_rect)
        K, use, _s = derive_K(base, rect, (0.0, 0.12, 0.10, 0.02))
        dist = np.array(base["dist"], float).ravel()
        W, H = use[2], use[3]
        np.savez(out + "_calib.npz", K=K, dist=dist, width=W, height=H, rms=base.get("rms", np.nan),
                 note="yolo_fly.py, same crop as neo_live.py")
        if phone is None:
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
            full = list(getattr(phone, "screen", None) or (f0.shape[1], f0.shape[0]))
            if list(cfg.get("screen", [])) != full:
                sys.exit(f"phone screen {full[0]}x{full[1]} but sticks set up on {cfg.get('screen')}")
            sticks = Sticks(phone.dev, cfg)
        if a.pi_phone:
            cap = PP.PiCapture(phone, use)       # gyro from the brightness plane, colour only on demand
        else:
            cap = NeoCapture(phone, use, None if a.no_record else out + ".mp4")
        dv = getattr(cap, "gyro_div", 4)
        cap.gyro_K = D.scale_K(K, (W, H), (W // dv, H // dv))

    model = YR.load_model(a.yolo, YR.WORDS, a.imgsz, custom_words=False)
    keys = TerminalKeys(pilot_holder := {}) if (os.name != "nt" and sys.stdin.isatty()) else None
    run = YL.Runner(model, K, dist, cat, room, W, H, 5.0, a.imgsz)
    pilot = Mission(sticks, head, speed=a.speed, up_stick=a.up_stick, up_s=a.up_s, dist=a.dist, up_to=a.up_to,
                    min_turn=a.min_turn)
    if not a.source:
        import blackbox
        run.box = blackbox.BlackBox(out + "_box")
    pilot.tiny = hasattr(model, "detect")
    if pilot.tiny:
        # ~1 answer a second on the Pi Zero: a position is fresh for 2 s, and the
        # moves are firmer (09.12: "more decisive sticks")
        pilot.age, pilot.vmax = 2.0, a.vmax
        pilot.turn_stick, pilot.turn_push, pilot.turn_pause = a.turn_stick, 0.4, 0.4
        if a.pi_phone:
            run.level = a.gimbal_pitch          # the Neo's gimbal holds the camera level (level_pose.py)
        run.prefer_position = True              # turning in place: name the window by the place
        run.forget_s = 30.0
        bed = next((o for o in room_json.get("objects", []) if o.get("name") == "bed" and "at_m" in o), None)
        if bed is not None:
            x0, sx = float(bed["at_m"][0]), float(bed["size_m"][0])
            pilot.land_x = round(x0 + 0.65 * sx, 2)      # well on the bed, away from the headboard end
        print(f"  landing target from the room model: x {pilot.land_x:.2f} (bed)")
    run.hint = head.yaw                             # the gyro tells the two windows apart
    run.rot = head.R                                # tiny model: where the window must be after a turn
    LZ.HOOKS["key"] = pilot.on_key                  # keys typed in the terminal (Windows)
    if keys is not None:
        pilot_holder["on_key"] = pilot.on_key       # keys typed in the terminal (Linux / Raspberry Pi)
    print(f"  {'DRY RUN - nothing is sent to the drone. ' if (a.dry or a.source) else ''}"
          "t take off, g mission, h STOP, l land, q quit")

    stop = [False]
    signal.signal(signal.SIGINT, lambda *_: stop.__setitem__(0, True))
    WIN = "YOLO MISSION  (h = STOP)"
    trail, last_out, n = [], None, 0
    last_f, t_web = None, 0.0
    t_start, c_main0 = time.time(), time.thread_time()
    t_print = 0.0
    web = None
    if a.web:
        import web_view
        web = web_view.WebView(a.web)
    last_line = None
    small_prev = None
    logw = open(out + "_log.csv", "w", newline="")
    lg = csv.writer(logw)
    lg.writerow(["time", "frame", "state", "x", "y", "z", "yolo_yaw", "heading", "pos_age", "rcw", "lr", "bf", "object", "msg"])
    try:
        while not stop[0] and not pilot.stop:
            if cap is not None:
                if a.pi_phone:
                    # one core: convert a frame to colour only when the detector is free for it
                    ok, f = cap.read(convert=not run.busy)
                else:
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
            if f is not None:
                head.mark(n)
                run.give(n, f)
                last_f = f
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
                        pilot.on_fix(s.get("obj", ""))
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
            if web is not None and last_f is not None and time.time() - t_web > 1.0:
                t_web = time.time()
                v = last_f.copy()
                for d in dets:
                    if d[6] is not None:
                        cv2.polylines(v, [np.asarray(d[6], np.int32).reshape(-1, 1, 2)], True, (0, 255, 0), 2)
                for i, txt in enumerate([f"{st}: {msg[:60]}",
                                         "no position" if C is None else
                                         f"x {C[0]:.2f}  y {C[1]:.2f}  z {C[2]:.2f}  ({age:.1f} s)"
                                         + ("" if yaw is None else f"  heading {yaw:.0f}")]):
                    cv2.putText(v, txt, (6, 18 + 18 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 3, cv2.LINE_AA)
                    cv2.putText(v, txt, (6, 18 + 18 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
                okj, jb = cv2.imencode(".jpg", v, [cv2.IMWRITE_JPEG_QUALITY, 70])
                if okj:
                    web.update(jb.tobytes())
            if a.no_show:                            # no drawing at all: the Pi's CPU is for YOLO
                line = f"  [{st}] {msg[:90]}"
                if line != last_line or time.time() - t_print > 2.0:   # on a change, or every 2 s
                    t_print = time.time()
                    print(line + ("" if C is None else f"   pos ({C[0]:.2f}, {C[1]:.2f}, {C[2]:.2f})"))
                    last_line = line
                continue
            # ── screen ──
            if f is None:
                continue
            vis = f.copy()
            YR.draw(vis, dets, YR.WORDS, stale=False)
            col = {"IDLE": (200, 200, 200), "LAND": (0, 200, 255)}.get(st, (0, 230, 0))
            for i, (txt, c_) in enumerate([(f"{st}: {msg}", col),
                                           (("no position" if C is None else
                                             f"x {C[0]:.2f}  y {C[1]:.2f}  z {C[2]:.2f}  ({age:.1f} s old)")
                                            + ("" if yaw is None else f"   heading {yaw:.0f}"), (255, 255, 255)),
                                           ("t take off + up   g forward, turn, land at the window   h STOP   l land   q quit", (170, 170, 170))]):
                cv2.putText(vis, txt, (10, 28 + 26 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 4, cv2.LINE_AA)
                cv2.putText(vis, txt, (10, 28 + 26 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.6, c_, 2, cv2.LINE_AA)
            cur = None if C is None or yaw is None else (C, yaw, "whole")
            mp = YL.room_map(room_json, room, trail, cur, age is not None and age > 0.8)
            P = lambda x, y: (int(30 + x * YL.MAP_SCALE), int(30 + (room[1] - y) * YL.MAP_SCALE))
            cv2.line(mp, P(BED_X, 0.45), P(BED_X, 2.15), (200, 160, 60), 1, cv2.LINE_AA)   # land beyond this line
            cv2.circle(mp, P(BED_X - 0.2, BED_Y), 6, (200, 160, 60), 2)
            for tgt, g in pilot.scan:
                if g is not None:
                    cv2.circle(mp, P(g[0], g[1]), 3, (255, 200, 0), -1)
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
        if run.box is not None:
            run.box.close()
        if cap is not None:
            cap.stop = True
            cap.release()
        if not a.no_show:
            cv2.destroyAllWindows()
        if keys is not None:
            keys.close()
        print(f"\n  sticks released. saved {out}_log.csv" + ("" if (a.source or a.no_record or a.pi_phone) else f", {out}.mp4"))
        if a.pi_phone and cap is not None:
            wall = max(1e-6, time.time() - t_start)
            parts = [("phone stream (USB+ADB+decode)", getattr(phone, "cpu", 0.0)),
                     ("gyro", getattr(cap, "cpu", 0.0)), ("detector + PnP", getattr(run, "cpu", 0.0)),
                     ("main loop + view", time.thread_time() - c_main0)]
            print(f"  CPU over {wall:.0f} s: " + ", ".join(f"{k} {100 * v / wall:.0f}%" for k, v in parts)
                  + f"  (frames decoded {phone.decoded / wall:.1f}/s)")
        if hasattr(model, "detect"):
            print(f"  tiny model: network {run.n_net} times, followed {run.n_follow}, re-found by the gyro {run.n_pred}; "
                  f"median {np.median(run.ms):.0f} ms per answer"
                  + (f"; gyro {np.median(cap.gyro_ms):.0f} ms per frame" if getattr(cap, "gyro_ms", None) else ""))
        if a.pi_phone:
            # sticks are already released (pilot.close). Leave without tearing down
            # libusb under a running reader thread - that segfaulted (09.12).
            sys.stdout.flush()
            os._exit(0)


if __name__ == "__main__":
    main()
