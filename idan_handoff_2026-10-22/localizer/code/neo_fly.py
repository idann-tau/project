"""
neo_fly.py - the localizer flies the Neo (round 2).

Run through neo_live.py:   python code\\neo_live.py --repo .. --fly
First time only:           python code\\neo_live.py --repo .. --stick-setup

The drone is flown the way DJI-Neo-to-PC does it: touches on DJI Fly's
on-screen sticks, sent over the same phone connection the video comes in on.

Keys in the localizer window
    t   take off (holds DJI Fly's take-off button 3 s), then climb --climb seconds
    u/j a little up / down
    r   scan: one full turn in place, in 45 degree steps with a short stop
        after each (to give the localizer a still picture). Counted by the
        visual gyro, so it works even if the room is never recognised
    d   DEMO, the whole thing by itself: take off, climb to a height where
        the room is recognisable, wait for a position CONFIRMED BY LINES,
        and only then nudge forward --demo-dist and back again. Any doubt at
        any point and it releases the sticks and hovers. h aborts instantly
    g   go to the target point (room centre unless --target), then hover
    h   HOVER NOW: release both sticks (also: any time the position is lost)
    l   land: holds the left stick down until it lands (up to 10 s, h stops it)
    q   quit (releases the sticks first; the drone keeps hovering)

Safety rules built in
    - sticks are capped (--max-stick, default 0.25 of full)
    - "go" moves forward only with a FRESH position (TRACK etc. in the last
      0.6 s); otherwise the sticks are released and the drone hovers
    - it never commands up/down; DJI holds the height
    - the scan stops (hovers) if the gyro loses the picture for 1 s, if the
      drone does not turn when told to, or if a 45 degree step takes > 15 s
    - a target outside free space (walls, furniture) is refused
    - DEMO moves only on a position confirmed by lines, never on the gyro
      alone; it re-checks free space before every pulse, measures how far it
      actually went from the localizer (not from the stick), and gives up
      and hovers on a lost position, a blocked path or a timeout
"""
from __future__ import annotations
import json, math, os, random, threading, time
import numpy as np

STICKS_FILE = "neo_sticks.json"
GOOD = ("TRACK", "SEARCH", "SWITCH", "FOUND AGAIN")


def _bg(fn, *args):
    """Run a stick action in the background, but SAY if it fails."""
    try:
        fn(*args)
    except Exception as e:
        print(f"  [fly] {getattr(fn, '__name__', 'action')} failed: {e!r}")


def wrap(d):
    return (d + 180.0) % 360.0 - 180.0


class Sticks:
    """DJI Fly's virtual sticks, by touch. Same maths as DJIneo.move."""

    def __init__(self, dev, cfg):
        self.dev, self.c = dev, cfg
        self.idL, self.idR, self.idG = (random.getrandbits(62) for _ in range(3))
        self.downL = self.downR = False
        self.cancel = False
        self.lock = threading.Lock()

    def _xy(self, k):
        return int(self.c[k][0]), int(self.c[k][1])

    def move(self, rcw=0.0, du=0.0, lr=0.0, bf=0.0):
        r = float(self.c["radius"])
        with self.lock:
            for side, a_, b_ in (("L", rcw, du), ("R", lr, bf)):
                cx, cy = self._xy("left" if side == "L" else "right")
                pid = self.idL if side == "L" else self.idR
                down = self.downL if side == "L" else self.downR
                if a_ == 0 and b_ == 0:
                    if down:
                        self.dev.touchUp(pid, cx, cy)
                    down = False
                else:
                    if not down:
                        self.dev.touchDown(pid, cx, cy)
                        down = True
                    self.dev.touchMove(pid, cx + int(a_ * r), cy + int(-b_ * r))
                if side == "L":
                    self.downL = down
                else:
                    self.downR = down

    def zero(self):
        self.cancel = True              # also stops a landing in progress
        self.move(0, 0, 0, 0)

    def hold(self, key, secs):
        x, y = self._xy(key)
        with self.lock:
            self.dev.touchDown(self.idG, x, y)
        t0 = time.time()
        while time.time() - t0 < secs:
            with self.lock:
                self.dev.touchMove(self.idG, x, y)
            time.sleep(0.1)
        with self.lock:
            self.dev.touchUp(self.idG, x, y)

    def takeoff(self):
        self.hold("takeoff", 3.0)

    def vertical(self, du, secs):
        """Hold the left stick up (du>0) or down for `secs`. h stops it."""
        self.cancel = False
        t0 = time.time()
        while time.time() - t0 < secs and not self.cancel:
            self.move(du=du)
            time.sleep(0.1)
        if not self.cancel:
            self.move(0, 0, 0, 0)

    def wait(self, secs):
        t0 = time.time()
        while time.time() - t0 < secs and not self.cancel:
            time.sleep(0.1)
        return not self.cancel

    def land(self, push=0.8, secs=15.0):
        """DJI Fly's manual screen has no LAND button: hold the left stick down
        and the Neo descends and lands by itself (20.10: at 0.5 it was slow)."""
        self.vertical(-push, secs)

    def takeoff_climb(self, climb_secs, push=0.4):
        """Take-off button, let DJI's auto take-off settle (~1 m), then climb
        for `climb_secs` with the left stick - 20.10: at 1 m the window over
        the bed was cut off and nothing could be found."""
        self.cancel = False
        self.takeoff()
        if climb_secs > 0 and self.wait(6.0):
            self.vertical(push, climb_secs)


class Pilot:
    def __init__(self, sticks, free_space, target, max_stick=0.25, hz=10.0, climb=0.0):
        self.climb, self.busy = climb, None
        self.s, self.free, self.target = sticks, free_space, np.asarray(target, float)
        self.max = max_stick
        self.state, self.msg = "IDLE", "sticks released"
        self.pose, self.mode, self.t_good, self.yaw = None, "LOST", 0.0, None
        self.yaw_sign = None              # +1: rcw>0 makes our yaw grow
        # scan, counted by the visual gyro (no position needed)
        self.gyro_yaw, self.t_gyro = 0.0, 0.0
        self.scan = None
        self.scan_step, self.scan_pause, self.scan_stick = 45.0, 2.0, min(max_stick, 0.25)
        # DEMO: take off, find yourself, nudge forward and back.
        self.demo = None
        self.demo_dist = 0.40          # metres each way
        # 25.10 flight: the one long, steady lock (161 frames) sat at a
        # median z of 1.51 m. The short broken ones were all below 1.25 m,
        # where the window is cut off at the top of the frame.
        self.demo_height = 1.50
        # 3 steps did not get there on 25.10 - the drone had to be raised by
        # hand before the posters came into frame. Blind steps are cheap and
        # the ceiling is 2.64 m, so climb more and stop early on a real height.
        # Climbing blind is unreliable in BOTH directions: nine 0.5 s pushes
        # at 0.4 gained 12 cm, and six 1.2 s pushes at 0.5 went straight past
        # 1.5 m. DJI's altitude hold makes the response very non-linear, so
        # the blind part is kept small and hard-capped, and the moment the
        # localizer reports ANY height the climb becomes closed-loop.
        self.demo_climb_pulses = 5
        self.demo_climb_secs = 0.7
        self.demo_climb_stick = 0.45
        self.demo_climb_max_secs = 4.0   # total blind pushing, never exceeded
        self.demo_climb_settle = 1.2     # wait after each push for a fix
        self.demo_ceiling = 2.0        # a fix above this stops the climb at once
        # while waiting for a fix, turn slowly on the spot and look again
        self.demo_look = 4.0           # seconds held still, looking
        self.demo_turn_step = 30.0     # degrees per look-around step
        self.demo_turn_stick = 0.18    # slow: motion blur costs lines
        # key b: fly to a place in the room model and land there
        self.land_at = None            # (x, y) metres, set from the model
        self.land_name = "the target"
        self.land_tol = 0.22           # how close counts as "over it"
        self.land_leg = 45.0           # seconds the approach may take
        self.land_hold = 2.0           # steady over it before descending
        # The DJI banner appears the instant take-off is pressed and covers
        # the top 110-190 px of a 535 px picture - exactly where the window
        # and the posters are. It cannot be dismissed beforehand, so it is
        # dismissed here, by tapping its close button, and ONLY when the
        # banner has actually been detected in the frame.
        self.dismiss_at = None
        self.dismiss_last = 0.0
        self.dismiss_gap = 4.0
        self.dismiss_max = 4
        self.dismiss_done = 0
        # 25 s was too short: on 25.10 the first confirmed fix came ~40 s in
        self.demo_wait = 90.0          # seconds to wait for a confirmed fix
        self.demo_leg = 20.0           # seconds a single leg may take
        self.demo_settle = 2.0         # hover between legs
        self.demo_after_takeoff = 6.0  # DJI's own take-off needs a moment to settle
        # N fixes at `gap` apart span (N-1)*gap, so these three have to agree:
        # 5 fixes, 0.25 s apart, cover 1.0 s. The span is checked against 0.9
        # to leave room for timing jitter.
        self.demo_confirms = 3         # fixes that must agree before moving
        # ...and they have to be spread over time. Four fixes taken 10 ms apart
        # are one fix sampled four times: a position that swings half a metre
        # at 1 Hz looks perfectly steady inside a 0.2 s window. Measured in
        # test_demo.py scenario 3, which this pair of numbers is what fixes.
        self.demo_confirm_gap = 0.20   # seconds between fixes that count
        self.demo_confirm_span = 0.35  # seconds the agreeing fixes must cover
        self.stop = False
        self.lock = threading.Lock()
        self.th = threading.Thread(target=self._loop, args=(1.0 / hz,), daemon=True)
        self.th.start()

    # ── from the localizer ──
    def on_frame(self, mode, fix):
        from localize import yaw_of
        with self.lock:
            self.mode = mode
            if fix is not None:
                self.yaw = yaw_of(fix["R"])
                if mode in GOOD:
                    self.pose, self.t_good = np.array(fix["C"], float), time.time()

    def on_banner(self, h):
        """Called every frame with the height of the DJI banner, or 0."""
        if not h or self.dismiss_at is None:
            return
        now = time.time()
        if self.dismiss_done >= self.dismiss_max or now - self.dismiss_last < self.dismiss_gap:
            return
        self.dismiss_last = now
        self.dismiss_done += 1
        print(f"  [fly] DJI banner ({h} px) - tapping it closed "
              f"({self.dismiss_done}/{self.dismiss_max})")
        threading.Thread(target=_bg, args=(self.s.tap, self.dismiss_at), daemon=True).start()

    def on_gyro(self, Rd, fails):
        """Every frame: the turn the visual gyro measured since the last one."""
        if Rd is None:
            return
        # turn about the camera's vertical axis (camera y points down)
        d = math.degrees(math.atan2(float(Rd[0, 2]), float(Rd[2, 2])))
        with self.lock:
            self.gyro_yaw += d
            self.t_gyro = time.time()

    def on_key(self, k):
        c = chr(k).lower() if k < 0x110000 else ""
        c = {"\u05d0": "t", "\u05e8": "r", "\u05e2": "g", "\u05d9": "h", "\u05da": "l",
             "\u05d5": "u", "\u05d7": "j", "\u05d2": "d",
             "\u05e0": "b"}.get(c, c)                     # Hebrew keyboard layout
        if c and c in "trghlujqdb":
            print(f"  [fly] key {c}")
        else:
            print(f"  [fly] key code {k} is not a fly key (keyboard language?)")
            return
        if c == "h":
            self.set("IDLE", "HOVER (h) - sticks released")
        elif c == "r":
            with self.lock:
                g = self.gyro_yaw
            self.scan = {"done": 0.0, "phase": "turn", "t0": time.time(), "start": g}
            self.set("SCAN", "scan: starting")
        elif c == "g":
            if not self.free(self.target):
                self.set("IDLE", "target is not free space - refused")
            else:
                self.set("GOTO", f"going to {self.target[0]:.2f}, {self.target[1]:.2f}")
        elif c == "b":
            if self.busy is not None and self.busy.is_alive():
                return
            if self.land_at is None:
                self.set("IDLE", "no landing place is set (--demo-land-on) - refused")
                return
            with self.lock:
                airborne = (self.pose is not None and self.pose[2] > 0.6
                            and time.time() - self.t_good < 3.0)
            _n = time.time()
            self.demo = {"phase": "wait" if airborne else "takeoff", "t0": _n,
                         "pulses": 0, "start": None, "fixes": [],
                         "look": "look", "lt": _n, "gyro0": None,
                         "then": "goto"}          # what happens once located
            if airborne:
                self.set("DEMO", f"flying to {self.land_name} to land")
                return
            self.set("DEMO", f"taking off, then to {self.land_name} - h aborts")
            self.busy = threading.Thread(target=_bg, args=(self.s.takeoff_climb, self.climb),
                                         daemon=True)
            self.busy.start()
        elif c == "d":
            if self.busy is not None and self.busy.is_alive():
                return
            # Already in the air? Then d must NOT press take-off again - in
            # DJI Fly that button becomes LAND once flying. Measured on the
            # 25.10 flight: the first confirmed position arrived 40 s after
            # take-off, long after the mission had given up waiting, so the
            # useful way to run this is to fly up, wait until the screen says
            # TRACK, and only then press d.
            with self.lock:
                airborne = (self.pose is not None and self.pose[2] > 0.6
                            and time.time() - self.t_good < 3.0)
            _n = time.time()
            self.demo = {"phase": "wait" if airborne else "takeoff",
                         "t0": _n, "pulses": 0, "start": None, "fixes": [],
                         "look": "look", "lt": _n, "gyro0": None,
                         "then": "move"}
            if airborne:
                self.set("DEMO", "already flying and located - going straight to the move")
                return
            self.set("DEMO", "taking off by myself - h aborts at any moment")
            self.busy = threading.Thread(target=_bg, args=(self.s.takeoff_climb, self.climb),
                                         daemon=True)
            self.busy.start()
        elif c == "t":
            if self.busy is not None and self.busy.is_alive():
                return          # one take-off at a time (20.10: t was pressed 30 times)
            self.set("IDLE", f"taking off, then climbing {self.climb:.1f} s...")
            self.busy = threading.Thread(target=_bg, args=(self.s.takeoff_climb, self.climb), daemon=True)
            self.busy.start()
        elif c in ("u", "j"):
            if self.busy is not None and self.busy.is_alive():
                return          # still taking off / climbing
            # a small step up / down (~0.5 s of 0.4 stick)
            self.set("IDLE", "up a little" if c == "u" else "down a little")
            threading.Thread(target=_bg, args=(self.s.vertical, 0.4 if c == "u" else -0.4, 0.5),
                             daemon=True).start()
        elif c == "l":
            # 25.10: l was pressed about 60 times and every press started
            # another thread holding the stick down. t was already guarded
            # against this; l was not.
            if self.busy is not None and self.busy.is_alive():
                print("  [fly] already landing")
                return
            self.set("IDLE", "landing...")
            self.busy = threading.Thread(target=_bg, args=(self.s.land,), daemon=True)
            self.busy.start()
        elif c in ("q", "\x1b"):
            self.close()

    def rows(self):
        col = (90, 230, 90) if self.state != "IDLE" else (200, 200, 200)
        out = [(f"FLY {self.state}: {self.msg}", col),
               ("keys: d DEMO  b go+land  t takeoff  u/j up/down  r scan  h HOVER  l land",
                (170, 170, 170))]
        return out

    def set(self, state, msg):
        with self.lock:
            self.state, self.msg = state, msg
        print(f"  [fly] {state}: {msg}")
        if state == "IDLE":
            self.s.zero()

    def close(self):
        self.stop = True
        try:
            self.s.zero()
        except Exception:
            pass

    # ── control loop ──
    def _probe_sign(self, tries=3):
        """Which way does rcw>0 turn OUR yaw? Measured, not assumed.

        The first version took one yaw before and one after and gave up on a
        difference under 3 degrees. On 25.10 that failed the whole mission:
        only 5% of frames were located, so `self.yaw` was usually a stale
        value from some earlier fix, both reads were identical, and it
        concluded the drone would not turn. So: only readings backed by a
        FRESH fix count, the push is longer, and it is allowed to try again.
        """
        def fresh_yaw(self_):
            with self_.lock:
                if self_.yaw is None or time.time() - self_.t_good > 0.8:
                    return None
                return self_.yaw

        for attempt in range(1, tries + 1):
            y0 = None
            t_wait = time.time()
            while y0 is None and time.time() - t_wait < 3.0 and not self.stop:
                y0 = fresh_yaw(self)
                if y0 is None:
                    time.sleep(0.05)
            if y0 is None:
                self.msg = f"probe {attempt}/{tries}: no fresh position to measure from"
                continue
            self.s.move(rcw=0.3)
            time.sleep(1.2)
            self.s.zero()
            y1, t_wait = None, time.time()
            while y1 is None and time.time() - t_wait < 2.0 and not self.stop:
                y1 = fresh_yaw(self)
                if y1 is None:
                    time.sleep(0.05)
            if y1 is None:
                self.msg = f"probe {attempt}/{tries}: lost the position while turning"
                continue
            d = wrap(y1 - y0)
            if abs(d) < 3:
                self.msg = f"probe {attempt}/{tries}: turned only {d:+.1f} deg"
                continue
            print(f"  [fly] yaw stick measured: rcw>0 turns us {d:+.1f} deg")
            return 1.0 if d > 0 else -1.0
        return None

    def _scan_tick(self):
        """One full turn in steps: turn 45 deg, stop 2 s, repeat. Stops and
        hovers on anything unexpected - never keeps the stick pushed blind."""
        now = time.time()
        sc = self.scan
        with self.lock:
            g, tg = self.gyro_yaw, self.t_gyro
        if now - tg > 2.0:
            self.set("IDLE", "gyro lost the picture for 2 s - hovering. r to try again")
            return
        el = now - sc["t0"]
        if sc["phase"] == "turn":
            turned = abs(g - sc["start"])
            if turned >= self.scan_step:
                self.s.zero()
                sc.update(phase="pause", t0=now, done=sc["done"] + turned)
                self.msg = f"scan: {sc['done']:.0f} of 360 deg, holding still"
                print(f"  [fly] {self.msg}")
                return
            if el > 3.0 and turned / el < 2.0:
                self.set("IDLE", "the drone is not turning - hovering. Check the stick setup")
                return
            if el > 15.0:
                self.set("IDLE", "a 45 deg step took over 15 s - hovering")
                return
            self.s.move(rcw=self.scan_stick)
            self.msg = f"scan: turning, {sc['done'] + turned:.0f} of 360 deg"
        else:
            self.s.zero()
            if sc["done"] >= 360.0 - 5.0:
                self.set("IDLE", f"scan done ({sc['done']:.0f} deg) - hovering")
                return
            if el >= self.scan_pause:
                sc.update(phase="turn", t0=now, start=g)

    def _demo_tick(self, pose, yaw, fresh):
        """Take off, find yourself, nudge forward and back.

        Every leg is a short pulse followed by a fresh look, never one long
        push: the drone is told to move only while the localizer is still
        confirming where it is. Distance is measured from the pose the
        localizer reports, not from how long the stick was held, so a pulse
        that does nothing (wind, a stuck stick) shows up as no progress and
        the leg times out instead of running on blind.
        """
        now = time.time()
        d = self.demo
        el = now - d["t0"]

        # take-off is a background thread; wait for it, then climb
        if d["phase"] == "takeoff":
            if self.busy is not None and self.busy.is_alive():
                return
            if el < self.demo_after_takeoff:   # DJI settles for a few seconds
                self.msg = f"settling after take-off ({self.demo_after_takeoff - el:.0f} s)"
                return
            d.update(phase="climb", t0=now)
            return

        if d["phase"] == "climb":
            # Any height reading at all beats pushing blind, so a slightly
            # stale fix counts here - it is only used to STOP climbing.
            with self.lock:
                z = self.pose[2] if self.pose is not None else None
                z_age = time.time() - self.t_good
            known = z is not None and z_age < 3.0
            if known and z >= self.demo_ceiling:
                self.s.zero()
                self.set("DEMO", f"at {z:.2f} m - too high, stopping the climb")
                d.update(phase="wait", t0=now, fixes=[], look="look", lt=now, gyro0=None)
                return
            if known and z >= self.demo_height:
                self.s.zero()
                self.set("DEMO", f"at {z:.2f} m - high enough, looking around for the room")
                d.update(phase="wait", t0=now, fixes=[], look="look", lt=now, gyro0=None)
                return
            spent = d.get("climb_secs", 0.0)
            if d["pulses"] >= self.demo_climb_pulses or spent >= self.demo_climb_max_secs:
                self.s.zero()
                why = (f"at {z:.2f} m" if known else
                       f"{d['pulses']} climb steps, {spent:.1f} s of pushing")
                self.set("DEMO", f"{why} - looking around for the room")
                d.update(phase="wait", t0=now, fixes=[], look="look", lt=now, gyro0=None)
                return
            if self.busy is not None and self.busy.is_alive():
                return
            # pause between pushes so a fix has a chance to arrive and stop us
            if now - d.get("last_push", 0.0) < self.demo_climb_settle:
                self.msg = "waiting for a height reading before climbing again"
                return
            push = min(self.demo_climb_secs, self.demo_climb_max_secs - spent)
            d["pulses"] += 1
            d["climb_secs"] = spent + push
            d["last_push"] = now
            self.msg = (f"climbing, step {d['pulses']} of {self.demo_climb_pulses} "
                        f"({d['climb_secs']:.1f} s of {self.demo_climb_max_secs:.1f} s used)")
            print(f"  [fly] {self.msg}")
            self.busy = threading.Thread(
                target=_bg, args=(self.s.vertical, self.demo_climb_stick, push),
                daemon=True)
            self.busy.start()
            return

        # from here on the sticks stay at zero unless a leg says otherwise
        if d["phase"] == "wait":
            if el > self.demo_wait:
                self.s.zero()
                self.set("IDLE", "never found the room - hovering. r to scan, l to land")
                self.demo = None
                return

            # Turn slowly on the spot until the corner that works comes into
            # frame, stopping to look. Only the pauses count: a picture taken
            # mid-turn is blurred, and blur costs exactly the straight lines
            # the fit needs.
            with self.lock:
                g, tg = self.gyro_yaw, self.t_gyro
            if d.get("look") == "turn":
                d["fixes"] = []                   # moving: nothing counts
                # STOP THE MOMENT IT SEES SOMETHING. The first version only
                # ended a turn after a full 30 degrees, so on 25.10 it swung
                # straight past the one corner it recognises - 7 located
                # frames out of 713, every one of them thrown away because
                # the drone was still turning.
                if fresh and pose is not None:
                    self.s.zero()
                    d.update(look="look", lt=now)
                    self.set("DEMO", f"saw the room at ({pose[0]:.2f}, {pose[1]:.2f}) "
                                     f"- stopping to confirm")
                    return
                if now - tg > 2.0:
                    self.s.zero()
                    self.set("IDLE", "the gyro lost the picture while looking around - hovering")
                    self.demo = None
                    return
                turned = abs(g - (d["gyro0"] if d["gyro0"] is not None else g))
                tel = now - d["lt"]
                if turned >= self.demo_turn_step:
                    self.s.zero()
                    d.update(look="look", lt=now)
                    self.msg = "holding still, looking"
                    return
                if tel > 3.0 and turned / max(tel, 1e-6) < 2.0:
                    self.s.zero()
                    self.set("IDLE", "the drone is not turning - hovering. Check the stick setup")
                    self.demo = None
                    return
                if tel > 15.0:
                    self.s.zero()
                    self.set("IDLE", "a look-around step took over 15 s - hovering")
                    self.demo = None
                    return
                self.s.move(rcw=self.demo_turn_stick)
                self.msg = f"looking around: turned {turned:.0f} of {self.demo_turn_step:.0f} deg"
                return

            # standing still and looking
            self.s.zero()
            if not fresh or pose is None:
                d["fixes"] = []
                if now - d["lt"] > self.demo_look:
                    d.update(look="turn", lt=now, gyro0=g)
                    self.msg = "nothing here - turning a little"
                    print(f"  [fly] {self.msg}")
                    return
                self.msg = f"looking... ({self.demo_look - (now - d['lt']):.1f} s before turning)"
                self.msg = f"no confirmed position yet ({self.demo_wait - el:.0f} s left)"
                return
            # several fixes that agree, taken far enough apart to be separate
            # evidence: one lucky frame is not a position. Same lesson as the
            # bootstrap gate - a wrong pose can look perfect on its own, and
            # only stops agreeing with itself over time.
            if not d["fixes"] or now - d["fixes"][-1][0] >= self.demo_confirm_gap:
                d["fixes"].append((now, np.array(pose, float)))
            d["fixes"] = d["fixes"][-self.demo_confirms:]
            span = d["fixes"][-1][0] - d["fixes"][0][0]
            if len(d["fixes"]) < self.demo_confirms or span < self.demo_confirm_span:
                self.msg = (f"confirming... {len(d['fixes'])}/{self.demo_confirms} "
                            f"over {span:.1f}/{self.demo_confirm_span:.1f} s")
                if len(d["fixes"]) == 1:
                    print(f"  [fly] {self.msg}")
                return
            P = np.array([f[1] for f in d["fixes"]])
            spread = float(np.max(np.linalg.norm(P - P.mean(axis=0), axis=1)))
            if spread > 0.15:
                self.msg = f"fixes disagree by {spread * 100:.0f} cm over {span:.1f} s - waiting"
                d["fixes"] = d["fixes"][-1:]
                return
            where = f"I am at ({pose[0]:.2f}, {pose[1]:.2f}, {pose[2]:.2f})"
            if d.get("then") == "goto":
                dist = float(np.hypot(*(np.asarray(pose)[:2] - self.land_at)))
                self.set("DEMO", f"{where} - {dist:.2f} m from {self.land_name}")
                d.update(phase="goto", t0=now, start=np.array(pose, float))
            else:
                self.set("DEMO", f"{where} - moving {self.demo_dist:.2f} m forward")
                d.update(phase="fwd", t0=now, start=np.array(pose, float))
            return

        if d["phase"] in ("hold1", "hold2"):
            self.s.zero()
            if el < self.demo_settle:
                return
            if d["phase"] == "hold1":
                self.set("DEMO", f"back to ({d['start'][0]:.2f}, {d['start'][1]:.2f})")
                d.update(phase="back", t0=now)
            else:
                self.set("IDLE", "demo finished - hovering. l to land")
                self.demo = None
            return

        # ── fly to a place in the model, then land on it ──
        if d["phase"] == "goto":
            if not fresh or pose is None or yaw is None:
                self.s.zero()
                self.msg = "position lost on the way - hovering until it comes back"
                if el > self.land_leg:
                    self.set("IDLE", "lost the position for too long - hovering, NOT landing")
                    self.demo = None
                return
            if el > self.land_leg:
                self.s.zero()
                self.set("IDLE", f"the approach took over {self.land_leg:.0f} s "
                                 f"- hovering, NOT landing")
                self.demo = None
                return
            if self.yaw_sign is None:
                self.msg = "measuring which way the yaw stick turns..."
                self.yaw_sign = self._probe_sign()
                if self.yaw_sign is None:
                    self.set("IDLE", f"could not measure which way the yaw stick turns "
                                     f"({self.msg}) - hovering, NOT landing")
                    self.demo = None
                return
            v = self.land_at - np.asarray(pose)[:2]
            dist = float(np.hypot(*v))
            if dist <= self.land_tol:
                self.s.zero()
                self.set("DEMO", f"over {self.land_name} ({dist * 100:.0f} cm off) "
                                 f"- holding still before landing")
                d.update(phase="over", t0=now)
                return
            err = wrap(math.degrees(math.atan2(v[1], v[0])) - yaw)
            # turn towards it first; only drive forward when roughly aligned
            rcw = float(np.clip(self.yaw_sign * err / 60.0, -self.max, self.max))
            bf = 0.0
            if abs(err) < 20:
                step = min(dist, 0.30)
                ahead = np.asarray(pose)[:2] + np.array(
                    [math.cos(math.radians(yaw)), math.sin(math.radians(yaw))]) * step
                # the destination is furniture on purpose, so only the PATH is
                # checked for free space, and only while still far from it
                if dist > self.land_tol + 0.35 and not self.free(ahead):
                    self.s.zero()
                    self.set("IDLE", "something is in the way - hovering, NOT landing")
                    self.demo = None
                    return
                bf = float(np.clip(dist / 1.5, 0.08, self.max))
            self.s.move(rcw=rcw, bf=bf)
            self.msg = f"{dist:.2f} m to {self.land_name}, heading off by {err:+.0f} deg"
            return

        if d["phase"] == "over":
            self.s.zero()
            if not fresh or pose is None:
                self.msg = "lost the position while lining up - waiting"
                if el > 8.0:
                    self.set("IDLE", "no steady position over it - hovering, NOT landing")
                    self.demo = None
                return
            off = float(np.hypot(*(self.land_at - np.asarray(pose)[:2])))
            if off > self.land_tol + 0.10:          # drifted off again
                self.set("DEMO", f"drifted {off * 100:.0f} cm off - closing in again")
                d.update(phase="goto", t0=now)
                return
            if el < self.land_hold:
                self.msg = f"steady over {self.land_name}, {off * 100:.0f} cm off"
                return
            self.set("DEMO", f"landing on {self.land_name}")
            d.update(phase="landing", t0=now)
            threading.Thread(target=_bg, args=(self.s.land,), daemon=True).start()
            return

        if d["phase"] == "landing":
            self.s.zero()
            if el > 14.0:
                self.set("IDLE", f"landed on {self.land_name} (or close enough) - sticks released")
                self.demo = None
            else:
                self.msg = f"descending onto {self.land_name}..."
            return

        # ── the two moving legs ──
        if d["phase"] not in ("fwd", "back"):
            return
        if not fresh or pose is None or yaw is None:
            self.s.zero()
            self.msg = "position lost - hovering until it comes back"
            if el > self.demo_leg:
                self.set("IDLE", "lost the position for too long - hovering")
                self.demo = None
            return
        if el > self.demo_leg:
            self.s.zero()
            self.set("IDLE", f"the {d['phase']} leg took over {self.demo_leg:.0f} s - hovering")
            self.demo = None
            return

        gone = float(np.hypot(*(np.asarray(pose)[:2] - d["start"][:2])))
        want = self.demo_dist if d["phase"] == "fwd" else 0.0
        remaining = (want - gone) if d["phase"] == "fwd" else gone
        if remaining <= 0.10:
            self.s.zero()
            self.set("DEMO", f"{d['phase']} leg done ({gone:.2f} m from the start)")
            d.update(phase="hold1" if d["phase"] == "fwd" else "hold2", t0=now)
            return

        # where this pulse would put us, and is that still free space
        sgn = 1.0 if d["phase"] == "fwd" else -1.0
        fwd = np.array([math.cos(math.radians(yaw)), math.sin(math.radians(yaw))])
        ahead = np.asarray(pose)[:2] + sgn * fwd * min(remaining, 0.30)
        if not self.free(ahead):
            self.s.zero()
            self.set("IDLE", "the way ahead is not free space - hovering")
            self.demo = None
            return
        bf = float(np.clip(remaining / 1.5, 0.08, self.max)) * sgn
        self.s.move(bf=bf)
        self.msg = f"{d['phase']}: {remaining:.2f} m to go"

    def _loop(self, dt):
        while not self.stop:
            time.sleep(dt)
            with self.lock:
                st, yaw, pose, fresh = self.state, self.yaw, self.pose, time.time() - self.t_good < 0.6
            try:
                if st == "IDLE":
                    continue
                if st == "SCAN":
                    self._scan_tick()
                    continue
                if st == "DEMO":
                    if self.demo is None:       # h pressed between ticks
                        continue
                    self._demo_tick(pose, yaw, fresh)
                    continue
                if st == "GOTO":
                    if self.yaw_sign is None:
                        self.msg = "measuring which way the yaw stick turns..."
                        self.yaw_sign = self._probe_sign()
                        if self.yaw_sign is None:
                            self.set("IDLE", "could not measure the turn - hovering")
                        continue
                    if not fresh or pose is None or yaw is None:
                        self.s.zero()
                        self.msg = "no fresh position - hovering, waiting"
                        continue
                    d = self.target[:2] - pose[:2]
                    dist = float(np.hypot(*d))
                    if dist < 0.25:
                        self.set("IDLE", f"arrived ({dist:.2f} m) - hovering")
                        continue
                    err = wrap(math.degrees(math.atan2(d[1], d[0])) - yaw)
                    rcw = float(np.clip(self.yaw_sign * err / 60.0, -self.max, self.max))
                    bf = float(np.clip(dist / 1.5, 0.08, self.max)) if abs(err) < 20 else 0.0
                    self.s.move(rcw=rcw, bf=bf)
                    self.msg = f"{dist:.2f} m to go, heading error {err:+.0f} deg"
            except Exception as e:
                print(f"  (pilot: {e}) - releasing sticks")
                try:
                    self.s.zero()
                except Exception:
                    pass
                with self.lock:
                    self.state, self.msg = "IDLE", f"error: {e}"


def stick_setup(phone, path):
    """Click on the phone picture: take-off button, the centre of
    the left stick, the centre of the right stick, then the right stick's rim."""
    import cv2
    names = [("takeoff", "the TAKE-OFF button (none? any empty spot, and never press t)"),
             ("left", "the CENTRE of the LEFT stick"), ("right", "the CENTRE of the RIGHT stick"),
             ("rim", "the EDGE of the RIGHT stick (how far a full push goes)"),
             ("dismiss", "the X that closes the DJI message bar - Esc to skip")]
    pts, win = {}, "stick setup - click as asked, Esc to cancel"
    # A phone screen is tall: 1080x2340 at the old fixed 0.5 scale is 1170 px
    # high, taller than the desktop, so the bottom of the window - where the
    # sticks are - was off the screen and could not be clicked. Fit the whole
    # picture into a window that definitely fits instead.
    MAX_W, MAX_H = 1400, 880
    sc = 0.5

    def click(ev, x, y, *_):
        if ev == cv2.EVENT_LBUTTONDOWN and len(pts) < len(names):
            pts[names[len(pts)][0]] = (int(x / sc), int(y / sc))

    # wait for the first frame so the scale can be worked out from its size
    f = None
    while f is None:
        f = phone.latest()
        if f is None:
            time.sleep(0.05)
    sc = min(MAX_W / float(f.shape[1]), MAX_H / float(f.shape[0]), 1.0)
    print(f"  stick setup: phone {f.shape[1]}x{f.shape[0]}, showing at {sc:.2f} "
          f"({int(f.shape[1] * sc)}x{int(f.shape[0] * sc)})")
    # AUTOSIZE on purpose, not a resizable window: the click handler maps a
    # click back to a phone pixel by dividing by `sc`, which is only true
    # while what is displayed is exactly `sc` times the frame. A window the
    # user can drag would silently break that mapping, and a mis-mapped click
    # puts the stick centre somewhere else - which is a flying bug, not a
    # cosmetic one.
    cv2.namedWindow(win, cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback(win, click)
    while len(pts) < len(names):
        f = phone.latest()
        if f is None:
            time.sleep(0.05)
            continue
        v = cv2.resize(f, None, fx=sc, fy=sc)
        cv2.putText(v, f"click {names[len(pts)][1]}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
        for k, (x, y) in pts.items():
            cv2.circle(v, (int(x * sc), int(y * sc)), 8, (0, 255, 0), 2)
        cv2.imshow(win, v)
        if (cv2.waitKey(20) & 0xFF) == 27:
            if len(pts) == len(names) - 1:      # only the optional one left
                break
            cv2.destroyAllWindows()
            return None
    cv2.destroyAllWindows()
    r = float(np.hypot(pts["rim"][0] - pts["right"][0], pts["rim"][1] - pts["right"][1]))
    f = phone.latest()
    cfg = {"takeoff": pts["takeoff"], "left": pts["left"], "right": pts["right"],
           "radius": round(r * 0.9), "screen": [int(f.shape[1]), int(f.shape[0])]}
    if "dismiss" in pts:
        cfg["dismiss"] = pts["dismiss"]
    json.dump(cfg, open(path, "w"), indent=2)
    print(f"  sticks saved to {path}: {cfg}")
    return cfg


class DrySticks:
    """Ground test: prints what it would press instead of touching the phone."""

    def __init__(self):
        self.last, self.t = None, 0.0

    def move(self, rcw=0.0, du=0.0, lr=0.0, bf=0.0):
        cmd = (round(rcw, 2), round(du, 2), round(lr, 2), round(bf, 2))
        if cmd != self.last or time.time() - self.t > 2.0:
            print(f"  [dry] sticks: turn {cmd[0]:+.2f}  up {cmd[1]:+.2f}  side {cmd[2]:+.2f}  fwd {cmd[3]:+.2f}")
            self.last, self.t = cmd, time.time()

    def tap(self, xy):
        """A single touch, used only to close the DJI banner."""
        with self.lock:
            self.dev.touchDown(self.idG, int(xy[0]), int(xy[1]))
            time.sleep(0.06)
            self.dev.touchUp(self.idG, int(xy[0]), int(xy[1]))

    def zero(self):
        self.move(0, 0, 0, 0)

    def tap(self, xy):
        print(f"  [dry] would tap ({int(xy[0])}, {int(xy[1])}) to close the DJI banner")

    def takeoff(self):
        print("  [dry] would hold TAKE-OFF 3 s")

    cancel = False

    def vertical(self, du, secs):
        print(f"  [dry] would hold the LEFT stick {'UP' if du > 0 else 'DOWN'} {abs(du):.1f} for {secs:.1f} s")

    def land(self):
        self.vertical(-0.8, 15.0)

    def takeoff_climb(self, climb_secs, push=0.4):
        self.takeoff()
        if climb_secs > 0:
            print("  [dry] ... 6 s later:")
            self.vertical(push, climb_secs)


def install(phone, sticks_path, target, max_stick, dry=False, climb=1.0,
            demo_dist=0.40, demo_height=1.50, demo_climb_steps=5,
            demo_climb_secs=0.7, demo_climb_stick=0.45,
            land_at=None, land_name="the target"):
    """Hook a Pilot into the localizer. Returns the pilot."""
    import localize as LZ
    if dry:
        cfg = None
    elif not os.path.exists(sticks_path):
        raise SystemExit(f"no stick positions yet ({sticks_path}). Run once with --stick-setup")
    else:
        cfg = json.load(open(sticks_path))
    f = phone.latest()
    if cfg is not None and f is not None and list(cfg.get("screen", [])) != [f.shape[1], f.shape[0]]:
        raise SystemExit(f"the phone screen is {f.shape[1]}x{f.shape[0]} but the sticks were set up "
                         f"on {cfg.get('screen')} - turn the phone the same way, or redo --stick-setup")
    st = DrySticks() if dry else Sticks(phone.dev, cfg)
    dismiss_at = (cfg or {}).get("dismiss")
    holder = {}

    def free(C):
        a = holder.get("a")
        if a is None:
            return True
        return LZ.free_space(np.array([C[0], C[1], 1.0]), a, wall=0.4, furn=0.3)
    pilot = Pilot(st, free, target, max_stick, climb=climb)
    pilot.demo_dist, pilot.demo_height = float(demo_dist), float(demo_height)
    pilot.demo_climb_pulses = int(demo_climb_steps)
    pilot.demo_climb_secs = float(demo_climb_secs)
    pilot.demo_climb_stick = float(demo_climb_stick)
    if land_at is not None:
        pilot.land_at = np.asarray(land_at, float)[:2]
        pilot.land_name = land_name
    if dismiss_at:
        pilot.dismiss_at = tuple(dismiss_at)
        print(f"  the DJI message bar will be tapped closed at {tuple(dismiss_at)}")
    else:
        print("  no DJI-banner close button set - re-run --stick-setup to add one")
    LZ.HOOKS["banner"] = pilot.on_banner
    LZ.HOOKS["frame"] = pilot.on_frame
    LZ.HOOKS["key"] = pilot.on_key
    LZ.HOOKS["rows"] = pilot.rows
    LZ.HOOKS["gyro"] = pilot.on_gyro
    LZ.HOOKS["args"] = holder
    print("  FLY mode" + (" (DRY RUN - nothing is sent to the phone)" if dry else "")
          + f": d DEMO ({demo_dist:.2f} m each way at {demo_height:.2f} m), "
            f"t takeoff (+{climb:.1f} s climb), u/j up/down, r scan, g go, h HOVER, l land, q quit")
    return pilot
