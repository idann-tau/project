#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
test_demo.py - fly the DEMO mission on the ground, with no drone and no phone.

    python code\\test_demo.py

The pilot is given fake positions instead of the localizer's, and DrySticks
instead of a phone, so every stick command is printed rather than sent. The
point is to see the mission refuse to move when it should: no position, a
position that keeps changing its mind, a wall ahead, a position lost halfway,
and h pressed in the middle.

Five scenarios, each printing PASS or FAIL against what should happen.
"""
from __future__ import annotations

import math
import os
import sys
import threading
import time
import types

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

# neo_fly does `from localize import yaw_of` inside on_frame; stub it.
_lz = types.ModuleType("localize")
_lz.yaw_of = lambda R: float(R)       # our fake fixes carry the yaw directly
_lz.HOOKS = {}
sys.modules.setdefault("localize", _lz)

import neo_fly  # noqa: E402


class Recorder(neo_fly.DrySticks):
    """DrySticks, but remembers what it was asked to do."""

    def __init__(self):
        super().__init__()
        self.moves, self.events = [], []

    def move(self, rcw=0.0, du=0.0, lr=0.0, bf=0.0):
        self.moves.append((rcw, du, lr, bf))

    def zero(self):
        self.moves.append((0.0, 0.0, 0.0, 0.0))

    def tap(self, xy):
        self.events.append(f"tap {int(xy[0])},{int(xy[1])}")

    def takeoff(self):
        self.events.append("takeoff")

    def vertical(self, du, secs):
        self.events.append(f"vertical {du:+.1f} for {secs}s")

    def land(self):
        self.events.append("land")

    def takeoff_climb(self, climb_secs, push=0.4):
        self.events.append("takeoff")

    @property
    def pushed(self):
        """Did it ever actually command forward/back motion?"""
        return any(abs(m[3]) > 1e-6 for m in self.moves)


def build(free=lambda C: True, fast=True):
    st = Recorder()
    p = neo_fly.Pilot(st, free, target=(1.5, 1.5), max_stick=0.25, hz=20.0)
    if fast:                       # the same mission, in test time
        p.demo_after_takeoff = 0.3
        p.demo_settle = 0.2
        p.demo_wait = 3.0
        p.demo_leg = 2.0
        p.demo_climb_pulses = 2
        p.demo_look = 0.8      # look for this long before turning again
        # the confirmation window is NOT shortened: how long the fixes have to
        # agree for is the thing under test, and scenario 3 only catches a
        # jumping position because a full second of it is looked at.
    return p, st


def feed(p, pos, yaw=0.0, mode="TRACK"):
    """One frame from the localizer."""
    p.on_frame(mode, None if pos is None else {"C": np.array(pos, float), "R": yaw})


def run(p, secs, pos_at, yaw=0.0, mode="TRACK", hz=25.0):
    """Drive the pilot for `secs`, with pos_at(t) giving the position."""
    t0 = time.time()
    while time.time() - t0 < secs:
        t = time.time() - t0
        feed(p, pos_at(t), yaw, mode)
        time.sleep(1.0 / hz)


def check(name, ok, detail=""):
    print(f"  {'PASS' if ok else 'FAIL'}  {name}" + (f"   ({detail})" if detail else ""))
    return ok


results = []

# ── 1. the happy path ────────────────────────────────────────────────────
print("\n1. a clean run: takes off, finds itself, goes forward and comes back")
p, st = build()
moved = {"x": 1.00}


def happy(t):
    # the drone actually responds to the stick: integrate what was asked.
    # The gain is set so a leg finishes well inside demo_leg - otherwise the
    # mission ends on a timeout and the scenario would "pass" without ever
    # having flown it.
    m = st.moves[-1] if st.moves else (0, 0, 0, 0)
    moved["x"] += m[3] * 0.06
    return (moved["x"], 1.00, 1.40)


p.on_key(ord("d"))
run(p, 9.0, happy)
p.close()
results.append(check("finished the mission properly (not on a timeout)",
                     p.state == "IDLE" and p.demo is None and "finished" in p.msg,
                     f"state={p.state} msg={p.msg}"))
results.append(check("it did command forward motion", st.pushed))
results.append(check("it took off exactly once", st.events.count("takeoff") == 1,
                     f"events={st.events}"))
results.append(check("it came back towards where it started",
                     abs(moved["x"] - 1.00) < 0.15, f"ended at x={moved['x']:.2f}"))

# ── 2. the room is never recognised ──────────────────────────────────────
print("\n2. never finds the room: must give up and hover, never move sideways")
p, st = build()
p.on_key(ord("d"))
run(p, 5.0, lambda t: None, mode="LOST")
p.close()
results.append(check("gave up and hovered", p.state == "IDLE", f"msg={p.msg}"))
results.append(check("never pushed the stick", not st.pushed))

# ── 3. fixes that disagree ───────────────────────────────────────────────
print("\n3. the position keeps jumping: must not accept it")
p, st = build()
p.on_key(ord("d"))
run(p, 6.0, lambda t: (1.0 + 0.5 * math.sin(t * 9), 1.0, 1.40))
p.close()
results.append(check("refused to move on jumping fixes", not st.pushed, f"msg={p.msg}"))

# ── 4. a wall straight ahead ─────────────────────────────────────────────
print("\n4. no free space ahead: must refuse the leg")
p, st = build(free=lambda C: False)
p.on_key(ord("d"))
run(p, 6.0, lambda t: (1.00, 1.00, 1.40))
p.close()
results.append(check("refused and hovered", p.state == "IDLE" and "free space" in p.msg,
                     f"msg={p.msg}"))
results.append(check("never pushed into the wall", not st.pushed))

# ── 5. h in the middle ───────────────────────────────────────────────────
print("\n5. h pressed mid-mission: must stop at once and stay stopped")
p, st = build()
p.on_key(ord("d"))
run(p, 3.0, lambda t: (1.00, 1.00, 1.40))
p.on_key(ord("h"))
n_before = len(st.moves)
run(p, 1.0, lambda t: (1.00, 1.00, 1.40))
after = st.moves[n_before:]
p.close()
results.append(check("state went to IDLE", p.state == "IDLE", f"msg={p.msg}"))
results.append(check("no stick command after h",
                     all(abs(v) < 1e-9 for m in after for v in m), f"{len(after)} commands after"))

# ── 6. d pressed while already airborne ──────────────────────────────────
print("\n6. already flying and located: d must NOT press take-off again")
p, st = build()
# give it a confirmed, airborne position BEFORE pressing d
for _ in range(3):
    feed(p, (1.00, 1.00, 1.40))
    time.sleep(0.02)
p.on_key(ord("d"))
run(p, 4.0, lambda t: (1.00, 1.00, 1.40))
p.close()
results.append(check("did not press take-off", st.events.count("takeoff") == 0,
                     f"events={st.events}"))
results.append(check("went straight to looking for the room",
                     "already flying" in " ".join([p.msg]) or p.state in ("DEMO", "IDLE"),
                     f"msg={p.msg}"))


# ── 7. the corner that works is behind it ────────────────────────────────
print("\n7. nothing in front: must turn slowly on the spot, then move once it sees")
p, st = build()
seen = {"yaw": 0.0}


def gyro_turn():
    """Pretend the drone turns while rcw is pushed, and tell the pilot so."""
    m = st.moves[-1] if st.moves else (0, 0, 0, 0)
    d = m[0] * 12.0                      # degrees per tick while pushing
    seen["yaw"] += d
    Rd = np.array([[math.cos(math.radians(d)), 0, math.sin(math.radians(d))],
                   [0, 1, 0],
                   [-math.sin(math.radians(d)), 0, math.cos(math.radians(d))]])
    p.on_gyro(Rd, 0)


p.on_key(ord("d"))
t0 = time.time()
turned_before_fix = False
while time.time() - t0 < 6.0:
    # the room is only recognisable once it has turned at least 25 degrees
    pos = (1.00, 1.00, 1.40) if seen["yaw"] > 25 else None
    feed(p, pos, 0.0, "TRACK" if pos else "LOST")
    gyro_turn()
    if pos is None and any(abs(m[0]) > 1e-6 for m in st.moves[-3:]):
        turned_before_fix = True
    time.sleep(0.02)
p.close()
results.append(check("it turned on the spot while searching", turned_before_fix,
                     f"turned {seen['yaw']:.0f} deg in total"))
results.append(check("it found the room and stopped searching", seen["yaw"] > 25,
                     f"msg={p.msg}"))
results.append(check("it never gave up with 'never found'", "never found" not in p.msg,
                     f"msg={p.msg}"))


# ── 8. fly to a place in the model and land on it ────────────────────────
print("\n8. key b: must reach the target, hold, then land - and never land short")
p, st = build()
p.land_at = np.array([0.46, 0.96])      # the mattress centre in Idan's room
p.land_name = "mattress"
p.land_hold = 0.3
p.land_leg = 6.0
at = {"p": np.array([1.90, 1.60])}


def approach(t):
    m = st.moves[-1] if st.moves else (0, 0, 0, 0)
    # the drone obeys: drive along the bearing to the target when pushed
    v = p.land_at - at["p"]
    n = np.linalg.norm(v)
    if n > 1e-6 and abs(m[3]) > 1e-6:
        at["p"] = at["p"] + (v / n) * m[3] * 0.09
    return (at["p"][0], at["p"][1], 1.45)


p.yaw_sign = 1.0                        # skip the probe, it needs real turning
p.on_key(ord("b"))
t0 = time.time()
landed_at = None
while time.time() - t0 < 9.0:
    pos = approach(0)
    yaw = math.degrees(math.atan2(*(p.land_at - at["p"])[::-1]))
    feed(p, pos, yaw, "TRACK")
    if "land" in st.events and landed_at is None:
        landed_at = at["p"].copy()
    time.sleep(0.02)
p.close()
off = float(np.linalg.norm((landed_at if landed_at is not None else at["p"]) - p.land_at))
results.append(check("it landed", "land" in st.events, f"events={st.events}"))
results.append(check("it landed ON the target, not short",
                     landed_at is not None and off <= p.land_tol + 0.05,
                     f"{off*100:.0f} cm from the centre"))

# ── 9. b with the position lost on the way: must not land blind ──────────
print("\n9. position lost during the approach: must hover, never land blind")
p, st = build()
p.land_at = np.array([0.46, 0.96]); p.land_name = "mattress"
p.land_leg = 2.0; p.yaw_sign = 1.0
p.on_key(ord("b"))
t0 = time.time()
reached_goto = False
while time.time() - t0 < 6.0:
    t = time.time() - t0
    # located and approaching for the first 2.5 s - long enough to confirm
    # (5 fixes over 0.9 s) and get into the goto leg - then the room is gone
    pos = (1.90, 1.60, 1.45) if t < 2.5 else None
    feed(p, pos, 180.0, "TRACK" if pos else "LOST")
    if "m to mattress" in p.msg:
        reached_goto = True
    time.sleep(0.02)
p.close()
results.append(check("it did get as far as approaching", reached_goto, f"msg={p.msg}"))
results.append(check("did not land", "land" not in st.events, f"events={st.events}"))
results.append(check("hovered and said it was not landing",
                     p.state == "IDLE" and "NOT landing" in p.msg, f"msg={p.msg}"))


# ── 10. the climb must stop at the target height ─────────────────────────
print("\n10. a drone that climbs fast must stop at the height we asked for")
p, st = build()
p.demo_height = 1.50
p.demo_ceiling = 2.00
p.demo_climb_pulses = 9           # plenty of rope to hang itself with
p.demo_climb_secs = 0.3
p.demo_climb_settle = 0.15
p.demo_climb_max_secs = 4.0
h = {"z": 1.00}


def rising(t):
    # every climb push gains a lot of height - the 25.10 overshoot
    if "vertical" in (st.events[-1] if st.events else ""):
        h["z"] += 0.22
        st.events.append("counted")
    return (1.00, 1.00, h["z"])


p.on_key(ord("d"))
t0 = time.time()
peak = 0.0
while time.time() - t0 < 5.0:
    pos = rising(0)
    peak = max(peak, pos[2])
    feed(p, pos, 0.0, "TRACK")
    time.sleep(0.02)
p.close()
results.append(check("it stopped climbing near the target, not at the ceiling",
                     peak < p.demo_ceiling, f"reached {peak:.2f} m (ceiling guard {p.demo_ceiling})"))
results.append(check("it did not use every climb step",
                     st.events.count("vertical +0.5 for 0.3s") < 9 or peak < 1.9,
                     f"{st.events.count('vertical +0.5 for 0.3s')} pushes, peak {peak:.2f} m"))


# ── 11. it must stop turning the instant it recognises the room ──────────
print("\n11. a glimpse of the room mid-turn must stop the turn at once")
p, st = build()
p.demo_look = 0.5
seen = {"yaw": 0.0, "stopped_at": None}


def spin():
    m = st.moves[-1] if st.moves else (0, 0, 0, 0)
    d = m[0] * 10.0
    seen["yaw"] += d
    Rd = np.array([[math.cos(math.radians(d)), 0, math.sin(math.radians(d))],
                   [0, 1, 0],
                   [-math.sin(math.radians(d)), 0, math.cos(math.radians(d))]])
    p.on_gyro(Rd, 0)


p.on_key(ord("d"))
t0 = time.time()
while time.time() - t0 < 6.0:
    # the room becomes visible after only 8 degrees - well inside one
    # 30 degree step, so a turn that runs to completion would miss it
    visible = seen["yaw"] > 8
    feed(p, (1.00, 1.00, 1.45) if visible else None, 0.0, "TRACK" if visible else "LOST")
    if visible and seen["stopped_at"] is None:
        seen["stopped_at"] = seen["yaw"]
    spin()
    time.sleep(0.02)
p.close()
overshoot = seen["yaw"] - (seen["stopped_at"] or 0)
results.append(check("it did see the room", seen["stopped_at"] is not None,
                     f"turned {seen['yaw']:.0f} deg"))
results.append(check("it stopped turning promptly, well short of a full step",
                     overshoot < 15.0, f"kept turning {overshoot:.0f} deg after seeing it"))
results.append(check("it got past confirming and acted",
                     "moving" in p.msg or "m to" in p.msg or "leg" in p.msg or "finished" in p.msg,
                     f"msg={p.msg}"))


# ── 12. the DJI banner must be tapped closed, but not spammed ────────────
print("\n12. the DJI banner: tap it closed, only when present, with a limit")
p, st = build()
p.dismiss_at = (980, 250)
p.dismiss_gap = 0.3
p.dismiss_max = 3
for _ in range(50):                 # banner present on many frames in a row
    p.on_banner(150)
    time.sleep(0.02)
taps_present = sum(1 for e in st.events if "tap" in e.lower())
before = len(st.events)
for _ in range(30):                 # banner gone
    p.on_banner(0)
    time.sleep(0.01)
taps_absent = len(st.events) - before
p.close()
results.append(check("it tapped while the banner was up", taps_present >= 1,
                     f"{taps_present} taps"))
results.append(check("it did not spam - capped", taps_present <= p.dismiss_max,
                     f"{taps_present} taps, cap {p.dismiss_max}"))
results.append(check("it never tapped with no banner", taps_absent == 0,
                     f"{taps_absent} taps with no banner"))

# and with no close button configured it must do nothing at all
p2, st2 = build()
p2.dismiss_at = None
for _ in range(20):
    p2.on_banner(150)
    time.sleep(0.01)
p2.close()
results.append(check("no close button set -> no taps at all", len(st2.events) == 0,
                     f"events={st2.events}"))


print()
bad = results.count(False)
print(f"{len(results) - bad} of {len(results)} checks passed")
sys.exit(1 if bad else 0)
