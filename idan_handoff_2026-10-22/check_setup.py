#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
check_setup.py - is everything needed for a live flight actually here?

    python check_setup.py

Run it from this folder, on the machine that will fly the drone. It only
looks; it changes nothing and it never touches the drone.

It checks four things, in the order they will bite you:
  1. Python packages the live path imports.
  2. The DJI-Neo-to-PC library, its scrcpy server and adb.
  3. The phone: plugged in, authorised, and which one.
  4. The config that will be used: model, calibration, stick calibration.
"""
from __future__ import annotations

import importlib
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
LOC = os.path.join(HERE, "localizer")
REPO = os.path.join(HERE, "DJI-Neo-to-PC-main")
CONFIG = os.path.join(LOC, "configs", "idan_live_mirror.json")

OK, BAD, WARN = "  OK   ", "  MISSING ", "  NOTE "
problems: list[str] = []


def need(label, ok, fix="", warn_only=False):
    print(f"{OK if ok else (WARN if warn_only else BAD)}{label}")
    if not ok:
        if fix:
            print(f"         -> {fix}")
        if not warn_only:
            problems.append(label)
    return ok


print("\n1. Python packages")
print(f"       python {sys.version.split()[0]}  ({sys.executable})")
for mod, why, fix, opt in (
    ("numpy", "maths, everywhere", "pip install numpy", False),
    ("cv2", "images and the windows", "pip install opencv-python", False),
    ("av", "decodes the phone screen stream", "pip install av", False),
    ("PIL", "only to print a new chessboard", "pip install pillow", True),
):
    try:
        m = importlib.import_module(mod)
        v = getattr(m, "__version__", "")
        need(f"{mod:<6} {v:<10} {why}", True)
    except Exception:
        need(f"{mod:<6} {'':<10} {why}", False, fix, warn_only=opt)
print("       (the 'keyboard' package is only for the library's own FPVdemo.py "
      "- the flight path does not use it)")

print("\n2. The DJI-Neo-to-PC library")
need("DJI-Neo-to-PC-main/ is next to this file", os.path.isdir(REPO))
for f in ("scrcpy.py", "DJIneo.py"):
    need(f"  {f}", os.path.isfile(os.path.join(REPO, f)))
jars = [f for f in os.listdir(REPO) if f.endswith(".jar")] if os.path.isdir(REPO) else []
need(f"  scrcpy server jar ({jars[0] if jars else '-'})", bool(jars))

adb = None
for cand in (os.path.join(REPO, "adb.exe"), os.path.join(REPO, "windows", "adb.exe"), "adb"):
    try:
        subprocess.run([cand, "version"], capture_output=True, timeout=10)
        adb = cand
        break
    except Exception:
        continue
need(f"  adb runs ({adb or 'not found'})", adb is not None,
     "the bundled one is DJI-Neo-to-PC-main\\windows\\adb.exe")

# scrcpy.py calls bare "adb" with no path, and neo_live chdirs into the repo
# before calling it, so adb.exe has to sit in the REPO ROOT (or on PATH).
# Finding it only under windows\ is not enough - that was a FileNotFoundError
# deep inside scrcpy.py, which reads like a missing phone rather than a
# missing adb. This is what the library's own README means by "extract the
# 'windows' directory in the working directory of the project".
on_path = False
try:
    subprocess.run(["adb", "version"], capture_output=True, timeout=10)
    on_path = True
except Exception:
    pass
need("  adb is where scrcpy.py will look (repo root, or PATH)",
     on_path or os.path.isfile(os.path.join(REPO, "adb.exe")),
     "copy DJI-Neo-to-PC-main\\windows\\*  into  DJI-Neo-to-PC-main\\")

print("\n3. The phone")
if adb:
    try:
        out = subprocess.run([adb, "devices"], capture_output=True, text=True, timeout=15).stdout
        lines = [l.split() for l in out.splitlines()[1:] if l.strip()]
        ready = [l[0] for l in lines if len(l) > 1 and l[1] == "device"]
        unauth = [l[0] for l in lines if len(l) > 1 and l[1] == "unauthorized"]
        if unauth:
            need(f"  phone {unauth[0]} is UNAUTHORISED", False,
                 "unlock the phone and tick 'Always allow from this computer'")
        need(f"  exactly one authorised phone ({', '.join(ready) if ready else 'none'})",
             len(ready) == 1,
             "plug it in, turn on USB debugging, and accept the prompt"
             if not ready else "more than one: pass --device <serial>")
        if ready:
            try:
                sz = subprocess.run([adb, "shell", "wm", "size"], capture_output=True,
                                    text=True, timeout=10).stdout.strip()
                print(f"         screen: {sz}")
            except Exception:
                pass
    except Exception as e:
        need(f"  adb devices failed ({e})", False)
else:
    print("       skipped - no adb")

print("\n4. The config that will be used")
need(os.path.relpath(CONFIG, HERE), os.path.isfile(CONFIG))
if os.path.isfile(CONFIG):
    cfg = json.load(open(CONFIG, encoding="utf-8"))
    model = os.path.join(LOC, cfg["model"])
    calib = os.path.join(LOC, cfg["calib"])
    if need(f"  room model  {cfg['model']}", os.path.isfile(model)):
        m = json.load(open(model, encoding="utf-8"))
        n = len(m["objects"])
        need(f"    {n} objects: {', '.join(o['name'] for o in m['objects'])}", n >= 10,
             "this looks like the old 5-object model - the full one is the project's room.json",
             warn_only=True)
    need(f"  calibration {cfg['calib']}", os.path.isfile(calib))
    if "elhar" in cfg["calib"].lower():
        print(f"{WARN}  that calibration is Elhar's phone, not yours")
        print("         -> not necessarily wrong: it is the Neo's lens as DJI Fly shows it,")
        print("            and neo_live rescales it to your screen. But verify it before")
        print("            trusting a number - see README_ANDROID.md, section 'הכיול'.")

sticks = os.path.join(LOC, "configs", "neo_sticks.json")
if os.path.isfile(sticks):
    s = json.load(open(sticks, encoding="utf-8"))
    print(f"{OK}  stick calibration exists, set up on a {s.get('screen')} screen")
    print("         -> if your phone reports a different size above, redo --stick-setup")
else:
    print(f"{WARN}  no stick calibration yet (configs/neo_sticks.json)")
    print("         -> needed only for --fly, not for watching the video.")
    print("            python code\\neo_live.py --repo ..\\DJI-Neo-to-PC-main "
          "--config configs\\idan_live_mirror.json --stick-setup")

print()
if problems:
    print(f"{len(problems)} thing(s) to fix before a live run:")
    for p in problems:
        print(f"  - {p.strip()}")
    sys.exit(1)
print("Everything the live path needs is here.")
print("Next: a dry run that touches nothing -")
print("  python code\\neo_live.py --repo ..\\DJI-Neo-to-PC-main "
      "--config configs\\idan_live_mirror.json --fly-dry --debug-jobs")
