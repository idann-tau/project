#!/usr/bin/env python3
"""
run.py - run the localizer from a config file.

    python code\\run.py configs\\idan_drone_test.json
    python code\\run.py configs\\idan_check2.json --no-show --log results\\check2.csv

A config file is where it is decided WHICH VIDEO goes with WHICH ROOM MODEL
and WHICH CAMERA CALIBRATION. That pairing is the one mistake nothing
downstream can detect: a wrong calibration does not crash, it just produces
wrong numbers. So it lives in one place, written down, not retyped.

Paths in a config are relative to the localizer folder. Anything after the
config name goes straight to localize.py and overrides the config.

The detector's catalogue (names and sizes of the rectangles to look for) is
DERIVED from the room model on every run, so editing room.json is enough -
there is no second file to forget to update.
"""
from __future__ import annotations
import json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import localize
import from_room_json


def path(p):
    if p is None:
        return None
    p = str(p)
    if "://" in p or p.isdigit():          # stream URL or camera index
        return p
    return p if os.path.isabs(p) else os.path.join(ROOT, p)


def main():
    if len(sys.argv) < 2 or sys.argv[1] in ("-h", "--help"):
        print(__doc__)
        print("configs available:")
        for f in sorted(os.listdir(os.path.join(ROOT, "configs"))):
            if f.endswith(".json"):
                c = json.load(open(os.path.join(ROOT, "configs", f), encoding="utf-8"))
                print(f"  configs\\{f:<28s} {c.get('title', '')}")
        return
    cfg_path = sys.argv[1]
    if not os.path.exists(cfg_path):
        cfg_path = path(cfg_path)
    cfg = json.load(open(cfg_path, encoding="utf-8"))
    extra = sys.argv[2:]

    model = path(cfg["model"])
    det, skipped = from_room_json.convert(
        json.load(open(model, encoding="utf-8")), verbose=False,
        skip=set(cfg.get("detector_skip", [])))
    cache = os.path.join(ROOT, "results", "cache")
    os.makedirs(cache, exist_ok=True)
    name = os.path.splitext(os.path.basename(cfg_path))[0]
    det_path = os.path.join(cache, f"{name}_detector.json")
    with open(det_path, "w") as f:
        json.dump(det, f, indent=2)
    if skipped:
        print("not used by the rectangle detector: "
              + ", ".join(f"{n} ({why})" for n, why in skipped))

    argv = ["--source", path(cfg["video"]), "--model", model,
            "--detector-model", det_path, "--calib", path(cfg["calib"]),
            "--solver", path(cfg.get("solver", "code/idan")),
            "--title", cfg.get("title", name)]
    if cfg.get("edge_skip"):
        argv += ["--edge-skip"] + list(cfg["edge_skip"])
    if cfg.get("truth"):
        argv += ["--truth"] + [str(v) for v in cfg["truth"]]
    for k, v in cfg.get("options", {}).items():
        flag = "--" + k.replace("_", "-")
        if v is True:
            argv.append(flag)
        elif v in (False, None):
            continue
        elif isinstance(v, (list, tuple)):
            argv += [flag] + [str(x) for x in v]
        else:
            argv += [flag, str(v)]
    localize.main(argv + extra)


if __name__ == "__main__":
    main()
