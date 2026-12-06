#!/usr/bin/env python3
"""
make_models.py - (on the PC) build the ONNX files the Pi tests read.

    python pi_zero/make_models.py            # writes pi_zero/models/*.onnx

1. yoloe_room_{256,320,416}.onnx  - our trained room model, for pi_bench.py
2. tiny designs (untrained), for tiny_bench.py - speed only:
   femto / pico / pico_pose / nano, at 160x96 and 224x128
Needs ultralytics (PC only). ONNX opset 12 so OpenCV's dnn can read it.
"""
import os, shutil

# ultralytics is imported INSIDE the functions that need it, not here. The
# TINY table below is the one definition of what "femto" means and train_tiny.py
# imports this module purely to read it - so importing it must not require
# ultralytics at all, let alone a version new enough to have YOLOE. It did,
# and on a machine where `python3` is an older interpreter with an older
# ultralytics the training run died on `from ultralytics import YOLOE` while
# building a dictionary.
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "models")
WORK = os.path.join(HERE, "_work")


def cfg_dir():
    import ultralytics
    return os.path.join(os.path.dirname(ultralytics.__file__), "cfg", "models", "11")


def room():
    from ultralytics import YOLOE
    os.makedirs(OUT, exist_ok=True); os.makedirs(WORK, exist_ok=True)
    src = os.path.join(HERE, "..", "code", "yoloe_room.pt")
    for sz in (256, 320, 416):
        tmp = os.path.join(WORK, f"room{sz}.pt"); shutil.copy(src, tmp)
        out = YOLOE(tmp).export(format="onnx", imgsz=sz, opset=12, simplify=True, dynamic=False)
        shutil.move(out, os.path.join(OUT, f"yoloe_room_{sz}.onnx"))

TINY = {  # name: (base yaml, [depth, width, max_channels], kpt_shape)
    "nano_det": ("yolo11.yaml", [0.50, 0.25, 1024], None),
    "pico_det": ("yolo11.yaml", [0.33, 0.125, 256], None),
    "pico_pose": ("yolo11-pose.yaml", [0.33, 0.125, 256], [4, 3]),  # 4 corners per object
    "femto_det": ("yolo11.yaml", [0.33, 0.0625, 128], None),
    # femto with corners. Added 6.12 after Elhar measured the real Zero W:
    # trained pico_pose 160x96 = 0.83 s/frame, over the 0.5 s budget, while
    # femto at the same size = 0.46 s. femto_det was already fast enough and
    # was never usable - a box has no corners and cannot feed PnP - so this
    # is the smallest design that can actually fly.
    "femto_pose": ("yolo11-pose.yaml", [0.33, 0.0625, 128], [4, 3]),
}

def tiny():
    import yaml
    from ultralytics import YOLO
    os.makedirs(OUT, exist_ok=True); os.makedirs(WORK, exist_ok=True)
    cfg_root = cfg_dir()
    for name, (base, scale, kpt) in TINY.items():
        d = yaml.safe_load(open(os.path.join(cfg_root, base)))
        d["nc"] = 8; d["scales"] = {"x": scale}
        if kpt:
            d["kpt_shape"] = kpt
        cfg = os.path.join(WORK, f"{name}-x.yaml"); yaml.safe_dump(d, open(cfg, "w"))
        for h, w in ((96, 160), (128, 224)):
            out = YOLO(cfg).export(format="onnx", imgsz=[h, w], opset=12, simplify=True, dynamic=False)
            shutil.move(out, os.path.join(OUT, f"{name}_{w}x{h}.onnx"))

if __name__ == "__main__":
    room(); tiny(); shutil.rmtree(WORK, ignore_errors=True)
    print("done:", sorted(os.listdir(OUT)))
