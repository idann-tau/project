# YOLO flight code on a Raspberry Pi: what is ready and what to do

Status 10.11: everything below runs on Linux. It was tested in a Linux
container: headless mode, keys typed in the terminal, the exported NCNN and
ONNX models. **It has not been tried on a Pi yet.**

## What was already adjusted in the code

| What | Where | Why on a Pi |
|---|---|---|
| `--no-show` | `yolo_mission.py` | No window and no drawing: all the CPU goes to YOLO. The state prints in the terminal when it changes. |
| Single keys in the terminal | `yolo_mission.py` (`TerminalKeys`) | Over SSH there is no window to press keys in. `t` `g` `h` `l` `q` work without Enter. On Windows the existing `msvcrt` reader stays. |
| Exported model | `yolo_export.py`, `--yolo` in `yolo_mission.py` | NCNN is the format Ultralytics recommends for a Pi. The room's words stay built in. |
| Smaller input | `--imgsz` | Measured on 48 room frames: 640 found the window in 23, 544 in 21, 416 in 18. |
| Paths | everything | `os.path` only, no Windows paths in the code. |

Measured in the cloud (x86, 2 cores), on 12 frames of the 08.11 flight:
NCNN 416 took 119 ms per frame against 136 ms for the original, and both
found the same objects in 10 of the 12 frames (the other 2: borderline
weak detections). A Pi will be slower; it has to be measured there.

## Setup on the Pi (Raspberry Pi OS 64-bit, Pi 5 recommended)

```
sudo apt update && sudo apt install -y python3-venv adb git
git clone https://github.com/idann-tau/project.git && cd project/idan_handoff_2026-10-22
python3 -m venv ~/venv && source ~/venv/bin/activate
bash install.sh          # from the repo root; detects the Pi and uses apt
cd localizer
python code/yolo_export.py                 # once: makes code/yoloe_room_416_ncnn_model
```

The phone connects to the Pi by USB, the same as to the PC (`adb devices` must
show it). On Linux the `adb` the library uses is the system one installed above.

## Flying from the Pi (over SSH)

```
python code/yolo_mission.py --repo ../DJI-Neo-to-PC-main --no-show \
    --yolo yoloe_room_416_ncnn_model --imgsz 416
```
`t` take off, `g` go, `h` STOP, `l` land, `q` quit. It saves the same
`results/yolo/fly_<time>_log.csv` and recording as on the PC.

## Still open for the Pi

1. **Speed on the Pi itself:** YOLO there may be 0.5–1 s per frame. The
   mission waits for positions between pushes, so it gets slower but stays
   safe. If it is too slow: `--imgsz 320` (export at 320 too).
2. **The stick positions** (`configs/neo_sticks.json`) belong to a phone,
   not to a computer: the same phone keeps its file.
3. **Power:** the Pi and the phone both on a battery, if the Pi flies on
   the drone. A Neo cannot carry a Pi, so for now the Pi stays on the ground
   next to the phone.
