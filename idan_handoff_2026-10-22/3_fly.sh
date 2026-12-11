#!/bin/bash
# REAL flight. Keys in this terminal:
#   t  take off, climb to ~1.2 m (once the window is seen)
#   g  1 m toward the window (over the bed), turn in place until the window above the bed is seen again, land
#   h  STOP (hover)   l  land   q  quit
# Someone stands by to catch the drone. Live view: http://<pi-address>:8080
cd "$(dirname "$0")/localizer"
python3 code/yolo_mission.py --repo ../DJI-Neo-to-PC-main --pi-phone --no-show --no-record \
    --yolo pico_pose_trained_160x96.onnx --web 8080 --up-to 1.2 --dist 1.0 \
    --speed 0.4 --min-turn 180 --turn-stick 0.4 --up-stick 0.45 --up-s 2.5
