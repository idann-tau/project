#!/bin/bash
# DRY: everything runs, positions are printed, NOTHING is sent to the drone.
# Live view on the PC: http://<pi-address>:8080
cd "$(dirname "$0")/localizer"
python3 code/yolo_mission.py --repo ../DJI-Neo-to-PC-main --pi-phone --no-show --no-record \
    --yolo pico_pose_trained_160x96.onnx --web 8080 --dry
