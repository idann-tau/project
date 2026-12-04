#!/bin/bash
# setup_pi.sh - install what the drone code needs on a Raspberry Pi (any model).
# Run once:  bash setup_pi.sh        (takes 10-30 min on a Pi Zero)
set -u
echo "== machine: $(tr -d '\0' < /proc/device-tree/model 2>/dev/null)  ($(uname -m))"
sudo apt-get update
sudo apt-get install -y python3-numpy python3-opencv ffmpeg || echo "!! numpy/opencv/ffmpeg install failed"
sudo apt-get install -y adb || sudo apt-get install -y android-tools-adb || echo "!! adb not available from apt"
echo
python3 -c "import cv2, numpy; print('OpenCV', cv2.__version__, ' numpy', numpy.__version__)" || echo "!! OpenCV not importable"
command -v adb >/dev/null && adb version | head -1 || echo "!! no adb"
command -v ffmpeg >/dev/null && ffmpeg -version | head -1 || echo "!! no ffmpeg"
echo "== done. next:  python3 pi_bench.py --quick   then   python3 pi_bench.py"
