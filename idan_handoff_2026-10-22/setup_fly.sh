#!/bin/bash
# once, on the Pi: what the flight needs (10-30 min on a Zero)
sudo apt-get update
sudo apt-get install -y python3-numpy python3-opencv python3-av \
     python3-usb1 python3-rsa python3-pyasn1 python3-cryptography libusb-1.0-0
# The adb program from apt crashes on the Zero ('Illegal instruction'): ADB is
# spoken from Python instead (adb-shell, pure Python).
pip3 install --no-deps --break-system-packages adb-shell
# let a normal user open the phone over USB (no sudo needed)
echo 'SUBSYSTEM=="usb", ENV{DEVTYPE}=="usb_device", MODE="0666"' | sudo tee /etc/udev/rules.d/51-android.rules >/dev/null
sudo udevadm control --reload-rules && sudo udevadm trigger
python3 -c "import cv2, numpy, av, adb_shell, usb1; print('OK  OpenCV', cv2.__version__, ' PyAV', av.__version__, ' adb-shell', adb_shell.__version__)"
echo "unplug and plug the phone back in once"
