#!/usr/bin/env bash
# ===================================================================
#  install.sh - Linux, including the Raspberry Pi.
#
#      bash install.sh            what you need to RUN the localizer
#      bash install.sh train      ... plus ultralytics/torch, for training
#
#  On a normal PC this builds a .venv inside this folder and installs into
#  it, so nothing touches the system Python.
#
#  On a Raspberry Pi it does NOT do that, on purpose - see below.
# ===================================================================
set -u
cd "$(dirname "$0")"
WANT_TRAIN=0
[ "${1:-}" = "train" ] && WANT_TRAIN=1

REQ="idan_handoff_2026-10-22/localizer/requirements.txt"
REQ_TRAIN="idan_handoff_2026-10-22/localizer/requirements-train.txt"

echo
echo "============================================================"
echo "  Project 3446 - local install"
echo "  folder: $(pwd)"
echo "============================================================"
echo

is_pi() { grep -qi raspberry /proc/device-tree/model 2>/dev/null; }

# ---------------------------------------------------------------- Pi
if is_pi; then
    MODEL=$(tr -d '\0' < /proc/device-tree/model)
    echo "[1/3] $MODEL"
    echo
    echo "  Installing from apt, not into a .venv, and that is deliberate:"
    echo "  pip would build numpy and OpenCV from source on this CPU, which"
    echo "  takes hours on a Zero and sometimes runs out of memory. The apt"
    echo "  packages are prebuilt for this architecture."
    echo
    sudo apt-get update
    sudo apt-get install -y python3-numpy python3-opencv python3-av \
         python3-usb1 python3-rsa python3-pyasn1 python3-cryptography libusb-1.0-0 \
      || { echo "[X] apt install failed"; exit 1; }

    # adb from apt crashes on the Zero ("Illegal instruction"), so ADB is
    # spoken from Python instead.
    echo "[2/3] adb-shell (the apt adb binary crashes on ARMv6)"
    pip3 install --no-deps --break-system-packages adb-shell

    # let a normal user open the phone over USB, without sudo
    echo 'SUBSYSTEM=="usb", ENV{DEVTYPE}=="usb_device", MODE="0666"' \
        | sudo tee /etc/udev/rules.d/51-android.rules >/dev/null
    sudo udevadm control --reload-rules && sudo udevadm trigger

    echo "[3/3] checking ..."
    python3 -c "import cv2, numpy, av, adb_shell, usb1; \
print('    OpenCV', cv2.__version__, ' numpy', numpy.__version__, ' adb-shell', adb_shell.__version__)" \
      || { echo "[X] the packages did not import"; exit 1; }

    if [ "$WANT_TRAIN" = "1" ]; then
        echo
        echo "  NOTE: 'train' was asked for, and it is being ignored here."
        echo "  ultralytics and torch do not install on a Pi Zero. Train on a"
        echo "  PC and copy the .onnx over; that is the whole point of the"
        echo "  tiny model."
    fi
    echo
    echo "============================================================"
    echo "  Done. Unplug the phone and plug it back in once, then:"
    echo "      cd idan_handoff_2026-10-22 && bash 1_check_phone.sh"
    echo "============================================================"
    exit 0
fi

# ---------------------------------------------------------------- PC
PY=""
for c in python3 python; do
    if command -v "$c" >/dev/null 2>&1 && \
       "$c" -c 'import sys; sys.exit(0 if sys.version_info[:2]>=(3,9) else 1)' 2>/dev/null; then
        PY="$c"; break
    fi
done
if [ -z "$PY" ]; then
    echo "[X] No Python 3.9 or newer found. Install one and run this again."
    exit 1
fi
echo "[1/4] Python $($PY -c 'import sys;print(sys.version.split()[0])') ($PY)"

if [ -x ".venv/bin/python" ]; then
    echo "[2/4] .venv already here, reusing it"
else
    echo "[2/4] creating .venv ..."
    "$PY" -m venv .venv || { echo "[X] could not create .venv"; exit 1; }
fi
VPY="$(pwd)/.venv/bin/python"

echo "[3/4] installing dependencies ..."
"$VPY" -m pip install --upgrade pip --quiet
"$VPY" -m pip install -r "$REQ" || { echo "[X] install failed"; exit 1; }
if [ "$WANT_TRAIN" = "1" ]; then
    echo "      + training packages (ultralytics pulls torch, ~2 GB) ..."
    "$VPY" -m pip install -r "$REQ_TRAIN" || { echo "[X] install failed"; exit 1; }
fi

echo "[4/4] checking ..."
"$VPY" -c "import cv2, numpy; print('    OpenCV', cv2.__version__, ' numpy', numpy.__version__)" \
  || { echo "[X] the packages did not import"; exit 1; }

echo
echo "============================================================"
echo "  Done. Use this Python for everything in the project:"
echo
echo "      source .venv/bin/activate"
echo "      cd idan_handoff_2026-10-22/localizer"
echo "      python code/run.py configs/idan_check3.json --no-show"
echo
echo "  'activate' once per terminal. After it, plain 'python' is the"
echo "  project's own - no more python vs python3."
echo "============================================================"
