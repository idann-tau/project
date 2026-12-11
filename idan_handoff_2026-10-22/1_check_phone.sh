#!/bin/bash
# phone on the Pi's USB (OTG), screen on and unlocked; accept 'Allow USB debugging' on the phone
cd "$(dirname "$0")/localizer"
python3 code/pi_phone.py --ping || exit 1
sleep 3
echo "-- now open DJI Fly on the camera view; measuring the stream for 15 s..."
python3 code/pi_phone.py ../DJI-Neo-to-PC-main 1024 8
