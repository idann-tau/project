#!/bin/bash
# SAFE: open a drawing app on the phone first (Samsung Notes -> new note -> pen), NOT DJI Fly.
# Draws a square in the middle of the screen through the same path the sticks use.
cd "$(dirname "$0")/localizer"
python3 code/pi_phone.py --touch-test ../DJI-Neo-to-PC-main
