import DJIneo

import keyboard
import cv2

"""
In this example you can fly and see video from the drone in live!
Like a computer game, move the drone with the keyboard and see its image
on your computer screen!

    press F - to takeoff the drone.
    press R - to land the drone.
    press E - to enable control from keyboard (joystick disabled)
    press Q - to disable control from keyboard (joystick enabled)
    press X - to close the problem

    press W/S - to move up/down (ascent)
    press A/D - to rotate left/right (yaw control)
    press ↑/↓ - to move forward/backward (pitch)
    press ←/→ - to move left/right (roll)
"""

# General settings
WINDOW_NAME = 'drone view'
SCALE_FACTOR = 1

# Movement factors
MOVE_VALUE = 0.5
ROTATE_VALUE = 0.5

enabled = False

with DJIneo.DJIneo() as drone:

    print("Press 'X' to exit.")
    while not keyboard.is_pressed('x'):
        
        # Get last frame, check if it is valid.
        frame = drone.getFrame()
        if frame is None:
            continue

        # Resize it to fit the PC screen.
        resized_frame = cv2.resize(frame, None,
                                   fx = SCALE_FACTOR,
                                   fy = SCALE_FACTOR)
        
        # Show frame.
        cv2.imshow(WINDOW_NAME, resized_frame)
        cv2.waitKey(20)

        # Move the drone with the keyboard
        # Core variables
        yaw = 0.0       # Rotate, left horizontal stick
        ascent = 0.0    # Ascent, left vertical stick
        roll = 0.0      # Side movement, right horizontal stick
        pitch = 0.0     # Forward movement, right vertical stick

        # Set core variables based on key presses
        if keyboard.is_pressed('a'): yaw = -ROTATE_VALUE
        if keyboard.is_pressed('d'): yaw =  ROTATE_VALUE
        if keyboard.is_pressed('s'): ascent  = -MOVE_VALUE
        if keyboard.is_pressed('w'): ascent  =  MOVE_VALUE

        if keyboard.is_pressed('left'):  roll = -MOVE_VALUE
        if keyboard.is_pressed('right'): roll =  MOVE_VALUE
        if keyboard.is_pressed('down'):  pitch = -MOVE_VALUE
        if keyboard.is_pressed('up'):    pitch =  MOVE_VALUE

        # Send the movement command
        drone.move(yaw, ascent, roll, pitch)

        # Special commands
        if keyboard.is_pressed('f'): drone.takeoff()
        if keyboard.is_pressed('r'): drone.land()


print('finished.')