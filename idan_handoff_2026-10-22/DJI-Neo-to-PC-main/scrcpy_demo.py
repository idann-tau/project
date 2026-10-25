import scrcpy
import numpy
import cv2
import random


"""
In this example you will see the scrcpy library strengths. It will show how to
get live video feed from the device, how to register touch events, and how to
manipulate it to get multitouch events.

    press Q - to close the program.
    press LMB - as index finger over the screen. You can hold / drag etc.
    press RMB - to pinch around the center of the screen. Work best on map
                like applications.
    
    L/RMB = Left / Right Mouse Button
"""


# General settings
WINDOW_NAME = 'screen'
SCALE_FACTOR = 1 / 3


# To make multiple touch events at once, each touch event mast have an unique ID.
POINTER_ID_LEFT         = random.getrandbits(63)
POINTER_ID_RIGHT        = random.getrandbits(63)
POINTER_ID_RIGHT_NEG    = random.getrandbits(63)


frame = None
down_left  = False
down_right = False

cv2.namedWindow(WINDOW_NAME)

with scrcpy.scrcpy() as device:

    def mouseEventListener(event, x, y, flags, param):
        """
        Register events from the OpenCV window that show the phone screen.
        """
        global frame, down_left, down_right

        if frame is None:
            return x, y

        x = int(x / SCALE_FACTOR)
        y = int(y / SCALE_FACTOR)

        x = int(numpy.clip(x, 0, frame.shape[1] - 1))
        y = int(numpy.clip(y, 0, frame.shape[0] - 1))
        
        rx = frame.shape[1] - x - 1
        ry = frame.shape[0] - y - 1

        # Left mouse button click.
        if event == cv2.EVENT_LBUTTONDOWN:
            down_left = True
            device.touchDown(POINTER_ID_LEFT, x, y)
            
        # Left mouse button release.
        if event == cv2.EVENT_LBUTTONUP:
            down_left = False
            device.touchUp(POINTER_ID_LEFT, x, y)

        # Right mouse button click.
        if event == cv2.EVENT_RBUTTONDOWN:
            down_right = True
            device.touchDown(POINTER_ID_RIGHT, x, y)
            device.touchDown(POINTER_ID_RIGHT_NEG, rx, ry)
        
        # Right mouse button release.
        if event == cv2.EVENT_RBUTTONUP:
            down_right = False
            device.touchUp(POINTER_ID_RIGHT, x, y)
            device.touchUp(POINTER_ID_RIGHT_NEG, rx, ry)
        
        # Mouse movement
        if event == cv2.EVENT_MOUSEMOVE:
            if down_left:
                device.touchMove(POINTER_ID_LEFT, x, y)

            if down_right:
                device.touchMove(POINTER_ID_RIGHT, x, y)
                device.touchMove(POINTER_ID_RIGHT_NEG, rx, ry)
        
    
    # Register the previous function to get mouse events from the screen.
    cv2.setMouseCallback(WINDOW_NAME, mouseEventListener)
    
    while cv2.waitKey(1) != ord('q'):
        
        # Get last frame, check if it is valid.
        frame = device.getLastFrame()
        if frame is None:
            continue

        # Resize it to fit the PC screen.
        resized_frame = cv2.resize(frame, None, fx = SCALE_FACTOR, fy = SCALE_FACTOR)
        cv2.imshow(WINDOW_NAME, resized_frame)


# Remove the OpenCV window.
cv2.destroyWindow(WINDOW_NAME)
print('finished.')