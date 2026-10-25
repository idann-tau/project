import scrcpy
import random
import numpy
import time

class DJIneo:
    """
    TODO
    """

    # Settings file keynames.
    __VIDEO_CROP_TOP__  = 'VIDEO_TOP'
    __VIDEO_CROP_BOT__  = 'VIDEO_BOT'
    __TAKEOFF_X__       = 'TAKEOFF_X'
    __TAKEOFF_Y__       = 'TAKEOFF_Y'
    __LAND_X__          = 'LAND_X'
    __LAND_Y__          = 'LAND_Y'
    __LJOYSTICK_X__     = 'JOYSTICK_LEFT_X'
    __LJOYSTICK_Y__     = 'JOYSTICK_LEFT_Y'
    __RJOYSTICK_X__     = 'JOYSTICK_RIGHT_X'
    __RJOYSTICK_Y__     = 'JOYSTICK_RIGHT_Y'
    __JOYSTICK_RADIUS__ = 'JOYSTICK_RADIUS'

    __REQUIRED_KEYS__ = [
        __VIDEO_CROP_TOP__,
        __VIDEO_CROP_BOT__,
        __TAKEOFF_X__,
        __TAKEOFF_Y__,
        __LAND_X__,
        __LAND_Y__,
        __LJOYSTICK_X__,
        __LJOYSTICK_Y__,
        __RJOYSTICK_X__,
        __RJOYSTICK_Y__,
        __JOYSTICK_RADIUS__,
    ]

    __DELIMITER__ = '='
    __COMMENT__   = '#'


    def __init__(self, device : str | None = None, settingsFile : str = "settings.txt"):
        """
        TODO
        """
        # Parse file
        self._settings = self.__parse_settings(settingsFile)

        for key in DJIneo.__REQUIRED_KEYS__:

            # Check if key exists
            if key not in self._settings:
                raise ValueError(f"Settings file missing key : {key}")
            
            # Check if value is integer
            try:
                self._settings[key] = int(self._settings[key])
            except:
                raise ValueError(f"Settings value of key {key} is not a number")
        
        # Connect to phone
        self._device = scrcpy.scrcpy(device = device)

        self._pointerID_general    = random.getrandbits(63)
        self._pointerID_joystick_L = random.getrandbits(63)
        self._pointerID_joystick_R = random.getrandbits(63)

        self._joystick_L_down = False
        self._joystick_R_down = False


    def __parse_settings(self, filename):
        """
        TODO
        """
        settingsMap = {}
        file = open(filename, "r")

        for line in file:

            # Remove comment from the line.
            comment_pos = line.find(DJIneo.__COMMENT__)
            if comment_pos >= 0:
                line = line[:comment_pos]
            
            # Split to value and key
            delimiter_pos = line.find(DJIneo.__DELIMITER__)
            if delimiter_pos < 0:
                # Skip incurrent values.
                continue

            key = line[:delimiter_pos].strip()
            value = line[delimiter_pos + 1:].strip()

            # Save findings to settings map.
            settingsMap[key] = value
        
        file.close()
        return settingsMap


    ###### Object handling methods ######

    # Called on command like "with DJIneo(...) as drone:"
    def __enter__(self):
        return self


    # Called when the scope of 'with' is ended
    def __exit__(self, exc_type, exc_value, traceback):
        self.destroy()


    def destroy(self, timeout : None | float = None):
        """
        Clean after the object, closes all the communication and threads.
        """
        self._device.destroy()

    
    ###### Drone functionalities ######

    def getFrame(self) -> numpy.ndarray | None:
        """
        TODO
        """
        frame = self._device.getLastFrame()
        if frame is None:
            return None

        cropped_frame = frame[
            self._settings[DJIneo.__VIDEO_CROP_TOP__]:
            self._settings[DJIneo.__VIDEO_CROP_BOT__]
        ]
        return cropped_frame


    def takeoff(self):
        """
        TODO
        """
        self._device.touchDown(
            self._pointerID_general,
            self._settings[DJIneo.__TAKEOFF_X__],
            self._settings[DJIneo.__TAKEOFF_Y__],
        )

        # Hold button for 3 second.
        for _ in range(30):
            self._device.touchMove(
                self._pointerID_general,
            self._settings[DJIneo.__TAKEOFF_X__],
            self._settings[DJIneo.__TAKEOFF_Y__],
            )
            time.sleep(0.1)
        
        self._device.touchUp(
            self._pointerID_general,
            self._settings[DJIneo.__TAKEOFF_X__],
            self._settings[DJIneo.__TAKEOFF_Y__],
        )


    def land(self):
        """
        TODO
        """
        self._device.touchDown(
            self._pointerID_general,
            self._settings[DJIneo.__LAND_X__],
            self._settings[DJIneo.__LAND_Y__],
        )

        # Hold button for 0.3 seconds.
        for _ in range(3):
            self._device.touchMove(
                self._pointerID_general,
                self._settings[DJIneo.__LAND_X__],
                self._settings[DJIneo.__LAND_Y__],
            )
            time.sleep(0.1)
        
        self._device.touchUp(
            self._pointerID_general,
            self._settings[DJIneo.__LAND_X__],
            self._settings[DJIneo.__LAND_Y__],
        )

        time.sleep(0.1)
        self.takeoff()


    def move(self, rcw : float, du : float, lr : float, bf : float):
        """
        Set drone movements forces - parameters equal to control stick movement.
        All values are real numbers between -1.0 to 1.0, where 0.0 is no movement.

        Args:
            rcw (float): rotate clock wise (1.0), or anti clockwise (-1.0).
            du  (float): move downward (-1.0) or upward (1.0).
            lr  (float): move to the left (-1.0) or to the right (1.0).
            bf  (float): move backward (-1.0) or forward (1.0).
        """
        # Make sure the values are between -1.0 and 1.0
        rcw = float(numpy.clip(rcw, -1., 1.))
        du  = float(numpy.clip( du, -1., 1.))
        lr  = float(numpy.clip( lr, -1., 1.))
        bf  = float(numpy.clip( bf, -1., 1.))

        # Set center of joystick
        joystick_L_X = self._settings[DJIneo.__LJOYSTICK_X__]
        joystick_L_Y = self._settings[DJIneo.__LJOYSTICK_Y__]
        joystick_R_X = self._settings[DJIneo.__RJOYSTICK_X__]
        joystick_R_Y = self._settings[DJIneo.__RJOYSTICK_Y__]

        # Move by the ratio set
        movement = self._settings[DJIneo.__JOYSTICK_RADIUS__]
        joystick_L_X += int(rcw * movement)
        joystick_L_Y += int(-du * movement)
        joystick_R_X += int( lr * movement)
        joystick_R_Y += int(-bf * movement)

        # Check if need to disable the button
        disable_L = rcw == 0 and du == 0
        disable_R =  lr == 0 and bf == 0

        # Disable left if needed
        if disable_L:
            if self._joystick_L_down:
                self._device.touchUp(
                    self._pointerID_joystick_L,
                    self._settings[DJIneo.__LJOYSTICK_X__],
                    self._settings[DJIneo.__LJOYSTICK_Y__],
                )
                self._joystick_L_down = False
        
        # Send command on left
        else:
            if not self._joystick_L_down:
                # Start left if needed
                self._device.touchDown(
                    self._pointerID_joystick_L,
                    self._settings[DJIneo.__LJOYSTICK_X__],
                    self._settings[DJIneo.__LJOYSTICK_Y__],
                )
                self._joystick_L_down = True
            self._device.touchMove(
                self._pointerID_joystick_L,
                joystick_L_X, joystick_L_Y,
            )

        # Disable right if needed
        if disable_R:
            if self._joystick_R_down:
                self._device.touchUp(
                    self._pointerID_joystick_R,
                    self._settings[DJIneo.__RJOYSTICK_X__],
                    self._settings[DJIneo.__RJOYSTICK_Y__],
                )
                self._joystick_R_down = False
        
        # Send command on right
        else:
            if not self._joystick_R_down:
                # Start right if needed
                self._device.touchDown(
                    self._pointerID_joystick_R,
                    self._settings[DJIneo.__RJOYSTICK_X__],
                    self._settings[DJIneo.__RJOYSTICK_Y__],
                )
                self._joystick_R_down = True
            self._device.touchMove(
                self._pointerID_joystick_R,
                joystick_R_X, joystick_R_Y,
            )
        