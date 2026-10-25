# DJI-Neo-to-PC

This project gives control over the DJI Neo drone, by remote controlling an Android phone connected to the drone.

This project utilizes the open project [SCRCPY v3.3.1](https://github.com/Genymobile/scrcpy/tree/v3.3.1). It injects the SCRCPY's server to the phone, and connect to it to receive the screen and send touch events. To run the SCRCPY server one needs a running ADB. Install it over your computer. For windows users, extract the 'windows' directory in the working directory of the project. The phone must be connected over an USB to the PC, as it is connected wirelessly to the drone.

The control of the drone is done from the [DJI Fly](https://www.dji.com/global/downloads/djiapp/dji-fly) app, which must be set and connected to the drone before launching this app. The drone has to be set in 'Manual mode', and the 'settings.txt' needs to be calibrated once for each phone, as the screen dimensions affect the app layout.

# Architecture

The project consists of two main parts, with two examples for them:

1. ***scrcpy.py*** - the python library to inject the SCRCPY server and control the phone.
2. ***scrcpy_demo.py*** - connects to the phone and gives basic functionality over the phone, with example for multitouch events.
3. ***DJIneo.py*** - the python library that gives simple control over the drone. 
4. ***FPVdemo.py*** - example that gives control over the drone and plays with it as a simulation.

