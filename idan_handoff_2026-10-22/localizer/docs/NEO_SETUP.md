# DJI Neo -> rectangles on screen

Goal: fly or carry the Neo around the room and watch `detect_rects.py` outline
the real rectangles it sees.

---

## 1. Getting frames off the Neo

The Neo has **no SDK**. There is no `ctello` equivalent, so the
`patrolingDrone-master` approach (drone -> library -> OpenCV) does not apply.
Two routes work.

### Route A - RTMP live stream (what you want)

The DJI Fly app can push the live feed to **any** RTMP URL, including one on
your own PC. Confirmed working with the Neo.

1. **Run an RTMP server on the PC.** Easiest is MediaMTX, one binary, no
   install:

       # download mediamtx for windows, unzip, then:
       mediamtx.exe

   It listens on `rtmp://0.0.0.0:1935` and also republishes as RTSP, which
   OpenCV reads with lower latency.

2. **Find the PC's LAN address**: `ipconfig` -> IPv4 Address, e.g.
   `192.168.1.129`.

3. **In DJI Fly**: `...` menu -> **Transmission** -> **Live Streaming Platforms**
   -> **RTMP** -> paste

       rtmp://192.168.1.129:1935/live/neo

   -> Start.

4. **Read it**:

       python detect_rects.py --source rtmp://127.0.0.1:1935/live/neo \
              --camera neo_camera.json --model elhars_room_model.json --pose

   If RTMP latency is bad, point OpenCV at the RTSP republish instead:
   `rtsp://127.0.0.1:8554/live/neo`.

**The network trap, read this before you waste an hour.** Flown with the phone
only, the Neo makes its own Wi-Fi and the phone joins *it*. Your PC is still on
the house Wi-Fi, so the phone cannot reach `192.168.1.129` and the stream goes
nowhere. Fix it one of these ways:

* Join the PC to the Neo's Wi-Fi as well, so phone and PC share a network. Then
  the RTMP URL is the PC's address *on that network* - check `ipconfig` again
  after joining, it changes.
* Or fly with the RC Motion 3 controller, which leaves the phone on house Wi-Fi.

Verify the path before you fly: with the server running, from the phone's
browser open `http://<PC-IP>:8888`. No page, no stream.

### Route B - record and replay (always works, use it as the fallback)

Record to the drone's internal storage, copy the MP4 over USB, then

    python detect_rects.py --source flight.mp4 --camera neo_camera.json \
           --model elhars_room_model.json --pose --save annotated.mp4

Not live, but nothing can fail and it is enough to show the detector working.
**Do this first today.** Get Route A running second.

---

## 2. Calibrate the camera - this is not optional

`neo_camera.json` currently holds an **estimate** worked out from DJI's
published numbers (1/2-inch sensor, FOV 117.6 deg, 14 mm equivalent): two
independent derivations gave 545 px and 560 px at 1440x1080, agreeing to 3%,
which scales to about **737 px at 1920x1080**. Electronic stabilisation crops
further, so the real value is higher. Treat it as a starting point, not a
measurement.

It matters more than usual here, for two reasons.

**The rectangle test is built on K.** The whole method decides "is this a real
rectangle" from `K^-1 h1 . K^-1 h2 = 0`. A wrong focal length does not add
noise, it biases that test, and every aspect ratio with it.

**117 degrees barrels hard.** The test also assumes straight lines stay
straight. Near the frame edge an uncorrected wide lens bends the side of a
wardrobe into an arc, the quad detector loses it, and anything it does find
gets the wrong aspect. `dist` is all zeros in the file right now, which is
certainly wrong.

How to do it, with what you already have:

1. Print `chessboard_9x6.png` and tape it flat to something rigid.
2. Record 30-60 seconds with the Neo, board filling different parts of the
   frame, tilted each way, near and far. **Edges and corners of the frame
   matter most** - that is where the distortion lives.
3. Copy the MP4 off, then run your existing `calibrate_camera.py` against it.
4. Write the resulting K and dist into `neo_camera.json` and set
   `"calibrated": true`.

Shoot calibration and flight in the **same video mode**. 4K and 1080p are
different crops of the sensor and do not share intrinsics.

---

## 3. What to expect on screen

Each detected quad is drawn with two numbers:

* **orth** - how close `K^-1h1 . K^-1h2` is to zero. Under about 0.05 it is a
  real rectangle in 3D. The wardrobe doors in your photo came out at
  0.007-0.019.
* **aspect** - its true width/height, recovered from the projection. Your
  wardrobe doors measured 0.17 and 0.24, and the model says 0.169 and 0.252.

A quad with a good orth and no label is a real rectangle the model does not
know about yet. That is information, not a failure - add it to the model.
