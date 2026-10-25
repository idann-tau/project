# Running the tracker with a Galaxy S24 as the camera

Written in the style of HANDOFF.md: what to do, and why, with the reasoning
that makes the "why" checkable. Read §1 before installing anything — the app
choice is not a matter of taste here.

---

## 1. Which app, and why the obvious choices are wrong

The camera for this project is not a webcam for video calls. It is a
**measuring instrument**. `camera_calibration.npz` records one number, `fx`,
that describes the lens at one focus position, and every pose the system
reports is computed through it. If the lens moves, `fx` is wrong, and a wrong
`fx` does not degrade gracefully — it biases every bearing, and PnP converts
that bias into metres of position error.

That single requirement eliminates most of the options:

| option | verdict |
|---|---|
| **Samsung built-in webcam mode** (One UI 8.5, USB) | **Disqualified.** It "automatically switches between lenses based on distance from the subject." Ultrawide and main have completely different focal lengths, so `fx` changes mid-session with no warning and no way to detect it from inside the tracker. |
| **DroidCam (free)** | 480p cap, and no focus lock. |
| **Iriun** | Convenient — appears as a normal webcam, so no code change — but no dependable manual focus control. |
| **IP Webcam** | **Use this.** Free, and the only one of the four that exposes fixed focus, fixed exposure, an explicit resolution, and a specific lens. |

The cost of IP Webcam is that it delivers an HTTP MJPEG stream rather than a
virtual webcam device, so `--camera` had to learn to accept a URL. That patch
is already applied (§5).

If you later find IP Webcam unworkable, Iriun is the fallback — but calibrate
immediately before each session and accept that accuracy will wander.

---

## 2. Phone setup (once)

Install **IP Webcam** from the Play Store.

In the app's video preferences, before starting the server:

1. **Resolution → 1280x720.** Match this to whatever you calibrate at. It also
   matches the aspect ratio of the existing calibration, which matters:
   `load_calibration` refuses to stretch `fx` and `fy` independently and will
   warn loudly if the aspect changes.
2. **Focus mode → a FIXED setting, not continuous.** The exact wording varies
   by app version; look for anything that stops the lens hunting. If the app
   offers a manual focus distance, set it near the far end — you are looking
   at walls a couple of metres away, not at close objects.
3. **Lock exposure and white balance** if the options exist. SIFT descriptors
   in the keyframe store are matched against frames from later sessions; auto
   exposure swinging between sessions makes those matches worse for no gain.
4. **Select the main rear camera.** Not ultrawide, not tele. The S24 has all
   three and they are three different cameras as far as calibration is
   concerned.
5. Start the server. The app shows a URL like `http://192.168.x.x:8080`.

---

## 3. Connect over USB, not WiFi

WiFi works but adds variable latency, and latency in odometry is not a delay —
it is an error, because a late frame's pose gets reported as the pose now.

On the phone: Settings → About phone → tap **Build number** seven times, then
Developer options → **USB debugging** on.

On the PC, install Android platform-tools (adb), plug in the cable, accept the
debugging prompt on the phone, then:

```bash
adb devices                       # confirm the phone is listed
adb forward tcp:8080 tcp:8080     # phone's 8080 now reachable at 127.0.0.1
```

Confirm it works by opening **http://127.0.0.1:8080/video** in a browser on
the PC. If the browser shows live video, OpenCV will too.

The forward has to be re-run after unplugging. It is not persistent.

---

## 4. What to run

`--list-cameras` is irrelevant for a URL source — there is no index to find.

**Back up the existing calibration first.** It describes the camera that
produced the current results; overwriting it is not reversible.

```bash
cp camera_calibration.npz camera_calibration.webcam.npz

# 1. Calibrate THROUGH THE PHONE, at the resolution you will track at.
python3 main.py calib --camera http://127.0.0.1:8080/video

# 2. Track. The first phone session needs --align again (see §5).
python3 gaussian_tracker.py \
    --model gs_Idan_room_updated2.ply \
    --camera http://127.0.0.1:8080/video \
    --align --room-width 2.927 --room-height 2.65
```

Quit with **`q`**, never the window X — the keyframe store is written on the
way out.

---

## 5. What the phone invalidates

**`keyframes.npz` is dead the moment you switch cameras.** `KeyframeStore.load`
rejects any store whose `fx` differs by more than 1.0 px:

```
store fx = 480.19   (= the 960.38 calibration at --scale 0.5)
```

A phone will not land within 1 px of that. The store will be ignored with a
printed message — this is correct behaviour, not a bug. It means **the first
phone session must use `--align`** to rebuild the store from scratch.

Worth knowing before you do: the existing 5-keyframe store covers only
0.87 × 0.53 × 0.94 m of a 2.70 × 2.93 m room, with three of its five frames
within 20 cm of each other — roughly three distinct viewpoints in one corner.
When you rebuild, walk the room properly and look in every direction. Coverage
is what makes relocalisation work, not count.

---

## 6. Code changes applied

Three files, one behaviour: `--camera` now accepts a URL as well as an index.

- **`main_tracker.py`** — added `camera_source()` (argparse type: integer stays
  an integer, anything else is a URL) and `_open_stream()` (opens the URL
  through FFMPEG, checks the frame is live). `open_camera()` dispatches to it
  when handed a string. **The integer path is untouched**, so every existing
  command still behaves exactly as before.
- **`gaussian_tracker.py`**, **`calibrate_camera.py`** — `--camera` changed
  from `type=int` to `type=camera_source`.

Verified against a real MJPEG server before delivery: the stream path opened,
read 40 consecutive frames at 29.2 fps at the correct resolution, and the
integer path still refuses a bad index rather than silently using another
camera.

### Known caveat: frame buffering

`_open_stream` asks for `CAP_PROP_BUFFERSIZE = 1`, but the FFMPEG backend
**ignores it** — the property reads back 0.0 after being set. Measured, not
assumed. If latency builds up during a session (the view lagging behind the
real camera by a growing amount), the fix is a reader thread that continuously
`grab()`s and keeps only the newest frame. Not implemented yet, because it is
not yet known whether it bites in practice.

---

## 7. Still blocking a real run

`gs_Idan_room_updated2.ply` is not in this folder, and per README.txt nothing
runs without it. Ask Idan.

Calibration (§4 step 1) does **not** need the model, so that step can be done
today. Tracking cannot.

The other room models in `wedge_action_template` are not substitutes — a
different scan has a different scale and different coverage, and the handoff is
explicit that results are not comparable across them.
