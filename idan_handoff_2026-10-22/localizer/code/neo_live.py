#!/usr/bin/env python3
"""
neo_live.py - LIVE localization from the DJI Neo, through the phone, with
the DJI-Neo-to-PC library (github.com/Penkov-D/DJI-Neo-to-PC).

Round 1: video only. The drone is NOT commanded by this script. You hold it
(or fly it by hand) and watch whether the map shows the right place.

    python code\\neo_live.py --repo C:\\Elhar\\Project\\lehakat_rehafim\\DJI-Neo-to-PC-main

What happens
------------
1. Connects to the phone over USB with that library's scrcpy wrapper, which
   streams the whole phone screen (DJI Fly running, connected to the drone).
2. SETUP window: where the camera picture sits inside the phone screen.
   Phone upright, as when we calibrated: the known place is used. Otherwise
   it looks for the part that MOVES - move the drone for the first seconds. Green = the camera picture, yellow = the part we use
   (minus --cut, to drop icons). Enter = start, r = look again, q = quit.
3. Works out the camera matrix for that picture from our calibration of the
   Neo through the phone (73 deg wide): same lens, just a different size and
   place on the screen, so it is scaled and shifted - no new chessboard.
4. Runs the localizer exactly as run.py does, with configs\\elhar_live_mirror.json
   (room model, objects to skip), on the live picture.
5. Records the live picture to results\\live\\neo_<time>.mp4 together with
   the matching calibration, so any run can be replayed and debugged later:

    python code\\run.py configs\\elhar_live_mirror.json --source results\\live\\neo_<time>.mp4 --calib results\\live\\neo_<time>_calib.npz

Keys in the localizer window: q quit, space pause, s screenshot.
Needs:  pip install av      (the library decodes the phone stream with PyAV)
"""
from __future__ import annotations
import argparse, os, sys, time, threading
import numpy as np, cv2

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)


# ── the phone stream ─────────────────────────────────────────────────

def find_repo(repo):
    """The folder that has the library's scrcpy.py and DJIneo.py. Accepts the
    folder, a parent of it (a ZIP often unpacks into a folder inside a folder),
    or the downloaded .zip itself (unpacked next to the project)."""
    repo = os.path.abspath(os.path.expanduser(repo))
    if repo.lower().endswith(".zip") and not os.path.isfile(repo):
        print(f"  {repo} does not exist - searching instead")
        repo = os.path.dirname(repo)
    if repo.lower().endswith(".zip") and os.path.isfile(repo):
        import zipfile
        dest = os.path.join(os.path.dirname(ROOT))
        print(f"unpacking {repo} -> {dest}")
        zipfile.ZipFile(repo).extractall(dest)
        repo = dest
    cands = []
    look = [repo] if os.path.isdir(repo) else []
    home = os.path.expanduser("~")
    look += [os.path.dirname(ROOT), os.path.join(home, "Downloads"), os.path.join(home, "Desktop")]
    for top in look:
        if not os.path.isdir(top):
            continue
        for d, dirs, files in os.walk(top):
            if d[len(top):].count(os.sep) >= 3:
                dirs[:] = []
                continue
            dirs[:] = [x for x in dirs if not x.startswith((".", "_")) and x not in ("localizer", "node_modules")]
            if "scrcpy.py" in files and "DJIneo.py" in files:
                cands.append(d)
        if cands:
            break
    if not cands:
        # not unpacked yet? look for the downloaded ZIP (any name) and unpack it
        import zipfile, glob
        zips = []
        for top in look:
            zips += glob.glob(os.path.join(top, "*.zip"))
        zips = sorted(set(zips), key=os.path.getmtime, reverse=True)[:40]
        for z in zips:
            try:
                names = zipfile.ZipFile(z).namelist()
            except Exception:
                continue
            hit = [n for n in names if n.endswith("DJIneo.py")]
            if hit and any(n.endswith("scrcpy.py") for n in names):
                dest = os.path.dirname(ROOT)
                print(f"found the library in {z} - unpacking to {dest}")
                zipfile.ZipFile(z).extractall(dest)
                return os.path.join(dest, os.path.dirname(hit[0]))
    if not cands:
        sys.exit("cannot find the DJI-Neo-to-PC folder (the one with scrcpy.py and DJIneo.py).\n"
                 f"  looked in: {', '.join(look)}\n"
                 "  download: https://github.com/Penkov-D/DJI-Neo-to-PC  ->  Code -> Download ZIP,\n"
                 "  unpack it, then:  python code\\neo_live.py --repo <that folder or the .zip>")
    if os.path.abspath(cands[0]) != repo:
        print(f"  using the library in {cands[0]}")
    return cands[0]


class Phone:
    """Latest phone-screen frame from the library's scrcpy wrapper."""

    def __init__(self, repo, device=None):
        repo = find_repo(repo)
        sys.path.insert(0, repo)
        try:
            import scrcpy as S
        except ImportError as e:
            sys.exit(f"cannot import the library ({e}).  pip install av")
        here = os.getcwd()
        # A server left running by a previous run (the library starts it with
        # cleanup=false) keeps the phone's video encoder, and the new one then
        # never sends a picture. Stop any leftover first.
        import subprocess
        serial = ["-s", device] if device else []
        for cmd in (["shell", "pkill", "-f", "com.genymobile.scrcpy.Server"], ["forward", "--remove-all"]):
            try:
                subprocess.run(["adb"] + serial + cmd, cwd=repo, capture_output=True, timeout=8)
            except Exception:
                pass
        time.sleep(0.5)
        os.chdir(repo)          # it pushes scrcpy-server-*.jar by a relative path,
        try:                    # and on Windows finds the bundled adb there
            self.dev = S.scrcpy(device=device)
        finally:
            os.chdir(here)
        self._last = None

    def latest(self):
        return self.dev.getLastFrame()

    def wait_first(self, timeout=20.0):
        t0 = time.time()
        while time.time() - t0 < timeout:
            f = self.latest()
            if f is not None:
                return f
            time.sleep(0.05)
        sys.exit("no picture from the phone in 20 s. Check:\n"
                 "  1. the phone screen is ON and UNLOCKED (a locked screen sends nothing)\n"
                 "  2. DJI Fly is open, in front, showing the camera\n"
                 "  3. unplug and replug the cable, then run again")

    def new_frame(self, timeout=2.0):
        """Block until a frame we have not returned before (or timeout)."""
        t0 = time.time()
        while time.time() - t0 < timeout:
            f = self.latest()
            if f is not None and f is not self._last:
                self._last = f
                return f
            time.sleep(0.003)
        return None

    def close(self):
        try:
            self.dev.destroy()
        except Exception:
            pass


# ── where the camera picture is on the screen ────────────────────────

def find_video(phone, secs, aspect):
    """Where on the screen the camera picture is: the bounding box of
    everything that changes over `secs` (max, not mean, so a slow pan still
    counts), then grown to the picture's aspect ratio. Static UI never
    changes, so it stays outside. Returns (x, y, w, h) or None."""
    t0, prev, acc = time.time(), None, None
    while time.time() - t0 < secs:
        f = phone.new_frame(0.5)
        if f is None:
            continue
        g = cv2.GaussianBlur(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY), (5, 5), 0)
        if prev is not None:
            d = cv2.absdiff(g, prev)
            acc = d if acc is None else np.maximum(acc, d)
        prev = g
    if acc is None:
        return None
    H, W = acc.shape
    m = (acc > 18).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(m, 8)
    big = [i for i in range(1, n) if st[i, cv2.CC_STAT_AREA] > 0.001 * H * W]
    if not big:
        return None
    x0 = min(st[i, 0] for i in big); y0 = min(st[i, 1] for i in big)
    x1 = max(st[i, 0] + st[i, 2] for i in big); y1 = max(st[i, 1] + st[i, 3] for i in big)
    w, h = x1 - x0, y1 - y0
    if w * h < 0.02 * H * W:
        return None
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    if w / h > aspect:
        h = w / aspect
    else:
        w = h * aspect
    w, h = min(w, W), min(h, H)
    x = int(round(min(max(cx - w / 2, 0), W - w))); y = int(round(min(max(cy - h / 2, 0), H - h)))
    return (x, y, int(round(w)), int(round(h)))


def derive_K(base, rect, cut):
    """Camera matrix for the used crop, from the calibration of the same
    Neo-through-phone chain. The calibrated picture was base['crop'] wide
    (1080 px); here it is rect[2] wide, so scale - and move the principal
    point with the picture. Distortion coefficients are in normalised
    units and do not change with scale."""
    K0 = np.array(base["K"], float)
    bw, bh = int(base["width"]), int(base["height"])
    x, y, w, h = rect
    s = w / bw
    K = K0.copy()
    K[0, 0] *= s; K[1, 1] *= s
    # principal point relative to the picture centre (robust if the app
    # crops the picture vertically to fill a wider screen)
    K[0, 2] = x + w / 2 + (K0[0, 2] - bw / 2) * s
    K[1, 2] = y + h / 2 + (K0[1, 2] - bh / 2) * s
    t, b, l, r = cut
    ux, uy = x + int(round(l * w)), y + int(round(t * h))
    uw, uh = int(round(w * (1 - l - r))), int(round(h * (1 - t - b)))
    K[0, 2] -= ux; K[1, 2] -= uy
    return K, (ux, uy, uw, uh), s


def setup(phone, a, base):
    rect = tuple(a.video_rect) if a.video_rect else None
    WIN = "SETUP"
    aspect = int(base["width"]) / int(base["height"])
    c = np.array(base["crop"]).ravel() if "crop" in base else None
    search = a.search
    while True:
        f = phone.wait_first()
        H, W = f.shape[:2]
        print(f"  phone screen {W}x{H}")
        if rect is None and not search and c is not None and W == int(c[0] + c[2]) and H > W:
            rect = tuple(int(v) for v in c)
            print(f"  same portrait layout as the calibration - picture at {rect}")
        if rect is None:
            print(f"looking for the camera picture for {a.find_secs:.0f} s - MOVE the drone ...")
            rect = find_video(phone, a.find_secs, aspect)
            if rect is None:
                rect = (0, 0, W, H)
                print("  not found - using the whole screen.  Press r and move the drone more, or pass --video-rect")
        K, use, s = derive_K(base, rect, a.cut)
        hfov = 2 * np.degrees(np.arctan(rect[2] / 2 / K[0, 0]))
        print(f"  camera picture {rect}   used {use}   scale x{s:.2f}   fx {K[0,0]:.0f}  HFOV {hfov:.1f} deg")
        print(f"  (next time: --video-rect {' '.join(str(int(v)) for v in rect)})")
        if a.no_setup:
            return K, use
        f = phone.latest()
        vis = f.copy()
        x, y, w, h = rect
        cv2.rectangle(vis, (x, y), (x + w, y + h), (0, 220, 0), 4)
        ux, uy, uw, uh = use
        cv2.rectangle(vis, (ux, uy), (ux + uw, uy + uh), (0, 220, 255), 3)
        sc = min(1.0, 900 / max(vis.shape[:2]))
        small = cv2.resize(vis, None, fx=sc, fy=sc)
        for i, txt in enumerate(["green = camera picture, yellow = what is used",
                                 "Enter = start", "r = search again (move the drone)",
                                 "m = draw it with the mouse", "q = quit"]):
            y = small.shape[0] - 20 - 26 * (4 - i)
            cv2.putText(small, txt, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 4, cv2.LINE_AA)
            cv2.putText(small, txt, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.imshow(WIN, small)
        k = 255
        while True:                     # wait for a key, or the window being closed
            k = cv2.waitKey(50) & 0xFF
            if k != 255:
                break
            try:
                if cv2.getWindowProperty(WIN, cv2.WND_PROP_VISIBLE) < 1:
                    k = ord("q"); break
            except cv2.error:
                k = ord("q"); break
        try:
            cv2.destroyWindow(WIN)
        except cv2.error:
            pass
        if k in (13, 10):
            return K, use
        if k == ord("r"):
            rect, search = None, True
            continue
        if k == ord("m"):
            f = phone.latest()
            sc = min(1.0, 900 / max(f.shape[:2]))
            r = cv2.selectROI("draw a box around the CAMERA PICTURE, then Enter",
                              cv2.resize(f, None, fx=sc, fy=sc), showCrosshair=False)
            cv2.destroyAllWindows()
            if r[2] > 10 and r[3] > 10:
                rect = tuple(int(round(v / sc)) for v in r)
            continue
        if k in (ord("q"), 27):
            phone.close(); sys.exit(0)


# ── the capture the localizer reads from ─────────────────────────────

class NeoCapture:
    """Looks like cv2.VideoCapture to localize.py; records everything."""

    def __init__(self, phone, use, rec_path, fps=30.0):
        self.phone, self.use = phone, use
        self.lock = threading.Lock()
        self.frame, self.seq, self.read_seq = None, 0, 0
        self.acc, self.acc_ok, self.gyro_K, self.fails = np.eye(3), False, None, 0
        self.stop = False
        ux, uy, uw, uh = use
        self.writer = None
        if rec_path:
            fourcc = (cv2.VideoWriter.fourcc(*"mp4v") if hasattr(cv2.VideoWriter, "fourcc")
                      else cv2.VideoWriter_fourcc(*"mp4v"))
            self.writer = cv2.VideoWriter(rec_path, fourcc, fps, (uw, uh))
        self.stop_requested = False      # q typed in the terminal (Windows)
        self.t = threading.Thread(target=self._pump, daemon=True)
        self.t.start()
        threading.Thread(target=self._console_keys, daemon=True).start()

    def _console_keys(self):
        """q (or x) typed in the TERMINAL also stops cleanly - the localizer
        window only hears keys when it has the focus."""
        try:
            import msvcrt
        except ImportError:
            return
        import localize as LZ
        while not self.stop:
            if msvcrt.kbhit():
                ch = msvcrt.getwch().lower()
                ch = {"\u05d0": "t", "\u05e8": "r", "\u05e2": "g", "\u05d9": "h", "\u05da": "l",
                      "\u05d5": "u", "\u05d7": "j", "\u05d2": "d", "\u05e0": "b", "/": "q",
                      "\u05e1": "x"}.get(ch, ch)
                if ch in ("q", "x"):
                    print("\n  q in the terminal - stopping and saving...")
                    self.stop_requested = True
                    return
                # fly keys typed in the TERMINAL work too (20.10: the keys
                # "did nothing" - the localizer window did not have the focus).
                # This list has to hold every key neo_fly.on_key accepts; d was
                # added to the pilot and forgotten here, so d in the terminal
                # was silently swallowed.
                if ch in "trghlujdb" and LZ.HOOKS.get("key") is not None:
                    try:
                        LZ.HOOKS["key"](ord(ch))
                    except Exception as e:
                        print(f"  [fly] key {ch}: {e!r}")
                elif ch.strip():
                    # never swallow a keypress in silence - that is what made
                    # this look like "the keys do nothing"
                    print(f"  [fly] '{ch}' is not a fly key here "
                          f"(keys: d b t u j r h l, or q to quit)")
            time.sleep(0.05)

    def _pump(self):
        """Every phone frame: record it, and feed the visual gyro (the
        localizer only looks at the newest frame, the gyro sees them all)."""
        import localize as LZ
        ux, uy, uw, uh = self.use
        prev = None
        while not self.stop:
            f = self.phone.new_frame(1.0)
            if f is None:
                continue
            c = np.ascontiguousarray(f[uy:uy + uh, ux:ux + uw])
            if self.writer is not None:
                self.writer.write(c)
            g = cv2.resize(cv2.cvtColor(c, cv2.COLOR_BGR2GRAY), (uw // 4, uh // 4),
                           interpolation=cv2.INTER_AREA)
            bh = LZ.banner_height(g)
            if bh:          # a static notification bar would tell the gyro "not turning"
                g = LZ.hide_banner(g, bh)
            if prev is not None and self.gyro_K is not None:
                try:
                    Rs = LZ.gyro_step(prev, g, self.gyro_K)
                except Exception:
                    Rs = None
                with self.lock:
                    if Rs is not None:
                        self.acc = Rs @ self.acc; self.acc_ok = True
                    else:
                        self.fails += 100 if getattr(LZ.gyro_step, "jump", False) else 1
            prev = g
            with self.lock:
                self.frame, self.seq = c, self.seq + 1

    def take_rotation(self):
        """Rotation accumulated since the last call (None if not measured)."""
        with self.lock:
            R = self.acc if self.acc_ok else None
            self.acc, self.acc_ok = np.eye(3), False
            self.last_fails, self.fails = self.fails, 0
        return R

    def isOpened(self):
        return True

    def set(self, *a):
        return False

    def read(self):
        t0 = time.time()
        while time.time() - t0 < 3.0:
            with self.lock:
                if self.frame is not None and self.seq != self.read_seq:
                    self.read_seq = self.seq
                    return True, self.frame.copy()
            time.sleep(0.003)
        print("no new picture for 3 s - stopping")
        return False, None

    def release(self):
        self.stop = True
        self.t.join(timeout=2)
        if self.writer is not None:
            self.writer.release()
        self.phone.close()


# ── main ─────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repo", required=True, help="the DJI-Neo-to-PC folder")
    ap.add_argument("--config", default=os.path.join(ROOT, "configs", "elhar_live_mirror.json"),
                    help="which room model (default: Elhar's room)")
    ap.add_argument("--base-calib", default=os.path.join(ROOT, "calib", "neo_phone_mirror_elhar.npz"),
                    help="calibration of the Neo through the phone, scaled to the live picture")
    ap.add_argument("--device", default=None, help="adb serial, if more than one phone is plugged in")
    ap.add_argument("--video-rect", type=int, nargs=4, metavar=("X", "Y", "W", "H"),
                    help="where the camera picture is on the phone screen (skip the automatic search)")
    ap.add_argument("--cut", type=float, nargs=4, default=[0.0, 0.12, 0.10, 0.02],
                    metavar=("TOP", "BOTTOM", "LEFT", "RIGHT"),
                    help="fraction of the picture to drop on each side, to cut out app icons. "
                         "Default drops DJI Fly's gimbal slider (left), the timer (bottom) and the edge bar (right)")
    ap.add_argument("--find-secs", type=float, default=4.0)
    ap.add_argument("--search", action="store_true",
                    help="always search for the picture, even if the screen matches the calibration layout")
    ap.add_argument("--no-setup", action="store_true", help="skip the setup window")
    ap.add_argument("--no-record", action="store_true")
    ap.add_argument("--fly", action="store_true",
                    help="let the localizer fly the drone (keys t r g h l, see neo_fly.py)")
    ap.add_argument("--stick-setup", action="store_true",
                    help="click DJI Fly's take-off/land buttons and sticks once, then exit")
    ap.add_argument("--target", type=float, nargs=2, default=None, metavar=("X", "Y"),
                    help="where 'g' flies to (default: the middle of the room)")
    ap.add_argument("--max-stick", type=float, default=0.25)
    ap.add_argument("--demo-dist", type=float, default=0.40,
                    help="fly mode, key d: how far to nudge forward and back again, in metres")
    ap.add_argument("--demo-height", type=float, default=1.50,
                    help="fly mode, key d: climb to about this height before looking for the room "
                         "(measured: the one steady lock of the 25.10 flight sat at 1.51 m)")
    ap.add_argument("--demo-climb-secs", type=float, default=0.7,
                    help="fly mode: how long each climb push lasts (0.5 s barely moved it)")
    ap.add_argument("--demo-climb-stick", type=float, default=0.45,
                    help="fly mode: how hard each climb push is, 0..1")
    ap.add_argument("--demo-land-on", default=None,
                    help="fly mode, key b: the name of an object in the room model to fly "
                         "over and land on, e.g. mattress")
    ap.add_argument("--demo-climb-steps", type=int, default=5,
                    help="fly mode, key d: blind climb steps after take-off (0.5 s each). "
                         "Only used until the localizer reports a height of its own")
    ap.add_argument("--climb", type=float, default=0.0,
                    help="fly mode: after t, climb this many seconds (left stick 0.4) above DJI's ~1 m take-off height")
    ap.add_argument("--fly-dry", action="store_true",
                    help="like --fly, but only PRINTS the stick commands (ground test, nothing is sent)")
    a, extra = ap.parse_known_args()

    base = dict(np.load(a.base_calib, allow_pickle=True))
    phone = Phone(a.repo, a.device)
    sticks_path = os.path.join(ROOT, "configs", "neo_sticks.json")
    if a.stick_setup:
        import neo_fly
        phone.wait_first()
        neo_fly.stick_setup(phone, sticks_path)
        phone.close()
        return
    K, use = setup(phone, a, base)

    stamp = time.strftime("%Y%m%d_%H%M%S")
    live = os.path.join(ROOT, "results", "live"); os.makedirs(live, exist_ok=True)
    calib = os.path.join(live, f"neo_{stamp}_calib.npz")
    np.savez(calib, K=K, dist=np.array(base["dist"], float).ravel(),
             width=use[2], height=use[3], rms=base.get("rms", np.nan),
             note=f"derived by neo_live.py from {os.path.basename(a.base_calib)}: "
                  f"video rect scaled and shifted, crop {use} already applied")
    rec = None if a.no_record else os.path.join(live, f"neo_{stamp}.mp4")
    print(f"  calibration for this run: {calib}")
    if rec:
        print(f"  recording:                {rec}")

    cap = NeoCapture(phone, use, rec)
    _orig = cv2.VideoCapture
    cv2.VideoCapture = lambda src, *x, **k: cap if str(src).startswith("neo://") else _orig(src, *x, **k)

    pilot = None
    if a.fly or a.fly_dry:
        import neo_fly, json as _json
        cfgj = _json.load(open(a.config, encoding="utf-8"))
        rj = _json.load(open(os.path.join(ROOT, cfgj["model"]), encoding="utf-8"))
        if a.target is None:
            rm_ = rj.get("room_m", rj.get("room")); L_, W_ = (rm_["length"], rm_["width"]) if isinstance(rm_, dict) else (rm_[0], rm_[1])
            a.target = (L_ / 2, W_ / 2)
        # --demo-land-on names an object in the SAME room model the localizer
        # fits against, so the place it flies to and the place it measures
        # itself against cannot drift apart.
        land_at = None
        if a.demo_land_on:
            hit = [o for o in rj.get("objects", []) if o.get("name") == a.demo_land_on]
            if not hit:
                have = ", ".join(o.get("name", "?") for o in rj.get("objects", []))
                sys.exit(f"--demo-land-on {a.demo_land_on!r} is not in {cfgj['model']}.\n"
                         f"  the model has: {have}")
            o = hit[0]
            if o.get("kind") != "box":
                sys.exit(f"--demo-land-on {a.demo_land_on!r} is a {o.get('kind')}, "
                         f"not a box - there is no top to land on")
            at, sz = o["at_m"], o["size_m"]
            land_at = (at[0] + sz[0] / 2.0, at[1] + sz[1] / 2.0)
            print(f"  landing place: {a.demo_land_on} centre "
                  f"({land_at[0]:.2f}, {land_at[1]:.2f}) m, top at {at[2] + sz[2]:.2f} m")
        pilot = neo_fly.install(phone, sticks_path, a.target, a.max_stick, dry=a.fly_dry,
                                climb=a.climb, demo_dist=a.demo_dist, demo_height=a.demo_height,
                                demo_climb_steps=a.demo_climb_steps,
                                demo_climb_secs=a.demo_climb_secs,
                                demo_climb_stick=a.demo_climb_stick,
                                land_at=land_at, land_name=a.demo_land_on or "the target")

    import run
    log = os.path.join(live, f"neo_{stamp}.csv")
    sys.argv = ["run.py", a.config, "--source", "neo://live", "--calib", calib, "--log", log] + extra
    try:
        run.main()
    finally:
        if pilot is not None:
            pilot.close()       # sticks released: the drone hovers
        cap.release()
        print(f"\nsaved: {rec or '(not recorded)'}\n       {log}")


if __name__ == "__main__":
    main()
