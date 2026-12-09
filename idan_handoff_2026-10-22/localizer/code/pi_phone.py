#!/usr/bin/env python3
"""
pi_phone.py - the phone's screen and touches, light enough for a Pi Zero.

neo_live.Phone (through the DJI-Neo-to-PC library) streams the WHOLE phone
screen at full size (1080x2336) and converts every frame to BGR. The Zero
decodes 720p at ~5 frames/s, so that alone would eat the CPU. This client
starts the same scrcpy server (the jar from the DJI-Neo-to-PC folder) with
    max_size  - the phone scales the picture down before encoding
    max_fps   - and sends only as many frames as we can use
and converts a frame to BGR only when someone asks for it.

Touches keep FULL-SCREEN coordinates (configs/neo_sticks.json does not
change): they are scaled to the streamed size here, which is what the scrcpy
server expects.

Same interface as neo_live.Phone: .dev (touchDown / touchMove / touchUp),
latest(), new_frame(), wait_first(), close(), plus .screen = (w, h) full size
and .scale = streamed / full.
"""
from __future__ import annotations
import glob, os, random, socket, subprocess, sys, threading, time
import numpy as np

PORT = 27183


def _adb(serial, *args, **kw):
    cmd = ["adb"] + (["-s", serial] if serial else []) + list(args)
    return subprocess.run(cmd, capture_output=True, text=True, timeout=kw.get("timeout", 15))


def adb_program_works():
    """Raspberry Pi OS's adb dies with 'Illegal instruction' on the Zero's
    ARMv6 CPU (09.12.2026). Then we speak ADB ourselves (PyAdb)."""
    try:
        r = subprocess.run(["adb", "version"], capture_output=True, text=True, timeout=10)
        return r.returncode == 0
    except Exception:
        return False


class PyAdb:
    """ADB over USB in pure Python (adb-shell + libusb1): shell, push, and raw
    streams to a localabstract socket - all the scrcpy server needs.
    The phone asks 'Allow USB debugging?' the first time - accept it."""

    def __init__(self, serial=None, key_path=os.path.expanduser("~/.android/adbkey")):
        from adb_shell.adb_device import AdbDeviceUsb
        from adb_shell.auth.keygen import keygen
        from adb_shell.auth.sign_pythonrsa import PythonRSASigner
        if not os.path.exists(key_path):
            os.makedirs(os.path.dirname(key_path), exist_ok=True)
            keygen(key_path)
        signer = PythonRSASigner(open(key_path + ".pub").read(), open(key_path).read())
        print("  connecting to the phone over USB (accept 'Allow USB debugging' on the phone)...")
        # a second connection right after another program's (09.12: --ping, then the
        # stream test) can fail with LIBUSB_ERROR_IO until the phone resets the link
        last = None
        for attempt in range(4):
            self.dev = AdbDeviceUsb(serial=serial, default_transport_timeout_s=9.0)
            try:
                self.dev.connect(rsa_keys=[signer], auth_timeout_s=60.0)
                break
            except Exception as e:
                last = e
                try:
                    self.dev.close()
                except Exception:
                    pass
                print(f"  (USB connect failed, retrying: {type(e).__name__})")
                time.sleep(2.0 + attempt)
        else:
            raise SystemExit(f"cannot talk to the phone over USB: {last}\n"
                             "  unplug and plug the phone back in, and accept 'Allow USB debugging'")

    def close(self):
        try:
            self.dev.close()
        except Exception:
            pass

    def shell(self, cmd, timeout=15):
        return self.dev.shell(cmd, timeout_s=timeout, read_timeout_s=timeout)

    def push(self, local, remote):
        self.dev.push(local, remote)

    def shell_forever(self, cmd):
        """A command that runs until the end (the scrcpy server); output discarded."""
        def run():
            try:
                for _ in self.dev.streaming_shell(cmd, read_timeout_s=1e9):
                    pass
            except Exception:
                pass
        threading.Thread(target=run, daemon=True).start()

    def open(self, dest):
        return _AdbStream(self.dev, dest)


class _AdbStream:
    """Looks enough like a socket for this file: recv() and sendall()."""

    def __init__(self, dev, dest):
        import adb_shell.constants as C
        from adb_shell.adb_message import AdbMessage
        self.C, self.M, self.dev = C, AdbMessage, dev
        self.info = dev._open(dest.encode(), None, 1e9, None)
        self.lock = threading.Lock()

    def recv(self, n=0):
        cmd, data = self.dev._read_until([self.C.WRTE, self.C.CLSE], self.info)
        return b"" if cmd == self.C.CLSE else data

    def sendall(self, data):
        with self.lock:
            self.dev._io_manager.send(self.M(self.C.WRTE, self.info.local_id, self.info.remote_id, data), self.info)
            self.dev._io_manager.read([self.C.OKAY], self.info)

    def settimeout(self, t):
        pass

    def close(self):
        try:
            self.dev._clse(self.info)
        except Exception:
            pass


def screen_size(serial=None, pyadb=None):
    """Full screen size in the orientation the phone is held (DJI Fly: portrait here)."""
    out = pyadb.shell("wm size") if pyadb is not None else _adb(serial, "shell", "wm", "size").stdout
    sizes = [l.split(":")[1].strip() for l in out.splitlines() if "size" in l.lower()]
    w, h = (int(v) for v in sizes[-1].split("x"))
    # the scrcpy picture is the screen rounded down to multiples of 8 (2340 -> 2336
    # on the S24): stick positions were set up on that picture, so use the same size
    return w - w % 8, h - h % 8


class _Dev:
    """Touch injection over the scrcpy control socket (protocol message type 2)."""

    def __init__(self, sock, owner):
        self.sock, self.o = sock, owner
        self.lock = threading.Lock()

    def _touch(self, action, pid, x, y):
        w, h = self.o.size
        if not w:
            return
        sx, sy = int(round(x * self.o.scale)), int(round(y * self.o.scale))
        m = bytes([2, action & 0xFF]) + pid.to_bytes(8, "big") + sx.to_bytes(4, "big", signed=False) \
            + sy.to_bytes(4, "big", signed=False) + int(w).to_bytes(2, "big") + int(h).to_bytes(2, "big") \
            + (0xFFFF).to_bytes(2, "big") + (0).to_bytes(4, "big") + (0).to_bytes(4, "big")
        with self.lock:
            self.sock.sendall(m)

    def touchDown(self, pid, x, y):
        self._touch(0, pid, max(0, x), max(0, y))

    def touchUp(self, pid, x, y):
        self._touch(1, pid, max(0, x), max(0, y))

    def touchMove(self, pid, x, y):
        self._touch(2, pid, max(0, x), max(0, y))

    def destroy(self):
        self.o.close()


class PiPhone:
    def __init__(self, repo, device=None, max_size=1024, max_fps=8, bit_rate=800_000):
        import av
        self.serial = device
        jars = sorted(glob.glob(os.path.join(repo, "scrcpy-server-v*.jar")))
        if not jars:
            sys.exit(f"no scrcpy-server-v*.jar in {repo} - copy the DJI-Neo-to-PC folder to the Pi")
        jar = jars[-1]
        ver = os.path.basename(jar)[len("scrcpy-server-v"):-len(".jar")]
        remote = f"/data/local/tmp/{os.path.basename(jar)}"
        self.pyadb = None if adb_program_works() else PyAdb(device)
        if self.pyadb is not None:
            print("  (the adb program cannot run here - talking ADB from Python)")
        self.screen = screen_size(device, self.pyadb)
        self.scale = min(1.0, max_size / max(self.screen))
        self.size = (0, 0)                      # streamed size, known from the first frame
        scid = f"{random.getrandbits(31):08x}"
        server = (f"CLASSPATH={remote} app_process / com.genymobile.scrcpy.Server {ver} scid={scid} "
                  f"tunnel_forward=true video=true audio=false control=true cleanup=false raw_stream=true "
                  f"stay_awake=true max_size={max_size} max_fps={max_fps} video_bit_rate={bit_rate}")
        self._proc = None
        if self.pyadb is not None:
            A = self.pyadb
            try:
                A.shell("pkill -f com.genymobile.scrcpy.Server", timeout=8)
            except Exception:
                pass
            A.push(jar, remote)
            A.shell_forever(server)
            time.sleep(1.5)
            self._vs = A.open(f"localabstract:scrcpy_{scid}")
            self._cs = A.open(f"localabstract:scrcpy_{scid}")
        else:
            for cmd in (["shell", "pkill", "-f", "com.genymobile.scrcpy.Server"], ["forward", "--remove-all"]):
                try:
                    _adb(device, *cmd, timeout=8)
                except Exception:
                    pass
            _adb(device, "forward", f"tcp:{PORT}", f"localabstract:scrcpy_{scid}")
            _adb(device, "push", jar, remote, timeout=60)
            cmd = ["adb"] + (["-s", device] if device else []) + ["shell"] + server.split()
            self._proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            time.sleep(1.0)
            self._vs = socket.create_connection(("127.0.0.1", PORT), timeout=10)
            self._cs = socket.create_connection(("127.0.0.1", PORT), timeout=10)
            self._vs.settimeout(None)
        self.dev = _Dev(self._cs, self)
        self._codec = av.codec.context.CodecContext.create("h264", "r")
        self._raw, self._bgr, self._seq, self._bgr_seq, self._last = None, None, 0, -1, None
        self._lock = threading.Lock()
        self._live = True
        self.decoded = 0
        self.cpu = 0.0
        threading.Thread(target=self._read, daemon=True).start()
        print(f"  phone {self.screen[0]}x{self.screen[1]} streamed at x{self.scale:.2f}, "
              f"<= {max_fps} frames/s ({os.path.basename(jar)})")

    def _read(self):
        t0 = time.thread_time()
        while self._live:
            self.cpu = time.thread_time() - t0      # this thread's CPU seconds (USB + ADB + decode)
            try:
                data = self._vs.recv(1 << 18)
            except Exception:
                break
            if not data:
                break
            for pkt in self._codec.parse(data):
                for fr in self._codec.decode(pkt):
                    with self._lock:
                        self._raw, self._seq = fr, self._seq + 1
                        self.size = (fr.width, fr.height)
                    self.decoded += 1
        self._live = False

    def wait_raw(self, last_seq, timeout=1.0):
        """(seq, decoded frame) newer than last_seq, without converting it, or (last_seq, None)."""
        t0 = time.time()
        while time.time() - t0 < timeout:
            with self._lock:
                if self._raw is not None and self._seq != last_seq:
                    return self._seq, self._raw
            time.sleep(0.004)
        return last_seq, None

    def latest(self):
        with self._lock:
            raw, seq = self._raw, self._seq
        if raw is None:
            return None
        if seq != self._bgr_seq:                     # convert only frames someone looks at
            self._bgr, self._bgr_seq = raw.to_ndarray(format="bgr24"), seq
        return self._bgr

    def new_frame(self, timeout=2.0):
        t0 = time.time()
        while time.time() - t0 < timeout:
            f = self.latest()
            if f is not None and f is not self._last:
                self._last = f
                return f
            time.sleep(0.005)
        return None

    def wait_first(self, timeout=20.0):
        t0 = time.time()
        while time.time() - t0 < timeout:
            f = self.latest()
            if f is not None:
                return f
            time.sleep(0.05)
        sys.exit("no picture from the phone in 20 s: screen ON and unlocked, DJI Fly open showing the camera, "
                 "`adb devices` lists the phone as 'device'")

    def close(self):
        self._live = False
        # the USB link is NOT closed here: libusb closed while the reader thread is
        # still inside a read crashed Python at exit (09.12, segfault after q).
        # The process ending releases the device.
        for s in (self._vs, self._cs):
            try:
                s.close()
            except Exception:
                pass
        try:
            if self._proc is not None:
                self._proc.terminate()
        except Exception:
            pass


class PiCapture:
    """Like neo_live.NeoCapture, made for one slow core. Every frame feeds the
    visual gyro from the brightness plane the decoder already has (no colour
    conversion); a frame is converted to colour only when the mission asks for
    one (read(convert=True)) - i.e. when the detector is free to look at it."""

    def __init__(self, phone, use, gyro_div=8):
        import localize as LZ
        self.gyro_div = gyro_div                 # the gyro works on 1/gyro_div of the picture
        self.cpu = 0.0
        self.LZ, self.phone, self.use = LZ, phone, use
        self.lock = threading.Lock()
        self.raw, self.seq, self.read_seq = None, 0, 0
        self.acc, self.acc_ok, self.gyro_K, self.fails, self.last_fails = np.eye(3), False, None, 0, 0
        self.stop = self.stop_requested = False
        self.gyro_ms = []
        threading.Thread(target=self._pump, daemon=True).start()

    def _gray(self, raw):
        ux, uy, uw, uh = self.use
        pl = raw.planes[0]
        y = np.frombuffer(pl, np.uint8).reshape(raw.height, pl.line_size)
        return y[uy:uy + uh, ux:ux + uw]

    def _pump(self):
        import cv2
        LZ = self.LZ
        ux, uy, uw, uh = self.use
        prev, last = None, 0
        c0 = time.thread_time()
        dv = self.gyro_div
        while not self.stop:
            self.cpu = time.thread_time() - c0
            last, raw = self.phone.wait_raw(last, 1.0)
            if raw is None:
                continue
            t0 = time.time()
            g = cv2.resize(self._gray(raw), (uw // dv, uh // dv), interpolation=cv2.INTER_AREA)
            bh = LZ.banner_height(g)
            if bh:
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
            self.gyro_ms.append((time.time() - t0) * 1000)
            with self.lock:
                self.raw, self.seq = raw, self.seq + 1

    def read(self, convert=True):
        t0 = time.time()
        while time.time() - t0 < 3.0:
            with self.lock:
                raw, seq = self.raw, self.seq
            if raw is not None and seq != self.read_seq:
                self.read_seq = seq
                if not convert:
                    return True, None
                ux, uy, uw, uh = self.use
                return True, np.ascontiguousarray(raw.to_ndarray(format="bgr24")[uy:uy + uh, ux:ux + uw])
            time.sleep(0.004)
        print("no new picture for 3 s - stopping (is the drone's camera picture live on the phone?)")
        return False, None

    def take_rotation(self):
        with self.lock:
            R = self.acc if self.acc_ok else None
            self.acc, self.acc_ok = np.eye(3), False
            self.last_fails, self.fails = self.fails, 0
        return R

    def isOpened(self):
        return True

    def set(self, *a):
        return False

    def release(self):
        self.stop = True


if __name__ == "__main__":
    # python3 code/pi_phone.py --ping                                 is the phone there? (ADB only)
    # python3 code/pi_phone.py ../DJI-Neo-to-PC-main [max_size] [max_fps]   stream speed
    if len(sys.argv) > 1 and sys.argv[1] == "--ping":
        if adb_program_works():
            print(_adb(None, "devices").stdout)
        else:
            A = PyAdb()
            print("  phone:", A.shell("getprop ro.product.model").strip(), "| screen (as streamed):", screen_size(pyadb=A))
            A.close()
        sys.exit(0)
    if len(sys.argv) > 1 and sys.argv[1] == "--touch-test":
        # SAFE touch test: open a drawing app on the phone (e.g. Samsung Notes, new note,
        # pen) - NOT DJI Fly. Draws a square in the middle of the screen, in full-screen
        # coordinates, through the same path the sticks use.
        repo = sys.argv[2] if len(sys.argv) > 2 else "../DJI-Neo-to-PC-main"
        p = PiPhone(repo, max_size=864, max_fps=3)
        p.wait_first()
        W_, H_ = p.screen
        cx, cy, r = W_ // 2, H_ // 2, W_ // 5
        pts = [(cx - r, cy - r), (cx + r, cy - r), (cx + r, cy + r), (cx - r, cy + r), (cx - r, cy - r)]
        p.dev.touchDown(1, *pts[0])
        for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
            for k in range(1, 11):
                p.dev.touchMove(1, int(x0 + (x1 - x0) * k / 10), int(y0 + (y1 - y0) * k / 10))
                time.sleep(0.03)
        p.dev.touchUp(1, *pts[-1])
        print(f"  drew a square around the middle of the {W_}x{H_} screen - is it on the phone?")
        time.sleep(0.5)
        os._exit(0)
    repo = sys.argv[1] if len(sys.argv) > 1 else "../DJI-Neo-to-PC-main"
    ms = int(sys.argv[2]) if len(sys.argv) > 2 else 1024
    fps = int(sys.argv[3]) if len(sys.argv) > 3 else 8
    p = PiPhone(repo, max_size=ms, max_fps=fps)
    p.wait_first()
    t0, n0 = time.time(), p.decoded
    got = 0
    while time.time() - t0 < 15:
        if p.new_frame(1.0) is not None:
            got += 1
    dt = time.time() - t0
    print(f"  streamed {p.size[0]}x{p.size[1]}: decoded {(p.decoded - n0) / dt:.1f}/s, "
          f"converted to BGR {got / dt:.1f}/s over {dt:.0f} s")
    p.close()
    os._exit(0)
