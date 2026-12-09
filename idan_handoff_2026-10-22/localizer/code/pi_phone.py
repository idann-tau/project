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


def screen_size(serial=None):
    """Full screen size in the orientation the phone is held (DJI Fly: portrait here)."""
    out = _adb(serial, "shell", "wm", "size").stdout
    sizes = [l.split(":")[1].strip() for l in out.splitlines() if "size" in l.lower()]
    w, h = (int(v) for v in sizes[-1].split("x"))
    return w, h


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
    def __init__(self, repo, device=None, max_size=1024, max_fps=8, bit_rate=1_500_000):
        import av
        self.serial = device
        jars = sorted(glob.glob(os.path.join(repo, "scrcpy-server-v*.jar")))
        if not jars:
            sys.exit(f"no scrcpy-server-v*.jar in {repo} - copy the DJI-Neo-to-PC folder to the Pi")
        jar = jars[-1]
        ver = os.path.basename(jar)[len("scrcpy-server-v"):-len(".jar")]
        self.screen = screen_size(device)
        self.scale = min(1.0, max_size / max(self.screen))
        self.size = (0, 0)                      # streamed size, known from the first frame
        scid = f"{random.getrandbits(31):08x}"
        for cmd in (["shell", "pkill", "-f", "com.genymobile.scrcpy.Server"], ["forward", "--remove-all"]):
            try:
                _adb(device, *cmd, timeout=8)
            except Exception:
                pass
        _adb(device, "forward", f"tcp:{PORT}", f"localabstract:scrcpy_{scid}")
        _adb(device, "push", jar, f"/data/local/tmp/{os.path.basename(jar)}", timeout=60)
        cmd = ["adb"] + (["-s", device] if device else []) + [
            "shell", f"CLASSPATH=/data/local/tmp/{os.path.basename(jar)}", "app_process", "/",
            "com.genymobile.scrcpy.Server", ver, f"scid={scid}", "tunnel_forward=true",
            "video=true", "audio=false", "control=true", "cleanup=false", "raw_stream=true",
            "stay_awake=true", f"max_size={max_size}", f"max_fps={max_fps}", f"video_bit_rate={bit_rate}"]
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
        threading.Thread(target=self._read, daemon=True).start()
        print(f"  phone {self.screen[0]}x{self.screen[1]} streamed at x{self.scale:.2f}, "
              f"<= {max_fps} frames/s ({os.path.basename(jar)})")

    def _read(self):
        while self._live:
            try:
                data = self._vs.recv(1 << 18)
            except OSError:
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
        for s in (self._vs, self._cs):
            try:
                s.close()
            except Exception:
                pass
        try:
            self._proc.terminate()
        except Exception:
            pass


if __name__ == "__main__":
    # bench on the Pi:  python3 code/pi_phone.py ../DJI-Neo-to-PC-main [max_size] [max_fps]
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
