#!/usr/bin/env python3
"""
neo_stream.py - get the DJI Neo's live video into OpenCV, and prove the path
works before you fly.

The Neo has no SDK.  The only live route is the DJI Fly app's RTMP output,
pointed at a server on your own PC.  This script is that server, plus the
diagnostics for the three things that actually go wrong.

    python neo_stream.py --selftest     no drone, no phone: does the plumbing work?
    python neo_stream.py --probe        wait for the phone, report what arrives
    python neo_stream.py                serve, and run the detector on it

HOW IT FITS TOGETHER

    DJI Fly  --RTMP-->  ffmpeg -listen 1  --MPEG-TS/UDP-->  OpenCV

ffmpeg is the RTMP server (`-listen 1`), and it republishes locally as MPEG-TS
over UDP because OpenCV reads that reliably and with a small buffer, which
RTMP is not good at.  The video is copied, not re-encoded, so this costs
almost nothing.

THE THREE THINGS THAT GO WRONG

1.  Flown with the phone alone, the Neo makes its OWN Wi-Fi and the phone joins
    it.  Your PC is still on the house network, so the phone cannot see the PC
    at all and the stream goes nowhere.  Either join the PC to the drone's
    Wi-Fi too, or fly with the RC Motion 3 so the phone stays on house Wi-Fi.
    Either way, re-read the IP AFTER connecting: it changes.
2.  Windows Firewall silently drops the inbound connection on 1935.  The first
    run pops a dialog - allow it on private networks.  If you dismissed it
    once, it is remembered as "no" and you have to undo it by hand.
3.  Latency.  DJI Fly buffers for smoothness; `--probe` measures the real
    round trip so you know what you are working with instead of guessing.
"""
from __future__ import annotations

import os

# OpenCV reads these when its FFmpeg backend is first initialised, which
# happens on `import cv2`.  Setting them inside the function that imports cv2
# is already too late, which is why the decoder noise still came through.
os.environ.setdefault("OPENCV_FFMPEG_LOGLEVEL", "-8")
os.environ.setdefault("OPENCV_LOG_LEVEL", "SILENT")
os.environ.setdefault("OPENCV_VIDEOIO_DEBUG", "0")

import argparse

HERE = os.path.dirname(os.path.abspath(__file__))
import shutil
import socket
import subprocess
import sys
import time


def lan_addresses():
    """Every address the phone might be able to reach this machine on."""
    out = []
    try:
        host = socket.gethostname()
        for info in socket.getaddrinfo(host, None, socket.AF_INET):
            ip = info[4][0]
            if ip not in out:
                out.append(ip)
    except Exception:
        pass
    try:                                   # the address used for outbound traffic
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))
        ip = s.getsockname()[0]
        s.close()
        if ip not in out:
            out.insert(0, ip)
    except Exception:
        pass
    return [ip for ip in out if not ip.startswith("127.")]


def check_not_wsl():
    """Refuse to serve from inside WSL, with the reason.

    WSL2 sits behind NAT on a private virtual switch.  A server bound inside it
    is not reachable from anything else on the house network, so the phone can
    never deliver the stream no matter how correct the URL looks.  Nothing in
    the error you would otherwise get says this - ffmpeg listens happily and
    simply never receives a connection - so check for it up front.
    """
    inside = False
    try:
        with open("/proc/version") as f:
            v = f.read().lower()
        inside = ("microsoft" in v) or ("wsl" in v)
    except Exception:
        inside = bool(os.environ.get("WSL_DISTRO_NAME"))
    if not inside:
        return
    sys.exit(
        "\nThis is running inside WSL, and the live stream cannot work from here.\n"
        "\n"
        "WSL is on its own NAT'd network. ffmpeg will listen, the URL will look\n"
        "right, and the phone will never reach it.\n"
        "\n"
        "Use Windows PowerShell instead:\n"
        "  1. Start menu -> type  powershell  -> Enter\n"
        "  2. cd C:\\Elhar\\Project\\lehakat_rehafim\\blockout\n"
        "  3. python neo_stream.py --selftest\n"
        "\n"
        "WSL is still fine for the offline path, which needs no network:\n"
        "  python3 detect_rects.py --source flight.mp4 --camera neo_camera.json \\\n"
        "          --model elhars_room_model.json --pose --save annotated.mp4 --no-window\n")


def need(exe, how):
    got = shutil.which(exe)
    if not got:
        sys.exit(f"\n{exe} not found on PATH.\n  {how}\n")
    return got


def adb_screen_size():
    """The phone's real display size, from the phone.

    Needed because a capture size has to keep the screen's aspect ratio.  An
    S24 is 19.5:9; asking screenrecord for 1280x720 does not crop to 16:9, it
    SQUASHES the whole screen into it.  Every aspect ratio the rectangle test
    measures would come out wrong by the same factor, and a calibration done
    through that pipe would silently absorb the error.
    """
    try:
        out = subprocess.run(["adb", "shell", "wm", "size"],
                             capture_output=True, text=True, timeout=10).stdout
    except Exception:
        return None
    best = None
    for line in out.splitlines():
        if "size:" in line and "x" in line:
            try:
                w, h = line.split(":")[-1].strip().split("x")
                best = (int(w), int(h))
            except Exception:
                pass
            if line.strip().lower().startswith("override"):
                return best
    return best


def fit_size(screen, max_w):
    """Largest capture size under max_w that keeps the screen's aspect ratio.

    screenrecord also wants even numbers, and some encoders want multiples
    of 16, so round down to 16.
    """
    if not screen:
        return None
    w, h = screen
    if max(w, h) <= max_w:
        return None                      # native is already small enough
    sc = max_w / float(max(w, h))
    nw = int(round(w * sc / 16.0)) * 16
    nh = int(round(h * sc / 16.0)) * 16
    return f"{max(nw,16)}x{max(nh,16)}"


def adb_devices():
    out = subprocess.run(["adb", "devices"], capture_output=True, text=True).stdout
    rows = [l.split("\t") for l in out.splitlines()[1:] if "\t" in l]
    return [(d, state) for d, state in rows]


def phone_cmds(udp_port, size, bitrate, crop=None):
    """adb screenrecord -> ffmpeg -> MPEG-TS/UDP -> OpenCV.

    The Neo binds to exactly one control device, so the PC can never join the
    drone's link.  The phone can, and the phone is already showing the live
    picture - so the picture comes off the phone's SCREEN over the USB cable
    instead of off the network.

    `screenrecord` writes a raw h264 elementary stream to stdout, which ffmpeg
    wraps as MPEG-TS and republishes locally.  Android caps a single
    screenrecord at 180 s, so the caller restarts it.
    """
    # NO --size by default.  screenrecord scales the screen INTO whatever size
    # you ask for, and an S24 is 19.5:9 - forcing 1280x720 squashes the picture
    # horizontally.  That would bend every aspect ratio the rectangle test
    # measures and quietly poison the calibration along with it.  Native
    # resolution, scaled later by the detector if needed.
    rec = ["adb", "exec-out", "screenrecord", "--output-format=h264",
           f"--bit-rate={bitrate}", "--time-limit=180"]
    if size:
        rec.append(f"--size={size}")
    rec.append("-")
    vf = []
    if crop:
        vf = ["-vf", f"crop={crop}"]
    enc = ["ffmpeg", "-hide_banner", "-loglevel", "error",
           "-fflags", "nobuffer", "-flags", "low_delay",
           "-f", "h264", "-i", "pipe:0", "-an"]
    enc += (vf + ["-c:v", "libx264", "-preset", "ultrafast",
                  "-tune", "zerolatency", "-g", "30"]) if crop else ["-c:v", "copy"]
    enc += ["-f", "mpegts",
            f"tcp://127.0.0.1:{udp_port}?listen=1&listen_timeout=600000"]
    return rec, enc


def serve_phone(args):
    need("adb", "winget install Google.PlatformTools   (then reopen the shell)")
    need("ffmpeg", "winget install Gyan.FFmpeg   (then reopen the shell)")

    devs = adb_devices()
    ready = [d for d, st in devs if st == "device"]
    unauth = [d for d, st in devs if st == "unauthorized"]
    if unauth:
        sys.exit("\nThe phone is connected but has not authorised this PC.\n"
                 "Unlock it and tap 'Allow USB debugging' (tick 'always'), "
                 "then run this again.\n")
    if not ready:
        sys.exit("\nNo phone visible to adb.\n"
                 "  1. Settings -> About phone -> tap 'Build number' 7 times\n"
                 "  2. Settings -> Developer options -> USB debugging ON\n"
                 "  3. Plug in the USB cable, choose 'File transfer' if asked\n"
                 "  4. adb devices   should list it as 'device'\n")
    print(f"phone: {ready[0]}")
    screen = adb_screen_size()
    size = args.phone_size
    if size is None and screen and args.phone_max:
        size = fit_size(screen, args.phone_max)
    if screen:
        sw, sh = screen
        print(f"screen: {sw}x{sh}  (aspect {max(sw,sh)/min(sw,sh):.3f})")
    print(f"capture: {size or 'native'}")
    if size:
        cw, ch = (int(q) for q in size.split("x"))
        if screen:
            drift = abs((cw / ch) / (screen[0] / screen[1]) - 1.0)
            print(f"aspect kept to {drift*100:.2f}%")
    print("\nOpen DJI Fly so the live camera view fills the screen, "
          "then leave the phone alone.\n")

    rec, enc = phone_cmds(args.udp_port, size, args.phone_bitrate, args.crop)
    procs = []

    def start():
        p1 = subprocess.Popen(rec, stdout=subprocess.PIPE,
                              stderr=subprocess.DEVNULL)
        p2 = subprocess.Popen(enc, stdin=p1.stdout,
                              stderr=subprocess.DEVNULL)
        p1.stdout.close()
        return p1, p2

    import threading

    stop = threading.Event()
    runs = [0]
    t_start = [time.time()]

    def keeper():
        """screenrecord dies at 180 s; restart it until we are told to stop."""
        while not stop.is_set():
            t_start[0] = time.time()
            a, b = start()
            procs[:] = [a, b]
            while not stop.is_set() and a.poll() is None:
                time.sleep(0.3)
            for q in (a, b):
                if q.poll() is None:
                    q.terminate()
            if stop.is_set():
                break
            runs[0] += 1
            dt = time.time() - t_start[0]
            if dt < 10.0:
                # Not the 180 s limit - something is killing the pipe at once.
                print(f"  capture died after {dt:.1f}s (attempt {runs[0]}). "
                      f"Re-run with --verbose to see ffmpeg's reason.")
                if runs[0] >= 5:
                    print("  giving up: the capture will not stay alive.")
                    return
                time.sleep(2.0)
            else:
                print("  (180 s screenrecord limit reached - restarting)")

    t = threading.Thread(target=keeper, daemon=True)
    t.start()
    try:
        if args.probe:
            got = read_udp(args.udp_port, 30.0, "phone screen")
            if not got:
                print("\nnothing arrived. Check that DJI Fly is in the "
                      "foreground and the screen is not locked.")
                return
            print("\nprobe done. Now, in a SECOND PowerShell window:\n")
            print(f"  python {args.detector} --source \"{udp_url(args.udp_port)}\""
                  f" \\\n         --camera {args.camera} --model {args.model} "
                  f"{args.extra}")
            input("\npress Enter to stop ")
            return

        # NOT probing: the detector is the only reader.  Verifying here first
        # would open the socket, and the detector would then fail to bind it.
        print("waiting for the stream to come up ...")
        time.sleep(5.0)
        if args.calibrate:
            # one window, not two: serve the phone AND run the capture from the
            # same command.
            cmd = [sys.executable, os.path.join(HERE, "calibrate_chain.py"), "--grab",
                   "--source", udp_url(args.udp_port)] + args.calib_args.split()
        elif args.config:
            # the localizer, with everything else taken from the config file
            cmd = [sys.executable, os.path.join(HERE, "run.py"), args.config,
                   "--source", udp_url(args.udp_port)] + args.extra.split()
        else:
            cmd = [sys.executable, os.path.join(HERE, args.detector),
                   "--source", udp_url(args.udp_port),
                   "--camera", args.camera, "--model", args.model
                   ] + args.extra.split()
        print("\n" + " ".join(cmd) + "\n")
        subprocess.call(cmd)
    finally:
        stop.set()
        for q in procs:
            try:
                q.terminate()
            except Exception:
                pass


def need_ffmpeg():
    exe = shutil.which("ffmpeg")
    if not exe:
        sys.exit("ffmpeg not found on PATH.\n"
                 "  Windows:  winget install Gyan.FFmpeg   (then reopen the shell)\n"
                 "  or download a build and add its bin/ to PATH.")
    return exe


def serve_cmd(rtmp_port, udp_port, verbose=False):
    """ffmpeg as an RTMP server, republishing as MPEG-TS over UDP."""
    return [
        "ffmpeg", "-hide_banner",
        "-loglevel", "info" if verbose else "warning",
        "-fflags", "nobuffer", "-flags", "low_delay",
        "-listen", "1",
        "-i", f"rtmp://0.0.0.0:{rtmp_port}/live/neo",
        "-an", "-c:v", "copy",
        "-f", "mpegts",
        f"tcp://127.0.0.1:{udp_port}?listen=1&listen_timeout=600000",
    ]


def udp_url(port):
    """Where the detector reads the republished stream.

    TCP, not UDP, and the reason matters.  With UDP, ffmpeg sends to a port
    nobody is listening on yet, the kernel answers with ICMP port-unreachable,
    ffmpeg treats that as a write error and exits, adb gets SIGPIPE and dies
    too - and the restart loop spins forever.  That is exactly what happened:
    `screenrecord hit its 180 s limit` ninety times in half a minute, because
    it was not the time limit at all.

    With `tcp://...?listen=1` on the ffmpeg side, ffmpeg WAITS for a reader.
    No ICMP, no race over who starts first, and no second reader can steal the
    port.
    """
    return f"tcp://127.0.0.1:{port}"


def read_udp(udp_port, seconds, label, show=False):
    """Open the local UDP stream with OpenCV and report what is really there.

    "non-existing PPS 0 referenced" on the first second is normal and not an
    error: joining a UDP stream mid-picture means the decoder has no parameter
    set until the next keyframe arrives.  It stops on its own.
    """
    import cv2
    url = udp_url(udp_port)
    t0 = time.time()
    cap = None
    while time.time() - t0 < seconds:
        cap = cv2.VideoCapture(url, cv2.CAP_FFMPEG)
        if cap.isOpened():
            ok, f = cap.read()
            if ok and f is not None:
                break
        cap.release(); cap = None
        time.sleep(0.5)
    if cap is None:
        print(f"  {label}: nothing arrived in {seconds:.0f} s")
        return None

    h, w = f.shape[:2]
    print(f"  {label}: {w}x{h}, first frame after {time.time()-t0:.1f} s")
    n, t1, gaps = 0, time.time(), []
    last = t1
    while time.time() - t1 < 4.0:
        ok, f = cap.read()
        if not ok:
            break
        now = time.time()
        gaps.append(now - last); last = now
        n += 1
    cap.release()
    if n > 1:
        fps = n / (time.time() - t1)
        gaps = sorted(gaps[1:])
        print(f"  {label}: {fps:.1f} fps measured, "
              f"median gap {1000*gaps[len(gaps)//2]:.0f} ms, "
              f"worst {1000*gaps[-1]:.0f} ms")
    return (w, h)


def selftest(rtmp_port, udp_port):  # noqa: D401
    """No drone, no phone: push a test pattern through the exact same path.

    If this fails, the problem is ffmpeg or OpenCV on this machine, and no
    amount of fiddling with the phone will help.  If it passes and the drone
    still does not arrive, the problem is the network or the firewall.
    """
    need_ffmpeg()
    print("selftest: pushing a test pattern through ffmpeg -> UDP -> OpenCV\n")
    pub = subprocess.Popen(
        ["ffmpeg", "-hide_banner", "-loglevel", "error",
         "-re", "-f", "lavfi", "-i", "testsrc=size=1280x720:rate=30",
         "-c:v", "libx264", "-preset", "ultrafast", "-tune", "zerolatency",
         "-pix_fmt", "yuv420p", "-g", "30",
         "-f", "mpegts",
         f"tcp://127.0.0.1:{udp_port}?listen=1&listen_timeout=60000"],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        time.sleep(1.0)
        got = read_udp(udp_port, 12.0, "selftest")
    finally:
        pub.terminate()
        try:
            pub.wait(timeout=3)
        except Exception:
            pub.kill()
    bar = "=" * 64
    if got:
        print(f"\n{bar}\n  RESULT: PASS\n{bar}")
        print("  ffmpeg and OpenCV are fine on this machine.")
        print("  Anything that fails from here is the phone, the network "
              "or the firewall.")
        print(f"{bar}\n")
        return 0
    print(f"\n{bar}\n  RESULT: FAIL\n{bar}")
    print("  The local path is broken. Fix this before touching the drone.")
    print(f"{bar}\n")
    return 1


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rtmp-port", type=int, default=1935)
    ap.add_argument("--udp-port", type=int, default=5000)
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--probe", action="store_true",
                    help="wait for the stream and report resolution and rate, "
                         "then stop. Do this before the detector.")
    ap.add_argument("--wait", type=float, default=120.0,
                    help="seconds to wait for the phone to connect")
    ap.add_argument("--detector", default="detect_rects.py")
    ap.add_argument("--camera", default="neo_camera.json")
    ap.add_argument("--model", default="elhars_room_model.json")
    ap.add_argument("--extra", default="--fast --live --pose",
                    help="arguments passed through to the detector")
    ap.add_argument("--verbose", action="store_true")
    ap.add_argument("--phone", action="store_true",
                    help="read the phone's SCREEN over USB instead of serving "
                         "RTMP. Use this when the drone has no controller: the "
                         "Neo binds to one device only, so the PC can never "
                         "join its link.")
    ap.add_argument("--phone-size", default=None,
                    help="force a capture size. Leave unset: the phone is not "
                         "16:9 and forcing one distorts the picture.")
    ap.add_argument("--phone-bitrate", default="8000000")
    ap.add_argument("--config", default=None,
                    help="run the localizer with this config on the live stream")
    ap.add_argument("--calibrate", action="store_true",
                    help="run the calibration capture instead of the detector, "
                         "from this same window")
    ap.add_argument("--calib-args", default="",
                    help="passed through to calibrate_chain.py --grab")
    ap.add_argument("--phone-max", type=int, default=0,
                    help="longest capture side, 0 = native. Default native: "
                         "`wm size` reports the PHYSICAL screen, not the "
                         "current rotation, so a computed size comes out "
                         "portrait while DJI Fly runs landscape and the "
                         "picture gets letterboxed into a sliver. The "
                         "detector downscales anyway.")
    ap.add_argument("--crop", default=None,
                    help="ffmpeg crop, e.g. w:h:x:y, to cut the DJI Fly overlay")
    args = ap.parse_args()

    if args.phone:
        check_not_wsl()
        return serve_phone(args)

    check_not_wsl()
    if args.selftest:
        sys.exit(selftest(args.rtmp_port, args.udp_port))

    need_ffmpeg()
    ips = lan_addresses()
    print("=" * 70)
    print("  In DJI Fly:  ...  ->  Transmission  ->  RTMP  ->  paste ONE of these")
    print("=" * 70)
    if not ips:
        print("  no LAN address found - is this machine on a network?")
    for ip in ips:
        print(f"      rtmp://{ip}:{args.rtmp_port}/live/neo")
    print()
    print("  Flying with the phone only?  The phone is on the DRONE's Wi-Fi.")
    print("  Join this PC to that Wi-Fi as well, then run this again - the")
    print("  address above will be different and only the new one will work.")
    print("=" * 70)
    print(f"\nlistening on rtmp://0.0.0.0:{args.rtmp_port}/live/neo ...\n")

    srv = subprocess.Popen(serve_cmd(args.rtmp_port, args.udp_port, args.verbose))
    try:
        got = read_udp(args.udp_port, args.wait, "stream")
        if not got:
            print("\nnothing connected. In order of likelihood:")
            print("  1. the phone is on the drone's Wi-Fi and cannot see this PC")
            print("  2. Windows Firewall is dropping inbound "
                  f"{args.rtmp_port} - allow it for private networks")
            print("  3. the URL in DJI Fly does not match the one above")
            print(f"  run  python {os.path.basename(__file__)} --selftest  "
                  "to rule this machine out")
            return
        if args.probe:
            print("\nprobe done. The stream is live and readable.")
            print("Now run, in a SECOND shell while this one keeps serving:\n")
            print(f"  python {args.detector} --source "
                  f"udp://127.0.0.1:{args.udp_port} \\\n"
                  f"         --camera {args.camera} --model {args.model} "
                  f"{args.extra}")
            input("\npress Enter to stop serving ")
            return

        cmd = [sys.executable, args.detector,
               "--source", f"udp://127.0.0.1:{args.udp_port}",
               "--camera", args.camera, "--model", args.model] + args.extra.split()
        print("\n" + " ".join(cmd) + "\n")
        subprocess.call(cmd)
    finally:
        srv.terminate()
        try:
            srv.wait(timeout=3)
        except Exception:
            srv.kill()


if __name__ == "__main__":
    main()
