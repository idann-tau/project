#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
check_stream.py — does the drone's RTMP feed actually arrive, and is it usable?

    python3 check_stream.py rtmp://127.0.0.1:1935/live/stream

Run this before anything else. Everything downstream assumes frames arrive
with a known resolution, and three things can be wrong before a single pose
is computed: the stream may not open at all, it may open at a resolution
other than the one you calibrated, or it may arrive so compressed that the
line detector finds nothing to work with.

The last one is the reason this does more than print "connected". The whole
method rests on LSD finding long straight segments, and an H.264 stream at a
low bitrate blurs exactly the edges it needs. Counting segments on a real
frame is the only way to know, and it costs one second.
"""

from __future__ import annotations

import argparse
import os
import sys
import time

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
for p in (HERE, os.path.join(HERE, "new solver")):
    if p not in sys.path:
        sys.path.insert(0, p)


def list_addresses():
    """
    Every IPv4 this PC answers on, with a guess at which one to stream to.

    This exists because picking the wrong one is the commonest way the whole
    setup fails silently: the server runs, the app says it is streaming, and
    nothing arrives, because the phone was given the PC's Wi-Fi address while
    the only link between them is the USB cable.

    With USB tethering the phone's Wi-Fi stays on the drone and the PC is
    reachable only on the tether subnet -- 192.168.42.x on Android, often
    172.20.10.x on iPhone. Those are flagged below.
    """
    import socket
    seen = []
    try:
        for _f, _s, _p, _c, sa in socket.getaddrinfo(socket.gethostname(),
                                                     None, socket.AF_INET):
            if sa[0] not in seen:
                seen.append(sa[0])
    except socket.gaierror:
        pass
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))
        ip = s.getsockname()[0]
        s.close()
        if ip not in seen:
            seen.append(ip)
    except OSError:
        pass

    if not seen:
        print("  could not enumerate addresses — run  ipconfig  instead")
        return 1
    print("\n  this PC answers on:")
    best = None
    for ip in seen:
        if ip.startswith(("192.168.42.", "192.168.43.")):
            tag = "   <- USB tether (Android). USE THIS ONE."
            best = best or ip
        elif ip.startswith("172.20.10."):
            tag = "   <- USB tether (iPhone). USE THIS ONE."
            best = best or ip
        elif ip.startswith("127."):
            tag = "   (loopback — for check_stream on this PC only)"
        else:
            tag = "   (LAN/Wi-Fi — only if the phone is on this network)"
        print(f"    {ip:<16}{tag}")
    print()
    if best:
        print("  in DJI Fly set the RTMP address to:")
        print(f"      rtmp://{best}:1935/live/stream")
        print("  and check it here with:")
        print("      python3 check_stream.py rtmp://127.0.0.1:1935/live/stream")
    else:
        print("  No tether address found. Enable USB tethering on the phone —")
        print("  plugging the cable in is not enough, it is a separate switch")
        print("  (Android: Settings > Network > Hotspot & tethering > USB).")
    return 0


def main():
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("url", nargs="?",
                    help="rtmp:// or rtsp:// or http:// stream URL, "
                         "or a camera index")
    ap.add_argument("--ips", action="store_true",
                    help="list this PC's addresses and guess which one the "
                         "phone should stream to")
    ap.add_argument("--seconds", type=float, default=6.0)
    ap.add_argument("--save", default="stream_frame.png")
    ap.add_argument("--calib", default=None,
                    help="calibration file to compare the resolution against")
    args = ap.parse_args()

    if args.ips:
        return list_addresses()
    if not args.url:
        ap.print_help()
        return 1

    src = int(args.url) if args.url.isdigit() else args.url
    print(f"\n  opening {src!r} ...")
    cap = (cv2.VideoCapture(src, cv2.CAP_FFMPEG) if isinstance(src, str)
           else cv2.VideoCapture(src))
    if not cap.isOpened():
        cap.release()
        cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        print("  [FAIL] could not open it.")
        print("         - is the RTMP server running?")
        print("         - is DJI Fly actually streaming (not just configured)?")
        print("         - are the phone and this PC on the same network?")
        print("         - try the PC's LAN address in the app, and")
        print("           127.0.0.1 here")
        return 1
    try:
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    except cv2.error:
        pass

    n, t0, last = 0, time.time(), None
    while time.time() - t0 < args.seconds:
        ok, f = cap.read()
        if not ok:
            break
        last = f
        n += 1
    cap.release()

    if last is None:
        print("  [FAIL] opened, but no frames arrived.")
        return 1
    H, W = last.shape[:2]
    fps = n / max(time.time() - t0, 1e-6)
    print(f"  [OK]  {n} frames in {args.seconds:.0f}s  ->  {fps:.1f} fps")
    print(f"        resolution {W} x {H}")

    # Resolution against the calibration. A mismatch is not a warning, it is
    # a wrong answer waiting to happen: K scales with image size, and nothing
    # downstream can detect that it was handed the wrong one.
    from rect_pnp import load_calibration
    kw = {"path": args.calib} if args.calib else {}
    K, dist, calibrated = load_calibration(W, H, verbose=False, **kw)
    cal = np.load(args.calib) if args.calib else None
    if calibrated:
        import numpy as _np
        cw = int(cal["width"]) if cal is not None else None
        if cw is not None and cw != W:
            print(f"        [WARN] the calibration was taken at {cw} px wide, "
                  f"this stream is {W}")
            print(f"               K has been rescaled, which is exact only "
                  f"for a plain resize")
    else:
        print("        [WARN] no calibration for this camera yet")

    # The thing that actually decides whether the method can work here.
    from edge_fit import detect_segments
    segs, how = detect_segments(last, 15.0)
    if len(segs):
        L = np.hypot(segs[:, 2] - segs[:, 0], segs[:, 3] - segs[:, 1])
        print()
        print(f"  {how}: {len(segs)} segments over 15 px")
        print(f"        longest {L.max():.0f} px, "
              f"{int((L > 80).sum())} over 80 px, "
              f"{int((L > 150).sum())} over 150 px")
        verdict = ("plenty" if (L > 80).sum() >= 25 else
                   "workable" if (L > 80).sum() >= 10 else "THIN")
        print(f"        -> {verdict}")
        if verdict == "THIN":
            print("        Compression is eating the edges. Raise the stream")
            print("        bitrate/resolution in DJI Fly, or record onboard")
            print("        and process the file instead.")
    else:
        print("  [FAIL] no line segments found at all.")

    cv2.imwrite(args.save, last)
    print(f"\n  wrote {args.save} — look at it before trusting any of the above")
    return 0


if __name__ == "__main__":
    sys.exit(main())
