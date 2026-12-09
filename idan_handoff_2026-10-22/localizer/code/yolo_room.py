#!/usr/bin/env python3
"""
yolo_room.py - what a learned detector (YOLO) sees in the room.

Open-vocabulary YOLO (YOLOE, by Ultralytics): it is given WORDS ("window",
"picture frame", "wardrobe", ...) and finds them, with no training on our
room. Plain YOLO (COCO) knows bed / tv / laptop / chair but has no window,
picture or wardrobe - so an open-vocabulary model is the one that can name OUR
landmarks. It also gives the OUTLINE of each object (segmentation), and from
the outline the 4 corners of a window / picture / door are drawn - those are
the points a PnP needs.

yoloe_room.pt (next to this script) is YOLOE-11s with our words already
built in, so nothing else has to be downloaded. Other words (--classes) need
the text model:  pip install git+https://github.com/ultralytics/CLIP.git

This script only DETECTS and shows. It does not compute a position yet.
The plan, if detection is good: the box + its name tell the localizer WHICH
model object a rectangle is (the window above the bed, not the other window;
the third wardrobe door, not the second), and the lines/corners inside the
box give the exact pose, as now.

    # on a recording (no phone needed)
    python code\\yolo_room.py --source results\\live\\neo_20261020_232842.mp4

    # live, from the drone through the phone (DJI Fly open on the camera)
    python code\\yolo_room.py --repo ..\\DJI-Neo-to-PC-main

    # other words (needs the text model, see above)
    python code\\yolo_room.py --source ... --classes "window,picture frame,door"

Keys: q / Esc / closing the window / Ctrl+C - stop and save.
Saves results\\yolo\\yolo_<name>.mp4 (the picture with boxes) and
yolo_<name>.csv (frame, word, confidence, box) and prints a summary.

Needs (once):   pip install ultralytics
(yoloe_room.pt must be in the code folder, next to this script.)
"""
from __future__ import annotations
import argparse, csv, os, signal, sys, threading, time
import numpy as np, cv2

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)

# The words, and which objects of room.json each word can be. The words were
# picked by testing on our recordings (see README "YOLO"); a word that names the
# object the way people photograph it ("picture frame", not "picture") works better.
WORDS = {
    "window":         ["window", "window above bed"],
    "picture frame":  ["picture"],
    "wardrobe":       ["wardrobe"],
    "door":           ["door"],
    "bed":            ["bed"],
    "headboard":      ["headboard"],
    "television":     ["tv"],
    "nightstand":     ["nightstand window side", "nightstand door side"],
}
# one colour per word (BGR), so the same thing keeps its colour
PALETTE = [(0, 150, 0), (58, 96, 224), (201, 120, 63), (0, 138, 184),
           (187, 189, 179), (150, 80, 200), (60, 60, 230), (40, 180, 180),
           (200, 200, 60), (120, 120, 120)]
FLAT = {"window", "picture frame", "door", "television", "wardrobe"}   # corners make sense
DEFAULT_RECT = (0, 229, 1080, 608)   # the camera picture on Elhar's phone, upright


def load_model(name, words, imgsz, custom_words):
    tiny = str(name).endswith(".onnx") and "_pose_" in os.path.basename(str(name))
    if not tiny:
        try:
            from ultralytics import YOLOE
        except ImportError:
            sys.exit("ultralytics is not installed.  Run:  pip install ultralytics")
    path = name if os.path.isabs(name) or os.path.exists(name) else os.path.join(HERE, name)
    if not os.path.exists(path) and os.path.exists(os.path.join(ROOT, "pi_zero", "models", name)):
        path = os.path.join(ROOT, "pi_zero", "models", name)
    if not os.path.exists(path):
        if name == "yoloe_room.pt":
            sys.exit(f"{path} is missing - copy yoloe_room.pt into the code folder")
        path = name                     # ultralytics downloads its own models by name
    if str(path).endswith(".onnx") and "_pose_" in os.path.basename(str(path)):
        # the TINY model (pi_zero/, pico/femto): numpy + OpenCV only - no
        # ultralytics, so it runs on the Pi Zero. Corners come from its 4
        # keypoints, sharpened on image edges in yolo_live.Runner.
        import tiny_detect as TD
        m = TD.TinyModel(path, conf=0.5, drop=("wardrobe", "door"))   # Idan 7.12: unreliable
        m.detect(np.zeros((360, 640, 3), np.uint8))
        print(f"  model {os.path.basename(str(path))} (tiny): words {', '.join(TD.NAMES)} "
              f"(ignored: {', '.join(sorted(m.drop)) or '-'})")
        return m
    if str(path).endswith((".onnx", "_ncnn_model", "_ncnn_model/", "_openvino_model", "_openvino_model/")):
        # an EXPORTED model (yolo_export.py) - faster on a Raspberry Pi / plain
        # CPU. The words are baked in; it cannot learn new ones.
        from ultralytics import YOLO
        if custom_words:
            sys.exit("an exported model has its words built in - use yoloe_room.pt for --classes")
        m = YOLO(path, task="segment")
        m.predict(np.zeros((imgsz, imgsz, 3), np.uint8), imgsz=imgsz, verbose=False)
        print(f"  model {os.path.basename(str(path).rstrip('/'))} (exported): words {', '.join(m.names.values())}")
        return m
    m = YOLOE(path)
    if custom_words:
        try:
            m.set_classes(list(words), m.get_text_pe(list(words)))
        except ImportError:
            sys.exit("other words need the text model:  pip install git+https://github.com/ultralytics/CLIP.git")
    have = list(m.names.values()) if isinstance(m.names, dict) else list(m.names)
    print(f"  model {os.path.basename(str(path))}: words {', '.join(have)}")
    # warm up once, so the first real frame is not slow
    m.predict(np.zeros((imgsz, imgsz, 3), np.uint8), imgsz=imgsz, verbose=False)
    return m


def corners_of(poly):
    """4 corners from an object's outline (for flat things: window, picture,
    door). None if the outline is not close to a quadrilateral."""
    if poly is None or len(poly) < 4:
        return None
    c = np.asarray(poly, np.float32).reshape(-1, 1, 2)
    hull = cv2.convexHull(c)
    peri = cv2.arcLength(hull, True)
    for eps in (0.01, 0.02, 0.03, 0.05, 0.08):
        q = cv2.approxPolyDP(hull, eps * peri, True)
        if len(q) == 4:
            area_q, area_h = cv2.contourArea(q), cv2.contourArea(hull)
            return q.reshape(4, 2) if area_h > 0 and area_q / area_h > 0.85 else None
        if len(q) < 4:
            return None
    return None


class Detector:
    """Runs the model in the background on the newest frame, so the picture
    on screen stays smooth even when one detection takes 100-300 ms."""

    def __init__(self, model, words, conf, imgsz):
        self.m, self.words, self.conf, self.imgsz = model, list(words), conf, imgsz
        self.lock = threading.Lock()
        self.job = None                # (frame_no, frame)
        self.result = (None, [])       # (frame_no, [(word, conf, x1, y1, x2, y2)])
        self.ms = []
        self.stop = False
        self.th = threading.Thread(target=self._run, daemon=True)
        self.th.start()

    def give(self, n, frame):
        with self.lock:
            self.job = (n, frame)

    def take(self):
        with self.lock:
            return self.result

    def _run(self):
        while not self.stop:
            with self.lock:
                job, self.job = self.job, None
            if job is None:
                time.sleep(0.003)
                continue
            n, f = job
            t0 = time.time()
            r = self.m.predict(f, imgsz=self.imgsz, conf=self.conf, verbose=False)[0]
            self.ms.append((time.time() - t0) * 1000)
            dets = []
            names = r.names
            polys = r.masks.xy if getattr(r, "masks", None) is not None else None
            for i, b in enumerate(r.boxes):
                c = int(b.cls[0])
                w = names[c] if isinstance(names, dict) else names[c]
                x1, y1, x2, y2 = (float(v) for v in b.xyxy[0])
                q = corners_of(polys[i]) if polys is not None and w in FLAT else None
                dets.append((str(w), float(b.conf[0]), x1, y1, x2, y2, q))
            with self.lock:
                self.result = (n, dets)


def draw(img, dets, words, stale):
    for w, cf, x1, y1, x2, y2, q in dets:
        col = PALETTE[list(words).index(w) % len(PALETTE)] if w in words else (200, 200, 200)
        p1, p2 = (int(x1), int(y1)), (int(x2), int(y2))
        cv2.rectangle(img, p1, p2, col, 2 if not stale else 1, cv2.LINE_AA)
        if q is not None and not stale:
            cv2.polylines(img, [np.int32(q)], True, (255, 255, 255), 2, cv2.LINE_AA)
            H, W = img.shape[:2]
            for x, y in q:
                # a corner on the picture's edge is where the object was CUT, not its corner
                cut = x < 4 or y < 4 or x > W - 5 or y > H - 5
                cv2.circle(img, (int(x), int(y)), 6, (0, 0, 255), 2 if cut else -1, cv2.LINE_AA)
        room = words.get(w)
        lab = f"{w} {cf:.2f}" + (f" -> {'/'.join(room)}" if room and room != [w] else "")
        (tw, th), _ = cv2.getTextSize(lab, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        y = max(th + 6, p1[1])
        cv2.rectangle(img, (p1[0], y - th - 6), (p1[0] + tw + 6, y), col, -1)
        cv2.putText(img, lab, (p1[0] + 3, y - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)


def frames_from_video(path, every):
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        sys.exit(f"cannot open {path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    n = 0
    while True:
        ok, f = cap.read()
        if not ok:
            return
        n += 1
        if (n - 1) % every:
            continue
        yield n, f, fps


def frames_from_phone(repo, device, rect):
    from neo_live import Phone
    phone = Phone(repo, device)
    f = phone.wait_first()
    H, W = f.shape[:2]
    print(f"  phone screen {W}x{H}")
    x, y, w, h = rect if rect else ((DEFAULT_RECT) if (W, H) == (1080, 2336) else (0, 0, W, H))
    print(f"  camera picture at {x, y, w, h}" + ("" if rect else "  (other phone? pass --video-rect X Y W H)"))
    n = 0
    try:
        while True:
            f = phone.new_frame(2.0)
            if f is None:
                continue
            n += 1
            yield n, f[y:y + h, x:x + w].copy(), 30.0
    finally:
        phone.close()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--source", help="a video file")
    src.add_argument("--repo", help="LIVE: the DJI-Neo-to-PC folder (phone on USB, DJI Fly open)")
    ap.add_argument("--device", default=None, help="adb serial, if more than one phone")
    ap.add_argument("--video-rect", type=int, nargs=4, metavar=("X", "Y", "W", "H"),
                    help="where the camera picture is on the phone screen")
    ap.add_argument("--model", default="yoloe_room.pt",
                    help="yoloe_room.pt (default: our words built in), or yoloe-11s-seg.pt / "
                         "yoloe-11m-seg.pt with --classes")
    ap.add_argument("--classes", default=None,
                    help="comma-separated words (default: " + ", ".join(WORDS) + ")")
    ap.add_argument("--conf", type=float, default=0.15, help="lowest confidence shown")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--every", type=int, default=1, help="recording: use every N-th frame")
    ap.add_argument("--no-show", action="store_true")
    ap.add_argument("--no-save", action="store_true")
    a = ap.parse_args()

    words = {w.strip(): WORDS.get(w.strip(), [w.strip()]) for w in a.classes.split(",")} if a.classes else dict(WORDS)
    model = load_model(a.model, words, a.imgsz, custom_words=bool(a.classes) or a.model != "yoloe_room.pt")
    det = Detector(model, words, a.conf, a.imgsz)

    name = (os.path.splitext(os.path.basename(a.source))[0] if a.source
            else "live_" + time.strftime("%Y%m%d_%H%M%S"))
    out_dir = os.path.join(ROOT, "results", "yolo")
    os.makedirs(out_dir, exist_ok=True)
    vid_path = os.path.join(out_dir, f"yolo_{name}.mp4")
    csv_path = os.path.join(out_dir, f"yolo_{name}.csv")
    writer, rows = None, []

    stop = [False]
    signal.signal(signal.SIGINT, lambda *_: stop.__setitem__(0, True))
    frames = frames_from_video(a.source, a.every) if a.source else \
        frames_from_phone(a.repo, a.device, a.video_rect)
    live = a.source is None
    WIN = "YOLO - what the detector sees  (q to stop)"
    shown, last_logged, t_start, n_frames = False, None, time.time(), 0
    try:
        for n, f, fps in frames:
            if stop[0]:
                break
            n_frames += 1
            det.give(n, f)
            if not live:
                # a recording: wait for this frame's answer, so the saved video
                # shows every box on the frame it belongs to
                t0 = time.time()
                while det.take()[0] != n and time.time() - t0 < 10:
                    time.sleep(0.002)
            dn, dets = det.take()
            if dn is not None and dn != last_logged:
                last_logged = dn
                for w, cf, x1, y1, x2, y2, q in dets:
                    rows.append([dn, w, round(cf, 3), round(x1), round(y1), round(x2), round(y2),
                                 "" if q is None else " ".join(f"{v:.0f}" for v in np.ravel(q))])
            vis = f.copy()
            draw(vis, dets, words, stale=(dn is not None and n - dn > 15))
            ms = np.median(det.ms[-30:]) if det.ms else 0
            info = f"frame {n}   YOLO {ms:.0f} ms" + (f"   ({len(dets)} found)" if dets else "   (nothing)")
            cv2.putText(vis, info, (10, vis.shape[0] - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4, cv2.LINE_AA)
            cv2.putText(vis, info, (10, vis.shape[0] - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
            if not a.no_save:
                if writer is None:
                    writer = cv2.VideoWriter(vid_path, cv2.VideoWriter_fourcc(*"mp4v"),
                                             fps / (a.every if not live else 1), (vis.shape[1], vis.shape[0]))
                writer.write(vis)
            if not a.no_show:
                cv2.imshow(WIN, vis)
                shown = True
                k = cv2.waitKey(1) & 0xFF
                if k in (ord("q"), 27):
                    break
                try:
                    if cv2.getWindowProperty(WIN, cv2.WND_PROP_VISIBLE) < 1:
                        break
                except cv2.error:
                    break
    finally:
        det.stop = True
        if writer is not None:
            writer.release()
        if shown:
            cv2.destroyAllWindows()
        if not a.no_save:
            with open(csv_path, "w", newline="") as fh:
                wr = csv.writer(fh)
                wr.writerow(["frame", "word", "conf", "x1", "y1", "x2", "y2", "corners"])
                wr.writerows(rows)
        # summary
        el = time.time() - t_start
        print(f"\n  {n_frames} frames in {el:.0f} s; YOLO median {np.median(det.ms) if det.ms else 0:.0f} ms "
              f"per frame ({len(det.ms)} run)")
        seen = {}
        frames_with = {}
        for fr, w, cf, *_rest in rows:
            seen.setdefault(w, []).append(cf)
            frames_with.setdefault(w, set()).add(fr)
        for w in words:
            if w in seen:
                print(f"    {w:15s} in {len(frames_with[w]):5d} of {len(det.ms)} frames   "
                      f"confidence median {np.median(seen[w]):.2f}")
            else:
                print(f"    {w:15s} never")
        if not a.no_save:
            print(f"\n  saved: {vid_path}\n         {csv_path}")


if __name__ == "__main__":
    main()
