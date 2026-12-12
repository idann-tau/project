#!/usr/bin/env python3
"""
live_demo.py — live 6-DoF against a Gaussian Splatting model.

    python3 live_demo.py --camera 0 --record demo.mp4

No markers. No SIFT. No manual start pose. The pose is produced every frame
by minimising ||Ax+By+Cz|| over SO(3), and it is anchored to the model rather
than accumulated.

Three parts, each doing what it was measured to be good at
----------------------------------------------------------
FIND   render the model from every mapped viewpoint and compare with the
       camera. On a real photograph of this room the true pose came 1st of
       516. Slow (tens of seconds) but needs nothing to start from.

FIX    render at the current estimate, match photograph against render with
       LoFTR, take 3D from the render's z-buffer, solve PnP by the
       reduction. Each pass raises the photometric agreement -- measured
       +0.2328 -> +0.3160 over four passes -- and it is not circular: the
       3D is model geometry, the correspondence comes from comparing two
       real images, so a wrong pose produces matches that disagree with it.

TRACK  optical flow between frames, re-solving the same PnP on the same 3D
       points. Milliseconds per frame.

FIND and FIX run on a worker thread. Both take seconds, and running them in
the main loop is what made earlier versions freeze.

What this is accurate to, honestly
----------------------------------
About 8 cm on this scan. Started from five poses spanning 0-30 cm of error,
the correction converges to answers 8.1 cm apart about their own mean (one
outlier at 19.5 cm), and the converged pose beats the hand-aligned reference
photometrically, +0.399 against +0.226. The cluster sits ~19 cm from that
reference, which says the reference -- lined up by eye -- is the thing that
was wrong.

It was 17.2 cm until 29 Aug, and the difference was not the algorithm. Two
mistakes in the plumbing, both mine:

  * `Scene` defaulted to voxel=0.04, which merged gs_Idan_room_4.ply from
    1,066,157 Gaussians down to 93,826 before anything else ran. In a 2.9 m
    room at 320 px wide, 4 cm is about 5 px, so the default deleted detail
    at exactly the scale being matched. Every measurement taken before that
    date ran on 8.8% of the model without it being said anywhere.

  * `splat_render.render` was not a splat rasteriser. It sampled each
    Gaussian at nine points rather than evaluating its footprint, and
    composited by weighted average rather than front-to-back with
    transmittance. That is where the holes and the speckle came from, and it
    capped every experiment at 320x182 -- coverage fell to 59% at 640 px and
    9% at 1280. `render_ewa` does it properly and holds 100% at any size.

With both fixed the photometric objective peaks exactly on the true pose in
all three translation axes; with either one left in place it peaked 6 cm off.

The cost is speed: 2.4 s a frame against 0.24 s. So the two models are used
for different jobs -- the cheap one to RANK several hundred candidate
viewpoints during FIND, where a rough picture is enough, and the full one
with the correct rasteriser wherever the answer is actually decided.

Where Danny's method sits in this
---------------------------------
Steps 1, 2 and 4 of his instruction are used unchanged and produce every
pose: approximate the image with 2D Gaussians, take the peaks, solve PnP by
the ||Ax+By+Cz|| reduction. Step 3 -- comparing those peaks to the model's
3D Gaussians -- is implemented three separate ways in `danny_method.py` and
measured; none works on this scan. Re-measured on the FULL model with exact
front-to-back weights (`dominance_exact.py`), an image peak draws 24.3% of
its light from its largest Gaussian, needs 13 Gaussians to make up 90%, and
only 12% of peaks have any single Gaussian above half. Un-merging the model
makes this worse, not better: more Gaussians, each smaller. LoFTR stands in for
that one step. iGaussian (arXiv 2511.14149, Table II) reports the same
thing independently: matching a photograph to a Gaussian render, SIFT and
SuperPoint fail on more than half the pairs.
"""

from __future__ import annotations

# One BLAS thread. The renderer's matmuls are called from two Python threads
# (the video loop and the refinement worker) and this build's threaded BLAS
# crashes when re-entered that way -- see the lock in gaussian_locator.Scene.
# The lock stops two RENDERS overlapping; this stops the linear algebra
# inside one render from spawning a pool that overlaps with the other
# thread's. Both must be set before numpy is imported.
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import faulthandler
import sys
import threading
import time
import traceback

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from gaussian_locator import (Scene, Locator, fill_holes,          # noqa: E402
                              match_sharpness, camera_K, DEFAULT_MAP)
from geometric_locator import image_peaks_sparse                   # noqa: E402
from danny_refine import refine as danny_fix                       # noqa: E402
from peak_repeatability import lift_peaks                          # noqa: E402
from render_compare import (pose_looking, photo_score,             # noqa: E402
                            prepare_target, _opponent)
from pnp_reduction import solve_pnp_ransac, bearings_from_pixels   # noqa: E402
from run_locator import room_frame, draw_panel                     # noqa: E402

_LOG = None


def log(msg):
    """
    Append to a file, flushed every line.

    demo8 died between accepting a FIND and reporting the FIX, leaving an
    unfinalised mp4 with no moov atom, an empty failures directory, no CSV
    and no traceback -- so the process was killed rather than raising. A
    console that scrolls away and a video that is only written on a clean
    exit are not enough to find that. This is.
    """
    line = f"{time.strftime('%H:%M:%S')}  {msg}"
    print(line, flush=True)
    if _LOG is not None:
        _LOG.write(line + "\n")
        _LOG.flush()
        os.fsync(_LOG.fileno())


LK = dict(winSize=(21, 21), maxLevel=3,
          criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01))


class Worker(threading.Thread):
    """FIND and FIX, off the main loop so the video never stalls."""

    def __init__(self, scene, K, W, H, spots, yaws=12, pitch=-5.0,
                 w_col=0.30, scene_find=None, find_scale=0.5,
                 motion_abort=7.0):
        """
        Two models, on purpose.

        `scene` is the full one drawn with the correct EWA rasteriser, and it
        is used wherever the answer is kept: scoring a candidate before it is
        accepted, and every refinement pass. `scene_find` is the cheap merged
        model drawn with the point-sampled approximation, used only to RANK
        several hundred candidate viewpoints against each other. Ranking
        tolerates a rough picture -- the true pose still came first of 516 --
        and the sweep is 60x faster this way, which is the difference between
        FIND taking half a minute and taking twenty.
        """
        super().__init__(daemon=True)
        self.scene, self.K, self.W, self.H = scene, K, W, H
        self.scene_find = scene_find if scene_find is not None else scene
        self.find_scale = float(find_scale)
        self.fix_evals = 110
        self.fix_rounds = 0
        self.motion_abort = float(motion_abort)
        self.aborted = False
        # Several pitches, not one. The grid used to be positions x yaws at a
        # single fixed pitch, so a handheld camera tilted even slightly had no
        # candidate anywhere near it and the best available match was tens of
        # centimetres and several degrees out -- which is the "guess was off"
        # you saw. Searching pitch too used to be unaffordable at 40-50 s a
        # sweep; with the viewpoints pre-rendered it costs disk, not time.
        self.pitches = ([float(pitch)] if np.isscalar(pitch)
                        else [float(x) for x in pitch])
        self.views = [(np.asarray(p, float), float(y), float(q))
                      for p in spots
                      for y in np.linspace(0, 360, yaws, endpoint=False)
                      for q in self.pitches]
        self.pitch = self.pitches[0]
        self.w_col = w_col
        self.lock = threading.Lock()
        self.job = None                 # ("find"|"fix", frame, R, t)
        self.result = None              # (R, t, score, label)
        self.progress = ""
        self.busy = False
        self.stop = False
        self.latest = None              # newest camera frame, for re-scoring

    def submit(self, kind, frame, R=None, t=None):
        with self.lock:
            if self.busy:
                return False
            self.job = (kind, frame.copy(), R, t)
            self.busy = True
        return True

    def take(self):
        with self.lock:
            r, self.result = self.result, None
        return r

    def offer(self, frame):
        """Hand the worker the newest frame so it can judge its own answer."""
        with self.lock:
            self.latest = frame

    def _score(self, photo, R, t):
        """
        The number that decides what is believed: accurate renderer, FULL
        resolution.

        Half resolution was tried between demo15 and demo16 to save time, and
        it cost almost all of the discrimination. Measured on the reference
        capture, the gap between the true pose and one 10 cm away:

            full resolution   +0.2264 against +0.1644     gap 0.062
            half resolution   +0.2423 against +0.2346     gap 0.008

        A judge that cannot tell 10 cm from correct is not a judge. demo16
        held a pose 8% of the run against demo15's 17%, and FIX came back
        with negative scores where it had returned +0.13.
        """
        sc = 1.0
        Kf = np.asarray(self.K, float).copy()
        Kf[:2] *= sc
        Wf, Hf = max(64, int(self.W * sc)), max(48, int(self.H * sc))
        im, mask, _z = self.scene.render(R, t, Kf, Wf, Hf)
        if im is None or mask.mean() < 0.35:
            return -1.0
        f = match_sharpness(fill_holes(im, mask))
        lum, c1, c2 = _opponent(f.astype(np.float32))
        r = np.stack([lum / 255.0, c1, c2], 2).astype(np.float32)
        tgt, tg = prepare_target(cv2.resize(photo, (Wf, Hf)), Wf, Hf)
        return float(photo_score(r, mask, tgt, tg, w_col=self.w_col))

    def run(self):
        while not self.stop:
            with self.lock:
                job = self.job
                self.job = None
            if job is None:
                time.sleep(0.02)
                continue
            kind, frame, R, t = job
            try:
                log(f"[worker] {kind} started")
                t_job = time.perf_counter()
                if kind == "find":
                    R, t, s = self._find(frame)
                    label = "FIND"
                else:
                    R, t, s = danny_fix(self.scene_find, self.scene, frame,
                                        self.K, R, t, self.W, self.H,
                                        max_evals=self.fix_evals,
                                        rounds=self.fix_rounds)
                    label = "FIX"
                log(f"[worker] {kind} solved in "
                    f"{time.perf_counter()-t_job:.1f}s, re-scoring")
                # Judge the answer against the CURRENT frame, not the one the
                # job started from -- FIND spends a long time on one frozen
                # frame and the camera has usually moved by the time it
                # replies. This used to happen on the main loop, which was
                # fine at 38 ms a render and freezes the video at 2.4 s, so
                # it belongs here.
                with self.lock:
                    newest = self.latest
                s_now = (self._score(newest, R, t)
                         if (R is not None and newest is not None) else s)
                with self.lock:
                    self.result = (R, t, s, label, s_now)
                log(f"[worker] {kind} done in "
                    f"{time.perf_counter()-t_job:.1f}s, score {s_now:+.4f}")
            except Exception:                   # keep the demo alive
                log(f"[worker] {kind} FAILED\n{traceback.format_exc()}")
            finally:
                with self.lock:
                    self.busy = False
                    self.progress = ""

    def prepare(self, cache="find_cache.npz", verbose=True):
        """
        Render the candidate viewpoints ONCE, up front.

        These renders depend only on the model and the viewpoint grid. They
        do not depend on the camera frame at all -- yet every FIND was
        re-rendering all 516 of them, which is why a search took 40-50 s and
        why demo9 spent four minutes restarting searches it could never
        finish. Nothing about the answer changes; the same 516 pictures are
        simply drawn once instead of once per attempt.

        What is cached is the finished comparison input: holes filled,
        sharpness matched, converted to the opponent channels and pre-blurred
        exactly as `photo_score` would blur it, so scoring a candidate is
        reduced to two correlations on a 160x91 image. A search becomes a
        fraction of a second, which removes the reason the camera had to be
        held still at all.
        """
        sc = self.find_scale
        self.Wf = max(64, int(self.W * sc))
        self.Hf = max(48, int(self.H * sc))
        self.Kf = np.asarray(self.K, float).copy()
        self.Kf[:2] *= sc
        tag = (f"{os.path.basename(self.scene_find.model)}_"
               f"{len(self.scene_find.means)}_{len(self.views)}_"
               f"{self.Wf}x{self.Hf}_{self.pitches}")
        if cache and os.path.exists(cache):
            try:
                d = np.load(cache, allow_pickle=False)
                if str(d["tag"]) == tag:
                    self.cache_r = d["r"].astype(np.float32)
                    self.cache_m = d["m"].astype(bool)
                    self.cache_ok = d["ok"].astype(bool)
                    if verbose:
                        print(f"[find] {int(self.cache_ok.sum())} cached "
                              f"viewpoints from {cache}")
                    return
            except Exception:
                pass
        R_ = np.zeros((len(self.views), self.Hf, self.Wf, 3), np.float32)
        M_ = np.zeros((len(self.views), self.Hf, self.Wf), bool)
        OK = np.zeros(len(self.views), bool)
        t0 = time.perf_counter()
        for i, (p, yaw, pit) in enumerate(self.views):
            R, t = pose_looking(p, self.scene_find.up, yaw, pit)
            im, mask, _z = self.scene_find.render(R, t, self.Kf,
                                                  self.Wf, self.Hf)
            if im is None or mask.mean() < 0.4:
                continue
            f = match_sharpness(fill_holes(im, mask))
            lum, c1, c2 = _opponent(f.astype(np.float32))
            r = np.stack([lum / 255.0, c1, c2], 2).astype(np.float32)
            R_[i] = cv2.GaussianBlur(r, (0, 0), 1.5)   # what photo_score does
            M_[i] = mask
            OK[i] = True
            if verbose and i % 50 == 0:
                print(f"[find] pre-rendering {i}/{len(self.views)}", end="\r")
        self.cache_r, self.cache_m, self.cache_ok = R_, M_, OK
        if verbose:
            print(f"[find] {int(OK.sum())} viewpoints rendered in "
                  f"{time.perf_counter()-t0:.0f}s          ")
        if cache:
            np.savez(cache, tag=tag, r=R_.astype(np.float16), m=M_, ok=OK)

    def _find(self, photo):
        """
        Score the query against every cached viewpoint. No rendering.

        Because this now takes well under a second, there is no longer any
        need to abandon a search when the camera moves, and no need to make
        anyone hold still for it.
        """
        tgt, tg = prepare_target(cv2.resize(photo, (self.Wf, self.Hf)),
                                 self.Wf, self.Hf)
        best = (-9.0, None)
        for i in range(len(self.views)):
            if not self.cache_ok[i]:
                continue
            s = float(photo_score(self.cache_r[i], self.cache_m[i], tgt, tg,
                                  blur=0.0, w_col=self.w_col))
            if s > best[0]:
                best = (s, i)
        if best[1] is None:
            return None, None, -9.0
        p, yaw, pit = self.views[best[1]]
        R, t = pose_looking(p, self.scene_find.up, yaw, pit)
        return R, t, best[0]


def _dump(folder, i, frame, scene, R, t, K, W, H, score, label):
    """
    Write a rejected attempt out so it can be examined offline.

    The recording is not usable for this: the pose panel is drawn onto the
    frame before it is written, so cropping the camera half back out of the
    video gives you an image with a large black rectangle over a quarter of
    it, which scores badly for reasons that have nothing to do with
    localisation. Ask me how I know.
    """
    from gaussian_locator import fill_holes, match_sharpness
    os.makedirs(folder, exist_ok=True)
    tag = f"{label}_{i:05d}_{score:+.3f}".replace("+", "p").replace("-", "m")
    cv2.imwrite(os.path.join(folder, tag + "_camera.png"), frame)
    im, mask, _z = scene.render(R, t, K, W, H)
    if im is not None:
        cv2.imwrite(os.path.join(folder, tag + "_render.png"),
                    match_sharpness(fill_holes(im, mask)))
    np.savez(os.path.join(folder, tag + "_pose.npz"), R=R, t=t, K=K,
             width=W, height=H, score=score)


def safe_record_path(path):
    """
    Force the recording to a container OpenCV can actually write.

    Four runs of this demo have been lost to a stray trailing digit --
    demo.mp44, demo.mp445, demo5.mp43, demo6.mp43. cv2.VideoWriter does not
    complain about an extension it cannot handle: it creates the file, opens
    nothing, silently discards every frame, and leaves a zero-byte result
    that is only noticed afterwards. demo6 was a complete run with no
    recording at all. So the extension is checked here rather than trusted.
    """
    import re
    root, ext = os.path.splitext(str(path))
    ok = {".mp4", ".avi", ".mkv", ".mov"}
    if ext.lower() in ok:
        return path
    # ".mp43" -> ".mp4", ".mp445" -> ".mp4"
    m = re.match(r"^(\.[a-zA-Z]+)\d+$", ext)
    fixed = root + (m.group(1) if m and m.group(1).lower() in ok else ".mp4")
    print(f"[demo] '{path}' is not a container OpenCV can write - "
          f"recording to '{fixed}' instead")
    return fixed


def anchor(scene, frame, K, R, t, W, H, n_peaks=250, renderer=None,
           wait=0.08):
    """
    3D for the camera's peaks, from the model's z-buffer at this pose.

    Rendered under try_lock: this runs on the main loop, and if the worker is
    mid-refinement it gives up rather than either waiting (which freezes the
    video) or drawing anyway (which is what crashed demo12 -- two threads
    inside the same BLAS call on the same array). The existing flow points
    stay valid for another frame, so skipping costs nothing.
    """
    col, mask, z = scene.render(R, t, K, W, H, renderer=renderer,
                                try_lock=True, wait=wait)
    if col is None:
        return None, None
    small = cv2.resize(frame, (W, H))
    uv, _f = image_peaks_sparse(small, n_peaks)
    if len(uv) < 12:
        return None, None
    p3, ok = lift_peaks(uv, z, mask, K, R, t)
    if ok.sum() < 12:
        return None, None
    return p3, uv[ok].astype(np.float32).reshape(-1, 1, 2)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="gs_Idan_room_4.ply")
    ap.add_argument("--map", default=DEFAULT_MAP)
    ap.add_argument("--from-map", action="store_true",
                    help="take the render intrinsics from the locator map "
                         "instead of from the camera calibration. Only "
                         "correct if the map was built for THIS model and "
                         "THIS lens")
    ap.add_argument("--calibration", default="camera_calibration.npz")
    ap.add_argument("--render-width", type=int, default=320)
    ap.add_argument("--camera", default="0")
    ap.add_argument("--room-width", type=float, default=2.927)
    ap.add_argument("--room-height", type=float, default=2.65)
    ap.add_argument("--voxel", type=float, default=0.0,
                    help="merge cell for the model used to REFINE and SCORE. "
                         "0 is the full 1.07M-Gaussian model. The old 0.04 "
                         "default silently threw away 91%% of it")
    ap.add_argument("--find-voxel", type=float, default=0.04,
                    help="merge cell for the cheap model used only to rank "
                         "candidate viewpoints during FIND")
    ap.add_argument("--renderer", choices=("sampled", "ewa"), default="ewa",
                    help="'ewa' is a correct rasteriser; 'sampled' is the old "
                         "nine-point approximation, ~10x faster but full of "
                         "holes and unusable above 640 px wide")
    ap.add_argument("--peaks", type=int, default=250)
    ap.add_argument("--min-track", type=int, default=20)
    ap.add_argument("--fix-every", type=float, default=4.0,
                    help="seconds between model corrections")
    ap.add_argument("--check-every", type=int, default=20,
                    help="frames between agreement checks on the tracked pose")
    ap.add_argument("--find-agreement", type=float, default=0.05,
                    help="gate for accepting a FIND. FIND is a STARTING "
                         "POINT, not an answer -- it picks the best of 516 "
                         "coarse viewpoints on a grid, so it is expected to "
                         "be tens of cm out and to score far below a refined "
                         "pose. Judging it by the strict gate is what made "
                         "demo7 run 158 s, complete two full sweeps, and "
                         "reject both. What it feeds is FIX, and FIX is "
                         "judged strictly.")
    ap.add_argument("--dump-failures", default=None,
                    help="directory to write every rejected FIND into: the "
                         "raw camera frame and the render at the pose it "
                         "chose. Without this the only record is the video, "
                         "which has the overlay burned in and is useless as "
                         "a query.")
    ap.add_argument("--drop-agreement", type=float, default=None,
                    help="agreement below which a held pose is abandoned. "
                         "Defaults to 60%% of --min-agreement: acquiring and "
                         "losing should not share one number, or the demo "
                         "oscillates on the boundary")
    ap.add_argument("--min-agreement", type=float, default=0.13,
                    help="below this the pose is not believed and the search "
                         "restarts. The pose lined up by hand scored +0.233; "
                         "a diverged track in an earlier run sat at -0.062 "
                         "and was displayed as if it were fine")
    ap.add_argument("--max-roll", type=float, default=35.0,
                    help="degrees; a hand-held camera does not roll further, "
                         "so more than this means the track is lost")
    ap.add_argument("--reseed-every", type=int, default=24)
    ap.add_argument("--find-scale", type=float, default=0.5,
                    help="resolution multiplier for the FIND sweep. Ranking "
                         "does not need full size and this is ~4x faster")
    ap.add_argument("--still-thresh", type=float, default=3.0,
                    help="mean frame-to-frame difference counted as still")
    ap.add_argument("--still-frames", type=int, default=0,
                    help="consecutive still frames before FIND starts. Now 0: "
                         "with the viewpoints pre-rendered a search takes "
                         "0.4 s instead of 40-50 s, so there is nothing to "
                         "hold still FOR")
    ap.add_argument("--motion-abort", type=float, default=7.0,
                    help="no longer used: a search is now short enough that "
                         "the camera cannot outrun it. Kept so old command "
                         "lines still parse")
    ap.add_argument("--anchor-renderer", choices=("sampled", "ewa"),
                    default="sampled",
                    help="renderer for the z-buffer that seeds optical flow. "
                         "'ewa' returns proper expected depth and is better, "
                         "but runs on the main loop -- raise --reseed-every "
                         "well above 24 if you turn it on")
    ap.add_argument("--yaws", type=int, default=12)
    ap.add_argument("--pitches", type=float, nargs="+",
                    default=[-15.0, -5.0, 5.0],
                    help="camera tilts to include in the search grid")
    ap.add_argument("--panel", type=int, default=620)
    ap.add_argument("--colour-weight", type=float, default=0.30,
                    help="how much of the photometric score is chroma. Drop "
                         "to about 0.10 if the room light differs in COLOUR "
                         "from the scan (a blue or orange lamp): the cast "
                         "shifts every surface, so chroma stops being "
                         "evidence and starts being noise")
    ap.add_argument("--record", default=None)
    ap.add_argument("--csv", default=None)
    ap.add_argument("--fix-evals", type=int, default=110,
                    help="renders the pattern search may spend per FIX")
    ap.add_argument("--fix-rounds", type=int, default=0,
                    help="PnP-by-flow rounds after the search. 0 by default: "
                         "measured, they score worse than the search alone "
                         "and the judge discards them anyway")
    ap.add_argument("--preload-matcher", type=int, default=0)
    ap.add_argument("--find-cache", default="find_cache.npz")
    ap.add_argument("--log", default="demo_debug.log",
                    help="line-flushed progress log, kept even if the "
                         "process is killed")
    a = ap.parse_args()
    if a.record:
        a.record = safe_record_path(a.record)
    global _LOG
    _LOG = open(a.log, "w", buffering=1)
    # dumps a Python traceback even on a segfault or an OS kill signal
    faulthandler.enable(file=_LOG, all_threads=True)
    log(f"[demo] logging to {a.log}")

    scene = Scene(a.model, a.room_width, a.room_height, a.voxel, verbose=True,
                  renderer=a.renderer)
    scene_find = (scene if a.find_voxel == a.voxel else
                  Scene(a.model, a.room_width, a.room_height, a.find_voxel,
                        verbose=False, renderer="sampled"))
    print(f"[demo] refine/score on {len(scene.means):,} gaussians "
          f"({a.renderer}); find on {len(scene_find.means):,} (sampled)")
    # Intrinsics: from YOUR calibration by default, not from the locator map.
    #
    # The live loop only ever used the map for K, width and height -- none of
    # its points or descriptors. But locator_map.npz was built against the old
    # scan at an assumed field of view of 0.739, while this camera calibrates
    # to 0.753. build_map's own comment records what that costs: "fov 0.75
    # against a map built at 0.739 cost 4 cm of accuracy". Reading the lens
    # from the calibration removes both the stale-artifact risk and the 1.8%
    # field-of-view error, and makes the demo work on a model that has no map.
    if a.from_map and os.path.exists(a.map):
        loc = Locator(a.map, scene)
        K, W, H = loc.K, loc.width, loc.height
        print(f"[demo] intrinsics from {os.path.basename(a.map)} "
              f"(render {W}x{H}, fov {K[0,0]/W:.4f})")
    else:
        K, W, H = camera_K(a.calibration, width=a.render_width,
                           verbose=False)
        print(f"[demo] intrinsics from {os.path.basename(a.calibration)} "
              f"(render {W}x{H}, fov {K[0,0]/W:.4f})")
    floor0 = float(np.min(scene.means @ scene.up))

    src = int(a.camera) if str(a.camera).isdigit() else a.camera
    cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        print(f"[ERROR] could not open camera {a.camera}")
        return 1

    worker = Worker(scene, K, W, H, np.asarray(scene.spots, float),
                    a.yaws, a.pitches, w_col=a.colour_weight,
                    scene_find=scene_find,
                    find_scale=a.find_scale, motion_abort=a.motion_abort)
    print(f"[demo] {len(worker.views)} viewpoints to search")
    worker.prepare()
    worker.fix_evals, worker.fix_rounds = a.fix_evals, a.fix_rounds
    drop_at = (a.drop_agreement if a.drop_agreement is not None
               else 0.6 * a.min_agreement)
    print(f"[demo] acquire at {a.min_agreement:+.2f}, "
          f"hold down to {drop_at:+.2f}")
    if False:                       # torch is no longer on the demo's path
        # Torch gets its own PROCESS. Running it on the worker thread killed
        # demo8, demo9 and demo10 outright -- access violation, no traceback,
        # always on the first FIX. Warming it up on the main thread (demo10)
        # did not help: it is the call that crashes, not the construction.
        try:
            import loftr_locator as LOFTR
            LOFTR.STAGE = lambda m: log(f"[worker]   {m}")
            LOFTR.get_remote()
            log("[demo] matcher running in a separate process")
        except Exception as exc:
            log(f"[demo] could not start the matcher process: {exc}")
    worker.start()

    PW = a.panel
    WIN = "Gaussian Splatting 6-DoF"
    cv2.namedWindow(WIN, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WIN, 2 * PW, int(PW * H / W) + 44)

    R_cur = t_cur = xyz = uvp = prev_gray = None
    prev_tiny = None
    motion = 999.0
    still_n = 0
    score = None
    pose_src = "-"
    writer, rows, i = None, [], -1
    n_written = 0
    last_fix = 0.0
    asked_find = False
    model_img = None
    print("\n  F re-find from scratch   R re-anchor   Q quit\n")
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            i += 1
            worker.offer(frame)
            small = cv2.resize(frame, (W, H))
            gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
            tiny = cv2.resize(gray, (96, 54)).astype(np.float32)
            motion = (999.0 if prev_tiny is None
                      else float(np.abs(tiny - prev_tiny).mean()))
            prev_tiny = tiny
            t0 = time.perf_counter()

            res = worker.take()
            if res is not None:
                R2, t2, s2, label, s_now = res
                # Believe a correction only if it actually agrees with the
                # photograph. Accepting anything above -0.5 meant a pose
                # scoring -0.062 -- worse than nothing -- was taken and then
                # tracked onwards, which is how the last run ended up
                # reporting 50 degrees of pitch while looking at a window.
                # Re-score against the CURRENT frame, not the one the job
                # started from. FIND spends over a minute on a single frozen
                # frame, so by the time it answers the camera has usually
                # moved and its own score describes a moment that has passed.
                # Judging it on the old frame is how a stale pose gets
                # accepted and tracked onwards.
                # A FIX corrects a pose we already hold, so it is enough that
                # it be BETTER than what it replaces -- it does not have to
                # clear the acquisition bar on its own.
                #
                # The bar itself was wrong. 0.22 came from gt_capture.npz, a
                # frame lined up by hand, held still, well exposed. Live
                # handheld frames do not reach it even when the pose is
                # right: demo13 dumped a FIX at +0.164 whose render matches
                # the camera wall for wall -- same poster, same frame, same
                # bed -- and threw it away, while the genuinely wrong poses in
                # the same run sat at +0.065 to +0.112. The score ranks
                # correctly; only the threshold was set from the wrong frame.
                gate = a.find_agreement if label == "FIND" else a.min_agreement
                better = (label == "FIX" and score is not None
                          and s_now > score)
                if R2 is not None and (s_now >= gate or better):
                    R_cur, t_cur, score = R2, t2, s_now
                    pose_src = label
                    xyz = None                    # force a fresh anchor
                    print(f"[{label}] accepted, agreement {s_now:+.4f} "
                          f"(gate {gate:+.2f}; was {s2:+.4f} on the frame it "
                          f"searched)"
                          + ("  -> handing to FIX" if label == "FIND" else ""))
                    if label == "FIND":
                        # Snap to where the camera is NOW. Any movement during
                        # the search is within LoFTR's correction range, which
                        # measured usable out to about 40 cm.
                        worker.submit("fix", frame, R2, t2)
                        last_fix = time.time()
                        continue
                elif R2 is None and label == "FIND":
                    print("[FIND] abandoned - the camera moved. Hold still "
                          "and it will restart automatically.")
                    asked_find = False
                else:
                    if a.dump_failures and R2 is not None:
                        _dump(a.dump_failures, i, frame, scene, R2, t2,
                              K, W, H, s_now, label)
                    print(f"[{label}] REJECTED, agreement {s_now:+.4f} "
                          f"< {gate:+.2f}"
                          f"{'  (did the camera move during the search?)' if label == 'FIND' else ''}")
                    if label == "FIND":
                        asked_find = False        # try again from a new frame
                last_fix = time.time()

            if R_cur is None:
                # Only start a search from a frame the camera is actually
                # sitting on. FIND takes tens of seconds on one frozen frame,
                # and starting it mid-pan guarantees a wasted search: demo5
                # spent its whole run this way, restarting against a room that
                # kept changing. Waiting for stillness first costs a second
                # and saves the entire search.
                still_n = still_n + 1 if motion < a.still_thresh else 0
                ready = still_n >= a.still_frames
                state = "FINDING" if ready else "HOLD STILL"
                if not asked_find and ready and worker.submit("find", frame):
                    asked_find = True
            else:
                state = "TRACKING"
                if xyz is None or len(xyz) < a.min_track or \
                        i % a.reseed_every == 0:
                    # Anchoring runs on the main loop every `reseed_every`
                    # frames, so it has to be the fast renderer or the video
                    # stops: EWA is 2.4 s a frame against 0.24 s. The pose
                    # itself is not decided here -- FIX decides it, on the
                    # worker, with the accurate model -- this only supplies
                    # 3D for the points optical flow will carry between
                    # corrections.
                    # With no points at all there is nothing to track, so it
                    # is worth waiting for the lock. demo14 accepted a pose,
                    # immediately fired a FIX that held the renderer for 20 s,
                    # and every anchor attempt in that window gave up after
                    # 80 ms -- so the pose sat frozen, moving 0.0 mm a frame,
                    # for the whole segment. Once points exist, a stale set is
                    # fine for a frame and the short wait is right.
                    p3, uv2 = anchor(scene, frame, K, R_cur, t_cur, W, H,
                                     a.peaks, renderer=a.anchor_renderer,
                                     wait=(2.0 if xyz is None else 0.08))
                    if p3 is not None:
                        xyz, uvp, prev_gray = p3, uv2, gray
                if xyz is not None and prev_gray is not None:
                    nxt, st, _e = cv2.calcOpticalFlowPyrLK(prev_gray, gray,
                                                           uvp, None, **LK)
                    bk, st2, _e2 = cv2.calcOpticalFlowPyrLK(gray, prev_gray,
                                                            nxt, None, **LK)
                    good = (st.ravel() == 1) & (st2.ravel() == 1) & \
                           (np.linalg.norm(bk - uvp, axis=2).ravel() < 1.5)
                    if good.sum() >= 8:
                        u2 = nxt[good].reshape(-1, 2)
                        p3 = xyz[good.ravel()]
                        okp, R, t, inl = solve_pnp_ransac(
                            p3, bearings_from_pixels(u2, K), iters=300,
                            thresh_deg=2.5, min_inliers=8, seed=0)
                        if okp:
                            R_cur, t_cur = R, t
                            xyz = p3[inl]
                            uvp = u2[inl].reshape(-1, 1, 2).astype(np.float32)
                            prev_gray = gray
                # Is the pose still describing the room? Flow plus PnP will
                # happily drift into nonsense, and the only thing that
                # notices is a fresh comparison against the model.
                if i % a.check_every == 0 and R_cur is not None:
                    sc = worker._score(frame, R_cur, t_cur)
                    score = sc
                    roll = abs(room_frame(R_cur, scene.up)[0])
                    if sc < drop_at or roll > a.max_roll:
                        print(f"[lost] agreement {sc:+.4f} < {drop_at:+.2f}, "
                              f"roll {roll:.0f} deg — searching again")
                        R_cur = t_cur = xyz = None
                        asked_find = False
                        state = "FINDING"
                # periodic model correction, on the worker
                if R_cur is not None and (time.time() - last_fix) > a.fix_every:
                    if worker.submit("fix", frame, R_cur, t_cur):
                        last_fix = time.time()

            ms = (time.perf_counter() - t0) * 1000
            C = rpy = None
            hgt = 0.0
            if R_cur is not None:
                C = -R_cur.T @ t_cur
                rpy = room_frame(R_cur, scene.up)
                hgt = float(C @ scene.up) - floor0
                rows.append([i, C[0], C[1], C[2], rpy[0], rpy[1], rpy[2]])
                if i % 5 == 0 or model_img is None:
                    # preview panel only -- never used for any decision
                    im2, mk2, _z2 = scene_find.render(R_cur, t_cur, K, W, H,
                                                      try_lock=True)
                    if im2 is not None:
                        model_img = match_sharpness(fill_holes(im2, mk2))

            ph = int(round(PW * H / float(W)))
            live = cv2.resize(frame, (PW, ph))
            if model_img is None:
                side = np.zeros((ph, PW, 3), np.uint8)
                cv2.putText(side, "searching - hold still", (14, ph // 2),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (90, 90, 90), 1,
                            cv2.LINE_AA)
            else:
                side = cv2.resize(model_img, (PW, ph),
                                  interpolation=cv2.INTER_CUBIC)
                lab = cv2.cvtColor(side, cv2.COLOR_BGR2LAB)
                lab[:, :, 0] = cv2.createCLAHE(3.0, (8, 8)).apply(lab[:, :, 0])
                side = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
                cv2.putText(side, "MODEL FROM THIS POSE", (12, 28),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 220, 255), 2,
                            cv2.LINE_AA)
            if i % 100 == 0:
                log(f"[demo] frame {i}  state {state}  "
                    f"{'no pose' if R_cur is None else 'tracking'}  "
                    f"{worker.progress or '-'}")
            if state == "HOLD STILL":
                note = f"hold still  {still_n}/{a.still_frames}"
            else:
                note = worker.progress or (
                f"{pose_src}  agreement {score:+.3f}"
                f"{'  LOW' if score is not None and score < a.min_agreement else ''}"
                if score is not None else "")
            draw_panel(live, C, rpy if rpy else (0, 0, 0), state,
                       0 if xyz is None else len(xyz), ms, hgt, note)
            view = np.hstack([live, side])
            bar = np.zeros((44, view.shape[1], 3), np.uint8)
            cv2.putText(bar, "accuracy about 8 cm on this scan   |   "
                             "F re-find   R re-anchor   Q quit",
                        (12, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.62,
                        (255, 255, 255), 1, cv2.LINE_AA)
            view = np.vstack([view, bar])
            cv2.imshow(WIN, view)
            if a.record:
                if writer is None:
                    size = (view.shape[1], view.shape[0])
                    writer = cv2.VideoWriter(
                        a.record, cv2.VideoWriter_fourcc(*"mp4v"), 20.0, size)
                    if not writer.isOpened():
                        alt = os.path.splitext(a.record)[0] + ".avi"
                        print(f"[demo] mp4v encoder unavailable - "
                              f"recording to {alt}")
                        a.record = alt
                        writer = cv2.VideoWriter(
                            alt, cv2.VideoWriter_fourcc(*"MJPG"), 20.0, size)
                    if not writer.isOpened():
                        print("[demo] WARNING: cannot record; "
                              "the pose log will still be written")
                        a.record = None
                        writer = None
                if writer is not None:
                    writer.write(view)
                    n_written += 1

            k = cv2.waitKey(1) & 0xFF
            if k == ord("q"):
                break
            if k == ord("f"):
                R_cur = t_cur = xyz = None
                asked_find = False
            if k == ord("r"):
                xyz = None
    except KeyboardInterrupt:
        log("[demo] interrupted by Ctrl-C")
    except Exception:
        log(f"[demo] CRASHED in the main loop\n{traceback.format_exc()}")
    finally:
        worker.stop = True
        cap.release()
        if writer is not None:
            writer.release()
        cv2.destroyAllWindows()
    csv_path = a.csv
    if csv_path is None and a.record:
        csv_path = os.path.splitext(a.record)[0] + ".csv"
    if csv_path and rows:
        np.savetxt(csv_path, np.array(rows), delimiter=",",
                   header="frame,x,y,z,roll,pitch,yaw", comments="")
        print(f"[demo] {len(rows)} poses -> {csv_path}")
    if a.record:
        sz = os.path.getsize(a.record) if os.path.exists(a.record) else 0
        print(f"[demo] {n_written} frames -> {a.record} "
              f"({sz/1e6:.1f} MB)"
              f"{'   <-- EMPTY, nothing was recorded' if sz < 1000 else ''}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
