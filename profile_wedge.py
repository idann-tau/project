#!/usr/bin/env python3
"""
profile_wedge.py — Where does the time actually go in the Wedge PnP solver?

Answers three questions, in order of importance:

  Q1. What fraction of wall-clock is sympy (building the equations) vs
      msolve (solving them) vs process/IO overhead?
      -> Decides whether trace-reuse inside msolve is even worth pursuing.

  Q2. How much of the "msolve" time is fixed subprocess-spawn cost rather
      than actual algebra?
      -> Decides whether a persistent process would help.

  Q3. Is the monomial support of the wedge equations IDENTICAL across
      different A, B, C?
      -> This is the load-bearing assumption behind the elimination-template
         ("learn once, apply per frame") plan. If it fails, that plan dies
         here and we save weeks.

Run from the project folder:

    python profile_wedge.py

Requires: msolve on PATH (or set MSOLVE_BIN env var / --msolve flag).
Nothing here modifies wedge_pnp_solver.py.
"""

import argparse
import os
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from collections import OrderedDict

import numpy as np
import sympy as sp
from sympy import Poly

# ----------------------------------------------------------------------
# Import the existing solver. We only READ from it.
# ----------------------------------------------------------------------
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

try:
    import wedge_pnp_solver as W
except Exception as exc:  # pragma: no cover
    print(f"[FATAL] Could not import wedge_pnp_solver.py: {exc}")
    sys.exit(1)

Q_VARS = W.Q_VARS
FREE_VARS = W.FREE_VARS  # [q2, q3, q4]
TARGET_FRAME_MS = 1000.0 / 30.0  # 33.3 ms = one frame at 30fps


# ══════════════════════════════════════════════════════════════════════
# Helpers
# ══════════════════════════════════════════════════════════════════════

try:
    from sympy.core.cache import clear_cache as _sympy_clear_cache
except Exception:  # pragma: no cover
    _sympy_clear_cache = None


def _clear_sympy_cache():
    """Drop sympy's memoisation so a 'cold' measurement is really cold."""
    if _sympy_clear_cache is not None:
        try:
            _sympy_clear_cache()
        except Exception:
            pass


class Stage:
    """Accumulates timings for one named stage across repetitions."""

    def __init__(self, name):
        self.name = name
        self.samples = []

    def add(self, seconds):
        self.samples.append(seconds * 1000.0)  # store as ms

    @property
    def median(self):
        return statistics.median(self.samples) if self.samples else float("nan")

    @property
    def total(self):
        return sum(self.samples)


def _fmt_ms(x):
    if x != x:  # NaN
        return "     n/a"
    return f"{x:8.2f}"


def _bar(fraction, width=28):
    filled = int(round(fraction * width))
    return "#" * filled + "." * (width - filled)


# ══════════════════════════════════════════════════════════════════════
# Q2: fixed subprocess-spawn overhead
# ══════════════════════════════════════════════════════════════════════

def measure_spawn_overhead(msolve_bin, reps=7):
    """
    Time msolve on a trivial system (x^2-1). Whatever this costs is pure
    fixed overhead: process creation, dynamic linking, file IO, teardown.
    Any real solve pays this on top of its actual algebra.
    """
    times = []
    for _ in range(reps):
        with tempfile.NamedTemporaryFile(mode="w", suffix=".ms", delete=False) as f:
            f.write("x\n0\nx^2-1\n")
            tmp = f.name
        t0 = time.perf_counter()
        try:
            subprocess.run([msolve_bin, "-f", tmp, "-p", "53"],
                           capture_output=True, text=True, timeout=60)
        finally:
            if os.path.exists(tmp):
                os.unlink(tmp)
        times.append((time.perf_counter() - t0) * 1000.0)
    # Discard the first run (cold binary load) if we have enough samples.
    useful = times[1:] if len(times) > 2 else times
    return statistics.median(useful), times[0]


# ══════════════════════════════════════════════════════════════════════
# Q1: per-stage breakdown of one full solve
# ══════════════════════════════════════════════════════════════════════

def profile_one_solve(A, B, C, msolve_bin, stages, use_6eq=True,
                      m_digits=53, cold=True, run_msolve=True):
    """
    Run one complete solve, timing each stage separately.

    Mirrors what solve_wedge_pnp() does internally, but instrumented.
    Returns dict with the raw msolve stdout and the number of solutions,
    so we can sanity-check that we actually solved the thing.
    """
    if cold:
        _clear_sympy_cache()

    # ---- Stage 1: build P_obj (symbolic, degree 4 in q) ----------------
    t0 = time.perf_counter()
    P_obj = W.build_P_obj(A, B, C)
    stages["1. sympy: build P_obj"].add(time.perf_counter() - t0)

    # ---- Stage 2: 6 wedge equations (4 gradients + 6 expands) ---------
    t0 = time.perf_counter()
    eqs_homog, pairs = W.build_wedge_equations_homogeneous(P_obj)
    stages["2. sympy: wedge equations"].add(time.perf_counter() - t0)

    # ---- Stage 3: dehomogenize (q1 = 1) -------------------------------
    t0 = time.perf_counter()
    eqs_dehom = [sp.expand(eq.subs(W.q1, 1)) for eq in eqs_homog]
    stages["3. sympy: dehomogenize"].add(time.perf_counter() - t0)

    eqs_to_solve = eqs_dehom if use_6eq else eqs_dehom[:3]

    # ---- Stage 4: sympy -> msolve text (Poly + clear_denoms + str) ----
    t0 = time.perf_counter()
    poly_strs = [W._sympy_poly_to_msolve(eq) for eq in eqs_to_solve]
    stages["4. sympy: poly -> text"].add(time.perf_counter() - t0)

    input_text = "q2,q3,q4\n0\n" + ",\n".join(poly_strs) + "\n"

    if not run_msolve:
        # sympy-only profile: stages 1-4 are all we can measure.
        return {"ok": True, "n_sols": 0, "P_obj": None, "sympy_only": True}

    # ---- Stage 5: write tempfile --------------------------------------
    t0 = time.perf_counter()
    with tempfile.NamedTemporaryFile(mode="w", suffix=".ms", delete=False) as f:
        f.write(input_text)
        tmp_path = f.name
    stages["5. io: write tempfile"].add(time.perf_counter() - t0)

    # ---- Stage 6: msolve subprocess (spawn + algebra) -----------------
    t0 = time.perf_counter()
    try:
        result = subprocess.run(
            [msolve_bin, "-f", tmp_path, "-p", str(m_digits)],
            capture_output=True, text=True, timeout=300,
        )
    except FileNotFoundError:
        return {"ok": False, "error": f"msolve binary not found: {msolve_bin}",
                "n_sols": 0}
    except subprocess.TimeoutExpired:
        return {"ok": False, "error": "msolve timed out (300s)", "n_sols": 0}
    finally:
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)
    stages["6. msolve: subprocess"].add(time.perf_counter() - t0)

    if result.returncode != 0:
        return {"ok": False, "error": result.stderr.strip()[:400], "n_sols": 0}

    # ---- Stage 7: parse msolve output ---------------------------------
    t0 = time.perf_counter()
    try:
        solutions = W._parse_msolve_output(result.stdout, 3)
    except Exception as exc:
        return {"ok": False, "error": f"parse failed: {exc}", "n_sols": 0}
    stages["7. parse output"].add(time.perf_counter() - t0)

    # ---- Stage 8: post-process (filter parasitics, pick best) ---------
    t0 = time.perf_counter()
    A_f = np.array(A, dtype=float)
    B_f = np.array(B, dtype=float)
    C_f = np.array(C, dtype=float)
    best = None
    for sol in solutions:
        q_raw = np.array([1.0, sol[0], sol[1], sol[2]])
        n2 = float(q_raw @ q_raw)
        if n2 < 1e-6:
            continue
        q = q_raw / np.sqrt(n2)
        R = W.quaternion_to_rotation_numeric(q)
        v = A_f @ R[:, 0] + B_f @ R[:, 1] + C_f @ R[:, 2]
        p = float(v @ v)
        if best is None or p < best[0]:
            best = (p, q)
    stages["8. post-process"].add(time.perf_counter() - t0)

    return {"ok": True, "n_sols": len(solutions),
            "P_obj": None if best is None else best[0]}


# ══════════════════════════════════════════════════════════════════════
# Q3: is the monomial support invariant across different A, B, C?
# ══════════════════════════════════════════════════════════════════════

def check_structural_invariance(n_instances=6, seed=1234):
    """
    THE decisive question for the elimination-template plan.

    Build the dehomogenized wedge system for several DIFFERENT random
    A, B, C and compare, equation by equation, the SET OF MONOMIALS that
    appear with a nonzero coefficient.

    If that set is identical every time, then the only thing changing
    frame to frame is a vector of numeric coefficients dropped into a
    fixed skeleton -- which is exactly what makes a precomputed
    elimination template (learn once, apply per frame) possible.

    If it varies, the template would have to be rebuilt per frame and the
    whole approach collapses.
    """
    rng = np.random.default_rng(seed)
    supports = []   # supports[k][i] = frozenset of monomials of eq i, instance k
    counts = []

    for _ in range(n_instances):
        A = rng.integers(-9, 10, (3, 3)).astype(object)
        B = rng.integers(-9, 10, (3, 3)).astype(object)
        C = rng.integers(-9, 10, (3, 3)).astype(object)

        P_obj = W.build_P_obj(A, B, C)
        eqs_homog, _pairs = W.build_wedge_equations_homogeneous(P_obj)
        eqs_dehom = [sp.expand(eq.subs(W.q1, 1)) for eq in eqs_homog]

        per_eq = []
        per_eq_counts = []
        for eq in eqs_dehom:
            if eq == 0:
                per_eq.append(frozenset())
                per_eq_counts.append(0)
                continue
            p = Poly(eq, *FREE_VARS)
            per_eq.append(frozenset(p.monoms()))
            per_eq_counts.append(len(p.monoms()))
        supports.append(per_eq)
        counts.append(per_eq_counts)

    ref = supports[0]
    identical = all(s == ref for s in supports[1:])

    # Also compute the union, which is what a template would have to allocate.
    union = [frozenset().union(*(s[i] for s in supports)) for i in range(len(ref))]

    return {
        "identical": identical,
        "ref_counts": counts[0],
        "all_counts": counts,
        "union_counts": [len(u) for u in union],
        "n_instances": n_instances,
    }


# ══════════════════════════════════════════════════════════════════════
# Reporting
# ══════════════════════════════════════════════════════════════════════

def print_breakdown(stages, label):
    print()
    print("=" * 72)
    print(f"  PER-STAGE BREAKDOWN — {label}")
    print("=" * 72)

    rows = [(name, st.median) for name, st in stages.items() if st.samples]
    total = sum(m for _, m in rows)
    if total <= 0:
        print("  (no samples)")
        return 0.0

    print(f"  {'stage':<28} {'median ms':>10}  {'share':>7}")
    print("  " + "-" * 68)
    for name, med in rows:
        frac = med / total
        print(f"  {name:<28} {_fmt_ms(med)}  {frac*100:6.1f}%  {_bar(frac)}")
    print("  " + "-" * 68)
    print(f"  {'TOTAL':<28} {_fmt_ms(total)}  {'100.0%':>7}")

    sympy_ms = sum(m for n, m in rows if n.startswith(("1.", "2.", "3.", "4.")))
    msolve_ms = sum(m for n, m in rows if n.startswith("6."))
    print()
    print(f"  sympy (stages 1-4):  {_fmt_ms(sympy_ms)} ms   ({sympy_ms/total*100:5.1f}%)")
    print(f"  msolve (stage 6):    {_fmt_ms(msolve_ms)} ms   ({msolve_ms/total*100:5.1f}%)")
    print(f"  frame budget @30fps: {TARGET_FRAME_MS:8.2f} ms")
    print(f"  over budget by:      {total/TARGET_FRAME_MS:8.1f}x")
    return total


def print_verdict(total_ms, sympy_ms, msolve_ms, spawn_ms, struct):
    print()
    print("=" * 72)
    print("  VERDICT")
    print("=" * 72)

    if total_ms <= 0:
        print("  No timing data collected.")
        return

    sympy_share = sympy_ms / total_ms
    msolve_share = msolve_ms / total_ms
    spawn_share = (spawn_ms / total_ms) if total_ms else 0.0

    print()
    print(f"  Current cost per solve : {total_ms:.1f} ms "
          f"({total_ms/TARGET_FRAME_MS:.0f}x the 33ms frame budget)")
    print()

    # --- Where the time is -------------------------------------------
    if sympy_share > 0.5:
        print("  * sympy DOMINATES ({:.0f}% of wall clock).".format(sympy_share * 100))
        print("    Speeding up msolve cannot help much: even an INSTANT solver")
        print("    would only get you to {:.1f} ms.".format(total_ms - msolve_ms))
        print("    -> Caching the symbolic build is the first move, and it is a")
        print("       prerequisite for the elimination-template plan anyway.")
    elif msolve_share > 0.5:
        print("  * msolve DOMINATES ({:.0f}% of wall clock).".format(msolve_share * 100))
        if spawn_share > 0.25:
            print("    But {:.0f}% of total is just PROCESS SPAWN overhead ({:.1f} ms),".format(
                spawn_share * 100, spawn_ms))
            print("    not algebra. A persistent process would reclaim most of that.")
        else:
            print("    Spawn overhead is only {:.1f} ms, so this is real algebra.".format(spawn_ms))
            print("    -> Only a structurally different method will help.")
    else:
        print("  * Cost is SPLIT between sympy ({:.0f}%) and msolve ({:.0f}%).".format(
            sympy_share * 100, msolve_share * 100))
        print("    Both must be addressed; fixing either alone caps out at ~2x.")

    # --- Is the template plan alive? ---------------------------------
    print()
    if struct["identical"]:
        print("  * STRUCTURAL INVARIANCE: CONFIRMED.")
        print("    Across {} different random (A,B,C), every wedge equation had".format(
            struct["n_instances"]))
        print("    an IDENTICAL monomial support: {} monomials per equation.".format(
            struct["ref_counts"]))
        print("    Only the numeric coefficients change frame to frame.")
        print("    -> The elimination-template plan is viable. A fixed matrix")
        print("       skeleton can be built once offline and filled with floats")
        print("       every frame.")
    else:
        print("  * STRUCTURAL INVARIANCE: FAILED.")
        print("    Monomial support VARIES across instances:")
        for k, c in enumerate(struct["all_counts"]):
            print(f"      instance {k}: {c}")
        print("    Union support would be: {}".format(struct["union_counts"]))
        print("    -> Before abandoning the template plan, check whether the")
        print("       variation is only incidental zero coefficients from the")
        print("       small integer test matrices. Allocating the UNION support")
        print("       and letting some coefficients be zero usually rescues this.")

    print()
    print("=" * 72)


# ══════════════════════════════════════════════════════════════════════
# Main
# ══════════════════════════════════════════════════════════════════════

def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--msolve", default=os.environ.get("MSOLVE_BIN", W.MSOLVE_BIN),
                    help="path to the msolve binary (default: %(default)s)")
    ap.add_argument("--reps", type=int, default=3,
                    help="repetitions per configuration (default: 3)")
    ap.add_argument("--digits", type=int, default=2,
                    help="digits per matrix entry for the test instance (default: 2)")
    ap.add_argument("--eqs", type=int, choices=(3, 6), default=6,
                    help="how many wedge equations to send to msolve (default: 6)")
    ap.add_argument("--skip-msolve", action="store_true",
                    help="profile only the sympy side (no msolve needed)")
    args = ap.parse_args()

    print("=" * 72)
    print("  WEDGE PnP SOLVER — TIME BREAKDOWN")
    print("=" * 72)
    print(f"  python        : {sys.version.split()[0]}")
    print(f"  sympy         : {sp.__version__}")
    print(f"  numpy         : {np.__version__}")
    print(f"  equations sent: {args.eqs}")
    print(f"  reps          : {args.reps}")

    # ---- locate msolve ------------------------------------------------
    msolve_bin = args.msolve
    have_msolve = False
    if not args.skip_msolve:
        resolved = shutil.which(msolve_bin)
        if resolved is None:
            print(f"  msolve        : NOT FOUND ('{msolve_bin}' is not on PATH)")
            print()
            print("  Continuing with the sympy-only profile. Re-run with")
            print("  --msolve <path> to include the solver stages.")
        else:
            print(f"  msolve        : {resolved}")
            have_msolve = True
    else:
        print("  msolve        : skipped (--skip-msolve)")

    # ---- Q2: spawn overhead ------------------------------------------
    spawn_ms = 0.0
    if have_msolve:
        print()
        print("-" * 72)
        print("  Measuring fixed subprocess overhead (trivial system x^2-1)...")
        spawn_ms, first_ms = measure_spawn_overhead(msolve_bin)
        print(f"    first (cold) call : {first_ms:8.2f} ms")
        print(f"    median (warm)     : {spawn_ms:8.2f} ms  <- paid by EVERY solve")

    # ---- Q1: per-stage breakdown -------------------------------------
    A, B, C = W.generate_k_digit_matrices(args.digits, seed=42)
    print()
    print("-" * 72)
    print(f"  Test instance: {args.digits}-digit integer matrices (seed 42)")

    use_6eq = (args.eqs == 6)

    # Cold = sympy cache cleared before each rep (worst case, and what you
    # get on the first frame). Warm = cache retained (best case, and what
    # you would get on frame 2+ IF the inputs repeated -- they do not, but
    # this bounds how much sympy's own caching can possibly save you).
    cold_stages = OrderedDict((n, Stage(n)) for n in [
        "1. sympy: build P_obj", "2. sympy: wedge equations",
        "3. sympy: dehomogenize", "4. sympy: poly -> text",
        "5. io: write tempfile", "6. msolve: subprocess",
        "7. parse output", "8. post-process",
    ])
    warm_stages = OrderedDict((n, Stage(n)) for n in cold_stages)

    last = None
    print(f"  Running {args.reps} COLD reps (sympy cache cleared each time)...")
    for i in range(args.reps):
        last = profile_one_solve(A, B, C, msolve_bin, cold_stages,
                                 use_6eq=use_6eq, cold=True,
                                 run_msolve=have_msolve)
        if not last["ok"]:
            print(f"    [rep {i}] FAILED: {last['error']}")
            break
        print(f"    [rep {i}] ok"
              + (f" — {last['n_sols']} raw solutions" if have_msolve else " (sympy only)"))

    print(f"  Running {args.reps} WARM reps (sympy cache retained)...")
    for i in range(args.reps):
        r = profile_one_solve(A, B, C, msolve_bin, warm_stages,
                              use_6eq=use_6eq, cold=False,
                              run_msolve=have_msolve)
        if not r["ok"]:
            print(f"    [rep {i}] FAILED: {r['error']}")
            break

    if last and last.get("ok") and last.get("P_obj") is not None:
        print(f"  Sanity check: best P_obj = {last['P_obj']:.6e}")

    total_cold = print_breakdown(cold_stages, "COLD (sympy cache cleared)")
    total_warm = print_breakdown(warm_stages, "WARM (sympy cache retained)")

    if total_cold > 0 and total_warm > 0:
        print()
        print(f"  sympy's own caching buys: {total_cold - total_warm:.1f} ms "
              f"({(1 - total_warm/total_cold)*100:.0f}%) — and ONLY when the same")
        print("  matrices repeat, which never happens across real video frames.")

    # ---- Q3: structural invariance ------------------------------------
    print()
    print("-" * 72)
    print("  Checking monomial-support invariance across different (A,B,C)...")
    struct = check_structural_invariance()
    print(f"    instances tested : {struct['n_instances']}")
    print(f"    support per eq   : {struct['ref_counts']}")
    print(f"    identical        : {struct['identical']}")

    # ---- Verdict -------------------------------------------------------
    stages_for_verdict = cold_stages
    total = sum(st.median for st in stages_for_verdict.values() if st.samples)
    sympy_ms = sum(st.median for n, st in stages_for_verdict.items()
                   if st.samples and n.startswith(("1.", "2.", "3.", "4.")))
    msolve_ms = sum(st.median for n, st in stages_for_verdict.items()
                    if st.samples and n.startswith("6."))
    print_verdict(total, sympy_ms, msolve_ms, spawn_ms, struct)


if __name__ == "__main__":
    main()
