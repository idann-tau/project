#!/usr/bin/env python3
"""
check_solution_count.py — the gate that decides whether Stage 2 is buildable.

THE QUESTION
------------
The elimination-template ("learn once, apply per frame") plan needs the
QUOTIENT RING DIMENSION to be constant across inputs.

That number -- the count of COMPLEX solutions, with multiplicity -- fixes
the size of the action matrix and the monomial basis you eliminate against.
If it is the same for every A, B, C, the template has a fixed shape and can
be precomputed once.  If it drifts, the basis would have to be recomputed
per frame and Stage 2 collapses back into doing Groebner work every frame.

Note this is NOT the count of REAL solutions.  profile_wedge.py reported
18 real roots, but real roots appear and disappear as coefficients move --
that number is expected to vary and says nothing about feasibility.

METHOD
------
Solve over a large prime field F_p with msolve's -P 2 (rational
parametrization).  msolve reports the degree of the ideal directly.
Working mod p is fast and, for a random large p, agrees with the
characteristic-0 dimension on all but a measure-zero set of inputs.

We sample many random (A, B, C) drawn from several different distributions,
because a degeneracy that only shows up for, say, near-singular matrices is
exactly the kind of thing that would sink the plan in production.

Run:
    python check_solution_count.py                 # 20 instances, 3 equations
    python check_solution_count.py --eqs 6         # overdetermined system
    python check_solution_count.py -n 50           # more samples
"""

from __future__ import annotations

import argparse
import ast
import os
import shutil
import subprocess
import sys
import tempfile
import time
from collections import Counter

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import wedge_pnp_solver as W
from wedge_fast import WedgeTemplate

DEFAULT_PRIME = 1073741789  # just under 2^30; msolve rejects >= 2^31-1


# ══════════════════════════════════════════════════════════════════════
# msolve
# ══════════════════════════════════════════════════════════════════════

def run_msolve(text, msolve_bin, timeout=300):
    """Run msolve with -P 2 on the given input text. Returns (stdout, stderr, rc, ms)."""
    with tempfile.NamedTemporaryFile(mode="w", suffix=".ms", delete=False) as f:
        f.write(text)
        tmp = f.name
    t0 = time.perf_counter()
    try:
        r = subprocess.run([msolve_bin, "-f", tmp, "-P", "2"],
                           capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return None, "timeout", -1, timeout * 1000.0
    except FileNotFoundError:
        return None, f"msolve not found: {msolve_bin}", -1, 0.0
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)
    ms = (time.perf_counter() - t0) * 1000.0
    return r.stdout, r.stderr, r.returncode, ms


def parse_degree(stdout):
    """
    Pull the ideal degree out of msolve's -P 2 output.

    Format:  [dim, [char, nvars, degree, vars, elim_order, [ncomp, [comp...]]]]

    Returns (degree, w_degree, dim, note).  degree is None when the output
    is not a zero-dimensional parametrization.
    """
    if not stdout:
        return None, None, None, "empty output"
    raw = stdout.strip().rstrip(":").replace("\n", " ")
    try:
        data = ast.literal_eval(raw)
    except (SyntaxError, ValueError) as exc:
        return None, None, None, f"unparseable: {exc}"

    if not isinstance(data, list) or not data:
        return None, None, None, "unexpected shape"

    dim = data[0]
    if dim == -1:
        return None, None, dim, "no solutions"
    if len(data) < 2:
        return None, None, dim, "unexpected shape"
    if dim != 0:
        return None, None, dim, f"positive-dimensional (dim={dim})"

    info = data[1]
    try:
        degree = info[2]
    except Exception:
        return None, None, dim, "no degree field"

    w_deg = None
    try:
        comp = info[5][1]
        w_deg = comp[0][0]
    except Exception:
        pass

    return degree, w_deg, dim, ""


# ══════════════════════════════════════════════════════════════════════
# Input distributions
# ══════════════════════════════════════════════════════════════════════

def make_instances(n, rng):
    """
    Draw n random (A, B, C, label). Deliberately mixes regimes: if the
    quotient dimension is going to break, it will break on the odd ones.
    """
    out = []
    kinds = ["small int", "large int", "3-decimal float",
             "near-singular", "sparse", "mixed scale"]
    for i in range(n):
        kind = kinds[i % len(kinds)]
        if kind == "small int":
            M = lambda: rng.integers(-9, 10, (3, 3)).astype(object)
            A, B, C = M(), M(), M()
        elif kind == "large int":
            M = lambda: rng.integers(-10 ** 4, 10 ** 4, (3, 3)).astype(object)
            A, B, C = M(), M(), M()
        elif kind == "3-decimal float":
            M = lambda: np.round(rng.uniform(-5, 5, (3, 3)), 3).astype(object)
            A, B, C = M(), M(), M()
        elif kind == "near-singular":
            def M():
                base = rng.integers(-5, 6, (3, 2)).astype(float)
                third = base[:, 0] + base[:, 1]           # linearly dependent column
                m = np.column_stack([base, third])
                return np.round(m, 3).astype(object)
            A, B, C = M(), M(), M()
        elif kind == "sparse":
            def M():
                m = rng.integers(-9, 10, (3, 3)).astype(float)
                m[rng.random((3, 3)) < 0.5] = 0.0
                if not m.any():
                    m[0, 0] = 1.0
                return m.astype(object)
            A, B, C = M(), M(), M()
        else:  # mixed scale
            def M():
                m = rng.integers(-9, 10, (3, 3)).astype(float)
                m[0] *= 1000.0
                m[2] *= 0.001
                return np.round(m, 4).astype(object)
            A, B, C = M(), M(), M()
        out.append((A, B, C, kind))
    return out


# ══════════════════════════════════════════════════════════════════════
# Main
# ══════════════════════════════════════════════════════════════════════

def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-n", "--num", type=int, default=20, help="instances (default 20)")
    ap.add_argument("--eqs", type=int, choices=(3, 6), default=3,
                    help="equations sent to msolve (default 3 = square system)")
    ap.add_argument("--prime", type=int, default=DEFAULT_PRIME)
    ap.add_argument("--msolve", default=os.environ.get("MSOLVE_BIN", W.MSOLVE_BIN))
    ap.add_argument("--seed", type=int, default=20260816)
    ap.add_argument("--timeout", type=int, default=300)
    args = ap.parse_args()

    resolved = shutil.which(args.msolve)
    print("=" * 72)
    print("  STAGE-2 GATE — is the quotient-ring dimension constant?")
    print("=" * 72)
    print(f"  msolve    : {resolved or 'NOT FOUND — ' + args.msolve}")
    print(f"  prime     : {args.prime}")
    print(f"  equations : {args.eqs}")
    print(f"  instances : {args.num}")
    if resolved is None:
        print()
        print("  Cannot run without msolve. Use --msolve <path>.")
        sys.exit(1)

    tpl = WedgeTemplate.load_or_build(verbose=True)
    rng = np.random.default_rng(args.seed)
    instances = make_instances(args.num, rng)

    print()
    print(f"  {'#':>3} {'kind':<17} {'degree':>7} {'w_deg':>7} {'ms':>8}  note")
    print("  " + "-" * 66)

    degrees = Counter()
    by_kind = {}
    failures = []
    build_ms = []

    for i, (A, B, C, kind) in enumerate(instances):
        t0 = time.perf_counter()
        text = tpl.to_msolve_text(A, B, C, n_eqs=args.eqs,
                                  characteristic=args.prime)
        build_ms.append((time.perf_counter() - t0) * 1000.0)

        stdout, stderr, rc, ms = run_msolve(text, args.msolve, timeout=args.timeout)
        if rc != 0:
            note = (stderr or "").strip().splitlines()
            note = note[-1][:34] if note else f"rc={rc}"
            print(f"  {i:>3} {kind:<17} {'-':>7} {'-':>7} {ms:>8.1f}  FAIL: {note}")
            failures.append((i, kind, note))
            continue

        degree, w_deg, dim, note = parse_degree(stdout)
        if degree is None:
            print(f"  {i:>3} {kind:<17} {'-':>7} {'-':>7} {ms:>8.1f}  {note}")
            failures.append((i, kind, note))
            continue

        degrees[degree] += 1
        by_kind.setdefault(kind, Counter())[degree] += 1
        print(f"  {i:>3} {kind:<17} {degree:>7} "
              f"{(w_deg if w_deg is not None else '-'):>7} {ms:>8.1f}  {note}")

    # ---- verdict ------------------------------------------------------
    print()
    print("=" * 72)
    print("  RESULT")
    print("=" * 72)

    if not degrees:
        print("  No instance produced a zero-dimensional parametrization.")
        print("  Stage 2 cannot proceed until that is understood.")
        sys.exit(1)

    print(f"  degrees observed : {dict(degrees)}")
    print(f"  successes        : {sum(degrees.values())}/{args.num}")
    print(f"  failures         : {len(failures)}")
    print(f"  template build   : {np.median(build_ms):.2f} ms median "
          f"(this is the part that used to cost ~750 ms)")

    print()
    for kind, c in sorted(by_kind.items()):
        print(f"    {kind:<17} -> {dict(c)}")

    print()
    if len(degrees) == 1 and not failures:
        d = next(iter(degrees))
        print(f"  * GATE PASSED. Every instance had degree {d}.")
        print()
        print(f"    The action matrix is {d}x{d} and the quotient basis has {d}")
        print("    monomials, fixed for all inputs. Stage 2 is buildable:")
        print("    precompute the elimination template against that basis, then")
        print("    per frame fill it with floats and take an eigendecomposition.")
        print(f"    A dense {d}x{d} eigensolve is on the order of tens of")
        print("    microseconds, so the 33 ms frame budget is not in danger.")
    elif len(degrees) == 1 and failures:
        d = next(iter(degrees))
        print(f"  * GATE PASSED WITH CAVEATS. All successful solves gave degree {d},")
        print(f"    but {len(failures)} instance(s) failed outright:")
        for i, kind, note in failures[:8]:
            print(f"      #{i} ({kind}): {note}")
        print()
        print("    Check whether the failures are genuine degeneracies or just")
        print("    artificial inputs (the near-singular and sparse generators here")
        print("    are deliberately nastier than anything a real camera produces).")
        print("    If they only occur on synthetic edge cases, Stage 2 is still on,")
        print("    with a fallback path for the degenerate frames.")
    else:
        print("  * GATE FAILED. The degree is NOT constant:")
        for d, n in sorted(degrees.items(), key=lambda kv: -kv[1]):
            print(f"      degree {d}: {n} instance(s)")
        print()
        dominant = degrees.most_common(1)[0]
        print(f"    Dominant value is {dominant[0]} ({dominant[1]}/{sum(degrees.values())}).")
        print("    Before abandoning Stage 2, look at WHICH kinds deviate above.")
        print("    If the outliers are only the near-singular / sparse generators,")
        print("    the drop is a rank degeneracy in those synthetic matrices rather")
        print("    than a property of the problem, and a template built for the")
        print("    dominant degree plus a detect-and-fallback path still works.")
        print("    If ordinary small-int and float instances disagree, the")
        print("    quotient basis really is input-dependent and Stage 2 as")
        print("    described is not viable -- switch to Groebner.jl learn/apply.")

    print("=" * 72)


if __name__ == "__main__":
    main()
