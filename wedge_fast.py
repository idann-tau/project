#!/usr/bin/env python3
"""
wedge_fast.py — Stage 1: get sympy out of the per-frame path.

WHY THIS WORKS
--------------
Write W = [A | B | C]  (3x9) and u = the 9 entries of the rotation matrix
R(q) read column by column, so that

    v = A x + B y + C z = W u        (x, y, z are the columns of R)

Then the objective factors completely:

    P_obj = ||v||^2 = u^T (W^T W) u = u^T G u,      G = W^T W   (9x9, symmetric)

Everything that depends on A, B, C is now confined to G, and everything
that depends on q is confined to u.  G is 45 independent numbers (the
upper triangle) and costs one 9x9 matrix product to compute.

Because the wedge operator is LINEAR in P_obj:

    M_ab = q_a dP/dq_b - q_b dP/dq_a
         = sum_{j<=k} w_jk * G_jk * [ q_a d(u_j u_k)/dq_b - q_b d(u_j u_k)/dq_a ]
                                     \_________________  ________________/
                                                       \/
                                          depends ONLY on q  -->  precompute

...the bracketed polynomials depend only on q.  They are the same for every
frame, forever.  So we compute them ONCE, offline, in 4 variables (cheap --
no 27-symbol blowup), and store the result as an integer tensor

    T[e, m, p]  =  coefficient of monomial m in equation e, contributed by G_p

After that, one frame costs:

    G = W.T @ W                       # 9x9 matmul
    coeffs[e] = T[e] @ g              # 6 x 30 x 45 contraction

...and no sympy at all.

WHAT THIS REPLACES
------------------
Stages 1-4 of profile_wedge.py (build P_obj, wedge equations, dehomogenize,
poly->text) which measured ~799 ms of a ~954 ms solve.

EXACTNESS
---------
Integer in, integer out.  Float inputs are scaled by a common power of ten
to integers first; since scaling A, B, C together by s scales P_obj by s^2,
it scales every equation uniformly and leaves the zero set untouched.

Usage:
    python wedge_fast.py --selftest      # verify against the sympy path
    python wedge_fast.py --bench         # time it

    from wedge_fast import WedgeTemplate
    tpl = WedgeTemplate.load_or_build()
    support, coeffs = tpl.coefficients(A, B, C)
    text = tpl.to_msolve_text(A, B, C, n_eqs=6)
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from fractions import Fraction
from math import gcd

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# ----------------------------------------------------------------------
# sympy is needed only to DERIVE the template. Once wedge_template.npz
# exists, every per-frame call is numpy arithmetic -- which is the whole
# point of this module. So the symbolic stack is imported lazily and its
# absence is only an error if you actually ask for a rebuild.
#
# Same quaternion convention as wedge_pnp_solver.py, imported rather than
# redefined so the two can never drift apart.
# ----------------------------------------------------------------------
try:
    import sympy as sp
    from sympy import Poly, expand, symbols
    import wedge_pnp_solver as W_REF

    q1, q2, q3, q4 = W_REF.q1, W_REF.q2, W_REF.q3, W_REF.q4
    Q_VARS = W_REF.Q_VARS
    FREE_VARS = W_REF.FREE_VARS  # [q2, q3, q4]
    HAVE_SYMPY = True
except ImportError:
    sp = Poly = expand = symbols = None
    W_REF = None
    q1 = q2 = q3 = q4 = None
    Q_VARS = FREE_VARS = None
    HAVE_SYMPY = False


def _require_sympy(what):
    if not HAVE_SYMPY:
        raise ImportError(
            f"{what} needs sympy, which is not installed in this interpreter.\n"
            "Solving does NOT need it -- only deriving the cached template "
            "does.\nEither install it (pip install sympy) or copy an existing "
            "wedge_template.npz / wedge_action_template.npz next to this file.")


def quaternion_to_rotation_numeric(q):
    """
    Unit quaternion (w,x,y,z) -> rotation matrix.

    Duplicated from wedge_pnp_solver deliberately: it is pure numpy, and
    importing that module would drag sympy into the run-time path.
    """
    w, x, y, z = np.asarray(q, dtype=float)
    return np.array([
        [w * w + x * x - y * y - z * z, 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), w * w - x * x + y * y - z * z, 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), w * w - x * x - y * y + z * z],
    ])

# The 6 wedge pairs, in the SAME order as build_wedge_equations_homogeneous.
WEDGE_PAIRS = [(i, j) for i in range(4) for j in range(i + 1, 4)]

# The 45 independent entries of the symmetric 9x9 Gram matrix G.
GRAM_PAIRS = [(j, k) for j in range(9) for k in range(j, 9)]

CACHE_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                          "wedge_template.npz")


# ══════════════════════════════════════════════════════════════════════
# Offline: build the template
# ══════════════════════════════════════════════════════════════════════

def _u_basis():
    """
    The 9 entries of R(q), ordered so that v = W u with W = [A | B | C].

    v_r = sum_c A[r,c]*x[c] + B[r,c]*y[c] + C[r,c]*z[c], and x, y, z are the
    COLUMNS of R.  So u = (x0,x1,x2, y0,y1,y2, z0,z1,z2) with x[c] = R[c,0].
    """
    R = W_REF.quaternion_to_rotation_symbolic(q1, q2, q3, q4)
    u = []
    for col in range(3):
        for row in range(3):
            u.append(R[row, col])
    return u


def build_template(verbose=True):
    """
    Derive the fixed monomial support and the integer tensor T.

    Output:
        dict with
            'support'  : (n_mon, 3) int array of (e2,e3,e4) exponents
            'T'        : (6, n_mon, 45) int64 tensor
            'pairs'    : (6, 2) the wedge index pairs
            'gram'     : (45, 2) the (j,k) Gram indices
    """
    _require_sympy("building the wedge template")
    t0 = time.perf_counter()
    u = _u_basis()

    # S_p = u_j * u_k, with weight 1 on the diagonal and 2 off it, so that
    # sum_p w_p G_p S_p == sum_{j,k} G_jk u_j u_k exactly.
    if verbose:
        print("  [1/4] expanding the 45 products u_j*u_k ...", flush=True)
    S = []
    weights = []
    for (j, k) in GRAM_PAIRS:
        S.append(expand(u[j] * u[k]))
        weights.append(1 if j == k else 2)

    # N[e][p] = q_a dS_p/dq_b - q_b dS_p/dq_a, then dehomogenised at q1 = 1.
    if verbose:
        print("  [2/4] applying the wedge operator (6 x 45 polynomials) ...", flush=True)
    dS = [[expand(sp.diff(S_p, v)) for v in Q_VARS] for S_p in S]

    N = [[None] * len(GRAM_PAIRS) for _ in WEDGE_PAIRS]
    for e, (a, b) in enumerate(WEDGE_PAIRS):
        for p in range(len(GRAM_PAIRS)):
            expr = Q_VARS[a] * dS[p][b] - Q_VARS[b] * dS[p][a]
            N[e][p] = expand(expr.subs(q1, 1))

    # Collect the union of monomials appearing anywhere -- this is the
    # template's fixed support.
    if verbose:
        print("  [3/4] collecting the monomial support ...", flush=True)
    support = set()
    polys = [[None] * len(GRAM_PAIRS) for _ in WEDGE_PAIRS]
    for e in range(len(WEDGE_PAIRS)):
        for p in range(len(GRAM_PAIRS)):
            if N[e][p] == 0:
                polys[e][p] = None
                continue
            P = Poly(N[e][p], *FREE_VARS)
            polys[e][p] = P
            support.update(P.monoms())

    support = sorted(support, reverse=True)
    mon_index = {m: i for i, m in enumerate(support)}

    if verbose:
        print(f"  [4/4] filling the tensor ({len(WEDGE_PAIRS)} x "
              f"{len(support)} x {len(GRAM_PAIRS)}) ...", flush=True)
    T = np.zeros((len(WEDGE_PAIRS), len(support), len(GRAM_PAIRS)), dtype=np.int64)
    for e in range(len(WEDGE_PAIRS)):
        for p in range(len(GRAM_PAIRS)):
            P = polys[e][p]
            if P is None:
                continue
            w = weights[p]
            for mon, coeff in zip(P.monoms(), P.coeffs()):
                c = sp.Rational(coeff)
                assert c.q == 1, f"non-integer template coefficient {c}"
                T[e, mon_index[mon], p] = w * int(c.p)

    elapsed = time.perf_counter() - t0
    if verbose:
        print(f"  template built in {elapsed:.2f}s — support = {len(support)} monomials")

    return {
        "support": np.array(support, dtype=np.int64),
        "T": T,
        "pairs": np.array(WEDGE_PAIRS, dtype=np.int64),
        "gram": np.array(GRAM_PAIRS, dtype=np.int64),
    }


# ══════════════════════════════════════════════════════════════════════
# Input conditioning: exact integers
# ══════════════════════════════════════════════════════════════════════

def _decimals_of(value):
    """Number of digits after the decimal point in the shortest repr."""
    if isinstance(value, (int, np.integer)):
        return 0
    if HAVE_SYMPY and isinstance(value, sp.Rational):
        # Denominator must be a power of ten for a finite decimal form;
        # fall back to Fraction handling otherwise.
        return None
    s = repr(float(value))
    if "e" in s or "E" in s:
        return None
    if "." not in s:
        return 0
    return len(s.split(".")[1])


def to_integer_matrices(A, B, C):
    """
    Scale A, B, C by ONE common factor so every entry becomes an exact
    Python int.  Returns (A_i, B_i, C_i, scale).

    Scaling all three together by s multiplies P_obj by s^2, which scales
    every wedge equation uniformly and therefore leaves the solution set
    unchanged.  The scale is returned only for bookkeeping.
    """
    mats = [np.asarray(M, dtype=object) for M in (A, B, C)]

    # Try the fast path: everything is an int or a short decimal.
    decs = []
    ok = True
    for M in mats:
        for v in M.flat:
            d = _decimals_of(v)
            if d is None:
                ok = False
                break
            decs.append(d)
        if not ok:
            break

    if ok:
        scale = 10 ** (max(decs) if decs else 0)
        out = []
        for M in mats:
            Mi = np.empty(M.shape, dtype=object)
            for idx, v in np.ndenumerate(M):
                if isinstance(v, (int, np.integer)):
                    Mi[idx] = int(v) * scale
                else:
                    # Exact: go through the decimal string, not the binary float.
                    Mi[idx] = int(Fraction(repr(float(v))) * scale)
            out.append(Mi)
        return out[0], out[1], out[2], scale

    # General path: exact rationals, common denominator.
    _require_sympy("exact rational input matrices")
    fracs = [np.empty(M.shape, dtype=object) for M in mats]
    den = 1
    for M, F in zip(mats, fracs):
        for idx, v in np.ndenumerate(M):
            f = Fraction(sp.Rational(v).p, sp.Rational(v).q) if isinstance(v, sp.Rational) \
                else Fraction(v)
            F[idx] = f
            den = den * f.denominator // gcd(den, f.denominator)
    out = []
    for F in fracs:
        Mi = np.empty(F.shape, dtype=object)
        for idx, f in np.ndenumerate(F):
            Mi[idx] = int(f * den)
        out.append(Mi)
    return out[0], out[1], out[2], den


# ══════════════════════════════════════════════════════════════════════
# The template
# ══════════════════════════════════════════════════════════════════════

class WedgeTemplate:
    """Fixed-shape wedge system: fill 45 numbers in, get 6x30 coefficients out."""

    def __init__(self, support, T, pairs, gram):
        self.support = np.asarray(support)
        self.T = np.asarray(T)
        self.pairs = [tuple(p) for p in np.asarray(pairs).tolist()]
        self.gram = [tuple(g) for g in np.asarray(gram).tolist()]
        self.n_eqs, self.n_mon, self.n_gram = self.T.shape
        # Python-int view, used for exact big-integer contraction.
        self._T_obj = self.T.astype(object)

    # ---- persistence -------------------------------------------------
    def save(self, path=CACHE_FILE):
        np.savez_compressed(path, support=self.support, T=self.T,
                            pairs=np.array(self.pairs), gram=np.array(self.gram))
        return path

    @classmethod
    def load(cls, path=CACHE_FILE):
        d = np.load(path)
        return cls(d["support"], d["T"], d["pairs"], d["gram"])

    @classmethod
    def load_or_build(cls, path=CACHE_FILE, verbose=True):
        if os.path.exists(path):
            try:
                return cls.load(path)
            except Exception:
                pass
        if verbose:
            print("Building wedge template (one time only)...")
        data = build_template(verbose=verbose)
        tpl = cls(**data)
        tpl.save(path)
        if verbose:
            print(f"Saved to {path}")
        return tpl

    # ---- the hot path ------------------------------------------------
    def gram_vector(self, A, B, C, exact=True):
        """
        g[p] = G[j,k] for the 45 upper-triangular (j,k), where G = W^T W
        and W = [A | B | C].
        """
        if exact:
            Ai, Bi, Ci, _scale = to_integer_matrices(A, B, C)
            Wm = np.concatenate([Ai, Bi, Ci], axis=1)  # 3x9, dtype=object
            G = Wm.T @ Wm
            return np.array([G[j, k] for (j, k) in self.gram], dtype=object)
        Wm = np.concatenate([np.asarray(A, dtype=float),
                             np.asarray(B, dtype=float),
                             np.asarray(C, dtype=float)], axis=1)
        G = Wm.T @ Wm
        return np.array([G[j, k] for (j, k) in self.gram], dtype=float)

    def coefficients(self, A, B, C, exact=True):
        """
        Return (support, coeffs) where coeffs has shape (6, n_mon).

        coeffs[e, m] is the coefficient of monomial support[m] in wedge
        equation e, after dehomogenisation at q1 = 1.
        """
        g = self.gram_vector(A, B, C, exact=exact)
        T = self._T_obj if exact else self.T.astype(float)
        coeffs = T @ g  # (6, n_mon, 45) @ (45,) -> (6, n_mon)
        return self.support, coeffs

    # ---- msolve input ------------------------------------------------
    def to_msolve_text(self, A, B, C, n_eqs=6, var_names="q2,q3,q4",
                       characteristic=0):
        """
        Build msolve's input file contents directly from the template.

        Each equation is divided through by the gcd of its coefficients --
        smaller integers, identical zero set, faster for msolve to read.
        """
        support, coeffs = self.coefficients(A, B, C, exact=True)
        lines = []
        for e in range(min(n_eqs, self.n_eqs)):
            row = coeffs[e]
            nz = [(support[m], int(row[m])) for m in range(self.n_mon) if row[m] != 0]
            if not nz:
                lines.append("0")
                continue
            g = 0
            for _mon, c in nz:
                g = gcd(g, abs(c))
            if g > 1:
                nz = [(m, c // g) for m, c in nz]
            terms = []
            for mon, c in nz:
                parts = []
                for v, ex in zip(("q2", "q3", "q4"), mon):
                    if ex == 1:
                        parts.append(v)
                    elif ex > 1:
                        parts.append(f"{v}^{ex}")
                mono = "*".join(parts)
                if not mono:
                    terms.append(f"{c:+d}")
                else:
                    if c == 1:
                        terms.append(f"+{mono}")
                    elif c == -1:
                        terms.append(f"-{mono}")
                    else:
                        terms.append(f"{c:+d}*{mono}")
            expr = "".join(terms)
            lines.append(expr.lstrip("+"))
        return f"{var_names}\n{characteristic}\n" + ",\n".join(lines) + "\n"


# ══════════════════════════════════════════════════════════════════════
# Verification against the original sympy path
# ══════════════════════════════════════════════════════════════════════

def _sympy_reference_coeffs(A, B, C, support):
    """Coefficients of the 6 dehomogenised wedge equations, via wedge_pnp_solver."""
    _require_sympy("comparing against the sympy reference")
    eqs_dehom, _P, _eh, _pairs = W_REF.build_wedge_system(A, B, C, verbose=False)
    mon_index = {tuple(m): i for i, m in enumerate(support.tolist())}
    out = np.zeros((6, len(support)), dtype=object)
    extra = []
    for e, eq in enumerate(eqs_dehom):
        if eq == 0:
            continue
        P = Poly(eq, *FREE_VARS)
        for mon, c in zip(P.monoms(), P.coeffs()):
            r = sp.Rational(c)
            if mon not in mon_index:
                extra.append((e, mon, r))
                continue
            out[e, mon_index[mon]] = r
    return out, extra


def selftest(n_cases=5, seed=20260816, verbose=True):
    """
    The fast path must reproduce the sympy path exactly, up to one overall
    rational factor per equation (uniform scaling does not move the roots).
    """
    _require_sympy("the selftest (it compares against sympy)")
    tpl = WedgeTemplate.load_or_build(verbose=verbose)
    rng = np.random.default_rng(seed)

    print()
    print("=" * 68)
    print("  SELFTEST — fast template vs. wedge_pnp_solver.build_wedge_system")
    print("=" * 68)

    all_ok = True
    for case in range(n_cases):
        if case == 0:
            A, B, C = W_REF.generate_k_digit_matrices(2, seed=42)
            label = "generate_k_digit_matrices(2, seed=42)"
        elif case == 1:
            A = rng.integers(-9, 10, (3, 3)).astype(object)
            B = rng.integers(-9, 10, (3, 3)).astype(object)
            C = rng.integers(-9, 10, (3, 3)).astype(object)
            label = "random 1-digit integers"
        else:
            A = np.round(rng.uniform(-5, 5, (3, 3)), 3).astype(object)
            B = np.round(rng.uniform(-5, 5, (3, 3)), 3).astype(object)
            C = np.round(rng.uniform(-5, 5, (3, 3)), 3).astype(object)
            label = "random 3-decimal floats"

        support, fast = tpl.coefficients(A, B, C, exact=True)
        ref, extra = _sympy_reference_coeffs(A, B, C, support)

        if extra:
            print(f"  case {case} ({label}): FAIL — reference produced "
                  f"{len(extra)} monomials outside the template support")
            all_ok = False
            continue

        ok = True
        ratios = []
        for e in range(6):
            f_row = fast[e]
            r_row = ref[e]
            # Find a common scale factor from the first nonzero position.
            ratio = None
            for m in range(len(support)):
                fv, rv = f_row[m], r_row[m]
                if fv == 0 and rv == 0:
                    continue
                if fv == 0 or rv == 0:
                    ok = False
                    break
                cand = sp.Rational(rv) / sp.Rational(int(fv))
                if ratio is None:
                    ratio = cand
                elif cand != ratio:
                    ok = False
                    break
            if not ok:
                break
            ratios.append(ratio)

        if ok:
            uniform = len({sp.nsimplify(r) for r in ratios if r is not None}) <= 1
            note = "" if uniform else "  (per-equation scale factors differ — still valid)"
            print(f"  case {case} ({label}): PASS{note}")
        else:
            print(f"  case {case} ({label}): FAIL — coefficients disagree")
            all_ok = False

    print("=" * 68)
    print(f"  RESULT: {'ALL PASS' if all_ok else 'FAILURES PRESENT'}")
    print("=" * 68)
    return all_ok


# ══════════════════════════════════════════════════════════════════════
# Benchmark
# ══════════════════════════════════════════════════════════════════════

def bench(reps=20, seed=7):
    _require_sympy("the benchmark (it times the sympy path for comparison)")
    tpl = WedgeTemplate.load_or_build(verbose=True)
    rng = np.random.default_rng(seed)

    cases = []
    for _ in range(reps):
        cases.append((rng.integers(-99, 100, (3, 3)).astype(object),
                      rng.integers(-99, 100, (3, 3)).astype(object),
                      rng.integers(-99, 100, (3, 3)).astype(object)))

    # Fast path
    t0 = time.perf_counter()
    for (A, B, C) in cases:
        tpl.to_msolve_text(A, B, C, n_eqs=6)
    fast_ms = (time.perf_counter() - t0) / reps * 1000

    # Reference path (sympy), cold each time -- this is what a real frame costs
    try:
        from sympy.core.cache import clear_cache
    except Exception:
        clear_cache = lambda: None

    ref_reps = max(1, min(3, reps))
    t0 = time.perf_counter()
    for (A, B, C) in cases[:ref_reps]:
        clear_cache()
        eqs, _P, _eh, _p = W_REF.build_wedge_system(A, B, C, verbose=False)
        [W_REF._sympy_poly_to_msolve(eq) for eq in eqs]
    ref_ms = (time.perf_counter() - t0) / ref_reps * 1000

    print()
    print("=" * 68)
    print("  BENCHMARK — building msolve input for one frame")
    print("=" * 68)
    print(f"  sympy path  (stages 1-4): {ref_ms:9.2f} ms   [{ref_reps} reps]")
    print(f"  fast path   (template)  : {fast_ms:9.3f} ms   [{reps} reps]")
    if fast_ms > 0:
        print(f"  speedup                 : {ref_ms / fast_ms:9.0f}x")
    print()
    print(f"  Recall msolve itself costs ~150 ms, so end-to-end this takes")
    print(f"  a solve from ~950 ms to ~{150 + fast_ms:.0f} ms.")
    print("=" * 68)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--selftest", action="store_true", help="verify against the sympy path")
    ap.add_argument("--bench", action="store_true", help="time the fast path")
    ap.add_argument("--rebuild", action="store_true", help="force template rebuild")
    ap.add_argument("--show", action="store_true", help="print template info")
    args = ap.parse_args()

    if args.rebuild and os.path.exists(CACHE_FILE):
        os.unlink(CACHE_FILE)

    if not (args.selftest or args.bench or args.show):
        args.selftest = True

    if args.show:
        tpl = WedgeTemplate.load_or_build()
        print(f"  equations : {tpl.n_eqs}")
        print(f"  support   : {tpl.n_mon} monomials")
        print(f"  gram slots: {tpl.n_gram}")
        print(f"  tensor    : {tpl.T.shape}, nonzeros = {int((tpl.T != 0).sum())}")
        print(f"  monomials : {[tuple(m) for m in tpl.support.tolist()]}")

    if args.selftest:
        ok = selftest()
        if not ok:
            sys.exit(1)

    if args.bench:
        bench()


if __name__ == "__main__":
    main()
