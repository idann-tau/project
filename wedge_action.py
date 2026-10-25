#!/usr/bin/env python3
"""
wedge_action.py — Stage 2: msolve out of the per-frame path.

WHAT IT DOES
------------
Solves the Wedge PnP system with a precomputed elimination template plus an
eigendecomposition, entirely in floating point.  No sympy, no msolve, no
subprocess, at run time.

WHY IT IS POSSIBLE
------------------
Two facts, both verified rather than assumed:

  1. (wedge_fast.py)  The monomial support of the 6 wedge equations is fixed.
     Only 6x35 coefficients change per frame, and they come from the Gram
     matrix of [A|B|C] via a precomputed integer tensor.

  2. (this file, build step)  The quotient ring C[q2,q3,q4]/I has dimension
     D = 40 for every input, with an identical staircase.  So the monomial
     basis of the quotient is FIXED, which means the elimination that reduces
     any monomial to that basis has a FIXED shape.

Given both, one frame is pure linear algebra:

    coefficients      ->  fill a fixed 125x165 Macaulay matrix   (index scatter)
    C_E X = -C_B      ->  one LU solve, 125x125 with 40 RHS
    action matrices   ->  scatter rows of X into three 40x40 matrices
    eig(random combo) ->  40 eigenvectors = the 40 solutions
    Gauss-Newton      ->  polish to machine precision

THE POLISH STEP IS NOT OPTIONAL
-------------------------------
Action-matrix solvers are famously ill-conditioned, and this one is no
exception: raw relative residuals run ~5e-6 typical but blow past 1e-1 on
instances whose roots sit near the q1=0 dehomogenisation singularity (the
180-degree rotations).  A few Gauss-Newton steps on the original equations
pull the median to 2e-16.  Measured, not assumed -- see --selftest.

Usage:
    python wedge_action.py --build       # derive + cache the template (~5 s)
    python wedge_action.py --selftest    # correctness vs ground truth
    python wedge_action.py --bench       # per-frame timing

    from wedge_action import ActionSolver
    solver = ActionSolver.load_or_build()
    result = solver.solve(A, B, C)
    result["R"], result["q"], result["P_obj"]
"""

from __future__ import annotations

import argparse
import itertools
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# sympy is needed only to DERIVE the cached template, never to solve. Import
# the symbolic stack lazily so a run-time-only environment (no sympy) can
# still load wedge_action_template.npz and localise.
from wedge_fast import WedgeTemplate, quaternion_to_rotation_numeric

try:
    import wedge_pnp_solver as W
    HAVE_SYMPY = True
except ImportError:
    W = None
    HAVE_SYMPY = False

CACHE_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                          "wedge_action_template.npz")
GF_PRIME = 1073741789


# ══════════════════════════════════════════════════════════════════════
# Offline: derive the quotient basis and the elimination template
# ══════════════════════════════════════════════════════════════════════

def _quotient_basis(coeff_tpl, prime=GF_PRIME, seed=5, n_check=3, verbose=True):
    """
    Standard monomials of the leading ideal, computed over GF(prime).

    Working mod a large random prime is both fast and, for generic input,
    gives the same staircase as characteristic 0.  We repeat on several
    instances and require agreement -- if the staircase moved, the whole
    fixed-template premise would be void.
    """
    if not HAVE_SYMPY:
        raise ImportError(
            "deriving the quotient basis needs sympy, which is not installed "
            "here.\nSolving does not -- copy an existing "
            "wedge_action_template.npz next to this file instead.")
    from sympy import groebner, Poly
    from sympy.polys.orderings import grevlex

    q2, q3, q4 = W.q2, W.q3, W.q4
    support = [tuple(int(x) for x in m) for m in coeff_tpl.support]
    rng = np.random.default_rng(seed)

    basis_sets = []
    for t in range(n_check):
        A = rng.integers(-9, 10, (3, 3)).astype(object)
        B = rng.integers(-9, 10, (3, 3)).astype(object)
        C = rng.integers(-9, 10, (3, 3)).astype(object)
        _sup, co = coeff_tpl.coefficients(A, B, C, exact=True)

        eqs = []
        for e in range(coeff_tpl.n_eqs):
            expr = 0
            for m in range(coeff_tpl.n_mon):
                c = int(co[e][m])
                if c:
                    expr += c * q2 ** support[m][0] * q3 ** support[m][1] * q4 ** support[m][2]
            eqs.append(expr)

        G = groebner(eqs, q2, q3, q4, order="grevlex", modulus=prime)
        lead = [max(Poly(g, q2, q3, q4, modulus=prime).monoms(), key=grevlex)
                for g in G.exprs]
        maxe = max(max(L) for L in lead) + 2
        std = frozenset(
            m for m in itertools.product(range(maxe + 1), repeat=3)
            if not any(all(m[i] >= L[i] for i in range(3)) for L in lead)
        )
        basis_sets.append(std)
        if verbose:
            print(f"    instance {t}: |GB| = {len(G.exprs)}, D = {len(std)}")

    if len({frozenset(s) for s in basis_sets}) != 1:
        raise RuntimeError(
            "Quotient basis is NOT input-independent — the fixed-template "
            "approach does not apply. Sizes seen: "
            f"{[len(s) for s in basis_sets]}"
        )
    return sorted(basis_sets[0])


def build_action_template(verbose=True):
    """Derive everything the per-frame solve needs. Runs once."""
    t_start = time.perf_counter()
    coeff_tpl = WedgeTemplate.load_or_build(verbose=verbose)
    support = [tuple(int(x) for x in m) for m in coeff_tpl.support]

    if verbose:
        print("  [1/4] computing the quotient basis over GF(p) ...")
    basis = _quotient_basis(coeff_tpl, verbose=verbose)
    D = len(basis)
    bset = set(basis)
    bidx = {m: i for i, m in enumerate(basis)}
    maxdeg_b = max(sum(m) for m in basis)

    for need in [(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1)]:
        if need not in bset:
            raise RuntimeError(f"basis lacks {need}; cannot read off coordinates")

    # Degree bound: rows are mu*f_e with deg f_e = 4, and we must be able to
    # express q_v * b for every basis element b.
    d = maxdeg_b + 1
    cols = sorted([m for m in itertools.product(range(d + 1), repeat=3) if sum(m) <= d])
    colidx = {m: i for i, m in enumerate(cols)}
    mults = [m for m in itertools.product(range(d + 1), repeat=3) if sum(m) <= d - 4]
    cand_rows = [(e, mu) for e in range(coeff_tpl.n_eqs) for mu in mults]
    ecols = [m for m in cols if m not in bset]
    eidx = {m: i for i, m in enumerate(ecols)}

    if verbose:
        print(f"  [2/4] Macaulay shape: d={d}, {len(cand_rows)} candidate rows, "
              f"{len(cols)} columns, |E|={len(ecols)}, D={D}")
    if len(cand_rows) < len(ecols):
        raise RuntimeError("not enough rows to eliminate the excess monomials")

    # Scatter map over ALL candidate rows.
    rr, cc, ee, mm = [], [], [], []
    for r, (e, mu) in enumerate(cand_rows):
        for mi, m in enumerate(support):
            col = (m[0] + mu[0], m[1] + mu[1], m[2] + mu[2])
            j = colidx.get(col)
            if j is not None:
                rr.append(r); cc.append(j); ee.append(e); mm.append(mi)
    rr = np.array(rr); cc = np.array(cc); ee = np.array(ee); mm = np.array(mm)

    ei = np.array([colidx[m] for m in ecols])
    bi = np.array([colidx[m] for m in basis])

    # ---- pick |E| rows whose E-block is well conditioned -----------------
    if verbose:
        print("  [3/4] selecting rows by pivoted elimination ...")
    rng = np.random.default_rng(11)
    A = rng.integers(-9, 10, (3, 3)).astype(object)
    B = rng.integers(-9, 10, (3, 3)).astype(object)
    C = rng.integers(-9, 10, (3, 3)).astype(object)
    _s, co = coeff_tpl.coefficients(A, B, C, exact=False)
    M = np.zeros((len(cand_rows), len(cols)))
    np.add.at(M, (rr, cc), co[ee, mm])
    nrm = np.linalg.norm(M, axis=1, keepdims=True); nrm[nrm == 0] = 1.0
    M /= nrm

    CE = M[:, ei].copy()
    used = np.zeros(CE.shape[0], bool)
    sel = []
    for c in range(len(ecols)):
        col = np.abs(CE[:, c]).copy()
        col[used] = -1.0
        p = int(np.argmax(col))
        if col[p] < 1e-12:
            raise RuntimeError(f"E-block rank deficient at column {c}")
        sel.append(p); used[p] = True
        piv = CE[p, c]
        rest = np.where(~used)[0]
        CE[rest] -= np.outer(CE[rest, c] / piv, CE[p])
    sel = np.array(sel)

    # Restrict the scatter map to the selected rows.
    pos = {int(r): i for i, r in enumerate(sel)}
    keep = np.array([int(r) in pos for r in rr])
    rr_s = np.array([pos[int(r)] for r in rr[keep]])
    cc_s = cc[keep]; ee_s = ee[keep]; mm_s = mm[keep]

    # ---- action-matrix scatter maps --------------------------------------
    if verbose:
        print("  [4/4] building action-matrix index maps ...")
    direct_i, direct_j, direct_v = [], [], []
    xrow_i, xrow_src, xrow_v = [], [], []
    for v in range(3):
        for i, b in enumerate(basis):
            m = list(b); m[v] += 1; m = tuple(m)
            if m in bset:
                direct_i.append(i); direct_j.append(bidx[m]); direct_v.append(v)
            elif m in eidx:
                xrow_i.append(i); xrow_src.append(eidx[m]); xrow_v.append(v)
            else:
                raise RuntimeError(f"q{v+2}*{b} = {m} is outside the template")

    data = {
        "basis": np.array(basis, dtype=np.int64),
        "support": np.array(support, dtype=np.int64),
        "rr": rr_s, "cc": cc_s, "ee": ee_s, "mm": mm_s,
        "ei": ei, "bi": bi,
        "n_rows": np.array([len(sel)]), "n_cols": np.array([len(cols)]),
        "direct_i": np.array(direct_i), "direct_j": np.array(direct_j),
        "direct_v": np.array(direct_v),
        "xrow_i": np.array(xrow_i), "xrow_src": np.array(xrow_src),
        "xrow_v": np.array(xrow_v),
    }
    if verbose:
        print(f"  template ready in {time.perf_counter() - t_start:.2f}s "
              f"(D={D}, Macaulay {len(sel)}x{len(cols)})")
    return data


# ══════════════════════════════════════════════════════════════════════
# The solver
# ══════════════════════════════════════════════════════════════════════

class ActionSolver:
    def __init__(self, data, coeff_tpl=None):
        self.coeff_tpl = coeff_tpl or WedgeTemplate.load_or_build(verbose=False)
        self.basis = data["basis"]
        self.support = data["support"].astype(np.int64)
        self.rr = data["rr"]; self.cc = data["cc"]
        self.ee = data["ee"]; self.mm = data["mm"]
        self.ei = data["ei"]; self.bi = data["bi"]
        self.n_rows = int(np.asarray(data["n_rows"]).ravel()[0])
        self.n_cols = int(np.asarray(data["n_cols"]).ravel()[0])
        self.direct_i = data["direct_i"]; self.direct_j = data["direct_j"]
        self.direct_v = data["direct_v"]
        self.xrow_i = data["xrow_i"]; self.xrow_src = data["xrow_src"]
        self.xrow_v = data["xrow_v"]
        self.D = len(self.basis)

        bl = [tuple(int(x) for x in m) for m in self.basis.tolist()]
        self.i_one = bl.index((0, 0, 0))
        self.i_q2 = bl.index((1, 0, 0))
        self.i_q3 = bl.index((0, 1, 0))
        self.i_q4 = bl.index((0, 0, 1))

        # Fixed random action combination -- generic, so eigenvalues separate.
        self._cvec = np.random.default_rng(0).normal(size=3)

        # Exponent arrays for polishing, and their derivative shifts.
        self._E = self.support.astype(np.int64)
        self._Eshift = []
        for v in range(3):
            Ev = self._E.copy()
            Ev[:, v] = np.maximum(Ev[:, v] - 1, 0)
            self._Eshift.append(Ev)

        self._buf = np.zeros((self.n_rows, self.n_cols))

    # ---- persistence -------------------------------------------------
    def save(self, path=CACHE_FILE):
        np.savez_compressed(path, **{
            "basis": self.basis, "support": self.support,
            "rr": self.rr, "cc": self.cc, "ee": self.ee, "mm": self.mm,
            "ei": self.ei, "bi": self.bi,
            "n_rows": np.array([self.n_rows]), "n_cols": np.array([self.n_cols]),
            "direct_i": self.direct_i, "direct_j": self.direct_j,
            "direct_v": self.direct_v, "xrow_i": self.xrow_i,
            "xrow_src": self.xrow_src, "xrow_v": self.xrow_v,
        })
        return path

    @classmethod
    def load_or_build(cls, path=CACHE_FILE, verbose=False):
        if os.path.exists(path):
            try:
                d = np.load(path)
                return cls({k: d[k] for k in d.files})
            except Exception:
                pass
        if verbose:
            print("Building action template (one time only)...")
        data = build_action_template(verbose=verbose)
        s = cls(data)
        s.save(path)
        return s

    # ---- hot path ----------------------------------------------------
    def _roots(self, coeffs):
        """The 40 roots of the system, before polishing."""
        M = self._buf
        M[:] = 0.0
        np.add.at(M, (self.rr, self.cc), coeffs[self.ee, self.mm])
        nrm = np.linalg.norm(M, axis=1, keepdims=True)
        nrm[nrm == 0.0] = 1.0
        M = M / nrm

        X = -np.linalg.solve(M[:, self.ei], M[:, self.bi])   # |E| x D

        Mc = np.zeros((self.D, self.D))
        for v in range(3):
            c = self._cvec[v]
            dm = self.direct_v == v
            Mc[self.direct_i[dm], self.direct_j[dm]] += c
            xm = self.xrow_v == v
            np.add.at(Mc, self.xrow_i[xm], c * X[self.xrow_src[xm]])

        _w, V = np.linalg.eig(Mc)
        denom = V[self.i_one]
        good = np.abs(denom) > 1e-12
        V = V[:, good] / denom[good]
        return np.stack([V[self.i_q2], V[self.i_q3], V[self.i_q4]], axis=1)

    def _polish(self, z, coeffs, iters=4):
        """Batched Gauss-Newton on the 6 wedge equations. z is (K,3) complex."""
        if z.size == 0:
            return z
        E = self._E
        for _ in range(iters):
            V = np.prod(z[:, None, :] ** E[None, :, :], axis=2)      # (K, n_mon)
            F = V @ coeffs.T                                          # (K, n_eq)
            J = np.empty((z.shape[0], coeffs.shape[0], 3), dtype=complex)
            for v in range(3):
                Dv = (E[:, v][None, :] *
                      np.prod(z[:, None, :] ** self._Eshift[v][None, :, :], axis=2))
                J[:, :, v] = Dv @ coeffs.T
            Jh = np.conjugate(np.swapaxes(J, 1, 2))
            H = Jh @ J
            g = -(Jh @ F[:, :, None])
            H[:, 0, 0] += 1e-30; H[:, 1, 1] += 1e-30; H[:, 2, 2] += 1e-30
            try:
                step = np.linalg.solve(H, g)[:, :, 0]
            except np.linalg.LinAlgError:
                break
            bad = ~np.isfinite(step)
            if bad.any():
                step[bad] = 0.0
            z = z + step
        return z

    def solve(self, A, B, C, polish=True, real_tol=1e-6, want_all=False):
        """
        Minimise ||Ax + By + Cz||^2 over rotations R = [x y z].

        Returns dict with 'q', 'R', 'P_obj', 'n_real', 'n_roots', plus
        'solutions' when want_all=True.
        """
        _sup, coeffs = self.coeff_tpl.coefficients(A, B, C, exact=False)
        coeffs = np.asarray(coeffs, dtype=float)

        z = self._roots(coeffs)
        n_roots = z.shape[0]

        real_mask = np.max(np.abs(z.imag), axis=1) < real_tol
        zr = z[real_mask]
        if polish and zr.size:
            zr = self._polish(zr, coeffs)
            zr = zr[np.max(np.abs(zr.imag), axis=1) < max(real_tol, 1e-8)]

        if zr.size == 0:
            return {"q": None, "R": None, "P_obj": None,
                    "n_real": 0, "n_roots": n_roots, "solutions": []}

        qs = np.column_stack([np.ones(zr.shape[0]), zr.real])
        qs /= np.linalg.norm(qs, axis=1, keepdims=True)

        Af = np.asarray(A, dtype=float); Bf = np.asarray(B, dtype=float)
        Cf = np.asarray(C, dtype=float)

        best = None
        sols = []
        for q in qs:
            R = quaternion_to_rotation_numeric(q)
            v = Af @ R[:, 0] + Bf @ R[:, 1] + Cf @ R[:, 2]
            p = float(v @ v)
            if want_all:
                sols.append({"q": q, "R": R, "P_obj": p})
            if best is None or p < best[2]:
                best = (q, R, p)

        return {"q": best[0], "R": best[1], "P_obj": best[2],
                "n_real": qs.shape[0], "n_roots": n_roots,
                "solutions": sols}


# ══════════════════════════════════════════════════════════════════════
# Tests
# ══════════════════════════════════════════════════════════════════════

def selftest(verbose=True):
    solver = ActionSolver.load_or_build(verbose=True)
    tpl = solver.coeff_tpl
    E = solver.support

    def worst_rel_residual(z, coeffs):
        if z.size == 0:
            return float("nan")
        V = np.prod(z[:, None, :] ** E[None, :, :], axis=2)
        F = np.abs(V @ coeffs.T)
        S = np.abs(V) @ np.abs(coeffs.T)
        return float(np.max(F / np.maximum(S, 1e-300)))

    print()
    print("=" * 74)
    print("  A. ROOT COUNT AND RESIDUALS (random integer instances)")
    print("=" * 74)
    print(f"  {'#':>2} {'roots':>6} {'real':>5} {'raw resid':>11} {'polished':>11}")
    rng = np.random.default_rng(2024)
    raws, pols = [], []
    for i in range(8):
        A = rng.integers(-9, 10, (3, 3)).astype(object)
        B = rng.integers(-9, 10, (3, 3)).astype(object)
        C = rng.integers(-9, 10, (3, 3)).astype(object)
        _s, co = tpl.coefficients(A, B, C, exact=False)
        co = np.asarray(co, dtype=float)
        z = solver._roots(co)
        r_raw = worst_rel_residual(z, co)
        zp = solver._polish(z, co)
        r_pol = worst_rel_residual(zp, co)
        raws.append(r_raw); pols.append(r_pol)
        n_real = int((np.max(np.abs(z.imag), axis=1) < 1e-6).sum())
        print(f"  {i:>2} {z.shape[0]:>6} {n_real:>5} {r_raw:>11.2e} {r_pol:>11.2e}")
    print(f"  {'median':>15} {np.median(raws):>11.2e} {np.median(pols):>11.2e}")

    print()
    print("=" * 74)
    print("  B. GROUND TRUTH (R-series: P_obj has a known global minimum of 0)")
    print("=" * 74)
    print(f"  {'angle':>6} {'P_obj(target)':>15} {'P_obj(ours)':>14} {'ours<=target':>13}")
    rngr = np.random.default_rng(777)
    ok_gt = True
    for angle in [0, 1, 30, 90, 120, 150, 170, 179]:
        A, B, C, Rt = W._make_rotation_test_matrices(angle, [0, 0, 1], rngr)
        Af = np.asarray(A, float); Bf = np.asarray(B, float); Cf = np.asarray(C, float)
        vt = Af @ Rt[:, 0] + Bf @ Rt[:, 1] + Cf @ Rt[:, 2]
        pt = float(vt @ vt)
        res = solver.solve(A, B, C)
        if res["P_obj"] is None:
            print(f"  {angle:>6} {pt:>15.3e} {'no real root':>14} {'FAIL':>13}")
            ok_gt = False
            continue
        good = res["P_obj"] <= pt + 1e-9
        ok_gt &= good
        print(f"  {angle:>6} {pt:>15.3e} {res['P_obj']:>14.3e} "
              f"{('yes' if good else 'NO'):>13}")

    print()
    print("  Note: matching R_target exactly is NOT expected. The R-series")
    print("  generator only guarantees R_target is *a* global minimum; these")
    print("  instances have several. What must hold is P_obj(ours) <= P_obj(target),")
    print("  i.e. we never return something worse than the planted solution.")

    print()
    print("=" * 74)
    print(f"  RESULT: {'PASS' if ok_gt else 'FAIL'} — "
          f"median polished residual {np.median(pols):.1e}")
    print("=" * 74)
    return ok_gt


def bench(reps=30):
    solver = ActionSolver.load_or_build(verbose=True)
    rng = np.random.default_rng(7)
    cases = [(rng.integers(-99, 100, (3, 3)).astype(object),
              rng.integers(-99, 100, (3, 3)).astype(object),
              rng.integers(-99, 100, (3, 3)).astype(object)) for _ in range(reps)]

    solver.solve(*cases[0])  # warm

    t0 = time.perf_counter()
    for (A, B, C) in cases:
        solver.solve(A, B, C, polish=True)
    full = (time.perf_counter() - t0) / reps * 1000

    t0 = time.perf_counter()
    for (A, B, C) in cases:
        solver.solve(A, B, C, polish=False)
    nopol = (time.perf_counter() - t0) / reps * 1000

    t0 = time.perf_counter()
    for (A, B, C) in cases:
        solver.coeff_tpl.coefficients(A, B, C, exact=False)
    coef = (time.perf_counter() - t0) / reps * 1000

    print()
    print("=" * 74)
    print("  BENCHMARK — one complete solve")
    print("=" * 74)
    print(f"    coefficients only        : {coef:8.2f} ms")
    print(f"    solve, no polish         : {nopol:8.2f} ms")
    print(f"    solve, with polish       : {full:8.2f} ms")
    print()
    print(f"    frame budget @30fps      : {1000/30:8.2f} ms")
    print(f"    headroom                 : {(1000/30)/full:8.1f}x")
    print()
    print("  For comparison, measured earlier on the same machine class:")
    print("    original (sympy + msolve) :   ~954 ms")
    print("    stage 1 (fast + msolve)   :   ~151 ms")
    print(f"    stage 2 (this)            : {full:8.2f} ms")
    print("=" * 74)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--build", action="store_true")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--bench", action="store_true")
    ap.add_argument("--rebuild", action="store_true")
    args = ap.parse_args()

    if args.rebuild and os.path.exists(CACHE_FILE):
        os.unlink(CACHE_FILE)
        args.build = True

    if not (args.build or args.selftest or args.bench):
        args.selftest = True

    if args.build:
        s = ActionSolver.load_or_build(verbose=True)
        print(f"  cached at {CACHE_FILE}  (D = {s.D})")

    if args.selftest:
        if not selftest():
            sys.exit(1)

    if args.bench:
        bench()


if __name__ == "__main__":
    main()
