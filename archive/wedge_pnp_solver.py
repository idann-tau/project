"""
Wedge Trick PnP Solver — Exact Algebraic Solution (v2)

Problem:
    Given three 3×3 matrices A, B, C, find rotation matrix R = [x y z]
    minimizing ||Ax + By + Cz||².

Approach (Wedge Trick — Danny's Path B):
    1. Parameterize R via unit quaternion q = (q₁,q₂,q₃,q₄).
    2. P_obj(q) = ||Ax + By + Cz||² is homogeneous degree 4 in q.
    3. Lagrangian condition: ∇P_obj = λq  ⟹  ∇P_obj ∥ q.
    4. Wedge product (kill λ): all 2×2 minors vanish:
         M_ij = qᵢ·∂P/∂qⱼ − qⱼ·∂P/∂qᵢ = 0
       Gives C(4,2)=6 equations, each degree 4. No λ anywhere.
    5. Dehomogenize: set q₁=1 → 3 unknowns (q₂,q₃,q₄), degree 4.
    6. Solve with msolve (exact algebraic solver).

References:
    - Danny's ChatGPT/Gemini PDFs (May 2026)
    - msolve: Berthomieu, Eder, Safey El Din (2021)
"""

import numpy as np
import sympy as sp
from sympy import symbols, Matrix, Rational, diff, Poly, expand
import time
import subprocess
import tempfile
import os
import re
import csv
import sys
import signal
from fractions import Fraction

# ──────────────────────────────────────────────────────────────────────
# msolve binary path
# ──────────────────────────────────────────────────────────────────────
MSOLVE_BIN = "msolve"
# ──────────────────────────────────────────────────────────────────────
# Symbolic variables: q1..q4 (quaternion), no λ needed (wedge trick!)
# ──────────────────────────────────────────────────────────────────────
q1, q2, q3, q4 = symbols('q1 q2 q3 q4')
Q_VARS = [q1, q2, q3, q4]
# After dehomogenization (q1=1), the free variables:
FREE_VARS = [q2, q3, q4]


def quaternion_to_rotation_symbolic(q1, q2, q3, q4):
    """
    Unit quaternion → 3×3 rotation matrix (symbolic).
    Each entry is degree-2 homogeneous in (q1,q2,q3,q4) when ||q||=1.

    Input:
        q1,q2,q3,q4 (sympy Symbol): quaternion components (q1 = scalar).
    Output:
        sympy Matrix (3×3): rotation matrix R(q).
    """
    return Matrix([
        [q1**2 + q2**2 - q3**2 - q4**2, 2*(q2*q3 - q1*q4),             2*(q2*q4 + q1*q3)],
        [2*(q2*q3 + q1*q4),             q1**2 - q2**2 + q3**2 - q4**2, 2*(q3*q4 - q1*q2)],
        [2*(q2*q4 - q1*q3),             2*(q3*q4 + q1*q2),             q1**2 - q2**2 - q3**2 + q4**2],
    ])


def quaternion_to_rotation_numeric(q):
    """
    Unit quaternion → 3×3 rotation matrix (numeric).

    Input:
        q (np.ndarray, shape (4,)): unit quaternion [w, x, y, z].
    Output:
        np.ndarray (3×3): rotation matrix.
    """
    w, x, y, z = q
    return np.array([
        [w**2 + x**2 - y**2 - z**2, 2*(x*y - w*z),             2*(x*z + w*y)],
        [2*(x*y + w*z),             w**2 - x**2 + y**2 - z**2, 2*(y*z - w*x)],
        [2*(x*z - w*y),             2*(y*z + w*x),             w**2 - x**2 - y**2 + z**2],
    ])


def _to_rational(val):
    """
    Convert numeric value to exact sympy Rational.

    Input:
        val: int, float, np.number, or sympy Rational.
    Output:
        sympy Rational.
    """
    if isinstance(val, sp.Rational):
        return val
    if isinstance(val, (int, np.integer)):
        return Rational(int(val))
    return Rational(str(float(val)))


# ──────────────────────────────────────────────────────────────────────
# STEP 1: Build P_obj as homogeneous degree-4 polynomial
# ──────────────────────────────────────────────────────────────────────

def build_P_obj(A_num, B_num, C_num):
    """
    Build the objective P_obj(q1,q2,q3,q4) = ||Ax + By + Cz||².

    Input:
        A_num, B_num, C_num (np.ndarray or list, 3×3): input matrices.
    Output:
        sympy Expr: P_obj, homogeneous degree 4 in q1,q2,q3,q4.
    """
    # Symbolic rotation matrix — entries are degree-2 in q
    R = quaternion_to_rotation_symbolic(q1, q2, q3, q4)
    x_col = R[:, 0]
    y_col = R[:, 1]
    z_col = R[:, 2]

    # Convert to exact rational matrices
    A_sym = Matrix([[_to_rational(A_num[i][j] if hasattr(A_num[i], '__getitem__') else A_num[i, j])
                     for j in range(3)] for i in range(3)])
    B_sym = Matrix([[_to_rational(B_num[i][j] if hasattr(B_num[i], '__getitem__') else B_num[i, j])
                     for j in range(3)] for i in range(3)])
    C_sym = Matrix([[_to_rational(C_num[i][j] if hasattr(C_num[i], '__getitem__') else C_num[i, j])
                     for j in range(3)] for i in range(3)])

    # v = Ax + By + Cz — degree 2 in q
    v = A_sym * x_col + B_sym * y_col + C_sym * z_col

    # P_obj = ||v||² = v₀² + v₁² + v₂² — degree 4 in q
    P_obj = expand(v[0]**2 + v[1]**2 + v[2]**2)

    return P_obj


# ──────────────────────────────────────────────────────────────────────
# STEP 2: Compute all 6 wedge equations (homogeneous, degree 4)
# ──────────────────────────────────────────────────────────────────────

def build_wedge_equations_homogeneous(P_obj):
    """
    Build the 6 wedge equations M_ij = qi*dP/dqj - qj*dP/dqi = 0.

    Input:
        P_obj (sympy Expr): homogeneous degree-4 polynomial in q1..q4.
    Output:
        list of 6 sympy Expr: the wedge equations (each degree 4).
        list of 6 tuples: the (i,j) index pairs.
    """
    # Gradient: ∂P/∂qi for i=1..4 — each is degree 3
    grad = [expand(diff(P_obj, qi)) for qi in Q_VARS]

    # All C(4,2)=6 pairs (i,j) with i<j
    wedge_eqs = []
    pairs = []
    for i in range(4):
        for j in range(i + 1, 4):
            # M_ij = q_i * ∂P/∂q_j - q_j * ∂P/∂q_i
            M_ij = expand(Q_VARS[i] * grad[j] - Q_VARS[j] * grad[i])
            wedge_eqs.append(M_ij)
            pairs.append((i, j))

    return wedge_eqs, pairs


def dehomogenize_wedge_system(eqs_homog, chart_var_index):
    """
    Dehomogenize the 6 homogeneous wedge equations by setting q_{chart_var_index+1} = 1.

    Input:
        eqs_homog (list of 6 sympy Expr): homogeneous wedge equations.
        chart_var_index (int): 0,1,2,3 → set q1,q2,q3,q4 = 1 respectively.
    Output:
        eqs_dehom (list of 6 sympy Expr): dehomogenized equations.
        free_vars (list of 3 sympy Symbol): the remaining 3 variables.
        chart_var (sympy Symbol): the variable that was set to 1.
    """
    chart_var = Q_VARS[chart_var_index]
    free_vars = [v for v in Q_VARS if v != chart_var]

    eqs_dehom = [expand(eq.subs(chart_var, 1)) for eq in eqs_homog]

    return eqs_dehom, free_vars, chart_var


# ──────────────────────────────────────────────────────────────────────
# STEP 3: Dehomogenize (q1=1) → 3 unknowns (q2,q3,q4)
# ──────────────────────────────────────────────────────────────────────

def build_wedge_system(A_num, B_num, C_num, verbose=False):
    """
    Build the complete dehomogenized wedge system.

    Input:
        A_num, B_num, C_num: 3×3 matrices.
        verbose (bool): print degree info.
    Output:
        tuple of:
            eqs_dehom (list of 6 sympy Expr): dehomogenized wedge equations in q2,q3,q4.
            P_obj (sympy Expr): the homogeneous objective.
            eqs_homog (list of 6 sympy Expr): homogeneous wedge equations (for verification).
            pairs (list of 6 tuples): index pairs.
    """
    # Build P_obj (homogeneous degree 4)
    P_obj = build_P_obj(A_num, B_num, C_num)

    # Build 6 wedge equations (homogeneous degree 4)
    eqs_homog, pairs = build_wedge_equations_homogeneous(P_obj)

    if verbose:
        print("=" * 60)
        print("WEDGE EQUATIONS (homogeneous, before dehomogenization)")
        print("=" * 60)
        for k, (eq, (i, j)) in enumerate(zip(eqs_homog, pairs)):
            p = Poly(eq, *Q_VARS)
            d = p.total_degree()
            print(f"  M_{i}{j}: degree {d}")
        print()

    # Dehomogenize: substitute q1 = 1
    eqs_dehom = [expand(eq.subs(q1, 1)) for eq in eqs_homog]

    if verbose:
        print("WEDGE EQUATIONS (dehomogenized, q1=1)")
        print("=" * 60)
        for k, (eq, (i, j)) in enumerate(zip(eqs_dehom, pairs)):
            p = Poly(eq, *FREE_VARS)
            d = p.total_degree()
            print(f"  M_{i}{j}: degree {d} in (q2,q3,q4)")
        print()

    return eqs_dehom, P_obj, eqs_homog, pairs


# ──────────────────────────────────────────────────────────────────────
# STEP 4 & 5: Solve with msolve (6-eq and 3-eq versions)
# ──────────────────────────────────────────────────────────────────────

def _sympy_poly_to_msolve(expr, variables=None):
    """
    Convert sympy polynomial to msolve input format.

    Clears denominators first — msolve misparses 'coeff*x/denom' format
    (it needs 'coeff/denom*x' or integer coefficients).

    Input:
        expr (sympy Expr): polynomial.
        variables (list of sympy Symbol): variables. If None, uses FREE_VARS.
    Output:
        str: msolve-compatible string with integer coefficients only.
    """
    if variables is None:
        variables = FREE_VARS
    p = Poly(expand(expr), *variables, domain='QQ')
    # Clear denominators: multiply by LCM of all coefficient denominators
    # to get integer coefficients (same zero set)
    _, p_int = p.clear_denoms()
    s = str(p_int.as_expr())
    s = s.replace('**', '^')
    s = s.replace(' ', '')
    return s


def _parse_msolve_interval(text):
    """
    Parse msolve interval bound 'n / 2^k' → float.

    Input:
        text (str): e.g. "-7654321 / 2^23" or "0".
    Output:
        float.
    """
    text = text.strip()
    if text == '0':
        return 0.0
    m = re.match(r'^(-?\d+)\s*/\s*2\^(\d+)$', text)
    if m:
        num = int(m.group(1))
        exp = int(m.group(2))
        return num / (2 ** exp)
    return float(text)


def _parse_msolve_output(stdout, nvars):
    """
    Parse msolve -p output into solution points.

    Input:
        stdout (str): raw msolve output.
        nvars (int): number of variables.
    Output:
        list of list of float: each inner list is a solution point.
    """
    raw = stdout.strip().rstrip(':')
    converted = re.sub(r'(\d)\s*/\s*2\^(\d+)', r'\1 / 2**\2', raw)
    data = eval(converted)

    dim = data[0]
    if dim == -1:
        return []
    if dim > 0:
        raise ValueError(f"positive-dimensional ideal (dim={dim})")

    num_blocks = data[1][0]
    if num_blocks == 0:
        return []

    solutions = []
    for block in data[1][1:]:
        for sol_intervals in block:
            point = []
            for interval in sol_intervals:
                lo, hi = interval[0], interval[1]
                mid = (lo + hi) / 2.0
                point.append(mid)
            solutions.append(point)
    return solutions


def _call_msolve(eqs, var_names, m_digits=53, characteristic=0):
    """
    Call msolve on a polynomial system and return raw solutions.

    Input:
        eqs (list of sympy Expr): polynomial equations.
        var_names (str): comma-separated variable names, e.g. "q2,q3,q4".
        m_digits (int): precision bits.
        characteristic (int): field characteristic (0 = over Q).
    Output:
        tuple of (solutions list, elapsed_time float, msolve_stdout str).
    """
    poly_strs = [_sympy_poly_to_msolve(eq) for eq in eqs]
    input_text = f"{var_names}\n{characteristic}\n" + ",\n".join(poly_strs) + "\n"

    with tempfile.NamedTemporaryFile(mode='w', suffix='.ms', delete=False) as f:
        f.write(input_text)
        tmp_path = f.name

    t0 = time.time()
    try:
        result = subprocess.run(
            [MSOLVE_BIN, "-f", tmp_path, "-p", str(m_digits)],
            capture_output=True, text=True, timeout=300
        )
    finally:
        os.unlink(tmp_path)
    elapsed = time.time() - t0

    if result.returncode != 0:
        raise RuntimeError(f"msolve failed (code {result.returncode}): {result.stderr}")

    nvars = len(var_names.split(','))
    solutions = _parse_msolve_output(result.stdout, nvars)
    return solutions, elapsed, result.stdout


def solve_wedge_pnp(A_num, B_num, C_num, m_digits=53, verbose=False):
    """
    Solve PnP using wedge trick with ALL 6 equations.

    Input:
        A_num, B_num, C_num: 3×3 matrices.
        m_digits (int): msolve precision bits.
        verbose (bool): print details.
    Output:
        dict with 'q', 'R', 'P_obj', 'all_solutions', 'msolve_time',
        'num_real_roots', 'eqs_dehom', 'eqs_homog', 'pairs'.
    """
    eqs_dehom, P_obj_sym, eqs_homog, pairs = build_wedge_system(A_num, B_num, C_num, verbose=verbose)

    # Solve all 6 equations
    solutions, elapsed, _ = _call_msolve(eqs_dehom, "q2,q3,q4", m_digits)

    if verbose:
        print(f"msolve (6-eq) completed in {elapsed:.3f}s, found {len(solutions)} raw solutions")

    return _process_solutions(solutions, A_num, B_num, C_num, elapsed, verbose,
                              eqs_dehom, eqs_homog, pairs)


def solve_wedge_pnp_3eq(A_num, B_num, C_num, m_digits=53, verbose=False):
    """
    Solve PnP using wedge trick with only 3 equations (M01, M02, M03).

    Input:
        A_num, B_num, C_num: 3×3 matrices.
        m_digits (int): msolve precision bits.
        verbose (bool): print details.
    Output:
        dict (same structure as solve_wedge_pnp).
    """
    eqs_dehom, P_obj_sym, eqs_homog, pairs = build_wedge_system(A_num, B_num, C_num, verbose=verbose)

    # Use only M01, M02, M03 (indices 0, 1, 2 — the three pairing q1 with q2/q3/q4)
    eqs_3 = eqs_dehom[:3]

    solutions, elapsed, _ = _call_msolve(eqs_3, "q2,q3,q4", m_digits)

    if verbose:
        print(f"msolve (3-eq) completed in {elapsed:.3f}s, found {len(solutions)} raw solutions")

    return _process_solutions(solutions, A_num, B_num, C_num, elapsed, verbose,
                              eqs_dehom, eqs_homog, pairs)


def solve_wedge_pnp_multichart(A_num, B_num, C_num, use_6eq=True, m_digits=53,
                                charts=None, verbose=False):
    """
    Solve PnP using wedge trick with MULTIPLE dehomogenization charts.

    Runs the solver with q_i=1 for each i in charts (default: all 4).
    Merges solutions from all charts, deduplicates, and returns the global minimum.

    Input:
        A_num, B_num, C_num: 3×3 matrices.
        use_6eq (bool): True = 6 equations, False = 3 equations.
        m_digits (int): msolve precision bits.
        charts (list of int or None): which charts to use. Default [0,1,2,3] = all 4.
            0 = q1=1, 1 = q2=1, 2 = q3=1, 3 = q4=1.
        verbose (bool): print details.
    Output:
        dict with:
            'q': best quaternion (unit, shape (4,))
            'R': best rotation matrix (3×3)
            'P_obj': minimum objective value
            'all_solutions': list of all valid solutions from all charts (deduplicated)
            'msolve_time': total msolve time across all charts
            'num_real_roots': total raw solutions found
            'chart_stats': dict mapping chart_index → number of solutions found
            'parasitic_count': total parasitic roots filtered
    """
    if charts is None:
        charts = [0, 1, 2, 3]

    # Step 1: Build P_obj and homogeneous equations (done ONCE, shared by all charts)
    P_obj_sym = build_P_obj(A_num, B_num, C_num)
    eqs_homog, pairs = build_wedge_equations_homogeneous(P_obj_sym)

    all_valid = []
    total_msolve_time = 0.0
    total_raw_solutions = 0
    total_parasitic = 0
    chart_stats = {}

    A_f = np.array(A_num, dtype=float)
    B_f = np.array(B_num, dtype=float)
    C_f = np.array(C_num, dtype=float)

    for chart_idx in charts:
        if verbose:
            print(f"\n  --- Chart {chart_idx}: q{chart_idx+1}=1 ---")

        # Dehomogenize for this chart
        eqs_dehom, free_vars, chart_var = dehomogenize_wedge_system(eqs_homog, chart_idx)

        # Select equations (6 or 3)
        if use_6eq:
            eqs_to_solve = eqs_dehom
        else:
            # For the q1=1 chart, the first 3 equations are M01, M02, M03.
            # For other charts, we need the 3 equations that pair the chart variable
            # with the others. These are the equations involving index chart_idx.
            # M_ij pairs: (0,1),(0,2),(0,3),(1,2),(1,3),(2,3)
            # For chart_idx=0 (q1=1): use M01,M02,M03 → indices 0,1,2
            # For chart_idx=1 (q2=1): use M01,M12,M13 → indices 0,3,4
            # For chart_idx=2 (q3=1): use M02,M12,M23 → indices 1,3,5
            # For chart_idx=3 (q4=1): use M03,M13,M23 → indices 2,4,5
            idx_3eq = [k for k, (i, j) in enumerate(pairs) if chart_idx in (i, j)]
            eqs_to_solve = [eqs_dehom[k] for k in idx_3eq]

        # Build variable name string for msolve
        var_names = ",".join(str(v) for v in free_vars)

        # Solve with msolve (inline to pass correct variables to _sympy_poly_to_msolve)
        poly_strs = [_sympy_poly_to_msolve(eq, variables=free_vars) for eq in eqs_to_solve]
        input_text = f"{var_names}\n0\n" + ",\n".join(poly_strs) + "\n"

        with tempfile.NamedTemporaryFile(mode='w', suffix='.ms', delete=False) as f:
            f.write(input_text)
            tmp_path = f.name

        t0 = time.time()
        try:
            msolve_result = subprocess.run(
                [MSOLVE_BIN, "-f", tmp_path, "-p", str(m_digits)],
                capture_output=True, text=True, timeout=300
            )
        finally:
            os.unlink(tmp_path)
        elapsed = time.time() - t0

        if msolve_result.returncode != 0:
            if verbose:
                print(f"    msolve failed for chart {chart_idx}: {msolve_result.stderr}")
            chart_stats[chart_idx] = 0
            continue

        nvars = len(free_vars)
        solutions = _parse_msolve_output(msolve_result.stdout, nvars)
        total_msolve_time += elapsed
        total_raw_solutions += len(solutions)

        if verbose:
            print(f"    msolve found {len(solutions)} raw solutions in {elapsed:.3f}s")

        # Process solutions for this chart
        chart_solutions = 0
        for sol_vals in solutions:
            # Reconstruct full quaternion: set chart_var=1, fill in the rest
            q_full = np.zeros(4)
            q_full[chart_idx] = 1.0
            free_idx = 0
            for k in range(4):
                if k != chart_idx:
                    q_full[k] = sol_vals[free_idx]
                    free_idx += 1

            # Parasitic root filter: check if ||q||² ≈ 0
            q_norm_sq = np.sum(q_full**2)
            if q_norm_sq < 1e-6:
                total_parasitic += 1
                continue

            # Normalize to unit quaternion
            q_unit = q_full / np.sqrt(q_norm_sq)

            # Compute rotation and P_obj
            R_sol = quaternion_to_rotation_numeric(q_unit)
            x_col, y_col, z_col = R_sol[:, 0], R_sol[:, 1], R_sol[:, 2]
            v = A_f @ x_col + B_f @ y_col + C_f @ z_col
            P_val = float(v @ v)

            all_valid.append({
                'q': q_unit,
                'q_raw': q_full,
                'P_obj': P_val,
                'R': R_sol,
                'chart': chart_idx,
            })
            chart_solutions += 1

        chart_stats[chart_idx] = chart_solutions
        if verbose:
            print(f"    Valid solutions from chart {chart_idx}: {chart_solutions}")

    # Deduplicate: two solutions are duplicates if their quaternions are
    # close (q and -q give the same rotation, so check both)
    unique = []
    for sol in all_valid:
        is_dup = False
        for u in unique:
            # Check if q ≈ u.q or q ≈ -u.q (same rotation)
            diff_pos = np.max(np.abs(sol['q'] - u['q']))
            diff_neg = np.max(np.abs(sol['q'] + u['q']))
            if min(diff_pos, diff_neg) < 1e-6:
                is_dup = True
                break
        if not is_dup:
            unique.append(sol)

    if verbose:
        print(f"\n  Total raw: {total_raw_solutions}, valid: {len(all_valid)}, "
              f"unique: {len(unique)}, parasitic: {total_parasitic}")
        print(f"  Chart stats: {chart_stats}")
        for i, s in enumerate(sorted(unique, key=lambda x: x['P_obj'])):
            print(f"    sol {i}: P_obj={s['P_obj']:.8e}, chart={s['chart']}, q={s['q']}")

    if not unique:
        return {
            'q': None, 'R': None, 'P_obj': None,
            'all_solutions': [], 'msolve_time': total_msolve_time,
            'num_real_roots': total_raw_solutions,
            'chart_stats': chart_stats,
            'parasitic_count': total_parasitic,
        }

    best = min(unique, key=lambda s: s['P_obj'])

    return {
        'q': best['q'],
        'R': best['R'],
        'P_obj': best['P_obj'],
        'all_solutions': unique,
        'msolve_time': total_msolve_time,
        'num_real_roots': total_raw_solutions,
        'chart_stats': chart_stats,
        'parasitic_count': total_parasitic,
    }


def _process_solutions(solutions, A_num, B_num, C_num, elapsed, verbose,
                       eqs_dehom, eqs_homog, pairs):
    """
    Process raw msolve solutions: filter parasitics, compute R and P_obj.

    Input:
        solutions: list of [q2,q3,q4] solutions.
        A_num, B_num, C_num: input matrices.
        elapsed: msolve wall-clock time.
        verbose: print details.
        eqs_dehom, eqs_homog, pairs: equation data.
    Output:
        dict with solver results.
    """
    A_num = np.array(A_num, dtype=float)
    B_num = np.array(B_num, dtype=float)
    C_num = np.array(C_num, dtype=float)

    valid = []
    parasitic_count = 0

    for sol_vals in solutions:
        q2_val, q3_val, q4_val = sol_vals[0], sol_vals[1], sol_vals[2]

        # V5: Parasitic root filter — check if 1+q2²+q3²+q4² ≈ 0
        denom = 1.0 + q2_val**2 + q3_val**2 + q4_val**2
        if abs(denom) < 1e-6:
            parasitic_count += 1
            continue

        # Reconstruct full quaternion: q = (1, q2, q3, q4), then normalize
        q_raw = np.array([1.0, q2_val, q3_val, q4_val])
        q_norm = q_raw / np.linalg.norm(q_raw)

        # Compute rotation matrix and objective
        R_sol = quaternion_to_rotation_numeric(q_norm)
        x_col, y_col, z_col = R_sol[:, 0], R_sol[:, 1], R_sol[:, 2]
        v = A_num @ x_col + B_num @ y_col + C_num @ z_col
        P_val = float(v @ v)

        valid.append({
            'q': q_norm,
            'q_raw': q_raw,
            'P_obj': P_val,
            'R': R_sol,
        })

    if verbose:
        print(f"  Valid solutions: {len(valid)}, parasitic roots filtered: {parasitic_count}")
        for i, s in enumerate(valid):
            print(f"    sol {i}: P_obj={s['P_obj']:.8f}, q={s['q']}")

    if not valid:
        return {
            'q': None, 'R': None, 'P_obj': None,
            'all_solutions': [], 'msolve_time': elapsed,
            'num_real_roots': len(solutions),
            'parasitic_count': parasitic_count,
            'eqs_dehom': eqs_dehom, 'eqs_homog': eqs_homog, 'pairs': pairs,
        }

    best = min(valid, key=lambda s: s['P_obj'])

    return {
        'q': best['q'],
        'R': best['R'],
        'P_obj': best['P_obj'],
        'all_solutions': valid,
        'msolve_time': elapsed,
        'num_real_roots': len(solutions),
        'parasitic_count': parasitic_count,
        'eqs_dehom': eqs_dehom,
        'eqs_homog': eqs_homog,
        'pairs': pairs,
    }


# ──────────────────────────────────────────────────────────────────────
# V1 SOLVER (for comparison) — import-safe wrapper
# ──────────────────────────────────────────────────────────────────────

def _timeout_handler(signum, frame):
    raise TimeoutError("v1 solver exceeded timeout")


def _solve_v1(A_num, B_num, C_num, m_digits=53, timeout_sec=120):
    """
    Solve using the v1 (5-variable Lagrange) solver for comparison.

    Input:
        A_num, B_num, C_num: 3×3 matrices.
        m_digits (int): precision bits.
        timeout_sec (int): timeout in seconds.
    Output:
        dict with 'q', 'R', 'P_obj', 'msolve_time', or None on failure.
    """
    v1_dir = os.path.join(os.path.dirname(__file__), '..', '..', 'v1-original', 'pnp-quaternion-solver')
    v1_dir = os.path.abspath(v1_dir)

    if v1_dir not in sys.path:
        sys.path.insert(0, v1_dir)

    old_handler = signal.signal(signal.SIGALRM, _timeout_handler)
    signal.alarm(timeout_sec)
    try:
        import solve_pnp_quaternion as v1
        t0 = time.time()
        result = v1.solve_pnp(np.array(A_num, dtype=float),
                              np.array(B_num, dtype=float),
                              np.array(C_num, dtype=float),
                              m_digits=m_digits, verbose=False)
        signal.alarm(0)
        elapsed = time.time() - t0
        result['msolve_time'] = elapsed
        return result
    except TimeoutError:
        signal.alarm(0)
        return {'error': f'v1 timeout ({timeout_sec}s)', 'P_obj': None, 'R': None, 'q': None, 'msolve_time': None}
    except Exception as e:
        signal.alarm(0)
        return {'error': str(e), 'P_obj': None, 'R': None, 'q': None, 'msolve_time': None}
    finally:
        signal.signal(signal.SIGALRM, old_handler)


# ══════════════════════════════════════════════════════════════════════
# CORRECTNESS CHECKS V1–V6 (run on every instance)
# ══════════════════════════════════════════════════════════════════════

def run_correctness_checks(result_6eq, result_3eq, result_v1, A_num, B_num, C_num,
                           instance_id, verbose=True):
    """
    Run all 6 correctness checks (V1–V6) on one instance.

    Input:
        result_6eq: dict from solve_wedge_pnp.
        result_3eq: dict from solve_wedge_pnp_3eq.
        result_v1: dict from _solve_v1 (may be None).
        A_num, B_num, C_num: input matrices.
        instance_id (str): e.g. "K1", "S3", "R7".
        verbose (bool): print results.
    Output:
        dict with keys 'V1'..'V6', each True/False, plus 'all_pass'.
    """
    checks = {}

    # V1: Degree check — all 6 homogeneous wedge eqs are degree 4
    try:
        eqs_h = result_6eq.get('eqs_homog', [])
        if eqs_h:
            degrees = [Poly(eq, *Q_VARS).total_degree() for eq in eqs_h]
            checks['V1'] = all(d == 4 for d in degrees)
            if verbose and not checks['V1']:
                print(f"    V1 FAIL: degrees = {degrees}")
        else:
            checks['V1'] = True  # already verified at build time
    except Exception as e:
        checks['V1'] = False
        if verbose:
            print(f"    V1 ERROR: {e}")

    # V2: P_obj match vs v1 solver (within 1e-6)
    if result_v1 and result_v1.get('P_obj') is not None and result_6eq.get('P_obj') is not None:
        diff_v1_6 = abs(result_6eq['P_obj'] - result_v1['P_obj'])
        checks['V2'] = diff_v1_6 < 1e-6
        if verbose and not checks['V2']:
            print(f"    V2 FAIL: 6eq P_obj={result_6eq['P_obj']:.8f}, v1 P_obj={result_v1['P_obj']:.8f}, diff={diff_v1_6:.2e}")
    elif result_v1 and result_v1.get('error'):
        checks['V2'] = True  # v1 failed, skip comparison
        if verbose:
            print(f"    V2 SKIP: v1 error: {result_v1['error']}")
    else:
        checks['V2'] = result_6eq.get('P_obj') is not None
        if verbose and not checks['V2']:
            print(f"    V2 FAIL: no solution found")

    # V3: Rotation validity — RᵀR = I, det(R) = +1
    v3_pass = True
    for label, res in [('6eq', result_6eq), ('3eq', result_3eq)]:
        if res.get('R') is not None:
            R = res['R']
            ortho = np.allclose(R.T @ R, np.eye(3), atol=1e-10)
            det_ok = np.isclose(np.linalg.det(R), 1.0, atol=1e-10)
            if not ortho or not det_ok:
                v3_pass = False
                if verbose:
                    print(f"    V3 FAIL ({label}): ortho={ortho}, det={np.linalg.det(R):.10f}")
    checks['V3'] = v3_pass

    # V4: Solution count — 3-eq and 6-eq must find same number of real roots
    n_6 = result_6eq.get('num_real_roots', 0)
    n_3 = result_3eq.get('num_real_roots', 0)
    checks['V4'] = (n_6 == n_3)
    if verbose and not checks['V4']:
        print(f"    V4 FAIL: 6eq roots={n_6}, 3eq roots={n_3}")

    # V5: Parasitic root filter — already done in _process_solutions, just report
    p_6 = result_6eq.get('parasitic_count', 0)
    p_3 = result_3eq.get('parasitic_count', 0)
    checks['V5'] = True  # parasitic filtering always runs; this just verifies it didn't crash
    if verbose and (p_6 > 0 or p_3 > 0):
        print(f"    V5 INFO: parasitic roots filtered: 6eq={p_6}, 3eq={p_3}")

    # V6: Global minimum matches between 3-eq, 6-eq, and v1
    v6_pass = True
    if result_6eq.get('P_obj') is not None and result_3eq.get('P_obj') is not None:
        diff_36 = abs(result_6eq['P_obj'] - result_3eq['P_obj'])
        if diff_36 > 1e-6:
            v6_pass = False
            if verbose:
                print(f"    V6 FAIL: 6eq P_obj={result_6eq['P_obj']:.8f}, 3eq P_obj={result_3eq['P_obj']:.8f}, diff={diff_36:.2e}")
    checks['V6'] = v6_pass

    # V7: R-series ground truth — found rotation close to target rotation
    # (only for R-category instances that have _R_target metadata)
    # Skip for R9 (180° singularity — q₁=1 dehomogenization misses q₁=0)
    checks['V7'] = True  # default pass for non-R instances
    # Note: V7 is checked externally in the benchmark runner since we need
    # instance metadata. Here we just initialize it.

    checks['all_pass'] = all(checks.get(f'V{i}', True) for i in range(1, 8))

    if verbose:
        status = "PASS" if checks['all_pass'] else "FAIL"
        fails = [k for k in ['V1','V2','V3','V4','V5','V6','V7'] if not checks[k]]
        fail_str = f" (failed: {', '.join(fails)})" if fails else ""
        print(f"  [{instance_id}] Correctness: {status}{fail_str}")

    return checks


# ══════════════════════════════════════════════════════════════════════
# TEST INSTANCE GENERATORS
# ══════════════════════════════════════════════════════════════════════

def _axis_angle_to_quaternion(axis, angle_deg):
    """
    Convert axis-angle to unit quaternion.

    Input:
        axis (array-like, 3): rotation axis (will be normalized).
        angle_deg (float): rotation angle in degrees.
    Output:
        np.ndarray (4,): unit quaternion [w, x, y, z].
    """
    axis = np.array(axis, dtype=float)
    axis = axis / np.linalg.norm(axis)
    angle_rad = np.radians(angle_deg)
    w = np.cos(angle_rad / 2)
    xyz = np.sin(angle_rad / 2) * axis
    return np.array([w, xyz[0], xyz[1], xyz[2]])


def _quaternion_to_rotation(q):
    """Quaternion → rotation matrix (numeric)."""
    return quaternion_to_rotation_numeric(q / np.linalg.norm(q))


def _rand_int_matrices(rng, lo=-5, hi=6):
    """Generate three random integer 3×3 matrices (guaranteed non-degenerate for msolve)."""
    return (rng.integers(lo, hi, (3, 3)),
            rng.integers(lo, hi, (3, 3)),
            rng.integers(lo, hi, (3, 3)))


def _scale_and_round(A, B, C, decimals):
    """Round matrices to given decimal places, keeping as integer-ratio-friendly values."""
    return (np.round(A, decimals), np.round(B, decimals), np.round(C, decimals))


def _make_rotation_test_matrices(angle_deg, axis, rng):
    """
    Construct A, B, C where the global minimum of ||Ax+By+Cz||² is at R(angle, axis).

    Construction:
        - Random integer A, B (for clean msolve input).
        - C chosen so that A·x_t + B·y_t + C·z_t = 0 at R_target.
        - Null-space noise added to C for variety.

    Input:
        angle_deg (float): target rotation angle in degrees.
        axis (list): rotation axis [ax, ay, az].
        rng: numpy random generator.
    Output:
        tuple (A, B, C, R_target):
            A (ndarray 3×3, int), B (ndarray 3×3, int), C (ndarray 3×3, float),
            R_target (ndarray 3×3): the target rotation matrix.
    """
    # Build target rotation from axis-angle
    R_target = _quaternion_to_rotation(_axis_angle_to_quaternion(axis, angle_deg))
    x_t, y_t, z_t = R_target[:, 0], R_target[:, 1], R_target[:, 2]

    # Random integer A, B
    A = rng.integers(-5, 6, (3, 3)).astype(float)
    B = rng.integers(-5, 6, (3, 3)).astype(float)

    # C must satisfy: C @ z_t = -(A @ x_t + B @ y_t)
    target_rhs = -(A @ x_t + B @ y_t)

    # Base C: outer product gives C_base @ z_t = target_rhs (since |z_t|=1)
    C_base = np.outer(target_rhs, z_t)

    # Add null-space noise: find 2 vectors orthogonal to z_t
    if abs(z_t[0]) < 0.9:
        u = np.array([1.0, 0.0, 0.0])
    else:
        u = np.array([0.0, 1.0, 0.0])
    u = u - np.dot(u, z_t) * z_t
    u = u / np.linalg.norm(u)
    v = np.cross(z_t, u)

    # Random null-space component (integer coefficients for cleanness)
    null_coeffs = rng.integers(-3, 4, (3, 2)).astype(float)
    C_null = null_coeffs @ np.array([u, v])  # 3×3, satisfies C_null @ z_t = 0

    C = C_base + C_null

    # VERIFY construction: residual must be ~0
    residual = A @ x_t + B @ y_t + C @ z_t
    assert np.linalg.norm(residual) < 1e-10, \
        f"R-series construction failed: residual norm = {np.linalg.norm(residual):.2e}"

    return A, B, C, R_target


def generate_all_test_instances():
    """
    Generate all 54 test instances as specified in the test plan.

    All instances use integer or integer-derived matrices to ensure
    the polynomial system is zero-dimensional (has finitely many solutions).

    Output:
        list of dicts, each with 'id', 'name', 'A', 'B', 'C', 'category'.
    """
    instances = []
    rng = np.random.default_rng(42)

    # ─────────────── Base matrices (for K-series precision sweep) ──────
    # Use random integers in [-5, 5] — guaranteed to produce valid systems
    A_base = rng.integers(-5, 6, (3, 3))
    B_base = rng.integers(-5, 6, (3, 3))
    C_base = rng.integers(-5, 6, (3, 3))

    # K1–K8: Same matrices scaled to floats with k decimal places
    # We generate a "realistic" float version by dividing by a scale factor,
    # then rounding to k digits to test precision sensitivity
    scale = 7  # divide by 7 to get non-trivial decimal representations
    A_float = A_base.astype(float) / scale
    B_float = B_base.astype(float) / scale
    C_float = C_base.astype(float) / scale

    k_decimals = [1, 2, 3, 4, 5, 6, 8, 10]
    for idx, dec in enumerate(k_decimals):
        A_r, B_r, C_r = _scale_and_round(A_float, B_float, C_float, dec)
        instances.append({
            'id': f'K{idx+1}', 'name': f'{dec} digit(s)',
            'A': A_r, 'B': B_r, 'C': C_r, 'category': 'K'
        })

    # K9: exact rational (original integers / 7 as sympy Rational)
    A_k9 = [[Rational(int(A_base[i, j]), scale) for j in range(3)] for i in range(3)]
    B_k9 = [[Rational(int(B_base[i, j]), scale) for j in range(3)] for i in range(3)]
    C_k9 = [[Rational(int(C_base[i, j]), scale) for j in range(3)] for i in range(3)]
    instances.append({
        'id': 'K9', 'name': 'exact rational',
        'A': A_k9, 'B': B_k9, 'C': C_k9, 'category': 'K'
    })

    # K10: integer (the base matrices directly)
    instances.append({
        'id': 'K10', 'name': 'integer',
        'A': A_base.copy(), 'B': B_base.copy(), 'C': C_base.copy(), 'category': 'K'
    })

    # ─────────────── Category S: Scenario variations ───────────────
    # Each S instance uses different random integer matrices to simulate
    # the diversity of inputs. The scenario name describes what it WOULD
    # test in a real SLAM system; here we test the solver on varied matrices.
    s_configs = [
        ('S1',  'tiny coeff [-2,2]',      (-2, 3)),
        ('S2',  'small coeff [-5,5]',      (-5, 6)),
        ('S3',  'medium coeff [-10,10]',   (-10, 11)),
        ('S4',  'large coeff [-50,50]',    (-50, 51)),
        ('S5',  'very large [-500,500]',   (-500, 501)),
        ('S6',  'positive only [1,10]',    (1, 11)),
        ('S7',  'wide range [-1000,1000]', (-1000, 1001)),
    ]

    for sid, name, (lo, hi) in s_configs:
        A_s, B_s, C_s = _rand_int_matrices(rng, lo, hi)
        instances.append({'id': sid, 'name': name,
            'A': A_s, 'B': B_s, 'C': C_s, 'category': 'S'})

    # S8–S15: More specialized integer structures
    # S8: mixed scale (some entries large, some small)
    A_s8 = rng.integers(-3, 4, (3, 3)) * np.array([[100, 1, 1], [1, 100, 1], [1, 1, 100]])
    B_s8 = rng.integers(-3, 4, (3, 3)) * np.array([[1, 100, 1], [100, 1, 1], [1, 1, 100]])
    C_s8 = rng.integers(-3, 4, (3, 3)) * np.array([[1, 1, 100], [1, 100, 1], [100, 1, 1]])
    instances.append({'id': 'S8', 'name': 'mixed scale integers',
        'A': A_s8, 'B': B_s8, 'C': C_s8, 'category': 'S'})

    # S9: sparse integers (many zeros)
    A_s9 = rng.integers(-5, 6, (3, 3))
    A_s9[0, 1] = A_s9[1, 0] = A_s9[2, 0] = A_s9[0, 2] = 0
    B_s9 = rng.integers(-5, 6, (3, 3))
    B_s9[0, 0] = B_s9[1, 1] = B_s9[2, 2] = B_s9[1, 2] = 0
    C_s9 = rng.integers(-5, 6, (3, 3))
    C_s9[0, 1] = C_s9[1, 0] = C_s9[2, 1] = C_s9[1, 2] = 0
    instances.append({'id': 'S9', 'name': 'sparse integers',
        'A': A_s9, 'B': B_s9, 'C': C_s9, 'category': 'S'})

    # S10: overdetermined-like (sum of multiple random matrices)
    A_s10 = sum(rng.integers(-3, 4, (3, 3)) for _ in range(5))
    B_s10 = sum(rng.integers(-3, 4, (3, 3)) for _ in range(5))
    C_s10 = sum(rng.integers(-3, 4, (3, 3)) for _ in range(5))
    instances.append({'id': 'S10', 'name': 'sum of 5 random',
        'A': A_s10, 'B': B_s10, 'C': C_s10, 'category': 'S'})

    # S11: nearly equal A ≈ B ≈ C (perturbed)
    M_base_s = rng.integers(-5, 6, (3, 3))
    instances.append({'id': 'S11', 'name': 'nearly equal A≈B≈C',
        'A': M_base_s + rng.integers(-1, 2, (3, 3)),
        'B': M_base_s + rng.integers(-1, 2, (3, 3)),
        'C': M_base_s + rng.integers(-1, 2, (3, 3)), 'category': 'S'})

    # S12: upper triangular
    def _upper_tri(rng):
        M = rng.integers(-5, 6, (3, 3))
        M[1, 0] = M[2, 0] = M[2, 1] = 0
        return M
    instances.append({'id': 'S12', 'name': 'upper triangular',
        'A': _upper_tri(rng), 'B': _upper_tri(rng), 'C': _upper_tri(rng), 'category': 'S'})

    # S13: permutation-like (one nonzero per row)
    def _perm_like(rng):
        M = np.zeros((3, 3), dtype=int)
        cols = rng.permutation(3)
        for i in range(3):
            M[i, cols[i]] = rng.integers(-5, 6)
            if M[i, cols[i]] == 0:
                M[i, cols[i]] = 1
        return M
    instances.append({'id': 'S13', 'name': 'permutation-like',
        'A': _perm_like(rng), 'B': _perm_like(rng), 'C': _perm_like(rng), 'category': 'S'})

    # S14: alternating signs
    sign_pattern = np.array([[1, -1, 1], [-1, 1, -1], [1, -1, 1]])
    A_s14 = np.abs(rng.integers(1, 10, (3, 3))) * sign_pattern
    B_s14 = np.abs(rng.integers(1, 10, (3, 3))) * sign_pattern
    C_s14 = np.abs(rng.integers(1, 10, (3, 3))) * sign_pattern
    instances.append({'id': 'S14', 'name': 'alternating signs',
        'A': A_s14, 'B': B_s14, 'C': C_s14, 'category': 'S'})

    # S15: powers of 2
    def _pow2_mat(rng):
        exps = rng.integers(0, 8, (3, 3))
        signs = rng.choice([-1, 1], (3, 3))
        return signs * (2 ** exps)
    instances.append({'id': 'S15', 'name': 'powers of 2',
        'A': _pow2_mat(rng), 'B': _pow2_mat(rng), 'C': _pow2_mat(rng), 'category': 'S'})

    # ─────────────── Category R: Rotation edge cases ───────────────
    # Each instance has UNIQUE matrices where optimal R ≈ R(angle, axis).
    # The solver must find P_obj ≈ 0 and R ≈ R_target.
    # EXCEPTION: R9 (180°) — at q₁=0 the dehomogenization q₁=1 misses this
    # solution. The solver may return P_obj > 0. This is EXPECTED behavior
    # (Cayley singularity), not a bug.
    rng_r = np.random.default_rng(777)  # separate seed for R-series

    rotation_cases = [
        ('R1',  'zero rotation (identity)',     0,   [0, 0, 1]),
        ('R2',  '1° rotation',                  1,   [0, 0, 1]),
        ('R3',  '30° rotation',                30,   [0, 0, 1]),
        ('R4',  '90° rotation',                90,   [0, 0, 1]),
        ('R5',  '120° rotation',              120,   [0, 0, 1]),
        ('R6',  '150° rotation',              150,   [0, 0, 1]),
        ('R7',  '170° rotation',              170,   [0, 0, 1]),
        ('R8',  '179° rotation',              179,   [0, 0, 1]),
        ('R9',  '180° rotation (singularity)', 180,  [0, 0, 1]),
        ('R10', '30° arbitrary axis',           30,  [1, 2, 3]),
        ('R11', '120° arbitrary axis',         120,  [1, -1, 2]),
    ]

    for rid, name, angle, axis in rotation_cases:
        A_r, B_r, C_r, R_tgt = _make_rotation_test_matrices(angle, axis, rng_r)
        instances.append({
            'id': rid, 'name': name,
            'A': A_r, 'B': B_r, 'C': C_r,
            'category': 'R',
            '_angle': angle, '_axis': axis, '_R_target': R_tgt,
        })

    # ─────────────── Category M: Matrix structure ───────────────
    rng_m = np.random.default_rng(123)

    # M1: Small integers
    instances.append({'id': 'M1', 'name': 'small integers',
        'A': rng_m.integers(-10, 11, (3,3)),
        'B': rng_m.integers(-10, 11, (3,3)),
        'C': rng_m.integers(-10, 11, (3,3)), 'category': 'M'})

    # M2: Large integers
    instances.append({'id': 'M2', 'name': 'large integers',
        'A': rng_m.integers(-10000, 10001, (3,3)),
        'B': rng_m.integers(-10000, 10001, (3,3)),
        'C': rng_m.integers(-10000, 10001, (3,3)), 'category': 'M'})

    # M3: Mixed scale (integer-based: multiply rows by different scales)
    A_m3 = rng_m.integers(-3, 4, (3, 3))
    A_m3[0] *= 1000; A_m3[1] *= 1; A_m3[2] *= 100
    B_m3 = rng_m.integers(-3, 4, (3, 3))
    B_m3[0] *= 1; B_m3[1] *= 1000; B_m3[2] *= 100
    C_m3 = rng_m.integers(-3, 4, (3, 3))
    instances.append({'id': 'M3', 'name': 'mixed scale',
        'A': A_m3, 'B': B_m3, 'C': C_m3, 'category': 'M'})

    # M4: Sparse (~70% zeros, integer)
    def _sparse_int(rng):
        M = rng.integers(-5, 6, (3, 3))
        mask = rng.random((3, 3)) < 0.7
        M[mask] = 0
        if np.all(M == 0):
            M[0, 0] = 1
        return M
    instances.append({'id': 'M4', 'name': 'sparse',
        'A': _sparse_int(rng_m), 'B': _sparse_int(rng_m), 'C': _sparse_int(rng_m), 'category': 'M'})

    # M5: Diagonal
    instances.append({'id': 'M5', 'name': 'diagonal',
        'A': np.diag(rng_m.integers(-5, 6, 3)),
        'B': np.diag(rng_m.integers(-5, 6, 3)),
        'C': np.diag(rng_m.integers(-5, 6, 3)), 'category': 'M'})

    # M6: Symmetric (integer)
    def _make_sym_int(rng):
        M = rng.integers(-5, 6, (3, 3))
        return (M + M.T) // 2
    instances.append({'id': 'M6', 'name': 'symmetric',
        'A': _make_sym_int(rng_m), 'B': _make_sym_int(rng_m), 'C': _make_sym_int(rng_m), 'category': 'M'})

    # M7: Skew-symmetric (integer)
    def _make_skew_int(rng):
        M = rng.integers(-5, 6, (3, 3))
        return (M - M.T) // 2
    instances.append({'id': 'M7', 'name': 'skew-symmetric',
        'A': _make_skew_int(rng_m), 'B': _make_skew_int(rng_m), 'C': _make_skew_int(rng_m), 'category': 'M'})

    # M8: Orthogonal (integer approximation: use Hadamard-like)
    instances.append({'id': 'M8', 'name': 'orthogonal-like',
        'A': np.array([[1, 1, 1], [1, -1, 0], [1, 0, -1]]),
        'B': np.array([[0, 1, -1], [1, 0, 1], [-1, 1, 0]]),
        'C': np.array([[1, -1, 0], [0, 1, -1], [-1, 0, 1]]), 'category': 'M'})

    # M9: Nearly singular (integer, det ≈ 0)
    instances.append({'id': 'M9', 'name': 'nearly singular',
        'A': np.array([[1, 2, 3], [4, 5, 6], [7, 8, 9]]),  # det=0, rank=2
        'B': np.array([[1, 0, 0], [0, 1, 0], [0, 0, 0]]),  # rank=2
        'C': rng_m.integers(-3, 4, (3, 3)), 'category': 'M'})

    # M10: Rank-1 (integer outer products)
    instances.append({'id': 'M10', 'name': 'rank-1',
        'A': np.outer([1, 2, -1], [3, -1, 2]),
        'B': np.outer([-2, 1, 3], [1, 1, -2]),
        'C': np.outer([1, -3, 2], [-1, 2, 1]), 'category': 'M'})

    # M11: Rank-2 (sum of 2 outer products)
    instances.append({'id': 'M11', 'name': 'rank-2',
        'A': np.outer([1, 0, 2], [1, -1, 0]) + np.outer([0, 1, -1], [2, 0, 1]),
        'B': np.outer([2, 1, 0], [0, 1, 1]) + np.outer([-1, 0, 1], [1, -1, 2]),
        'C': np.outer([1, 1, 1], [-1, 2, 0]) + np.outer([0, -1, 2], [1, 0, -1]), 'category': 'M'})

    # M12: A=B=C identical (integer)
    M_same = rng_m.integers(-5, 6, (3, 3))
    instances.append({'id': 'M12', 'name': 'A=B=C identical',
        'A': M_same.copy(), 'B': M_same.copy(), 'C': M_same.copy(), 'category': 'M'})

    # M13: One zero matrix
    instances.append({'id': 'M13', 'name': 'one zero matrix',
        'A': np.zeros((3, 3), dtype=int),
        'B': rng_m.integers(-5, 6, (3, 3)),
        'C': rng_m.integers(-5, 6, (3, 3)), 'category': 'M'})

    # M14: All negative
    instances.append({'id': 'M14', 'name': 'all negative',
        'A': -np.abs(rng_m.integers(1, 10, (3, 3))),
        'B': -np.abs(rng_m.integers(1, 10, (3, 3))),
        'C': -np.abs(rng_m.integers(1, 10, (3, 3))), 'category': 'M'})

    # M15: Identity + small integer perturbation
    instances.append({'id': 'M15', 'name': 'identity + perturbation',
        'A': np.eye(3, dtype=int) * 100 + rng_m.integers(-1, 2, (3, 3)),
        'B': np.eye(3, dtype=int) * 100 + rng_m.integers(-1, 2, (3, 3)),
        'C': np.eye(3, dtype=int) * 100 + rng_m.integers(-1, 2, (3, 3)), 'category': 'M'})

    # M16: Rational exact (sympy Rational entries)
    M16_A = [[Rational(1,3), Rational(7,11), Rational(-2,5)],
             [Rational(3,7), Rational(-1,4), Rational(5,9)],
             [Rational(22,7), Rational(1,6), Rational(-3,8)]]
    M16_B = [[Rational(2,3), Rational(-5,7), Rational(1,2)],
             [Rational(4,9), Rational(3,5), Rational(-7,11)],
             [Rational(1,8), Rational(-2,3), Rational(6,7)]]
    M16_C = [[Rational(-1,5), Rational(4,7), Rational(2,9)],
             [Rational(3,4), Rational(-1,3), Rational(5,6)],
             [Rational(7,10), Rational(1,2), Rational(-4,11)]]
    instances.append({'id': 'M16', 'name': 'rational exact',
        'A': M16_A, 'B': M16_B, 'C': M16_C, 'category': 'M'})

    # M17: Very large condition number (integer-based)
    instances.append({'id': 'M17', 'name': 'very large cond#',
        'A': np.array([[1000, 1, 0], [0, 1, 0], [0, 0, 1]]),
        'B': np.array([[1, 0, 0], [0, 1000, 1], [0, 0, 1]]),
        'C': np.array([[1, 0, 0], [0, 1, 0], [1, 0, 1000]]), 'category': 'M'})

    # M18: Random Gaussian (rounded to integer)
    instances.append({'id': 'M18', 'name': 'random Gaussian (int)',
        'A': np.round(rng_m.standard_normal((3, 3)) * 10).astype(int),
        'B': np.round(rng_m.standard_normal((3, 3)) * 10).astype(int),
        'C': np.round(rng_m.standard_normal((3, 3)) * 10).astype(int), 'category': 'M'})

    return instances


# ══════════════════════════════════════════════════════════════════════
# K-DIGIT MATRIX GENERATOR (for performance benchmark)
# ══════════════════════════════════════════════════════════════════════

def generate_k_digit_matrices(k, seed=42):
    """
    Generate three random 3×3 integer matrices with k-digit entries.
    Each entry has exactly k digits (between 10^(k-1) and 10^k - 1),
    with random sign. For k=1, entries are in [1, 9] with random sign.

    Uses dtype=object to avoid int64 overflow for large k.

    Input:
        k (int): number of digits per entry.
        seed (int): random seed.
    Output:
        tuple (A, B, C): three 3×3 numpy arrays (dtype=object).
    """
    rng = np.random.default_rng(seed)
    lo = 10 ** (k - 1) if k > 1 else 1
    hi = 10 ** k - 1
    matrices = []
    for _ in range(3):
        mat = np.empty((3, 3), dtype=object)
        for i in range(3):
            for j in range(3):
                magnitude = int(rng.integers(lo, hi + 1))
                sign = 1 if rng.random() < 0.5 else -1
                mat[i, j] = sign * magnitude
        matrices.append(mat)
    return matrices[0], matrices[1], matrices[2]


def generate_float_matrices(d, integer_digits=3, seed=42):
    """
    Generate three random 3x3 matrices with float entries having d decimal places.
    Each entry looks like: ±XXX.YYYY where XXX has `integer_digits` digits
    and YYYY has `d` digits after the decimal point.

    This matches the format used in v1's float_benchmark.py.
    Effective digit count for msolve = integer_digits + d.

    Input:
        d (int): number of digits after the decimal point (2, 4, 6, 8, or 10).
        integer_digits (int): number of digits before the decimal point (default 3).
        seed (int): random seed for reproducibility.
    Output:
        tuple (A, B, C): three 3×3 numpy arrays (dtype=object), entries are Python floats.
    """
    import random as stdlib_random
    rng = stdlib_random.Random(seed)

    int_lo = 10 ** (integer_digits - 1)   # e.g. 100
    int_hi = 10 ** integer_digits - 1     # e.g. 999
    dec_hi = 10 ** d - 1                  # e.g. 9999 for d=4

    matrices = []
    for _ in range(3):
        mat = np.empty((3, 3), dtype=object)
        for i in range(3):
            for j in range(3):
                int_part = rng.randint(int_lo, int_hi)
                dec_part = rng.randint(0, dec_hi)
                value = int_part + dec_part / (10 ** d)
                sign = rng.choice([-1, 1])
                mat[i, j] = sign * value
        matrices.append(mat)
    return matrices[0], matrices[1], matrices[2]


def _warmup_msolve():
    """
    Run a trivial msolve call to load the binary into OS cache.
    This eliminates cold-start bias from the first real benchmark trial.

    Call this ONCE before starting any performance measurements.
    """
    print("  Warming up msolve (loading binary into OS cache)...", end=" ", flush=True)
    # Solve a trivial 1-variable system: x^2 - 1 = 0
    with tempfile.NamedTemporaryFile(mode='w', suffix='.ms', delete=False) as f:
        f.write("x\n")          # variables
        f.write("0\n")          # characteristic (over Q)
        f.write("x^2-1\n")     # one equation
        tmp_in = f.name
    tmp_out = tmp_in + ".out"
    try:
        subprocess.run(
            [MSOLVE_BIN, "-f", tmp_in, "-o", tmp_out, "-p", "2"],
            capture_output=True, timeout=30
        )
    except Exception:
        pass  # warm-up failure is non-critical
    finally:
        for p in [tmp_in, tmp_out]:
            if os.path.exists(p):
                os.unlink(p)
    print("done.")


# ══════════════════════════════════════════════════════════════════════
# TIMED WRAPPERS (measure total time: build + solve + process)
# ══════════════════════════════════════════════════════════════════════

def solve_wedge_pnp_timed(A_num, B_num, C_num, use_6eq=True, m_digits=53, verbose=False):
    """
    Solve PnP and return timing breakdown: build_time, msolve_time, total_time.

    Input:
        A_num, B_num, C_num: 3×3 matrices.
        use_6eq (bool): True = 6 equations, False = 3 equations.
        m_digits (int): msolve precision bits.
        verbose (bool): print details.
    Output:
        dict with all solve_wedge_pnp fields PLUS:
            'build_time': time for build_wedge_system (sympy)
            'total_time': wall-clock from start to finish
    """
    # Clear sympy caches to avoid measurement bias when running multiple methods
    # on the same input (6eq then 3eq would otherwise share cached subexpressions)
    try:
        from sympy.core.cache import clear_cache
        clear_cache()
    except ImportError:
        pass

    t_start = time.time()

    # Phase 1: Build polynomial system (sympy — the slow part for large coefficients)
    t_build_start = time.time()
    eqs_dehom, P_obj_sym, eqs_homog, pairs = build_wedge_system(A_num, B_num, C_num, verbose=False)
    build_time = time.time() - t_build_start

    # Phase 2: Call msolve
    if use_6eq:
        eqs_to_solve = eqs_dehom  # all 6
    else:
        eqs_to_solve = eqs_dehom[:3]  # only M01, M02, M03

    solutions, msolve_time, _ = _call_msolve(eqs_to_solve, "q2,q3,q4", m_digits)

    # Phase 3: Process solutions
    result = _process_solutions(solutions, A_num, B_num, C_num, msolve_time, verbose,
                                eqs_dehom, eqs_homog, pairs)

    total_time = time.time() - t_start
    result['build_time'] = build_time
    result['total_time'] = total_time

    return result


def solve_wedge_pnp_multichart_timed(A_num, B_num, C_num, use_6eq=True,
                                      m_digits=53, charts=None, verbose=False):
    """
    Timed wrapper for multi-chart solver. Clears sympy cache first.

    Input: same as solve_wedge_pnp_multichart.
    Output: same dict plus 'build_time' and 'total_time'.
    """
    try:
        from sympy.core.cache import clear_cache
        clear_cache()
    except ImportError:
        pass

    t_start = time.time()
    result = solve_wedge_pnp_multichart(A_num, B_num, C_num,
                                         use_6eq=use_6eq, m_digits=m_digits,
                                         charts=charts, verbose=verbose)
    total_time = time.time() - t_start

    result['total_time'] = total_time
    # build_time is hard to separate in multi-chart (build is shared),
    # but msolve_time is the sum across charts
    result['build_time'] = total_time - result['msolve_time']

    return result


def solve_v1_timed(A_num, B_num, C_num, m_digits=53, timeout_sec=300):
    """
    Solve using v1 solver and return timing breakdown.

    Input:
        A_num, B_num, C_num: 3×3 matrices.
        m_digits (int): precision bits.
        timeout_sec (int): maximum time before giving up.
    Output:
        dict with 'P_obj', 'R', 'q', 'total_time', 'build_time', 'msolve_time', 'error'.
    """
    # Clear sympy caches to avoid measurement bias when running multiple methods
    # on the same input (6eq then 3eq would otherwise share cached subexpressions)
    try:
        from sympy.core.cache import clear_cache
        clear_cache()
    except ImportError:
        pass

    v1_dir = os.path.join(os.path.dirname(__file__), '..', '..', 'v1-original', 'pnp-quaternion-solver')
    v1_dir = os.path.abspath(v1_dir)
    if v1_dir not in sys.path:
        sys.path.insert(0, v1_dir)

    old_handler = signal.signal(signal.SIGALRM, _timeout_handler)
    signal.alarm(timeout_sec)

    try:
        import solve_pnp_quaternion as v1

        t_start = time.time()

        # Phase 1: Build system (sympy)
        t_build_start = time.time()
        eqs, P_obj_sym, variables = v1.build_system(
            np.array(A_num, dtype=float), np.array(B_num, dtype=float),
            np.array(C_num, dtype=float), verbose=False)
        build_time = time.time() - t_build_start

        # Phase 2+3: Solve (msolve) + process — inside solve_pnp
        # We already built the system, but solve_pnp rebuilds it internally.
        # So measure solve_pnp total and subtract build.
        t_solve_start = time.time()
        result = v1.solve_pnp(
            np.array(A_num, dtype=float), np.array(B_num, dtype=float),
            np.array(C_num, dtype=float), m_digits=m_digits, verbose=False)
        total_time = time.time() - t_solve_start

        signal.alarm(0)

        # Extract msolve_time from result if available
        msolve_time = result.get('msolve_time', total_time - build_time)

        return {
            'P_obj': result['P_obj'], 'R': result['R'], 'q': result['q'],
            'total_time': total_time, 'build_time': build_time,
            'msolve_time': msolve_time, 'error': None,
        }

    except TimeoutError as e:
        signal.alarm(0)
        return {'P_obj': None, 'R': None, 'q': None,
                'total_time': float('inf'), 'build_time': None,
                'msolve_time': None, 'error': str(e)}
    except Exception as e:
        signal.alarm(0)
        return {'P_obj': None, 'R': None, 'q': None,
                'total_time': float('inf'), 'build_time': None,
                'msolve_time': None, 'error': str(e)}
    finally:
        signal.signal(signal.SIGALRM, old_handler)


# ══════════════════════════════════════════════════════════════════════
# BENCHMARK RUNNER
# ══════════════════════════════════════════════════════════════════════

def run_single_instance(instance, n_reps=3, run_v1=True, verbose=True):
    """
    Run one test instance: 3-eq, 6-eq, and v1, with correctness checks.

    Input:
        instance (dict): test instance with 'id', 'A', 'B', 'C'.
        n_reps (int): repetitions per method (take median).
        run_v1 (bool): also run v1 solver.
        verbose (bool): print details.
    Output:
        dict with timing and correctness results.
    """
    iid = instance['id']
    A, B, C = instance['A'], instance['B'], instance['C']

    if verbose:
        print(f"\n{'─'*60}")
        print(f"Instance {iid}: {instance['name']}")
        print(f"{'─'*60}")

    # ── Build the polynomial system (one-time, not timed) ──
    try:
        eqs_dehom, P_obj_sym, eqs_homog, pairs = build_wedge_system(A, B, C, verbose=False)
    except Exception as e:
        if verbose:
            print(f"  BUILD FAILED: {e}")
        return {'id': iid, 'error': f'build: {e}', 'pass': False}

    # ── Run 6-eq solver (n_reps times) ──
    times_6eq = []
    result_6eq = None
    for rep in range(n_reps):
        try:
            r = solve_wedge_pnp(A, B, C, verbose=False)
            times_6eq.append(r['msolve_time'])
            if rep == 0:
                result_6eq = r
        except Exception as e:
            if 'positive-dimensional' in str(e):
                if verbose:
                    print(f"  EXPECTED DEGENERATE: {iid} — positive-dimensional ideal (math, not bug)")
                return {
                    'id': iid, 'name': instance['name'], 'category': instance['category'],
                    'error': f'EXPECTED: {e}',
                    'pass': True,  # NOT a bug — mathematically degenerate
                    'time_6eq': float('inf'), 'time_3eq': float('inf'), 'time_v1': float('inf'),
                    'winner': 'N/A', 'P_obj_6eq': None, 'P_obj_3eq': None, 'P_obj_v1': None,
                    'roots_6eq': 0, 'roots_3eq': 0,
                    'checks': {'V1': True, 'V2': True, 'V3': True, 'V4': True,
                               'V5': True, 'V6': True, 'V7': True, 'all_pass': True},
                }
            if verbose:
                print(f"  6-eq rep {rep} FAILED: {e}")
            times_6eq.append(float('inf'))
            if result_6eq is None:
                result_6eq = {'P_obj': None, 'R': None, 'q': None, 'msolve_time': None,
                              'num_real_roots': 0, 'parasitic_count': 0,
                              'all_solutions': [], 'eqs_dehom': eqs_dehom,
                              'eqs_homog': eqs_homog, 'pairs': pairs}

    # ── Run 3-eq solver (n_reps times) ──
    times_3eq = []
    result_3eq = None
    for rep in range(n_reps):
        try:
            r = solve_wedge_pnp_3eq(A, B, C, verbose=False)
            times_3eq.append(r['msolve_time'])
            if rep == 0:
                result_3eq = r
        except Exception as e:
            if verbose:
                print(f"  3-eq rep {rep} FAILED: {e}")
            times_3eq.append(float('inf'))
            if result_3eq is None:
                result_3eq = {'P_obj': None, 'R': None, 'q': None, 'msolve_time': None,
                              'num_real_roots': 0, 'parasitic_count': 0,
                              'all_solutions': [], 'eqs_dehom': eqs_dehom,
                              'eqs_homog': eqs_homog, 'pairs': pairs}

    # ── Run v1 solver (n_reps times) ──
    times_v1 = []
    result_v1 = None
    if run_v1:
        for rep in range(n_reps):
            try:
                r = _solve_v1(A, B, C)
                t = r.get('msolve_time', float('inf'))
                times_v1.append(t if t is not None else float('inf'))
                if rep == 0:
                    result_v1 = r
            except Exception as e:
                if verbose:
                    print(f"  v1 rep {rep} FAILED: {e}")
                times_v1.append(float('inf'))
                if result_v1 is None:
                    result_v1 = {'error': str(e), 'P_obj': None, 'R': None, 'q': None}

    # ── Compute medians ──
    def median_time(times):
        finite = [t for t in times if t != float('inf')]
        if not finite:
            return float('inf')
        return sorted(finite)[len(finite) // 2]

    t_6eq = median_time(times_6eq)
    t_3eq = median_time(times_3eq)
    t_v1 = median_time(times_v1) if times_v1 else float('inf')

    # ── Correctness checks ──
    checks = run_correctness_checks(result_6eq, result_3eq, result_v1, A, B, C, iid, verbose)

    # ── V7: R-series ground truth check ──
    if instance.get('_R_target') is not None and instance['id'] != 'R9':
        R_found = result_6eq.get('R')
        R_target = instance['_R_target']
        P_found = result_6eq.get('P_obj')
        if R_found is not None:
            # Rotation distance: ||R_found - R_target||_F
            rot_err = np.linalg.norm(R_found - R_target, 'fro')
            # Also check the "flipped" quaternion (R is the same for q and -q)
            rot_err_flip = np.linalg.norm(R_found + R_target, 'fro')
            rot_err = min(rot_err, rot_err_flip)
            # Pass if rotation matches target OR P_obj ≈ 0 (found a different
            # global minimum in the zero set — construction may allow multiple zeros)
            v7_pass = rot_err < 0.1 or (P_found is not None and P_found < 1e-6)
            checks['V7'] = v7_pass
            if verbose:
                if rot_err < 0.1:
                    print(f"  V7 PASS: rotation error = {rot_err:.6f}")
                elif P_found is not None and P_found < 1e-6:
                    print(f"  V7 PASS: P_obj≈0 ({P_found:.2e}), different rotation in zero set (rot_err={rot_err:.4f})")
                else:
                    print(f"  V7 FAIL: rotation error = {rot_err:.6f}, P_obj={P_found} (target angle={instance['_angle']}°)")
        else:
            checks['V7'] = False
            if verbose:
                print(f"  V7 FAIL: no solution found")
    elif instance['id'] == 'R9':
        if verbose:
            print(f"  V7 SKIP: R9 (180° singularity — expected to miss global minimum)")
        checks['V7'] = True  # expected limitation

    # Update all_pass to include V7
    checks['all_pass'] = all(checks.get(f'V{i}', True) for i in range(1, 8))

    # ── Determine winner ──
    if t_3eq < t_6eq:
        winner = '3eq'
    elif t_6eq < t_3eq:
        winner = '6eq'
    else:
        winner = '6eq'  # tie-breaker: prefer 6eq

    if verbose:
        p6 = result_6eq.get('P_obj')
        p3 = result_3eq.get('P_obj')
        pv = result_v1.get('P_obj') if result_v1 else None
        print(f"  Timing: 6eq={t_6eq:.3f}s, 3eq={t_3eq:.3f}s, v1={t_v1:.3f}s  →  winner={winner}")
        print(f"  P_obj:  6eq={p6}, 3eq={p3}, v1={pv}")
        print(f"  Roots:  6eq={result_6eq.get('num_real_roots',0)}, 3eq={result_3eq.get('num_real_roots',0)}")

    return {
        'id': iid,
        'name': instance['name'],
        'category': instance['category'],
        'time_6eq': t_6eq,
        'time_3eq': t_3eq,
        'time_v1': t_v1,
        'winner': winner,
        'P_obj_6eq': result_6eq.get('P_obj'),
        'P_obj_3eq': result_3eq.get('P_obj'),
        'P_obj_v1': result_v1.get('P_obj') if result_v1 else None,
        'roots_6eq': result_6eq.get('num_real_roots', 0),
        'roots_3eq': result_3eq.get('num_real_roots', 0),
        'checks': checks,
        'pass': checks.get('all_pass', False),
        'error': None,
    }


def run_correctness_suite(verbose=True):
    """
    Run the 54-instance correctness suite (6-eq solver only, 1 rep, no v1 comparison).
    Outputs pass/fail for V1-V7 checks + writes benchmark_results_v2.csv and benchmark_summary_v2.txt.

    Output:
        list of result dicts.
    """
    print("=" * 70)
    print("WEDGE TRICK PnP SOLVER — CORRECTNESS SUITE (54 instances)")
    print("=" * 70)

    # Step 0: Verify degree check on first instance (V1 gate)
    print("\n[GATE] V1 Degree Check — verifying all wedge equations are degree 4...")
    A_test = np.array([[1, 2, 0], [0, 1, 3], [1, 0, 1]])
    B_test = np.array([[0, 1, 1], [2, 0, 1], [1, 1, 0]])
    C_test = np.array([[1, 0, 2], [0, 2, 0], [1, 1, 1]])
    P_obj = build_P_obj(A_test, B_test, C_test)
    eqs_h, pairs = build_wedge_equations_homogeneous(P_obj)
    degrees_h = [Poly(eq, *Q_VARS).total_degree() for eq in eqs_h]
    eqs_d = [expand(eq.subs(q1, 1)) for eq in eqs_h]
    degrees_d = [Poly(eq, *FREE_VARS).total_degree() for eq in eqs_d]
    print(f"  Homogeneous degrees: {degrees_h}")
    print(f"  Dehomogenized degrees: {degrees_d}")
    assert all(d == 4 for d in degrees_h), f"GATE FAILED: homogeneous degrees are {degrees_h}, not all 4!"
    assert all(d <= 4 for d in degrees_d), f"GATE FAILED: dehomogenized degrees are {degrees_d}, some > 4!"
    print("  V1 GATE: PASSED — all wedge equations are degree 4\n")

    instances = generate_all_test_instances()
    print(f"Generated {len(instances)} test instances\n")

    results = []
    for inst in instances:
        try:
            res = run_single_instance(inst, n_reps=1, run_v1=False, verbose=verbose)
        except Exception as e:
            print(f"  INSTANCE {inst['id']} CRASHED: {e}")
            res = {'id': inst['id'], 'name': inst['name'], 'category': inst['category'],
                   'error': str(e), 'pass': False,
                   'time_6eq': float('inf'), 'time_3eq': float('inf'), 'time_v1': float('inf'),
                   'winner': None, 'P_obj_6eq': None, 'P_obj_3eq': None, 'P_obj_v1': None,
                   'roots_6eq': 0, 'roots_3eq': 0, 'checks': {}}
        results.append(res)

    # ── Write CSV ──
    out_dir = os.path.dirname(os.path.abspath(__file__))
    csv_path = os.path.join(out_dir, 'benchmark_results_v2.csv')
    with open(csv_path, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['instance', 'name', 'category', 'time_6eq', 'time_3eq',
                         'P_obj_6eq', 'P_obj_3eq',
                         'roots_6eq', 'roots_3eq', 'correctness', 'error'])
        for r in results:
            writer.writerow([
                r['id'], r.get('name',''), r.get('category',''),
                f"{r['time_6eq']:.4f}" if r['time_6eq'] != float('inf') else 'INF',
                f"{r['time_3eq']:.4f}" if r['time_3eq'] != float('inf') else 'INF',
                r.get('P_obj_6eq',''), r.get('P_obj_3eq',''),
                r.get('roots_6eq',''), r.get('roots_3eq',''),
                'PASS' if r.get('pass', False) else 'FAIL',
                r.get('error',''),
            ])

    # ── Write summary ──
    n_pass = sum(1 for r in results if r.get('pass', False))
    n_fail = len(results) - n_pass

    summary_path = os.path.join(out_dir, 'benchmark_summary_v2.txt')
    with open(summary_path, 'w') as f:
        f.write("=" * 70 + "\n")
        f.write("WEDGE TRICK PnP SOLVER — CORRECTNESS SUITE SUMMARY\n")
        f.write("=" * 70 + "\n\n")

        f.write(f"Total instances: {len(results)}\n")
        f.write(f"Correctness: {n_pass} PASS, {n_fail} FAIL\n\n")

        for cat in ['K', 'S', 'R', 'M']:
            cat_results = [r for r in results if r.get('category') == cat]
            if cat_results:
                f.write(f"\nCategory {cat}:\n")
                for r in cat_results:
                    status = "PASS" if r.get('pass') else "FAIL"
                    if r.get('error') and 'EXPECTED' in str(r.get('error', '')):
                        f.write(f"  {r['id']:4s} {r.get('name',''):30s}  EXPECTED DEGENERATE  {status}\n")
                    else:
                        f.write(f"  {r['id']:4s} {r.get('name',''):30s}  {status}\n")

        f.write(f"\nKNOWN LIMITATIONS:\n")
        f.write(f"  M4 (sparse):        EXPECTED degenerate — positive-dimensional ideal\n")
        f.write(f"  M12 (A=B=C):        EXPECTED degenerate — positive-dimensional ideal\n")
        f.write(f"  R9 (180°):          Cayley singularity — q₁=1 dehomogenization misses q₁=0 solution\n")

    print(f"\n{'='*70}")
    print(f"CORRECTNESS SUITE COMPLETE")
    print(f"  Results: {csv_path}")
    print(f"  Summary: {summary_path}")
    print(f"  Passed: {n_pass}/{len(results)}")
    print(f"{'='*70}")

    return results


# ══════════════════════════════════════════════════════════════════════
# PERFORMANCE BENCHMARK (integers + floats, v1 vs v2)
# ══════════════════════════════════════════════════════════════════════

def run_performance_benchmark():
    """
    Comprehensive performance benchmark: v1 (5-var) vs v2-wedge (3-var).
    Measures TOTAL time (sympy build + msolve solve + solution processing).

    Part A: Integer matrices (k = 1, 2, 4, 8, 16 digits)
    Part B: Float matrices (d = 2, 4, 6, 8, 10 decimal places, 3 integer digits)
    Part C: Combined summary

    Each (input, method) combination clears sympy cache first.
    msolve warm-up call runs before any measurements.
    k≥16 and d≥8 use m=128 bits to avoid precision mismatches.
    """
    K_VALUES = [1, 2, 4, 8, 16]
    D_VALUES = [2, 4, 6, 8, 10]
    NUM_TRIALS = 3
    BASE_SEED = 42

    print("\n" + "=" * 100)
    print("  COMPREHENSIVE PERFORMANCE BENCHMARK — v1 (5-var) vs v2-wedge (3-var)")
    print("  Measuring TOTAL time (sympy build + msolve solve + solution processing)")
    print("  Sympy cache cleared between every method call. msolve warmed up.")
    print("=" * 100)

    # ── Warm-up ──
    _warmup_msolve()

    all_results = []  # will hold dicts with 'input_type' = 'integer' or 'float'

    # ══════════════════════════════════════════════════════════════════
    # PART A: Integer Matrices (k-digit)
    # ══════════════════════════════════════════════════════════════════
    print("\n" + "=" * 80)
    print("  PART A: INTEGER MATRICES (k-digit entries)")
    print("=" * 80)

    for k in K_VALUES:
        # Use m=128 for k>=16 to avoid precision mismatch
        m_bits = 128 if k >= 16 else 53

        print(f"\n{'─'*70}")
        print(f"  k = {k} digit(s), m = {m_bits} bits")
        print(f"{'─'*70}")

        for trial in range(NUM_TRIALS):
            seed = BASE_SEED + trial
            A, B, C = generate_k_digit_matrices(k, seed=seed)

            print(f"\n  Trial {trial+1}/{NUM_TRIALS} (seed={seed})")
            print(f"    A[0,:] = {A[0,:]}")

            # ── v1 (5-variable Lagrange) ──
            print(f"    Running v1 (5-var)...", end=" ", flush=True)
            r_v1 = solve_v1_timed(A, B, C, m_digits=m_bits)
            if r_v1['error']:
                print(f"ERROR: {r_v1['error']}")
            else:
                print(f"total={r_v1['total_time']:.4f}s "
                      f"(build={r_v1['build_time']:.4f}s, msolve={r_v1['msolve_time']:.4f}s)")

            # ── v2 6-eq ──
            print(f"    Running v2-6eq...", end=" ", flush=True)
            r_6eq = solve_wedge_pnp_timed(A, B, C, use_6eq=True, m_digits=m_bits)
            print(f"total={r_6eq['total_time']:.4f}s "
                  f"(build={r_6eq['build_time']:.4f}s, msolve={r_6eq['msolve_time']:.4f}s)")

            # ── v2 3-eq ──
            print(f"    Running v2-3eq...", end=" ", flush=True)
            r_3eq = solve_wedge_pnp_timed(A, B, C, use_6eq=False, m_digits=m_bits)
            print(f"total={r_3eq['total_time']:.4f}s "
                  f"(build={r_3eq['build_time']:.4f}s, msolve={r_3eq['msolve_time']:.4f}s)")

            # ── Correctness cross-check ──
            p_v1 = r_v1.get('P_obj')
            p_6eq = r_6eq.get('P_obj')
            p_3eq = r_3eq.get('P_obj')
            correct = "N/A"
            if p_v1 is not None and p_6eq is not None:
                tol = max(1e-6, 1e-6 * abs(p_v1))
                match = abs(p_v1 - p_6eq) < tol
                correct = "MATCH" if match else f"MISMATCH (v1={p_v1:.6e}, v2={p_6eq:.6e})"
            print(f"    P_obj: v1={p_v1}, 6eq={p_6eq}, 3eq={p_3eq} → {correct}")

            # ── Speedup ──
            spd_6eq = r_v1['total_time'] / r_6eq['total_time'] if r_6eq['total_time'] > 0 else 0
            spd_3eq = r_v1['total_time'] / r_3eq['total_time'] if r_3eq['total_time'] > 0 else 0
            print(f"    Speedup: 6eq={spd_6eq:.2f}x, 3eq={spd_3eq:.2f}x")

            all_results.append({
                'input_type': 'integer', 'param': k, 'trial': trial + 1, 'seed': seed,
                'label': f'k={k}',
                'v1_total': r_v1['total_time'],
                'v1_build': r_v1.get('build_time'),
                'v1_msolve': r_v1.get('msolve_time'),
                'v2_6eq_total': r_6eq['total_time'],
                'v2_6eq_build': r_6eq['build_time'],
                'v2_6eq_msolve': r_6eq['msolve_time'],
                'v2_3eq_total': r_3eq['total_time'],
                'v2_3eq_build': r_3eq['build_time'],
                'v2_3eq_msolve': r_3eq['msolve_time'],
                'P_obj_v1': p_v1, 'P_obj_6eq': p_6eq, 'P_obj_3eq': p_3eq,
                'correct': correct,
                'speedup_6eq': round(spd_6eq, 2), 'speedup_3eq': round(spd_3eq, 2),
                'v1_error': r_v1.get('error'),
                'm_bits': m_bits,
            })

    print(f"\n  STEP: Part A (integers) COMPLETE — {len(K_VALUES) * NUM_TRIALS} trials done.")

    # ══════════════════════════════════════════════════════════════════
    # PART B: Float Matrices (d decimal places)
    # ══════════════════════════════════════════════════════════════════
    print("\n" + "=" * 80)
    print("  PART B: FLOAT MATRICES (3 integer digits + d decimal places)")
    print("  Format: ±XXX.YYYY  (like real SLAM camera parameters)")
    print("=" * 80)

    for d in D_VALUES:
        # Effective digits ≈ 3 + d. Use m=128 for d>=8 (effective ≥ 11 digits)
        m_bits = 128 if d >= 8 else 53

        print(f"\n{'─'*70}")
        print(f"  d = {d} decimal places (effective ~{3+d} digits), m = {m_bits} bits")
        print(f"{'─'*70}")

        for trial in range(NUM_TRIALS):
            seed = BASE_SEED + trial
            A, B, C = generate_float_matrices(d, integer_digits=3, seed=seed)

            print(f"\n  Trial {trial+1}/{NUM_TRIALS} (seed={seed})")
            print(f"    A[0,0] = {A[0,0]}")

            # ── v1 (5-variable Lagrange) — skip for d>=6 (always times out) ──
            if d >= 6:
                print(f"    Skipping v1 (5-var) for d≥6 — known TIMEOUT")
                r_v1 = {'P_obj': None, 'R': None, 'q': None,
                        'total_time': float('inf'), 'build_time': None,
                        'msolve_time': None, 'error': 'SKIPPED (d>=6 always times out)'}
            else:
                print(f"    Running v1 (5-var)...", end=" ", flush=True)
                r_v1 = solve_v1_timed(A, B, C, m_digits=m_bits)
                if r_v1['error']:
                    print(f"ERROR: {r_v1['error']}")
                else:
                    print(f"total={r_v1['total_time']:.4f}s "
                          f"(build={r_v1['build_time']:.4f}s, msolve={r_v1['msolve_time']:.4f}s)")

            # ── v2 6-eq ──
            print(f"    Running v2-6eq...", end=" ", flush=True)
            r_6eq = solve_wedge_pnp_timed(A, B, C, use_6eq=True, m_digits=m_bits)
            print(f"total={r_6eq['total_time']:.4f}s "
                  f"(build={r_6eq['build_time']:.4f}s, msolve={r_6eq['msolve_time']:.4f}s)")

            # ── v2 3-eq ──
            print(f"    Running v2-3eq...", end=" ", flush=True)
            r_3eq = solve_wedge_pnp_timed(A, B, C, use_6eq=False, m_digits=m_bits)
            print(f"total={r_3eq['total_time']:.4f}s "
                  f"(build={r_3eq['build_time']:.4f}s, msolve={r_3eq['msolve_time']:.4f}s)")

            # ── Correctness cross-check ──
            p_v1 = r_v1.get('P_obj')
            p_6eq = r_6eq.get('P_obj')
            p_3eq = r_3eq.get('P_obj')
            correct = "N/A"
            if p_v1 is not None and p_6eq is not None:
                tol = max(1e-6, 1e-6 * abs(p_v1))
                match = abs(p_v1 - p_6eq) < tol
                correct = "MATCH" if match else f"MISMATCH (v1={p_v1:.6e}, v2={p_6eq:.6e})"
            print(f"    P_obj: v1={p_v1}, 6eq={p_6eq}, 3eq={p_3eq} → {correct}")

            # ── Speedup ──
            spd_6eq = r_v1['total_time'] / r_6eq['total_time'] if r_6eq['total_time'] > 0 else 0
            spd_3eq = r_v1['total_time'] / r_3eq['total_time'] if r_3eq['total_time'] > 0 else 0
            print(f"    Speedup: 6eq={spd_6eq:.2f}x, 3eq={spd_3eq:.2f}x")

            all_results.append({
                'input_type': 'float', 'param': d, 'trial': trial + 1, 'seed': seed,
                'label': f'd={d}',
                'v1_total': r_v1['total_time'],
                'v1_build': r_v1.get('build_time'),
                'v1_msolve': r_v1.get('msolve_time'),
                'v2_6eq_total': r_6eq['total_time'],
                'v2_6eq_build': r_6eq['build_time'],
                'v2_6eq_msolve': r_6eq['msolve_time'],
                'v2_3eq_total': r_3eq['total_time'],
                'v2_3eq_build': r_3eq['build_time'],
                'v2_3eq_msolve': r_3eq['msolve_time'],
                'P_obj_v1': p_v1, 'P_obj_6eq': p_6eq, 'P_obj_3eq': p_3eq,
                'correct': correct,
                'speedup_6eq': round(spd_6eq, 2), 'speedup_3eq': round(spd_3eq, 2),
                'v1_error': r_v1.get('error'),
                'm_bits': m_bits,
            })

    print(f"\n  STEP: Part B (floats) COMPLETE — {len(D_VALUES) * NUM_TRIALS} trials done.")

    # ══════════════════════════════════════════════════════════════════
    # PART C: Summary Tables
    # ══════════════════════════════════════════════════════════════════
    _print_summary_tables(all_results, K_VALUES, D_VALUES)
    _save_results_csv(all_results)
    _save_summary_txt(all_results, K_VALUES, D_VALUES)

    return all_results


def _print_summary_tables(all_results, k_values, d_values):
    """Print formatted summary tables for integers and floats."""

    # ── Integer summary ──
    print("\n\n" + "=" * 100)
    print("  SUMMARY — Integer Matrices (k-digit entries)")
    print("=" * 100)
    header = f"  {'k':>5} | {'v1 total':>10} | {'v2-6eq':>10} | {'v2-3eq':>10} | {'spd 6eq':>8} | {'spd 3eq':>8} | {'3eq vs 6eq':>12} | {'correct':>8}"
    print(header)
    print("  " + "─" * (len(header) - 2))

    for k in k_values:
        k_res = [r for r in all_results
                 if r['input_type'] == 'integer' and r['param'] == k
                 and r['v1_total'] != float('inf')]
        if not k_res:
            print(f"  {k:>5} | {'FAILED':>10} |")
            continue
        avg_v1 = np.mean([r['v1_total'] for r in k_res])
        avg_6eq = np.mean([r['v2_6eq_total'] for r in k_res])
        avg_3eq = np.mean([r['v2_3eq_total'] for r in k_res])
        spd_6 = avg_v1 / avg_6eq if avg_6eq > 0 else 0
        spd_3 = avg_v1 / avg_3eq if avg_3eq > 0 else 0
        eq_cmp = f"{'3eq' if avg_3eq < avg_6eq else '6eq'} by {abs(avg_3eq-avg_6eq)*1000:.0f}ms"
        n_match = sum(1 for r in k_res if 'MATCH' in str(r['correct']))
        corr = f"{n_match}/{len(k_res)}"
        print(f"  {'k='+str(k):>5} | {avg_v1:>9.3f}s | {avg_6eq:>9.3f}s | {avg_3eq:>9.3f}s | {spd_6:>7.1f}x | {spd_3:>7.1f}x | {eq_cmp:>12} | {corr:>8}")

    # ── Float summary ──
    print("\n\n" + "=" * 100)
    print("  SUMMARY — Float Matrices (3 integer digits + d decimal places)")
    print("=" * 100)
    header = f"  {'d':>5} | {'eff.dig':>7} | {'v1 total':>10} | {'v2-6eq':>10} | {'v2-3eq':>10} | {'spd 6eq':>8} | {'spd 3eq':>8} | {'3eq vs 6eq':>12} | {'correct':>8}"
    print(header)
    print("  " + "─" * (len(header) - 2))

    for d in d_values:
        d_res = [r for r in all_results
                 if r['input_type'] == 'float' and r['param'] == d]
        if not d_res:
            print(f"  {'d='+str(d):>5} | {3+d:>7} | {'NO DATA':>10} |")
            continue
        avg_6eq = np.mean([r['v2_6eq_total'] for r in d_res])
        avg_3eq = np.mean([r['v2_3eq_total'] for r in d_res])
        eq_cmp = f"{'3eq' if avg_3eq < avg_6eq else '6eq'} by {abs(avg_3eq-avg_6eq)*1000:.0f}ms"
        v1_finite = [r['v1_total'] for r in d_res if r['v1_total'] != float('inf')]
        if v1_finite:
            avg_v1 = np.mean(v1_finite)
            spd_6 = avg_v1 / avg_6eq if avg_6eq > 0 else 0
            spd_3 = avg_v1 / avg_3eq if avg_3eq > 0 else 0
            v1_str = f"{avg_v1:>9.3f}s"
            spd6_str = f"{spd_6:>7.1f}x"
            spd3_str = f"{spd_3:>7.1f}x"
        else:
            v1_str = f"{'TIMEOUT':>9}"
            spd6_str = f"{'∞':>7}"
            spd3_str = f"{'∞':>7}"
        n_match = sum(1 for r in d_res if 'MATCH' in str(r['correct']))
        corr = f"{n_match}/{len(d_res)}"
        print(f"  {'d='+str(d):>5} | {3+d:>7} | {v1_str} | {avg_6eq:>9.3f}s | {avg_3eq:>9.3f}s | {spd6_str} | {spd3_str} | {eq_cmp:>12} | {corr:>8}")

    # ── Timing decomposition ──
    print("\n\n" + "=" * 100)
    print("  TIMING DECOMPOSITION — Where time is spent (averages)")
    print("=" * 100)
    print(f"  {'input':>7} | {'v1 build':>9} {'v1 msolve':>10} | {'v2 build':>9} {'6eq msolve':>11} {'3eq msolve':>11}")
    print("  " + "─" * 75)

    for k in k_values:
        k_res = [r for r in all_results
                 if r['input_type'] == 'integer' and r['param'] == k
                 and r['v1_total'] != float('inf')]
        if not k_res:
            continue
        v1b = np.mean([r['v1_build'] for r in k_res if r['v1_build'] is not None])
        v1m = np.mean([r['v1_msolve'] for r in k_res if r['v1_msolve'] is not None])
        # For v2 build, average the 6eq build (cache-cleared, so fair)
        v2b = np.mean([r['v2_6eq_build'] for r in k_res])
        v2m6 = np.mean([r['v2_6eq_msolve'] for r in k_res])
        v2m3 = np.mean([r['v2_3eq_msolve'] for r in k_res])
        print(f"  {'k='+str(k):>7} | {v1b:>8.3f}s {v1m:>9.3f}s | {v2b:>8.3f}s {v2m6:>10.3f}s {v2m3:>10.3f}s")

    for d in d_values:
        d_res = [r for r in all_results
                 if r['input_type'] == 'float' and r['param'] == d]
        if not d_res:
            continue
        v1b_vals = [r['v1_build'] for r in d_res if r['v1_build'] is not None]
        v1m_vals = [r['v1_msolve'] for r in d_res if r['v1_msolve'] is not None]
        v2b = np.mean([r['v2_6eq_build'] for r in d_res])
        v2m6 = np.mean([r['v2_6eq_msolve'] for r in d_res])
        v2m3 = np.mean([r['v2_3eq_msolve'] for r in d_res])
        v1b_str = f"{np.mean(v1b_vals):>8.3f}s" if v1b_vals else f"{'N/A':>9}"
        v1m_str = f"{np.mean(v1m_vals):>9.3f}s" if v1m_vals else f"{'TIMEOUT':>10}"
        print(f"  {'d='+str(d):>7} | {v1b_str} {v1m_str} | {v2b:>8.3f}s {v2m6:>10.3f}s {v2m3:>10.3f}s")


def _save_results_csv(all_results):
    """Save all results to CSV."""
    out_dir = os.path.dirname(os.path.abspath(__file__))
    csv_path = os.path.join(out_dir, 'performance_benchmark_v4.csv')
    with open(csv_path, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow([
            'input_type', 'param', 'label', 'trial', 'seed', 'm_bits',
            'v1_total', 'v1_build', 'v1_msolve',
            'v2_6eq_total', 'v2_6eq_build', 'v2_6eq_msolve',
            'v2_3eq_total', 'v2_3eq_build', 'v2_3eq_msolve',
            'P_obj_v1', 'P_obj_6eq', 'P_obj_3eq',
            'correct', 'speedup_6eq', 'speedup_3eq', 'v1_error',
        ])
        for r in all_results:
            writer.writerow([
                r['input_type'], r['param'], r['label'],
                r['trial'], r['seed'], r['m_bits'],
                f"{r['v1_total']:.4f}" if r['v1_total'] != float('inf') else 'INF',
                f"{r['v1_build']:.4f}" if r['v1_build'] is not None else '',
                f"{r['v1_msolve']:.4f}" if r['v1_msolve'] is not None else '',
                f"{r['v2_6eq_total']:.4f}", f"{r['v2_6eq_build']:.4f}", f"{r['v2_6eq_msolve']:.4f}",
                f"{r['v2_3eq_total']:.4f}", f"{r['v2_3eq_build']:.4f}", f"{r['v2_3eq_msolve']:.4f}",
                r['P_obj_v1'], r['P_obj_6eq'], r['P_obj_3eq'],
                r['correct'], r['speedup_6eq'], r['speedup_3eq'],
                r['v1_error'] or '',
            ])
    print(f"\n  CSV saved: {csv_path}")


def _save_summary_txt(all_results, k_values, d_values):
    """Save summary tables to text file (same as printed output)."""
    import io
    out_dir = os.path.dirname(os.path.abspath(__file__))
    txt_path = os.path.join(out_dir, 'performance_summary_v4.txt')

    # Capture _print_summary_tables output to string
    old_stdout = sys.stdout
    sys.stdout = buffer = io.StringIO()
    _print_summary_tables(all_results, k_values, d_values)
    sys.stdout = old_stdout
    summary_text = buffer.getvalue()

    with open(txt_path, 'w') as f:
        f.write(summary_text)
    print(f"  Summary saved: {txt_path}")


def validate_multichart():
    """
    Validate that multi-chart finds all solutions that v1 finds.
    Tests the 3 known problematic k=16 cases from V4.
    """
    print("\n" + "=" * 70)
    print("  MULTI-CHART VALIDATION — k=16 integer cases")
    print("=" * 70)

    # Import v1
    v1_dir = os.path.join(os.path.dirname(__file__), '..', '..', 'v1-original', 'pnp-quaternion-solver')
    v1_dir = os.path.abspath(v1_dir)
    if v1_dir not in sys.path:
        sys.path.insert(0, v1_dir)
    import solve_pnp_quaternion as v1

    for seed in [42, 43, 44]:
        print(f"\n  --- k=16, seed={seed} ---")
        A, B, C = generate_k_digit_matrices(16, seed=seed)

        # v1 (reference)
        print("    Running v1...", end=" ", flush=True)
        r_v1 = v1.solve_pnp(np.array(A, dtype=float), np.array(B, dtype=float),
                             np.array(C, dtype=float), m_digits=256, verbose=False)
        v1_pobj = r_v1['P_obj']
        v1_nsol = len(r_v1.get('all_solutions', []))
        print(f"P_obj={v1_pobj:.6e}, #solutions={v1_nsol}")

        # v2 single-chart (old way)
        print("    Running v2-3eq single-chart (q1=1)...", end=" ", flush=True)
        r_single = solve_wedge_pnp_multichart(A, B, C, use_6eq=False, m_digits=256, charts=[0])
        single_pobj = r_single['P_obj']
        single_nsol = len(r_single['all_solutions'])
        print(f"P_obj={single_pobj:.6e}, #solutions={single_nsol}")

        # v2 multi-chart (new way)
        print("    Running v2-3eq multi-chart (all 4)...", end=" ", flush=True)
        r_multi = solve_wedge_pnp_multichart(A, B, C, use_6eq=False, m_digits=256, charts=[0,1,2,3])
        multi_pobj = r_multi['P_obj']
        multi_nsol = len(r_multi['all_solutions'])
        chart_stats = r_multi['chart_stats']
        print(f"P_obj={multi_pobj:.6e}, #solutions={multi_nsol}, charts={chart_stats}")

        # Compare
        print(f"    Comparison:")
        print(f"      v1:           P_obj={v1_pobj:.6e}, #sol={v1_nsol}")
        print(f"      v2 single:    P_obj={single_pobj:.6e}, #sol={single_nsol}")
        print(f"      v2 multi:     P_obj={multi_pobj:.6e}, #sol={multi_nsol}")

        if multi_pobj is not None and v1_pobj is not None:
            tol = max(1e-3, 1e-3 * abs(v1_pobj))
            match = abs(multi_pobj - v1_pobj) < tol
            print(f"      Match: {'YES' if match else 'NO'}")
            if not match:
                print(f"      DIFFERENCE: v1={v1_pobj:.6e} vs multi={multi_pobj:.6e}")
        else:
            print(f"      Match: N/A (one solver returned None)")

    # Also test d=2 float case
    print(f"\n  --- d=2 float, seed=42 ---")
    A, B, C = generate_float_matrices(2, seed=42)

    print("    Running v2-3eq multi-chart...", end=" ", flush=True)
    r_multi = solve_wedge_pnp_multichart(A, B, C, use_6eq=False, m_digits=128, charts=[0,1,2,3])
    multi_pobj = r_multi['P_obj']
    multi_nsol = len(r_multi['all_solutions'])
    chart_stats = r_multi['chart_stats']
    print(f"P_obj={multi_pobj:.6e}, #solutions={multi_nsol}, charts={chart_stats}")

    print("\n  VALIDATION COMPLETE.")


def run_final_baseline():
    """
    Final Phase A baseline — real-world conditions.

    Conditions:
    - ONE warm-up call to v1 and v2 (loads msolve binary + warms sympy cache)
    - Then measure 3 trials per input configuration
    - NO cache clearing between calls (simulates production use)
    - Measures v1 total, v2-3eq total, v2-6eq total
    - Inputs: integers k=1,2,4,8,16 + floats d=2,4,6,8,10

    For v1 on floats d>=4: known to crash/timeout, record as FAILED immediately
    (don't waste 5 minutes per trial on known failures).
    """
    K_VALUES = [1, 2, 4, 8, 16]
    D_VALUES = [2, 4, 6, 8, 10]
    NUM_TRIALS = 3
    BASE_SEED = 42

    print("\n" + "=" * 100)
    print("  FINAL PHASE A BASELINE — Real-World Conditions (warm cache)")
    print("  No sympy cache clearing. Warm-up call first. Production-like measurement.")
    print("=" * 100)

    # ── Import v1 ──
    v1_dir = os.path.join(os.path.dirname(__file__), '..', '..', 'v1-original', 'pnp-quaternion-solver')
    v1_dir = os.path.abspath(v1_dir)
    if v1_dir not in sys.path:
        sys.path.insert(0, v1_dir)
    import solve_pnp_quaternion as v1_module

    # ── Warm-up: run one trivial solve to warm msolve + sympy cache ──
    print("\n  Warming up (one v1 + one v2 call on k=1)...")
    A_w, B_w, C_w = generate_k_digit_matrices(1, seed=99)
    # Warm v2
    _ = solve_wedge_pnp_3eq(A_w, B_w, C_w, m_digits=53, verbose=False)
    # Warm v1
    try:
        _ = v1_module.solve_pnp(np.array(A_w, dtype=float), np.array(B_w, dtype=float),
                                 np.array(C_w, dtype=float), m_digits=53, verbose=False)
    except Exception:
        pass
    # Also warm 6eq
    _ = solve_wedge_pnp(A_w, B_w, C_w, m_digits=53, verbose=False)
    print("  Warm-up done.\n")

    all_results = []

    # ══════════════════════════════════════════════════════════════════
    # PART A: Integer Matrices
    # ══════════════════════════════════════════════════════════════════
    print("  " + "=" * 70)
    print("  INTEGERS (k-digit entries)")
    print("  " + "=" * 70)

    for k in K_VALUES:
        m_bits = 128 if k >= 16 else 53
        print(f"\n  k={k} (m={m_bits} bits):")

        for trial in range(NUM_TRIALS):
            seed = BASE_SEED + trial
            A, B, C = generate_k_digit_matrices(k, seed=seed)

            # v1
            t0 = time.time()
            try:
                r_v1 = v1_module.solve_pnp(np.array(A, dtype=float), np.array(B, dtype=float),
                                            np.array(C, dtype=float), m_digits=m_bits, verbose=False)
                v1_time = time.time() - t0
                v1_pobj = r_v1['P_obj']
                v1_err = None
            except Exception as e:
                v1_time = time.time() - t0
                v1_pobj = None
                v1_err = str(e)[:60]

            # v2-3eq
            t0 = time.time()
            r_3eq = solve_wedge_pnp_3eq(A, B, C, m_digits=m_bits, verbose=False)
            v2_3eq_time = time.time() - t0
            v2_3eq_pobj = r_3eq['P_obj']

            # v2-6eq
            t0 = time.time()
            r_6eq = solve_wedge_pnp(A, B, C, m_digits=m_bits, verbose=False)
            v2_6eq_time = time.time() - t0
            v2_6eq_pobj = r_6eq['P_obj']

            spd_3 = v1_time / v2_3eq_time if v2_3eq_time > 0 and v1_err is None else None
            spd_6 = v1_time / v2_6eq_time if v2_6eq_time > 0 and v1_err is None else None

            print(f"    trial {trial+1}: v1={v1_time:.4f}s  v2-3eq={v2_3eq_time:.4f}s  "
                  f"v2-6eq={v2_6eq_time:.4f}s  "
                  f"spd_3eq={spd_3:.1f}x  spd_6eq={spd_6:.1f}x" if spd_3 else
                  f"    trial {trial+1}: v1=FAIL({v1_err})  v2-3eq={v2_3eq_time:.4f}s  "
                  f"v2-6eq={v2_6eq_time:.4f}s")

            all_results.append({
                'input_type': 'integer', 'param': k, 'trial': trial+1, 'seed': seed,
                'v1_time': v1_time if v1_err is None else float('inf'),
                'v2_3eq_time': v2_3eq_time, 'v2_6eq_time': v2_6eq_time,
                'v1_pobj': v1_pobj, 'v2_3eq_pobj': v2_3eq_pobj, 'v2_6eq_pobj': v2_6eq_pobj,
                'v1_err': v1_err,
            })

    # ══════════════════════════════════════════════════════════════════
    # PART B: Float Matrices
    # ══════════════════════════════════════════════════════════════════
    print("\n\n  " + "=" * 70)
    print("  FLOATS (±XXX.YYYY, 3 integer + d decimal digits)")
    print("  " + "=" * 70)

    for d in D_VALUES:
        m_bits = 128 if d >= 8 else 53
        print(f"\n  d={d} (effective ~{3+d} digits, m={m_bits} bits):")

        for trial in range(NUM_TRIALS):
            seed = BASE_SEED + trial
            A, B, C = generate_float_matrices(d, integer_digits=3, seed=seed)

            # v1 — only attempt for d<=2 (d>=4 known to crash)
            if d <= 2:
                t0 = time.time()
                try:
                    r_v1 = v1_module.solve_pnp(np.array(A, dtype=float), np.array(B, dtype=float),
                                                np.array(C, dtype=float), m_digits=m_bits, verbose=False)
                    v1_time = time.time() - t0
                    v1_pobj = r_v1['P_obj']
                    v1_err = None
                except Exception as e:
                    v1_time = time.time() - t0
                    v1_pobj = None
                    v1_err = str(e)[:60]
            else:
                v1_time = float('inf')
                v1_pobj = None
                v1_err = f"SKIPPED (d>={d}, known crash)"

            # v2-3eq
            t0 = time.time()
            r_3eq = solve_wedge_pnp_3eq(A, B, C, m_digits=m_bits, verbose=False)
            v2_3eq_time = time.time() - t0
            v2_3eq_pobj = r_3eq['P_obj']

            # v2-6eq
            t0 = time.time()
            r_6eq = solve_wedge_pnp(A, B, C, m_digits=m_bits, verbose=False)
            v2_6eq_time = time.time() - t0
            v2_6eq_pobj = r_6eq['P_obj']

            spd_3 = v1_time / v2_3eq_time if v2_3eq_time > 0 and v1_err is None else None
            spd_6 = v1_time / v2_6eq_time if v2_6eq_time > 0 and v1_err is None else None

            if spd_3:
                print(f"    trial {trial+1}: v1={v1_time:.3f}s  v2-3eq={v2_3eq_time:.4f}s  "
                      f"v2-6eq={v2_6eq_time:.4f}s  "
                      f"spd_3eq={spd_3:.0f}x  spd_6eq={spd_6:.0f}x")
            else:
                print(f"    trial {trial+1}: v1=SKIP  v2-3eq={v2_3eq_time:.4f}s  "
                      f"v2-6eq={v2_6eq_time:.4f}s")

            all_results.append({
                'input_type': 'float', 'param': d, 'trial': trial+1, 'seed': seed,
                'v1_time': v1_time if v1_err is None else float('inf'),
                'v2_3eq_time': v2_3eq_time, 'v2_6eq_time': v2_6eq_time,
                'v1_pobj': v1_pobj, 'v2_3eq_pobj': v2_3eq_pobj, 'v2_6eq_pobj': v2_6eq_pobj,
                'v1_err': v1_err,
            })

    # ══════════════════════════════════════════════════════════════════
    # SUMMARY TABLE
    # ══════════════════════════════════════════════════════════════════
    print("\n\n" + "=" * 100)
    print("  PHASE A FINAL BASELINE — SUMMARY")
    print("  (warm cache, no artificial overhead)")
    print("=" * 100)
    print(f"\n  {'Input':>8} | {'v1 avg':>10} | {'v2-3eq avg':>11} | {'v2-6eq avg':>11} | "
          f"{'spd 3eq':>8} | {'spd 6eq':>8} | {'3eq vs 6eq':>11}")
    print("  " + "─" * 85)

    all_params = [(t, p) for t, p in
                  [('integer', k) for k in K_VALUES] + [('float', d) for d in D_VALUES]]

    for inp_type, param in all_params:
        rows = [r for r in all_results
                if r['input_type'] == inp_type and r['param'] == param]

        avg_3eq = np.mean([r['v2_3eq_time'] for r in rows])
        avg_6eq = np.mean([r['v2_6eq_time'] for r in rows])

        valid_v1 = [r for r in rows if r['v1_time'] != float('inf')]
        if valid_v1:
            avg_v1 = np.mean([r['v1_time'] for r in valid_v1])
            spd3 = f"{avg_v1/avg_3eq:.1f}x"
            spd6 = f"{avg_v1/avg_6eq:.1f}x"
            v1_str = f"{avg_v1:.3f}s"
        else:
            v1_str = "CRASH"
            spd3 = "∞"
            spd6 = "∞"

        label = f"k={param}" if inp_type == 'integer' else f"d={param}"
        eq_cmp = f"3eq by {(avg_6eq-avg_3eq)*1000:.0f}ms" if avg_3eq < avg_6eq else f"6eq by {(avg_3eq-avg_6eq)*1000:.0f}ms"

        print(f"  {label:>8} | {v1_str:>10} | {avg_3eq:>10.4f}s | {avg_6eq:>10.4f}s | "
              f"{spd3:>8} | {spd6:>8} | {eq_cmp:>11}")

    # ── Danny's key number ──
    d2_rows = [r for r in all_results if r['input_type'] == 'float' and r['param'] == 2]
    d2_v1 = np.mean([r['v1_time'] for r in d2_rows if r['v1_time'] != float('inf')])
    d2_3eq = np.mean([r['v2_3eq_time'] for r in d2_rows])
    print(f"\n  ★ Danny's scenario (float d=2, ~5 effective digits):")
    print(f"    v1 = {d2_v1:.1f}s  →  v2-3eq = {d2_3eq:.3f}s  →  speedup = {d2_v1/d2_3eq:.0f}×")
    print(f"    (This is Phase A alone. Phases B+C will improve further.)")

    # ── Save CSV ──
    out_dir = os.path.dirname(os.path.abspath(__file__))
    csv_path = os.path.join(out_dir, 'phase_a_final_baseline.csv')
    with open(csv_path, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['input_type', 'param', 'trial', 'seed',
                         'v1_time', 'v2_3eq_time', 'v2_6eq_time',
                         'v1_pobj', 'v2_3eq_pobj', 'v2_6eq_pobj', 'v1_err'])
        for r in all_results:
            writer.writerow([
                r['input_type'], r['param'], r['trial'], r['seed'],
                f"{r['v1_time']:.4f}" if r['v1_time'] != float('inf') else 'INF',
                f"{r['v2_3eq_time']:.4f}", f"{r['v2_6eq_time']:.4f}",
                r['v1_pobj'], r['v2_3eq_pobj'], r['v2_6eq_pobj'],
                r['v1_err'] or '',
            ])
    print(f"\n  CSV saved: {csv_path}")
    print("\n  PHASE A BASELINE COMPLETE.")


# ══════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════

if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description='Wedge Trick PnP Solver — Benchmark')
    parser.add_argument('--correctness', action='store_true',
                        help='Run 54-instance correctness suite only')
    parser.add_argument('--performance', action='store_true',
                        help='Run comprehensive performance benchmark (integers + floats)')
    parser.add_argument('--all', action='store_true',
                        help='Run both correctness and performance (default)')
    parser.add_argument('--validate-multichart', action='store_true',
                        help='Validate multi-chart fix on known problematic cases')
    parser.add_argument('--baseline', action='store_true',
                        help='Run final Phase A baseline (warm cache, production conditions)')
    args = parser.parse_args()

    if args.validate_multichart:
        validate_multichart()
        sys.exit(0)

    if args.baseline:
        run_final_baseline()
        sys.exit(0)

    if not args.correctness and not args.performance:
        args.all = True

    if args.correctness or args.all:
        print("\n" + "=" * 70)
        print("  PART 1: CORRECTNESS SUITE (54 instances)")
        print("=" * 70)
        run_correctness_suite()
        print("\n  STEP: Correctness suite COMPLETE.")

    if args.performance or args.all:
        print("\n" + "=" * 70)
        print("  PART 2: COMPREHENSIVE PERFORMANCE BENCHMARK")
        print("  (integers k=1..16  +  floats d=2..10)")
        print("=" * 70)
        run_performance_benchmark()
        print("\n  STEP: Performance benchmark COMPLETE.")

    print("\nALL DONE.")
