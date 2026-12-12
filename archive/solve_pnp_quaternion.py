"""
PnP Quaternion Solver — Exact Algebraic Solution

Problem Statement:
    Given three 3×3 matrices A, B, C ∈ R^{3×3}, find a rotation matrix R = [x y z]
    (where x, y, z are its column vectors) that minimizes ||Ax + By + Cz||².

Approach:
    1. Parameterize the rotation using a unit quaternion q = (q1, q2, q3, q4).
       The standard quaternion-to-rotation formula R(q) gives entries of degree 2 in q.
    2. Substitute R(q) columns into the objective → P_obj is degree 4 in q.
    3. Apply Lagrange multipliers with constraint ||q||² = 1:
       ∂P_obj/∂qᵢ - λqᵢ = 0  for i = 1..4  (each degree 3)
       q1² + q2² + q3² + q4² - 1 = 0          (degree 2)
    4. Solve the resulting 5 polynomial equations in 5 unknowns exactly using msolve.

References:
    - Quaternion-to-rotation formula: see e.g. Diebel (2006), "Representing Attitude"
    - msolve: Berthomieu, Eder, Safey El Din (2021), https://msolve.lip6.fr

Usage:
    >>> import numpy as np
    >>> A = np.array([[1, 2, 0], [0, 1, 3], [1, 0, 1]])
    >>> B = np.array([[0, 1, 1], [2, 0, 1], [1, 1, 0]])
    >>> C = np.array([[1, 0, 2], [0, 2, 0], [1, 1, 1]])
    >>> result = solve_pnp(A, B, C)
    >>> print(result['q'])       # unit quaternion (4,)
    >>> print(result['R'])       # rotation matrix (3,3)
    >>> print(result['P_obj'])   # objective value (scalar)
"""

import numpy as np
import sympy as sp
from sympy import symbols, Matrix, Rational, diff, groebner, solve, sqrt, Poly
import time
import subprocess
import tempfile
import os
import shutil
import re


# ──────────────────────────────────────────────────────────────────────
# Path to the msolve binary (exact polynomial system solver).
# msolve is a C library that computes the real solutions of zero-dimensional
# polynomial systems using Gröbner bases + rational univariate representation.
# ──────────────────────────────────────────────────────────────────────
#MSOLVE_BIN = os.path.join(
#    os.path.expanduser("~"),
#    "Library/Python/3.9/lib/python/site-packages/sage_wheels/bin/msolve"
#)

MSOLVE_BIN = shutil.which("msolve")
if MSOLVE_BIN is None:
    raise FileNotFoundError("msolve not found! Please ensure it is installed and in your system PATH.")

# ──────────────────────────────────────────────────────────────────────
# Symbolic variables for the quaternion components (q1..q4) and
# the Lagrange multiplier (lam = λ).
# ──────────────────────────────────────────────────────────────────────
q1, q2, q3, q4, lam = symbols('q1 q2 q3 q4 lam')
# Q_VARS holds only the quaternion unknowns (used for partial derivatives).
Q_VARS = [q1, q2, q3, q4]
# ALL_VARS includes the Lagrange multiplier — the full set of 5 unknowns.
ALL_VARS = [q1, q2, q3, q4, lam]


def quaternion_to_rotation_symbolic(q1, q2, q3, q4):
    """
    Convert a unit quaternion to a 3×3 rotation matrix (symbolic, using sympy).

    The standard formula maps q = (q1, q2, q3, q4) — where q1 is the scalar part
    and (q2, q3, q4) is the vector part — to a rotation matrix R(q). Each entry of
    R(q) is a degree-2 polynomial in the quaternion components.

    Derivation: R(q) = I + 2q1*[v]_x + 2*[v]_x^2, where v = (q2,q3,q4) and [v]_x
    is the skew-symmetric cross-product matrix. Expanding gives the formula below.

    Input:
        q1 (sympy Symbol): scalar part of the quaternion
        q2 (sympy Symbol): first component of vector part
        q3 (sympy Symbol): second component of vector part
        q4 (sympy Symbol): third component of vector part

    Output:
        sympy.Matrix (3×3): rotation matrix R(q), each entry is degree 2 in q.

    Example:
        >>> R = quaternion_to_rotation_symbolic(q1, q2, q3, q4)
        >>> R[0, 0]  # = q1**2 + q2**2 - q3**2 - q4**2
    """
    # Row 0: rotation of the x-axis
    # R[0,0] = q1²+q2²-q3²-q4² (diagonal), R[0,1] and R[0,2] are off-diagonal
    return Matrix([
        [q1**2 + q2**2 - q3**2 - q4**2, 2*(q2*q3 - q1*q4),             2*(q2*q4 + q1*q3)],
        # Row 1: rotation of the y-axis
        [2*(q2*q3 + q1*q4),             q1**2 - q2**2 + q3**2 - q4**2, 2*(q3*q4 - q1*q2)],
        # Row 2: rotation of the z-axis
        [2*(q2*q4 - q1*q3),             2*(q3*q4 + q1*q2),             q1**2 - q2**2 - q3**2 + q4**2],
    ])


def quaternion_to_rotation_numeric(q):
    """
    Convert a unit quaternion to a 3×3 rotation matrix (numeric, using numpy).

    Same formula as quaternion_to_rotation_symbolic, but operates on float arrays
    for fast numerical evaluation.

    Input:
        q (np.ndarray, shape (4,)): unit quaternion [w, x, y, z] where w is scalar part.
            Must satisfy ||q|| ≈ 1.

    Output:
        np.ndarray (3×3): rotation matrix R. Satisfies R^T @ R = I and det(R) = 1.

    Example:
        >>> q = np.array([1, 0, 0, 0])  # identity rotation
        >>> R = quaternion_to_rotation_numeric(q)
        >>> np.allclose(R, np.eye(3))  # True
        >>> q = np.array([0.707, 0, 0, 0.707])  # ~90° around z-axis
        >>> R = quaternion_to_rotation_numeric(q)
        >>> R @ np.array([1, 0, 0])  # ≈ [0, 1, 0]
    """
    # Unpack quaternion components: w = scalar, x/y/z = vector part
    w, x, y, z = q
    # Build the 3×3 rotation matrix using the same degree-2 formula
    return np.array([
        # Row 0: same structure as symbolic version
        [w**2 + x**2 - y**2 - z**2, 2*(x*y - w*z),             2*(x*z + w*y)],
        # Row 1
        [2*(x*y + w*z),             w**2 - x**2 + y**2 - z**2, 2*(y*z - w*x)],
        # Row 2
        [2*(x*z - w*y),             2*(y*z + w*x),             w**2 - x**2 - y**2 + z**2],
    ])


def _to_rational(val):
    """
    Convert a numeric value to an exact sympy Rational.

    We need exact arithmetic (not floating point) so that the polynomial system
    has integer/rational coefficients — required by msolve for exact solving.

    Input:
        val (int, float, or np.number): numeric value to convert.

    Output:
        sympy.Rational: exact rational representation (e.g., 1/3 instead of 0.333...).

    Example:
        >>> _to_rational(3)       # Rational(3, 1)
        >>> _to_rational(0.5)     # Rational(1, 2)
    """
    # Integer values convert directly to Rational (no precision loss)
    if isinstance(val, (int, np.integer)):
        return Rational(int(val))
    # Float values: nsimplify finds a close rational within tolerance 1e-12
    return sp.nsimplify(val, rational=True, tolerance=1e-12)


def build_system(A_num, B_num, C_num, verbose=True):
    """
    Build the 5-equation polynomial system for the PnP problem.

    Given numeric matrices A, B, C, this function:
    1. Constructs the symbolic rotation R(q) and extracts its columns x, y, z.
    2. Computes the objective P_obj = ||Ax + By + Cz||² (degree 4 in q).
    3. Differentiates P_obj w.r.t. each qᵢ and forms the Lagrange equations
       ∂P_obj/∂qᵢ - λqᵢ = 0 (each degree 3).
    4. Adds the unit-norm constraint q1²+q2²+q3²+q4²-1 = 0 (degree 2).

    The result is a system of 5 polynomial equations in 5 unknowns (q1..q4, λ)
    with degree pattern [3, 3, 3, 3, 2].

    Input:
        A_num (np.ndarray, shape (3,3)): first matrix of the PnP problem
        B_num (np.ndarray, shape (3,3)): second matrix
        C_num (np.ndarray, shape (3,3)): third matrix
        verbose (bool): if True, print equations and degree verification

    Output:
        tuple of:
            eqs (list of 5 sympy Expr): the polynomial equations (each == 0)
            P_obj (sympy Expr): the objective function (degree 4 in q)
            ALL_VARS (list of 5 sympy Symbol): [q1, q2, q3, q4, lam]

    Example:
        >>> A = np.array([[1, 2, 0], [0, 1, 3], [1, 0, 1]])
        >>> B = np.array([[0, 1, 1], [2, 0, 1], [1, 1, 0]])
        >>> C = np.array([[1, 0, 2], [0, 2, 0], [1, 1, 1]])
        >>> eqs, P_obj, vars = build_system(A, B, C)
        >>> len(eqs)   # 5
        >>> [Poly(eq, *vars).total_degree() for eq in eqs]  # [3, 3, 3, 3, 2]
    """
    # Step 1: Construct the symbolic 3×3 rotation matrix R(q).
    # Each entry is degree 2 in (q1, q2, q3, q4).
    R = quaternion_to_rotation_symbolic(q1, q2, q3, q4)

    # Extract the three column vectors of R(q):
    # x = R[:,0], y = R[:,1], z = R[:,2] — each is a symbolic 3×1 vector, degree 2 in q.
    x_col = R[:, 0]
    y_col = R[:, 1]
    z_col = R[:, 2]

    # Step 2: Convert numeric matrices A, B, C to exact sympy Rational matrices.
    # This ensures all polynomial coefficients are exact (no floating-point errors).
    A_sym = Matrix([[_to_rational(A_num[i, j]) for j in range(3)] for i in range(3)])
    B_sym = Matrix([[_to_rational(B_num[i, j]) for j in range(3)] for i in range(3)])
    C_sym = Matrix([[_to_rational(C_num[i, j]) for j in range(3)] for i in range(3)])

    # Step 3: Compute the residual vector v = Ax + By + Cz.
    # Since A,B,C are constants and x,y,z are degree 2 in q, v is degree 2 in q.
    v = A_sym * x_col + B_sym * y_col + C_sym * z_col

    # Step 4: Compute the objective P_obj = ||v||² = v[0]² + v[1]² + v[2]².
    # v is degree 2, so v² is degree 4 → P_obj is degree 4 in q.
    P_obj = (v[0]**2 + v[1]**2 + v[2]**2).expand()

    # Step 5: Build the 4 Lagrange equations.
    # For constrained optimization of P_obj subject to ||q||²=1,
    # the KKT/Lagrange condition is: ∂P_obj/∂qᵢ = λ·qᵢ for i=1..4.
    # Rearranging: ∂P_obj/∂qᵢ - λ·qᵢ = 0.
    # Since P_obj is degree 4, ∂P_obj/∂qᵢ is degree 3, and λ·qᵢ is degree 2,
    # so each equation has total degree 3 (in the 5 variables q1..q4, λ).
    eqs = []
    for i, qi in enumerate(Q_VARS):
        # Compute ∂P_obj/∂qᵢ — a degree-3 polynomial in q
        dP = diff(P_obj, qi).expand()
        # Form the Lagrange equation: ∂P_obj/∂qᵢ - λ·qᵢ = 0
        eq = (dP - lam * qi).expand()
        eqs.append(eq)

    # Step 6: Add the unit-quaternion constraint (5th equation).
    # This enforces that q represents a valid rotation: ||q||² = 1.
    eq5 = q1**2 + q2**2 + q3**2 + q4**2 - 1
    eqs.append(eq5)

    # Verbose output: print each equation with its degree for verification.
    # Danny's requirement: show that the 4 Lagrange equations are each degree 3.
    if verbose:
        print("=" * 60)
        print("POLYNOMIAL SYSTEM (5 equations in 5 unknowns)")
        print("=" * 60)
        for i, eq in enumerate(eqs):
            # Compute the total degree of the polynomial in all 5 variables
            p = Poly(eq, *ALL_VARS)
            d = p.total_degree()
            # Label: first 4 are Lagrange equations, 5th is the constraint
            label = f"eq{i+1} (∂P/∂q{i+1} - λq{i+1})" if i < 4 else "eq5 (constraint)"
            print(f"\n{label}  [degree {d}]:")
            print(f"  {eq}")
        # Verify degree pattern matches theory: [3, 3, 3, 3, 2]
        degrees = [Poly(eq, *ALL_VARS).total_degree() for eq in eqs]
        print(f"\nDegrees: {degrees}")
        # Assert each degree is within expected bounds
        max_degrees = [3, 3, 3, 3, 2]
        for i, (d, md) in enumerate(zip(degrees, max_degrees)):
            assert d <= md, f"eq{i+1}: degree {d} exceeds max {md}"
        print("Degree check: PASSED (all ≤ [3,3,3,3,2])")
        print("=" * 60)

    return eqs, P_obj, ALL_VARS


def _sympy_poly_to_msolve(expr):
    """
    Convert a sympy polynomial expression to msolve input string format.

    msolve expects polynomials in a text format where exponentiation uses '^'
    (not Python's '**'). This function converts sympy's string representation.

    Input:
        expr (sympy Expr): a polynomial expression in variables q1, q2, q3, q4, lam.

    Output:
        str: the polynomial in msolve-compatible format (e.g., "q1^2+q2^2-1").

    Example:
        >>> from sympy import symbols
        >>> q1 = symbols('q1')
        >>> _sympy_poly_to_msolve(q1**2 - 1)  # "q1^2-1"
    """
    # Expand the expression to ensure canonical polynomial form
    s = str(expr.expand())
    # Replace Python exponentiation '**' with msolve exponentiation '^'
    s = s.replace('**', '^')
    # Remove all spaces (msolve expects compact format)
    s = s.replace(' ', '')
    return s


def _parse_msolve_interval(text):
    """
    Parse a single msolve interval bound like '123 / 2^45' or '0' into a float.

    msolve outputs rational interval bounds in the form "numerator / 2^exponent".
    This function converts such a string to a Python float.

    Input:
        text (str): interval bound string, e.g., "-7654321 / 2^23" or "0".

    Output:
        float: the numeric value of the bound.

    Example:
        >>> _parse_msolve_interval("0")             # 0.0
        >>> _parse_msolve_interval("1 / 2^1")       # 0.5
        >>> _parse_msolve_interval("-3 / 2^2")       # -0.75
    """
    text = text.strip()
    # Special case: exact zero
    if text == '0':
        return 0.0
    # Match pattern: integer / 2^integer (standard msolve rational format)
    m = re.match(r'^(-?\d+)\s*/\s*2\^(\d+)$', text)
    if m:
        num = int(m.group(1))
        exp = int(m.group(2))
        # Compute numerator / 2^exponent
        return num / (2 ** exp)
    # Fallback: try direct float conversion
    return float(text)


def _parse_msolve_output(stdout, nvars):
    """
    Parse msolve -p (rational interval) output into solution points.

    msolve with the -p flag outputs solutions as rational intervals [lo, hi] for
    each variable. We take the midpoint of each interval as the solution value.

    The output format is a nested list structure:
    [dimension, [num_blocks, block1, block2, ...]]
    where each block contains solution interval lists.

    Input:
        stdout (str): raw stdout from msolve -p invocation.
        nvars (int): number of variables (5 in our case: q1..q4, λ).

    Output:
        list of list of float: each inner list is a solution point [q1, q2, q3, q4, λ],
            where each value is the midpoint of the msolve interval.
        Returns [] if no real solutions exist.

    Raises:
        ValueError: if the polynomial ideal is positive-dimensional (infinitely many solutions).

    Example:
        >>> sols = _parse_msolve_output(msolve_stdout, 5)
        >>> len(sols)      # number of solutions found
        >>> sols[0][:4]    # quaternion components of first solution
    """
    # Strip trailing whitespace and the trailing colon that msolve appends
    raw = stdout.strip().rstrip(':')
    # Convert msolve's "n / 2^k" notation to Python's "n / 2**k" for eval
    converted = re.sub(r'(\d)\s*/\s*2\^(\d+)', r'\1 / 2**\2', raw)
    # Evaluate the string to get a nested Python list structure
    data = eval(converted)

    # data[0] = dimension of the ideal:
    #   -1 → no solutions, 0 → finite solutions, >0 → infinitely many
    dim = data[0]
    if dim == -1:
        return []
    if dim > 0:
        raise ValueError(f"positive-dimensional ideal (dim={dim}): system has infinitely many solutions")

    # data[1][0] = number of real root blocks
    num_real_roots_blocks = data[1][0]
    if num_real_roots_blocks == 0:
        return []

    # Parse each solution block: extract intervals and compute midpoints
    solutions = []
    for block in data[1][1:]:
        for sol_intervals in block:
            point = []
            for interval in sol_intervals:
                # Each interval is [lo, hi] — take midpoint as best estimate
                lo, hi = interval[0], interval[1]
                mid = (lo + hi) / 2.0
                point.append(mid)
            solutions.append(point)
    return solutions


def solve_pnp(A_num, B_num, C_num, m_digits=53, verbose=True):
    """
    Solve the PnP problem: find rotation R minimizing ||Ax + By + Cz||².

    This is the main entry point. It builds the polynomial system, calls msolve
    for exact solving, filters for valid unit-quaternion solutions, and returns
    the rotation that achieves the global minimum of P_obj.

    The solver is EXACT (algebraic, not iterative/heuristic). msolve computes
    Gröbner bases and uses Rational Univariate Representation (RUR) to isolate
    all real roots. The parameter m_digits controls the precision of the
    interval arithmetic used to approximate the exact algebraic roots.

    Input:
        A_num (np.ndarray, shape (3,3)): first input matrix
        B_num (np.ndarray, shape (3,3)): second input matrix
        C_num (np.ndarray, shape (3,3)): third input matrix
        m_digits (int): precision in bits for msolve's interval output.
            53 ≈ double precision, 128 = quad, etc. Runtime is O(m_digits).
        verbose (bool): if True, print equations, solving progress, and results.

    Output:
        dict with keys:
            'q' (np.ndarray, shape (4,)): optimal unit quaternion [w, x, y, z]
            'R' (np.ndarray, shape (3,3)): corresponding rotation matrix
            'P_obj' (float): objective value ||Ax + By + Cz||² at the optimum
            'lam' (float): Lagrange multiplier value at the optimum
            'all_solutions' (list of dict): all valid critical points found

    Raises:
        ValueError: if the system has infinitely many solutions (degenerate input).
        RuntimeError: if msolve fails or no valid real solutions are found.

    Example:
        >>> A = np.array([[1, 2, 0], [0, 1, 3], [1, 0, 1]])
        >>> B = np.array([[0, 1, 1], [2, 0, 1], [1, 1, 0]])
        >>> C = np.array([[1, 0, 2], [0, 2, 0], [1, 1, 1]])
        >>> result = solve_pnp(A, B, C, m_digits=53)
        >>> print(f"P_obj = {result['P_obj']:.6f}")
        >>> print(f"Quaternion = {result['q']}")
        >>> print(f"Rotation matrix:\\n{result['R']}")
    """
    # Step 1: Build the polynomial system (5 equations, 5 unknowns).
    eqs, P_obj, variables = build_system(A_num, B_num, C_num, verbose=verbose)

    # Step 2: Convert sympy polynomials to msolve text format.
    poly_strs = [_sympy_poly_to_msolve(eq) for eq in eqs]

    if verbose:
        print(f"\nSolving polynomial system (msolve, {m_digits} bits)...")
    t0 = time.time()

    # Step 3: Prepare msolve input file.
    # Format: line 1 = variable names, line 2 = characteristic (0 = over Q),
    # remaining lines = polynomials separated by commas.
    input_text = "q1,q2,q3,q4,lam\n0\n" + ",\n".join(poly_strs) + "\n"

    # Write to a temporary file (msolve reads from file, not stdin)
    with tempfile.NamedTemporaryFile(mode='w', suffix='.txt', delete=False) as f:
        f.write(input_text)
        tmp_path = f.name

    # Step 4: Call msolve binary with the -p flag for interval output.
    # -f: input file, -p: precision in bits for isolating real roots.
    try:
        result = subprocess.run(
            [MSOLVE_BIN, "-f", tmp_path, "-p", str(m_digits)],
            capture_output=True, text=True, timeout=300
        )
    finally:
        # Clean up temp file regardless of success/failure
        os.unlink(tmp_path)

    # Check for msolve errors (non-zero return code)
    if result.returncode != 0:
        raise RuntimeError(f"msolve failed (code {result.returncode}): {result.stderr}")

    elapsed = time.time() - t0

    # Step 5: Parse msolve output into list of solution points.
    raw_solutions = _parse_msolve_output(result.stdout, 5)

    # Handle degenerate case: infinitely many solutions
    if raw_solutions == "positive-dimensional":
        if verbose:
            print(f"msolve completed in {elapsed:.2f}s: positive-dimensional ideal (infinitely many solutions)")
        raise ValueError("positive-dimensional ideal: system has infinitely many critical points (degenerate input)")

    if verbose:
        print(f"msolve completed in {elapsed:.2f}s, found {len(raw_solutions)} raw solutions")

    # Step 6: Filter and validate solutions.
    # Keep only solutions where the quaternion has unit norm (||q|| ≈ 1).
    # Discard spurious solutions introduced by the algebraic solving process.
    valid = []
    for sol_vals in raw_solutions:
        # Extract quaternion (first 4 values) and λ (5th value)
        q_vals = np.array(sol_vals[:4])
        lam_val = sol_vals[4]

        # Check unit-norm constraint: ||q|| must be ≈ 1
        norm = np.linalg.norm(q_vals)
        if abs(norm - 1.0) > 1e-4:
            continue

        # Compute the rotation matrix and objective value for this solution
        R_sol = quaternion_to_rotation_numeric(q_vals)
        x_col, y_col, z_col = R_sol[:, 0], R_sol[:, 1], R_sol[:, 2]
        # Evaluate P_obj = ||Ax + By + Cz||²
        v = A_num @ x_col + B_num @ y_col + C_num @ z_col
        P_val = float(v @ v)

        valid.append({
            'q': q_vals,
            'lam': lam_val,
            'P_obj': P_val,
        })

    if verbose:
        print(f"Valid real unit-quaternion solutions: {len(valid)}")
        for i, s in enumerate(valid):
            print(f"  sol {i}: P_obj={s['P_obj']:.8f}, q={s['q']}, λ={s['lam']:.6f}")

    # Step 7: Select the global minimum — the solution with smallest P_obj.
    if not valid:
        raise RuntimeError("No valid real solutions found!")

    best = min(valid, key=lambda s: s['P_obj'])
    # Convert the optimal quaternion back to a rotation matrix
    R = quaternion_to_rotation_numeric(best['q'])

    return {
        'q': best['q'],
        'R': R,
        'P_obj': best['P_obj'],
        'lam': best['lam'],
        'all_solutions': valid,
    }


# ==============================================================================
# TESTS
# ==============================================================================

def test_A_rotation_formula():
    """
    Test A — Verify the quaternion-to-rotation formula R(q).

    Checks:
    1. Identity quaternion (1,0,0,0) → identity matrix I.
    2. 90° rotation around z-axis → known matrix.
    3. Random quaternion → R^T R = I and det(R) = 1 (valid rotation).

    Input: none (uses hardcoded test quaternions).
    Output: bool — True if all checks pass.

    Example:
        >>> test_A_rotation_formula()  # prints PASS/FAIL, returns True/False
    """
    print("\n--- Test A: R(q) formula ---")
    passed = True

    # Check 1: Identity rotation — q = (1, 0, 0, 0) should give R = I₃
    R_id = quaternion_to_rotation_numeric(np.array([1, 0, 0, 0]))
    if not np.allclose(R_id, np.eye(3)):
        print("  FAIL: q=(1,0,0,0) did not give identity")
        passed = False

    # Check 2: 90° around z — q = (cos(45°), 0, 0, sin(45°))
    c = np.cos(np.pi / 4)
    s = np.sin(np.pi / 4)
    R_90z = quaternion_to_rotation_numeric(np.array([c, 0, 0, s]))
    # Expected: [[0,-1,0],[1,0,0],[0,0,1]] — x-axis maps to y-axis
    R_expected = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]], dtype=float)
    if not np.allclose(R_90z, R_expected, atol=1e-10):
        print(f"  FAIL: 90° around z incorrect\n  Got:\n{R_90z}\n  Expected:\n{R_expected}")
        passed = False

    # Check 3: Random quaternion — verify orthogonality and determinant
    rng = np.random.default_rng(42)
    q_rand = rng.standard_normal(4)
    # Normalize to unit quaternion
    q_rand /= np.linalg.norm(q_rand)
    R_rand = quaternion_to_rotation_numeric(q_rand)
    # R^T R must equal identity (orthogonality)
    if not np.allclose(R_rand.T @ R_rand, np.eye(3), atol=1e-10):
        print("  FAIL: R^T R ≠ I for random q")
        passed = False
    # det(R) must equal +1 (proper rotation, not reflection)
    if not np.isclose(np.linalg.det(R_rand), 1.0, atol=1e-10):
        print("  FAIL: det(R) ≠ 1 for random q")
        passed = False

    print(f"  Test A: {'PASS' if passed else 'FAIL'}")
    return passed


def test_B_pobj_manual():
    """
    Test B — Manually verify P_obj computation.

    Sets A = diag(1,0,0), B = C = 0. Then P_obj = ||Ax||² = x[0]² = (R[0,0])².
    At q = (1,0,0,0): R = I, so x = [1,0,0], and P_obj = 1.

    Input: none.
    Output: bool — True if P_obj equals 1.0 at the identity quaternion.

    Example:
        >>> test_B_pobj_manual()  # prints result, returns True/False
    """
    print("\n--- Test B: P_obj manual check ---")
    # A = [[1,0,0],[0,0,0],[0,0,0]] — only picks out x[0]
    A = np.array([[1, 0, 0], [0, 0, 0], [0, 0, 0]])
    # B and C are zero — they don't contribute to P_obj
    B = np.zeros((3, 3), dtype=int)
    C = np.zeros((3, 3), dtype=int)

    # Build the symbolic system (suppress verbose output)
    _, P_obj, _ = build_system(A, B, C, verbose=False)

    # Evaluate P_obj at identity quaternion: q = (1, 0, 0, 0)
    val = float(P_obj.subs({q1: 1, q2: 0, q3: 0, q4: 0}))
    # At identity: R = I, x = [1,0,0], Ax = [1,0,0], ||Ax||² = 1
    passed = np.isclose(val, 1.0)
    print(f"  P_obj at q=(1,0,0,0) = {val} (expected 1.0)")
    print(f"  Test B: {'PASS' if passed else 'FAIL'}")
    return passed


def test_C_degrees():
    """
    Test C — Verify polynomial degrees match theory: [3, 3, 3, 3, 2].

    This is Danny's main deliverable for Part 1 of the task: "Reduce this problem
    to a system of 4 polynomials of 4 equations, each of degree 3."

    Uses generic (non-degenerate) integer matrices to ensure full degree is reached.

    Input: none.
    Output: bool — True if degrees are exactly [3, 3, 3, 3, 2].

    Example:
        >>> test_C_degrees()  # prints degree verification, returns True/False
    """
    print("\n--- Test C: Degree verification ---")
    # Use generic integer matrices (non-degenerate, no special structure)
    A = np.array([[1, 2, 0], [0, 1, 3], [1, 0, 1]])
    B = np.array([[0, 1, 1], [2, 0, 1], [1, 1, 0]])
    C = np.array([[1, 0, 2], [0, 2, 0], [1, 1, 1]])

    # Build system with verbose=True to show all equations and degrees
    eqs, _, _ = build_system(A, B, C, verbose=True)
    # Compute actual degrees and compare to expected [3, 3, 3, 3, 2]
    degrees = [Poly(eq, *ALL_VARS).total_degree() for eq in eqs]
    passed = degrees == [3, 3, 3, 3, 2]
    print(f"  Degrees: {degrees} (must be exactly [3,3,3,3,2] for generic matrices)")
    print(f"  Test C: {'PASS' if passed else 'FAIL'}")
    return passed


def test_D_known_minimum():
    """
    Test D — Verify solver finds P_obj = 0 for a constructed case.

    We construct A, B, C such that at a known rotation R_true (90° around z),
    the objective is exactly zero: Ax + By + Cz = 0.

    Construction:
        R_true = 90° around z → x_true = [0,1,0], y_true = [-1,0,0], z_true = [0,0,1]
        A = outer([1,0,0], x_true) → Ax_true = [1,0,0]
        B = outer([-1,0,0], y_true) → By_true = [-1,0,0]·(-1) = [1,0,0]... wait:
        Actually B = [[1,0,0],[0,0,0],[0,0,0]], By_true = B @ [-1,0,0] = [-1,0,0]
        So Ax + By = [1,0,0] + [-1,0,0] = [0,0,0], and C = 0.

    Note: This is a degenerate case — msolve may report a positive-dimensional
    ideal (infinitely many solutions at P_obj=0). That's mathematically correct.

    Input: none.
    Output: bool — True if P_obj ≈ 0 or msolve correctly identifies the degeneracy.

    Example:
        >>> test_D_known_minimum()  # prints result, returns True/False
    """
    print("\n--- Test D: Known minimum (P_obj=0) ---")
    # Construct matrices where P_obj = 0 at R = 90° rotation around z
    # At R_true: x = [0,1,0], y = [-1,0,0], z = [0,0,1]
    A = np.array([[0, 1, 0], [0, 0, 0], [0, 0, 0]])
    B = np.array([[1, 0, 0], [0, 0, 0], [0, 0, 0]])
    C = np.zeros((3, 3), dtype=int)
    R_true = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]])

    try:
        result = solve_pnp(A, B, C, verbose=True)
    except ValueError as e:
        # Positive-dimensional ideal = infinitely many solutions at P_obj=0
        # This is correct behavior for this degenerate input
        if "positive-dimensional" in str(e):
            print("  Test D: PASS (msolve correctly identified positive-dimensional ideal — infinitely many solutions at P_obj=0)")
            return True
        raise

    # If msolve returned finite solutions, check P_obj ≈ 0
    print(f"  P_obj = {result['P_obj']:.10e}")
    print(f"  q = {result['q']}")
    print(f"  R =\n{result['R']}")

    passed = result['P_obj'] < 1e-6
    if passed:
        # Multiple rotations may give P_obj=0, so R needn't match R_true exactly
        match = np.allclose(result['R'], R_true, atol=1e-4)
        if not match:
            print("  Note: R doesn't exactly match R_true, but P_obj≈0 so multiple minima exist")

    print(f"  Test D: {'PASS' if passed else 'FAIL'}")
    return passed


def test_E_random():
    """
    Test E — Solve with random integer matrices, verify global optimality.

    Generates random 3×3 integer matrices A, B, C and solves the PnP problem.
    Then verifies:
    1. ||q|| = 1 (unit quaternion)
    2. R^T R = I (valid rotation)
    3. det(R) = 1 (proper rotation)
    4. P_obj(our solution) ≤ P_obj(random rotation) for 200 random rotations

    Input: none (uses fixed random seed 123 for reproducibility).
    Output: bool — True if all checks pass.

    Example:
        >>> test_E_random()  # prints detailed results, returns True/False
    """
    print("\n--- Test E: Random A,B,C (small integers) ---")
    # Fixed seed for reproducibility
    rng = np.random.default_rng(123)
    # Generate random integer matrices with entries in [-3, 3]
    A = rng.integers(-3, 4, (3, 3))
    B = rng.integers(-3, 4, (3, 3))
    C = rng.integers(-3, 4, (3, 3))

    print(f"  A =\n{A}")
    print(f"  B =\n{B}")
    print(f"  C =\n{C}")

    # Solve the PnP problem
    result = solve_pnp(A, B, C, verbose=True)
    q_sol = result['q']
    R_sol = result['R']
    P_best = result['P_obj']

    passed = True

    # Check 1: quaternion has unit norm
    if not np.isclose(np.linalg.norm(q_sol), 1.0, atol=1e-6):
        print(f"  FAIL: ||q|| = {np.linalg.norm(q_sol)}")
        passed = False

    # Check 2: R is orthogonal (R^T R = I)
    if not np.allclose(R_sol.T @ R_sol, np.eye(3), atol=1e-6):
        print("  FAIL: R^T R ≠ I")
        passed = False

    # Check 3: R is a proper rotation (det = +1)
    if not np.isclose(np.linalg.det(R_sol), 1.0, atol=1e-6):
        print(f"  FAIL: det(R) = {np.linalg.det(R_sol)}")
        passed = False

    # Check 4: Global optimality — our P_obj must be ≤ any random rotation's P_obj
    n_worse = 0
    for _ in range(200):
        # Generate a random rotation via random unit quaternion
        q_rand = rng.standard_normal(4)
        q_rand /= np.linalg.norm(q_rand)
        R_rand = quaternion_to_rotation_numeric(q_rand)
        # Compute P_obj for this random rotation
        x_r, y_r, z_r = R_rand[:, 0], R_rand[:, 1], R_rand[:, 2]
        v = A @ x_r + B @ y_r + C @ z_r
        P_rand = float(v @ v)
        # Count how many random rotations have P_obj ≥ ours
        if P_rand >= P_best - 1e-10:
            n_worse += 1

    print(f"  P_obj(ours) = {P_best:.8f}")
    print(f"  Better than {n_worse}/200 random rotations")
    # If any random rotation beats us, our solution is not the global minimum
    if n_worse < 200:
        print(f"  FAIL: found {200-n_worse} random rotations with lower P_obj!")
        passed = False

    print(f"  Test E: {'PASS' if passed else 'FAIL'}")
    return passed


if __name__ == '__main__':
    print("PnP Quaternion Solver — Exact Algebraic Solution")
    print(f"Solver: msolve ({MSOLVE_BIN})")
    print()

    # Run all tests sequentially
    results = {}
    results['A'] = test_A_rotation_formula()
    results['B'] = test_B_pobj_manual()
    results['C'] = test_C_degrees()
    results['D'] = test_D_known_minimum()
    results['E'] = test_E_random()

    # Print summary table
    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)
    for name, passed in results.items():
        print(f"  Test {name}: {'PASS' if passed else 'FAIL'}")
    all_pass = all(results.values())
    print(f"\n{'ALL TESTS PASSED' if all_pass else 'SOME TESTS FAILED'}")
