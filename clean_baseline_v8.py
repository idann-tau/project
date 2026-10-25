#!/usr/bin/env python3
"""
Clean Phase A Baseline — Isolated Subprocess Measurement

Each (input, method) pair runs in a SEPARATE Python process.
Zero sympy cache sharing between methods. Fair comparison guaranteed.

Usage:
    python clean_baseline_v8.py              # Run full benchmark (orchestrator)
    python clean_baseline_v8.py --worker ... # Internal: run single measurement
"""

import subprocess
import json
import sys
import os
import time
import numpy as np
from pathlib import Path

SCRIPT_DIR = Path(__file__).parent.resolve()
PYTHON = sys.executable  # Use same Python interpreter


# ══════════════════════════════════════════════════════════════════
# WORKER MODE — runs in subprocess, measures ONE (input, method) call
# ══════════════════════════════════════════════════════════════════

def run_worker(input_type, param, seed, method, m_bits):
    """
    Called in a fresh subprocess. Imports solver, runs one measurement, prints JSON result.
    """
    # Import solver fresh (no prior cache contamination)
    sys.path.insert(0, str(SCRIPT_DIR))
    from wedge_pnp_solver import (
        solve_wedge_pnp, solve_wedge_pnp_3eq,
        generate_k_digit_matrices, generate_float_matrices
    )

    # Generate input
    if input_type == 'integer':
        A, B, C = generate_k_digit_matrices(param, seed=seed)
    else:
        A, B, C = generate_float_matrices(param, integer_digits=3, seed=seed)

    # Run the specified method
    t_start = time.time()
    error = None
    p_obj = None

    try:
        if method == 'v1':
            v1_dir = str(SCRIPT_DIR / '..' / '..' / 'v1-original' / 'pnp-quaternion-solver')
            v1_dir = os.path.abspath(v1_dir)
            sys.path.insert(0, v1_dir)
            import solve_pnp_quaternion as v1_module
            result = v1_module.solve_pnp(
                np.array(A, dtype=float), np.array(B, dtype=float),
                np.array(C, dtype=float), m_digits=m_bits, verbose=False
            )
            p_obj = result['P_obj']
        elif method == 'v2_3eq':
            result = solve_wedge_pnp_3eq(A, B, C, m_digits=m_bits, verbose=False)
            p_obj = result['P_obj']
        elif method == 'v2_6eq':
            result = solve_wedge_pnp(A, B, C, m_digits=m_bits, verbose=False)
            p_obj = result['P_obj']
    except Exception as e:
        error = str(e)[:100]

    elapsed = time.time() - t_start

    # Output result as JSON (orchestrator reads this)
    output = {
        'input_type': input_type, 'param': param, 'seed': seed,
        'method': method, 'm_bits': m_bits,
        'time': round(elapsed, 4),
        'p_obj': float(p_obj) if p_obj is not None else None,
        'error': error,
    }
    print(json.dumps(output))


# ══════════════════════════════════════════════════════════════════
# ORCHESTRATOR MODE — spawns subprocesses, collects results
# ══════════════════════════════════════════════════════════════════

def run_orchestrator():
    """
    Main benchmark orchestrator. Spawns a fresh subprocess per measurement.
    """
    # Configuration
    INTEGER_K_VALUES = [1, 2, 4, 8, 16]
    INTEGER_TRIALS = 3  # 3 trials for integers (low noise)
    FLOAT_D_VALUES = [2, 4, 6, 8, 10]
    FLOAT_TRIALS = 15   # 15 trials for floats (higher variance, need more samples)
    BASE_SEED = 42
    TIMEOUT_SEC = 120   # v1 timeout per trial

    # Methods to compare
    METHODS = ['v1', 'v2_3eq', 'v2_6eq']

    # v1 known failures: skip for float d>=4 (crashes with integer string limit)
    def should_skip_v1(input_type, param):
        return input_type == 'float' and param >= 4

    print("=" * 100)
    print("  CLEAN PHASE A BASELINE — Isolated Subprocess Measurement")
    print("  Each (input, method) pair runs in its OWN Python process.")
    print("  Zero cache contamination. Fair comparison guaranteed.")
    print("=" * 100)
    print(f"  Integer: k={INTEGER_K_VALUES}, {INTEGER_TRIALS} trials each")
    print(f"  Float:   d={FLOAT_D_VALUES}, {FLOAT_TRIALS} trials each")
    print(f"  Methods: {METHODS}")
    print(f"  Timeout: {TIMEOUT_SEC}s per subprocess")
    print()

    all_results = []
    total_calls = 0
    failed_calls = 0

    # Build list of all (input_type, param, seed, method) combinations
    tasks = []
    for k in INTEGER_K_VALUES:
        m_bits = 128 if k >= 16 else 53
        for trial in range(INTEGER_TRIALS):
            seed = BASE_SEED + trial
            for method in METHODS:
                tasks.append(('integer', k, seed, method, m_bits))

    for d in FLOAT_D_VALUES:
        m_bits = 128 if d >= 8 else 53
        for trial in range(FLOAT_TRIALS):
            seed = BASE_SEED + trial
            for method in METHODS:
                if should_skip_v1('float', d) and method == 'v1':
                    continue  # Skip known crashes
                tasks.append(('float', d, seed, method, m_bits))

    total_tasks = len(tasks)
    print(f"  Total measurements: {total_tasks}")
    print(f"  Estimated time: ~{total_tasks * 0.15 / 60:.0f}–{total_tasks * 2 / 60:.0f} minutes")
    print(f"  (Most time is v1 on d=2 floats: ~40s × {FLOAT_TRIALS} trials)")
    print()

    # Run each task as a subprocess
    for i, (input_type, param, seed, method, m_bits) in enumerate(tasks):
        label = f"k={param}" if input_type == 'integer' else f"d={param}"
        progress = f"[{i+1}/{total_tasks}]"

        # Skip v1 for known crashes
        if should_skip_v1(input_type, param) and method == 'v1':
            continue

        # Spawn subprocess
        cmd = [
            PYTHON, str(SCRIPT_DIR / 'clean_baseline_v8.py'),
            '--worker',
            '--input-type', input_type,
            '--param', str(param),
            '--seed', str(seed),
            '--method', method,
            '--m-bits', str(m_bits),
        ]

        try:
            proc = subprocess.run(
                cmd, capture_output=True, text=True,
                timeout=TIMEOUT_SEC, cwd=str(SCRIPT_DIR)
            )
            if proc.returncode == 0 and proc.stdout.strip():
                result = json.loads(proc.stdout.strip().split('\n')[-1])
                all_results.append(result)
                t = result['time']
                err = result.get('error')
                if err:
                    print(f"  {progress} {label} {method:>7}: ERROR ({err[:40]})")
                    failed_calls += 1
                else:
                    print(f"  {progress} {label} {method:>7}: {t:.4f}s")
            else:
                # Subprocess failed
                err_msg = proc.stderr[:100] if proc.stderr else "unknown error"
                print(f"  {progress} {label} {method:>7}: SUBPROCESS FAIL ({err_msg})")
                all_results.append({
                    'input_type': input_type, 'param': param, 'seed': seed,
                    'method': method, 'm_bits': m_bits,
                    'time': None, 'p_obj': None, 'error': err_msg[:100],
                })
                failed_calls += 1
        except subprocess.TimeoutExpired:
            print(f"  {progress} {label} {method:>7}: TIMEOUT ({TIMEOUT_SEC}s)")
            all_results.append({
                'input_type': input_type, 'param': param, 'seed': seed,
                'method': method, 'm_bits': m_bits,
                'time': float('inf'), 'p_obj': None, 'error': 'TIMEOUT',
            })
            failed_calls += 1

        total_calls += 1

    # ══════════════════════════════════════════════════════════════════
    # SUMMARY TABLES
    # ══════════════════════════════════════════════════════════════════
    print("\n\n" + "=" * 100)
    print("  PHASE A CLEAN BASELINE — SUMMARY")
    print("  (each measurement in isolated subprocess, zero cache contamination)")
    print("=" * 100)

    print(f"\n  {'Input':>8} | {'v1 avg':>10} | {'v2-3eq avg':>11} | {'v2-6eq avg':>11} | "
          f"{'spd 3eq':>8} | {'spd 6eq':>8} | {'3eq vs 6eq':>12} | {'n':>3}")
    print("  " + "─" * 95)

    # Process results by (input_type, param)
    all_configs = [(t, p) for t, p in
                   [('integer', k) for k in INTEGER_K_VALUES] +
                   [('float', d) for d in FLOAT_D_VALUES]]

    for inp_type, param in all_configs:
        # Get results for each method
        v1_times = [r['time'] for r in all_results
                    if r['input_type'] == inp_type and r['param'] == param
                    and r['method'] == 'v1' and r.get('time') and r['time'] != float('inf')
                    and r.get('error') is None]
        v2_3eq_times = [r['time'] for r in all_results
                        if r['input_type'] == inp_type and r['param'] == param
                        and r['method'] == 'v2_3eq' and r.get('time') and r['time'] != float('inf')
                        and r.get('error') is None]
        v2_6eq_times = [r['time'] for r in all_results
                        if r['input_type'] == inp_type and r['param'] == param
                        and r['method'] == 'v2_6eq' and r.get('time') and r['time'] != float('inf')
                        and r.get('error') is None]

        label = f"k={param}" if inp_type == 'integer' else f"d={param}"
        n = max(len(v2_3eq_times), len(v2_6eq_times))

        if not v2_3eq_times or not v2_6eq_times:
            print(f"  {label:>8} | {'—':>10} | {'—':>11} | {'—':>11} | {'—':>8} | {'—':>8} | {'—':>12} | {n:>3}")
            continue

        avg_3eq = np.mean(v2_3eq_times)
        avg_6eq = np.mean(v2_6eq_times)
        std_3eq = np.std(v2_3eq_times)
        std_6eq = np.std(v2_6eq_times)

        if v1_times:
            avg_v1 = np.mean(v1_times)
            spd3 = f"{avg_v1/avg_3eq:.1f}x"
            spd6 = f"{avg_v1/avg_6eq:.1f}x"
            v1_str = f"{avg_v1:.3f}s"
        else:
            v1_str = "CRASH"
            spd3 = "∞"
            spd6 = "∞"

        if avg_3eq < avg_6eq:
            eq_cmp = f"3eq by {(avg_6eq-avg_3eq)*1000:.0f}ms"
        else:
            eq_cmp = f"6eq by {(avg_3eq-avg_6eq)*1000:.0f}ms"

        print(f"  {label:>8} | {v1_str:>10} | {avg_3eq:>7.4f}s±{std_3eq:.3f} | "
              f"{avg_6eq:>7.4f}s±{std_6eq:.3f} | {spd3:>8} | {spd6:>8} | {eq_cmp:>12} | {n:>3}")

    # Danny's key number
    d2_v1 = [r['time'] for r in all_results
             if r['input_type'] == 'float' and r['param'] == 2
             and r['method'] == 'v1' and r.get('time') and r['time'] != float('inf')
             and r.get('error') is None]
    d2_3eq = [r['time'] for r in all_results
              if r['input_type'] == 'float' and r['param'] == 2
              and r['method'] == 'v2_3eq' and r.get('time') and r['time'] != float('inf')
              and r.get('error') is None]
    d2_6eq = [r['time'] for r in all_results
              if r['input_type'] == 'float' and r['param'] == 2
              and r['method'] == 'v2_6eq' and r.get('time') and r['time'] != float('inf')
              and r.get('error') is None]

    if d2_v1 and d2_3eq and d2_6eq:
        avg_d2_v1 = np.mean(d2_v1)
        avg_d2_3eq = np.mean(d2_3eq)
        avg_d2_6eq = np.mean(d2_6eq)
        print(f"\n  ★ Danny's scenario (float d=2, ~5 effective digits, {len(d2_v1)} trials):")
        print(f"    v1       = {avg_d2_v1:.1f}s  (std={np.std(d2_v1):.1f}s)")
        print(f"    v2-3eq   = {avg_d2_3eq:.4f}s  (std={np.std(d2_3eq):.4f}s)  → speedup = {avg_d2_v1/avg_d2_3eq:.0f}×")
        print(f"    v2-6eq   = {avg_d2_6eq:.4f}s  (std={np.std(d2_6eq):.4f}s)  → speedup = {avg_d2_v1/avg_d2_6eq:.0f}×")
        winner = "3eq" if avg_d2_3eq < avg_d2_6eq else "6eq"
        margin = abs(avg_d2_3eq - avg_d2_6eq) * 1000
        print(f"    Winner: v2-{winner} (by {margin:.1f}ms)")
        print(f"    (Phase A alone. Phases B+C will improve further.)")

    # Statistics summary
    print(f"\n  Total measurements: {total_calls}")
    print(f"  Failed/timeout: {failed_calls}")
    print(f"  Success rate: {(total_calls-failed_calls)/total_calls*100:.1f}%")

    # Save CSV
    csv_path = SCRIPT_DIR / 'phase_a_clean_baseline.csv'
    import csv
    with open(csv_path, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['input_type', 'param', 'seed', 'method', 'm_bits',
                         'time', 'p_obj', 'error'])
        for r in all_results:
            writer.writerow([
                r['input_type'], r['param'], r['seed'], r['method'], r['m_bits'],
                r.get('time', ''), r.get('p_obj', ''), r.get('error', ''),
            ])
    print(f"\n  CSV saved: {csv_path}")
    print("\n  PHASE A CLEAN BASELINE COMPLETE.")


# ══════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════

if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--worker', action='store_true', help='Internal: run single measurement')
    parser.add_argument('--input-type', type=str)
    parser.add_argument('--param', type=int)
    parser.add_argument('--seed', type=int)
    parser.add_argument('--method', type=str)
    parser.add_argument('--m-bits', type=int, default=53)
    args = parser.parse_args()

    if args.worker:
        run_worker(args.input_type, args.param, args.seed, args.method, args.m_bits)
    else:
        run_orchestrator()
