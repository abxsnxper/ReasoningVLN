"""
bootstrap_sr_ci.py -- bootstrap confidence intervals for SR (and secondarily
SPL) on existing val_unseen runs. READ-ONLY: no episodes run, no model calls,
no files under outputs/ touched. Only reads outputs/<run_id>/val_unseen/
traces_episodes.jsonl (already-completed runs) and writes into analysis/.

  python scripts/bootstrap_sr_ci.py
"""

import json
import os
import sys

import numpy as np

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ANALYSIS_DIR = os.path.join(_PROJECT_ROOT, "analysis")

N_RESAMPLES = 10000
SEED = 42

CONDITIONS = [
    ("V0", "v0_qwen3vlplus_seed100"),
    ("V1", "v1_qwen3vlplus_seed100"),
    ("V5", "v5_qwen3vlplus_seed100"),
    ("V6", "v6_qwen3vlplus_seed100"),
    ("V6 (flash)", "v6_qwen3vlplus_seed100_percqwen3vlflash"),
    ("V6 (plus)", "v6_qwen3vlplus_seed100_percqwen3vlplus"),
]

PAIRWISE = [
    ("V1", "V0", "does adding a grounded trace change SR?"),
    ("V6 (flash)", "V6 (plus)", "does a stronger perceiver change SR?"),
]


def load_metric(run_id, key):
    """Returns a list of per-episode metric values (skips episodes missing
    the key rather than crashing) or None if the file itself is missing."""
    path = os.path.join(_PROJECT_ROOT, "outputs", run_id, "val_unseen", "traces_episodes.jsonl")
    if not os.path.exists(path):
        return None
    vals = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            m = rec.get("metrics", {})
            if key in m and m[key] is not None:
                vals.append(float(m[key]))
    return vals


def bootstrap_ci(values, rng, n_resamples=N_RESAMPLES):
    """Returns (point_estimate, ci_low, ci_high, resampled_array).
    values: list of 0/1 (or continuous, for SPL) per-episode values."""
    arr = np.asarray(values, dtype=float)
    n = len(arr)
    point = float(arr.mean())
    idx = rng.integers(0, n, size=(n_resamples, n))
    resampled_means = arr[idx].mean(axis=1)
    ci_low, ci_high = np.percentile(resampled_means, [2.5, 97.5])
    return point, float(ci_low), float(ci_high), resampled_means


def pairwise_diff_ci(values_a, values_b, rng, n_resamples=N_RESAMPLES):
    """Resamples A and B INDEPENDENTLY each iteration; returns
    (observed_diff, ci_low, ci_high) on (mean_A - mean_B)."""
    arr_a, arr_b = np.asarray(values_a, dtype=float), np.asarray(values_b, dtype=float)
    n_a, n_b = len(arr_a), len(arr_b)
    observed_diff = float(arr_a.mean() - arr_b.mean())
    idx_a = rng.integers(0, n_a, size=(n_resamples, n_a))
    idx_b = rng.integers(0, n_b, size=(n_resamples, n_b))
    diffs = arr_a[idx_a].mean(axis=1) - arr_b[idx_b].mean(axis=1)
    ci_low, ci_high = np.percentile(diffs, [2.5, 97.5])
    return observed_diff, float(ci_low), float(ci_high)


def main():
    os.makedirs(ANALYSIS_DIR, exist_ok=True)
    rng = np.random.default_rng(SEED)

    # ---- load ----
    sr_values = {}   # condition -> list of 0/1
    spl_values = {}  # condition -> list of floats (only if present)
    skipped = []
    for cond, run_id in CONDITIONS:
        success = load_metric(run_id, "success_plan")
        if success is None:
            skipped.append((cond, run_id))
            continue
        sr_values[cond] = [1.0 if v > 0 else 0.0 for v in success]
        spl = load_metric(run_id, "spl_plan")
        if spl is not None and len(spl) == len(success):
            spl_values[cond] = spl

    print("=== Conditions loaded ===")
    for cond, run_id in CONDITIONS:
        if cond in sr_values:
            print("  {:<14} {} (n={})".format(cond, run_id, len(sr_values[cond])))
    if skipped:
        print("=== Skipped (file missing) ===")
        for cond, run_id in skipped:
            print("  {:<14} {} -- outputs/{}/val_unseen/traces_episodes.jsonl not found".format(
                cond, run_id, run_id))
    print()

    # ---- per-condition SR CI ----
    sr_results = {}
    print("=== SR: 95% bootstrap CI ({} resamples, seed={}) ===".format(N_RESAMPLES, SEED))
    print("{:<14} {:>4} {:>8} {:>8} {:>8}".format("condition", "n", "SR", "CI_low", "CI_high"))
    for cond, run_id in CONDITIONS:
        if cond not in sr_values:
            continue
        point, lo, hi, _ = bootstrap_ci(sr_values[cond], rng)
        sr_results[cond] = (len(sr_values[cond]), point, lo, hi)
        print("{:<14} {:>4} {:>8.4f} {:>8.4f} {:>8.4f}".format(
            cond, len(sr_values[cond]), point, lo, hi))
    print()

    # ---- write SR CSV ----
    sr_csv_path = os.path.join(ANALYSIS_DIR, "sr_confidence_intervals.csv")
    with open(sr_csv_path, "w", newline="", encoding="utf-8") as f:
        import csv
        w = csv.writer(f)
        w.writerow(["condition", "n", "sr", "ci_low", "ci_high"])
        for cond, run_id in CONDITIONS:
            if cond not in sr_results:
                continue
            n, point, lo, hi = sr_results[cond]
            w.writerow([cond, n, round(point, 4), round(lo, 4), round(hi, 4)])
    print("CSV -> " + sr_csv_path)
    print()

    # ---- pairwise SR diff CIs ----
    print("=== Pairwise SR difference CIs (independent resampling of each side) ===")
    pairwise_rows = []
    for a, b, question in PAIRWISE:
        if a not in sr_values or b not in sr_values:
            print("  {} - {}: SKIPPED (missing condition)".format(a, b))
            continue
        diff, lo, hi = pairwise_diff_ci(sr_values[a], sr_values[b], rng)
        crosses_zero = lo <= 0.0 <= hi
        verdict = "CROSSES 0 -- NOT statistically significant at 95%" if crosses_zero \
            else "does NOT cross 0 -- statistically significant at 95%"
        print("  {} - {}  ({})".format(a, b, question))
        print("    observed diff = {:+.4f}   95% CI = [{:+.4f}, {:+.4f}]   {}".format(
            diff, lo, hi, verdict))
        pairwise_rows.append((a, b, diff, lo, hi, crosses_zero))
    print()

    # ---- secondary: SPL, same treatment (per-condition only; no pairwise) ----
    if spl_values:
        print("=== SPL: 95% bootstrap CI (secondary) ===")
        print("{:<14} {:>4} {:>8} {:>8} {:>8}".format("condition", "n", "SPL", "CI_low", "CI_high"))
        spl_rows = []
        for cond, run_id in CONDITIONS:
            if cond not in spl_values:
                continue
            point, lo, hi, _ = bootstrap_ci(spl_values[cond], rng)
            print("{:<14} {:>4} {:>8.4f} {:>8.4f} {:>8.4f}".format(
                cond, len(spl_values[cond]), point, lo, hi))
            spl_rows.append((cond, len(spl_values[cond]), point, lo, hi))
        spl_csv_path = os.path.join(ANALYSIS_DIR, "spl_confidence_intervals.csv")
        with open(spl_csv_path, "w", newline="", encoding="utf-8") as f:
            import csv
            w = csv.writer(f)
            w.writerow(["condition", "n", "spl", "ci_low", "ci_high"])
            for cond, n, point, lo, hi in spl_rows:
                w.writerow([cond, n, round(point, 4), round(lo, 4), round(hi, 4)])
        print("CSV -> " + spl_csv_path)
    else:
        print("(no spl_plan data found -- skipping secondary SPL CIs)")


if __name__ == "__main__":
    main()
