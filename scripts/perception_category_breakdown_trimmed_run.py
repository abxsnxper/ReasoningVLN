"""
perception_category_breakdown_trimmed_run.py -- same replay methodology as
perception_category_breakdown.py (READ-ONLY, teleport-replay, zero API
calls), applied to a SINGLE run_id passed on the command line instead of the
hardcoded pm.V6_RUNS pool. Built to check the trimmed-vocabulary run
(v6_..._exbathtub-bed-curtain-fireplace-mirror-plant-sink-toilet-tv_monitor)
against the existing baseline category breakdown in
analysis/perception_miss_by_category.csv /
analysis/perceiver_hallucination_by_category.csv, without touching those
pooled baseline files.

  python scripts/perception_category_breakdown_trimmed_run.py <run_id> [split ...]
"""

import csv
import os
import sys

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(_PROJECT_ROOT, "src"))
sys.path.insert(0, _PROJECT_ROOT)

from vln_grounding import rollout  # noqa: E402
import perception_category_breakdown as pcb  # noqa: E402

ANALYSIS_DIR = os.path.join(_PROJECT_ROOT, "analysis")


def main():
    run_id = sys.argv[1]
    splits = sys.argv[2:] or ["val_unseen"]

    allow_list = rollout.load_allow_list()
    print("run_id: {}".format(run_id))
    print("splits: {}".format(splits))
    print("allow_list ({} categories): {}".format(
        len(allow_list) if allow_list else 0, sorted(allow_list) if allow_list else None))
    print()

    pooled_gt = {}
    pooled_perc = {}

    def merge(target, source):
        for k, v in source.items():
            if k not in target:
                target[k] = dict(v)
            else:
                for field, val in v.items():
                    target[k][field] = target[k].get(field, 0) + val

    for split in splits:
        result = pcb.replay_with_category_breakdown(run_id, split, allow_list)
        if result is None:
            print("skip {} / {} (traces.jsonl/traces.json not found)".format(run_id, split))
            continue
        gt_stats, perc_stats = result
        merge(pooled_gt, gt_stats)
        merge(pooled_perc, perc_stats)
        print("replayed {} / {}: {} ground-truth categories, {} perceiver-claimed categories".format(
            run_id, split, len(gt_stats), len(perc_stats)))
    print()

    safe_run_id = run_id.replace("/", "_")
    gt_csv = os.path.join(ANALYSIS_DIR, "perception_miss_by_category_{}.csv".format(safe_run_id))
    gt_rows = []
    for cat, s in pooled_gt.items():
        n = s["visible_n"]
        miss_rate = round(s["missed_n"] / n, 4) if n else None
        gt_rows.append((cat, n, s["missed_n"], s["extracted_n"], miss_rate))
    gt_rows.sort(key=lambda r: (-(r[4] or 0), -r[1]))
    with open(gt_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["raw_category", "visible_n", "missed_n", "extracted_n", "miss_rate"])
        for row in gt_rows:
            w.writerow(row)
    print("CSV -> " + gt_csv)
    print()
    print("=== Ground-truth miss rate by category (worst first) ===")
    print("{:<14} {:>6} {:>7} {:>10} {:>10}".format("category", "n", "missed", "extracted", "miss_rate"))
    for cat, n, missed, extracted, rate in gt_rows:
        print("{:<14} {:>6} {:>7} {:>10} {:>10}".format(
            cat, n, missed, extracted, "{:.1%}".format(rate) if rate is not None else "n/a"))
    print()

    perc_csv = os.path.join(ANALYSIS_DIR, "perceiver_hallucination_by_category_{}.csv".format(safe_run_id))
    perc_rows = []
    for cat, s in pooled_perc.items():
        n = s["claimed_n"]
        halluc_rate = round(s["hallucinated_n"] / n, 4) if n else None
        perc_rows.append((cat, n, s["hallucinated_n"], s["correct_n"], halluc_rate))
    perc_rows.sort(key=lambda r: (-(r[4] or 0), -r[1]))
    with open(perc_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["claimed_category", "claimed_n", "hallucinated_n", "correct_n", "hallucination_rate"])
        for row in perc_rows:
            w.writerow(row)
    print("CSV -> " + perc_csv)
    print()
    print("=== Perceiver hallucination rate by claimed category (worst first) ===")
    print("{:<14} {:>6} {:>12} {:>9} {:>10}".format("category", "n", "hallucinated", "correct", "halluc_rate"))
    for cat, n, halluc, correct, rate in perc_rows:
        print("{:<14} {:>6} {:>12} {:>9} {:>10}".format(
            cat, n, halluc, correct, "{:.1%}".format(rate) if rate is not None else "n/a"))


if __name__ == "__main__":
    main()
