"""
perception_category_breakdown.py -- WHICH specific landmark categories drive
V6's aggregate miss/hallucination rates (measure_perception_miss.py only
reported pooled totals, never a per-category split). READ-ONLY, same replay
method as measure_perception_miss.py -- zero perceiver/reasoner/API calls, no
new episodes. Reuses that script's exact replay functions (imported, not
duplicated) so the methodology is identical.

## Two separate tables, on purpose (see module docstring reasoning)

`candidate_categories()` (semantic_support.py) is an ASYMMETRIC synonym
expansion: candidate_categories("chair", allow_list) -> {chair, seating,
stool}, but candidate_categories("seating", allow_list) -> {seating} only.
Grouping ground-truth misses by CANONICAL name would triple-count a single
real chair instance across chair/seating/stool. So:

  - Ground-truth miss rate is grouped by RAW MP3D category name (from
    id2name -- unique, no expansion, no double-counting).
  - Perceiver hallucination rate is grouped by the perceiver's own claimed
    canonical_name (a single string per landmark, no set-expansion ambiguity
    -- it's literally what the perceiver said).

These answer two different, complementary questions: "which real-world
categories does the perceiver most often fail to report" vs. "which claimed
categories does the perceiver most often get wrong."

  python scripts/perception_category_breakdown.py
"""

import csv
import os
import sys
from collections import defaultdict

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # sibling import below
sys.path.insert(0, os.path.join(_PROJECT_ROOT, "src"))
sys.path.insert(0, _PROJECT_ROOT)

from vln_grounding import rollout  # noqa: E402
from vln_grounding.semantic_support import candidate_categories, norm_noun  # noqa: E402
import measure_perception_miss as pm  # noqa: E402 -- reuses its replay_run(), V6_RUNS, etc.

ANALYSIS_DIR = os.path.join(_PROJECT_ROOT, "analysis")
MIN_N = 15  # below this many observations, flag as low-confidence rather than hide


def replay_with_category_breakdown(run_id, split, allow_list):
    """Mirrors measure_perception_miss.replay_run()'s replay loop exactly
    (same teleport/observe/visible_instance_table calls), but additionally
    keys the perceiver side by each landmark's own claimed canonical_name
    (not the expanded synonym set replay_run() itself works with)."""
    traces_path = os.path.join(_PROJECT_ROOT, "outputs", run_id, split, "traces.jsonl")
    if not os.path.exists(traces_path):
        traces_path = os.path.join(_PROJECT_ROOT, "outputs", run_id, split, "traces.json")
    if not os.path.exists(traces_path):
        return None
    steps = pm.M.load_steps(traces_path)
    if not steps:
        return None

    by_episode = defaultdict(list)
    for s in steps:
        by_episode[str(s["episode_id"])].append(s)
    for eid in by_episode:
        by_episode[eid].sort(key=lambda s: s.get("step_id", 0))
    targets = set(by_episode.keys())

    env = rollout.build_env(split, max_steps=60, verify=True)
    id2name_cache = {}
    gt_stats = defaultdict(lambda: {"visible_n": 0, "missed_n": 0, "extracted_n": 0})
    perc_stats = defaultdict(lambda: {"claimed_n": 0, "correct_n": 0, "hallucinated_n": 0})
    try:
        found = 0
        for _ in range(len(env.episodes)):
            if found >= len(targets):
                break
            env.reset()
            eid = str(env.current_episode.episode_id)
            if eid not in targets:
                continue
            found += 1
            scene_id = str(env.current_episode.scene_id)
            if scene_id not in id2name_cache:
                id2name_cache[scene_id] = pm.build_id2name(env.sim.semantic_scene, key="index")
            id2name = id2name_cache[scene_id]

            for s in by_episode[eid]:
                if (s.get("loop_break") or {}).get("loop_break_fired"):
                    continue  # metrics hygiene -- same exclusion as everywhere else
                pose = s.get("agent_pose") or {}
                pos, heading = pose.get("position"), pose.get("heading_deg")
                if pos is None or heading is None:
                    continue

                sem, depth = pm._teleport_and_observe(env, pos, heading)
                visible = pm.visible_instance_table(sem, depth, id2name, allow_list)
                perc_set = pm.perceiver_canonical_set(s.get("perceiver"), allow_list)

                # ground truth: grouped by RAW category (no double-counting)
                for v in visible:
                    if not v["canonical_names"]:
                        continue
                    key = v["raw_category"]
                    gt_stats[key]["visible_n"] += 1
                    if set(v["canonical_names"]) & perc_set:
                        gt_stats[key]["extracted_n"] += 1
                    else:
                        gt_stats[key]["missed_n"] += 1

                visible_canonical_all = {n for v in visible for n in v["canonical_names"]}

                # perceiver side: grouped by the perceiver's OWN claimed name
                perc_block = s.get("perceiver") or {}
                for lm in perc_block.get("landmarks", []) or []:
                    if not isinstance(lm, dict):
                        continue
                    claimed = lm.get("canonical_name") or lm.get("raw_name") or ""
                    claimed_norm = norm_noun(claimed)
                    if not claimed_norm:
                        continue
                    cats = candidate_categories(claimed, allow_list)
                    if not cats:
                        continue  # off-allow-list claim -- not auto-verifiable, skip
                    perc_stats[claimed_norm]["claimed_n"] += 1
                    if cats & visible_canonical_all:
                        perc_stats[claimed_norm]["correct_n"] += 1
                    else:
                        perc_stats[claimed_norm]["hallucinated_n"] += 1
    finally:
        env.close()

    return gt_stats, perc_stats


def merge_stats(target, source):
    for k, v in source.items():
        for field, val in v.items():
            target[k][field] += val


def main():
    allow_list = rollout.load_allow_list()
    print("allow_list ({} categories): {}".format(
        len(allow_list) if allow_list else 0, sorted(allow_list) if allow_list else None))
    print("(pooled across all 3 V6 variants x both splits -- same replay method as "
         "measure_perception_miss.py, zero API calls, no new episodes)")
    print()

    pooled_gt = defaultdict(lambda: {"visible_n": 0, "missed_n": 0, "extracted_n": 0})
    pooled_perc = defaultdict(lambda: {"claimed_n": 0, "correct_n": 0, "hallucinated_n": 0})

    for run_id, cond_label in pm.V6_RUNS:
        for split in ("val_seen", "val_unseen"):
            result = replay_with_category_breakdown(run_id, split, allow_list)
            if result is None:
                continue
            gt_stats, perc_stats = result
            merge_stats(pooled_gt, gt_stats)
            merge_stats(pooled_perc, perc_stats)
            print("replayed {} / {}: {} ground-truth categories, {} perceiver-claimed categories seen".format(
                run_id, split, len(gt_stats), len(perc_stats)))

    print()

    # ---- ground-truth miss rate by category ----
    os.makedirs(ANALYSIS_DIR, exist_ok=True)
    gt_csv = os.path.join(ANALYSIS_DIR, "perception_miss_by_category.csv")
    gt_rows = []
    for cat, s in pooled_gt.items():
        n = s["visible_n"]
        miss_rate = round(s["missed_n"] / n, 4) if n else None
        gt_rows.append((cat, n, s["missed_n"], s["extracted_n"], miss_rate))
    gt_rows.sort(key=lambda r: (-(r[4] or 0), -r[1]))  # worst miss_rate first, then by N

    with open(gt_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["raw_category", "visible_n", "missed_n", "extracted_n", "miss_rate", "low_confidence_n_lt_15"])
        for cat, n, missed, extracted, rate in gt_rows:
            w.writerow([cat, n, missed, extracted, rate, n < MIN_N])
    print("CSV -> " + gt_csv)
    print()
    print("=== Ground-truth miss rate by category (worst first; visible_n >= {}) ===".format(MIN_N))
    print("{:<14} {:>6} {:>7} {:>10} {:>10}".format("category", "n", "missed", "extracted", "miss_rate"))
    for cat, n, missed, extracted, rate in gt_rows:
        if n < MIN_N:
            continue
        print("{:<14} {:>6} {:>7} {:>10} {:>10.1%}".format(cat, n, missed, extracted, rate))
    low_n = [r for r in gt_rows if r[1] < MIN_N]
    if low_n:
        print("\n(low-confidence, n<{}, shown in CSV but omitted above: {})".format(
            MIN_N, ", ".join(r[0] for r in low_n)))
    print()

    # ---- perceiver hallucination rate by claimed category ----
    perc_csv = os.path.join(ANALYSIS_DIR, "perceiver_hallucination_by_category.csv")
    perc_rows = []
    for cat, s in pooled_perc.items():
        n = s["claimed_n"]
        halluc_rate = round(s["hallucinated_n"] / n, 4) if n else None
        perc_rows.append((cat, n, s["hallucinated_n"], s["correct_n"], halluc_rate))
    perc_rows.sort(key=lambda r: (-(r[4] or 0), -r[1]))

    with open(perc_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["claimed_category", "claimed_n", "hallucinated_n", "correct_n",
                   "hallucination_rate", "low_confidence_n_lt_15"])
        for cat, n, halluc, correct, rate in perc_rows:
            w.writerow([cat, n, halluc, correct, rate, n < MIN_N])
    print("CSV -> " + perc_csv)
    print()
    print("=== Perceiver hallucination rate by claimed category (worst first; claimed_n >= {}) ===".format(MIN_N))
    print("{:<14} {:>6} {:>12} {:>9} {:>10}".format("category", "n", "hallucinated", "correct", "halluc_rate"))
    for cat, n, halluc, correct, rate in perc_rows:
        if n < MIN_N:
            continue
        print("{:<14} {:>6} {:>12} {:>9} {:>10.1%}".format(cat, n, halluc, correct, rate))
    low_n = [r for r in perc_rows if r[1] < MIN_N]
    if low_n:
        print("\n(low-confidence, n<{}, shown in CSV but omitted above: {})".format(
            MIN_N, ", ".join(r[0] for r in low_n)))


if __name__ == "__main__":
    main()
