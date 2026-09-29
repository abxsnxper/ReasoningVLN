"""
perceiver_confidence_calibration.py -- does the perceiver's own stated
`confidence` per landmark actually track whether that claim was correct
(matches ground truth) or hallucinated? READ-ONLY, same teleport-replay
methodology as measure_perception_miss.py / perception_category_breakdown.py
-- zero API calls, no new episodes. Reuses those scripts' exact replay
functions (imported, not duplicated).

Unlike perception_category_breakdown.py (which aggregates per CATEGORY),
this keeps one record per individual claimed landmark: (confidence,
correct/hallucinated). That's what a confidence-threshold-filter decision
needs -- not "which categories are bad" but "does confidence separate good
claims from bad ones at all, regardless of category."

  python scripts/perceiver_confidence_calibration.py <run_id> [split ...]
"""

import csv
import os
import sys
from collections import defaultdict

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(_PROJECT_ROOT, "src"))
sys.path.insert(0, _PROJECT_ROOT)

from vln_grounding import rollout  # noqa: E402
from vln_grounding.semantic_support import candidate_categories  # noqa: E402
import measure_perception_miss as pm  # noqa: E402

ANALYSIS_DIR = os.path.join(_PROJECT_ROOT, "analysis")


def replay_claim_confidence(run_id, split, allow_list):
    """Returns a list of (confidence, correct: bool) for every INDIVIDUAL
    claimed landmark that has both a numeric confidence and an
    auto-verifiable canonical_name (on-allow-list) -- mirrors
    perception_category_breakdown.py's hallucination check exactly, just
    kept per-claim instead of aggregated per-category."""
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
    records = []  # (confidence, correct)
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
                    continue
                pose = s.get("agent_pose") or {}
                pos, heading = pose.get("position"), pose.get("heading_deg")
                if pos is None or heading is None:
                    continue

                sem, depth = pm._teleport_and_observe(env, pos, heading)
                visible = pm.visible_instance_table(sem, depth, id2name, allow_list)
                visible_canonical_all = {n for v in visible for n in v["canonical_names"]}

                perc_block = s.get("perceiver") or {}
                for lm in perc_block.get("landmarks", []) or []:
                    if not isinstance(lm, dict):
                        continue
                    conf = lm.get("confidence")
                    if conf is None:
                        continue
                    claimed = lm.get("canonical_name") or lm.get("raw_name") or ""
                    cats = candidate_categories(claimed, allow_list)
                    if not cats:
                        continue  # off-allow-list claim -- not auto-verifiable, skip
                    correct = bool(cats & visible_canonical_all)
                    records.append((float(conf), correct))
    finally:
        env.close()

    return records


def summarize(label, records):
    if not records:
        print("{}: no auto-verifiable claims with confidence found".format(label))
        return None, None
    correct = [c for c, ok in records if ok]
    halluc = [c for c, ok in records if not ok]
    n = len(records)
    print("{} -- n={} claims ({} correct, {} hallucinated)".format(label, n, len(correct), len(halluc)))
    mean_conf_correct = sum(correct) / len(correct) if correct else None
    mean_conf_halluc = sum(halluc) / len(halluc) if halluc else None
    if mean_conf_correct is not None:
        print("  mean confidence | correct claims     : {:.3f}".format(mean_conf_correct))
    if mean_conf_halluc is not None:
        print("  mean confidence | hallucinated claims : {:.3f}".format(mean_conf_halluc))
    # simple threshold sweep: what happens to precision/recall if we drop
    # everything below a cutoff?
    print("  {:<10} {:>10} {:>10} {:>10} {:>10}".format(
        "cutoff", "kept_n", "kept_frac", "correct_%", "dropped_correct_%"))
    sweep_rows = []
    for cutoff in (0.0, 0.3, 0.5, 0.6, 0.7, 0.8, 0.9):
        kept = [(c, ok) for c, ok in records if c >= cutoff]
        dropped = [(c, ok) for c, ok in records if c < cutoff]
        kept_correct_pct = (sum(1 for _, ok in kept if ok) / len(kept) * 100) if kept else float("nan")
        dropped_correct_n = sum(1 for _, ok in dropped if ok)
        dropped_correct_pct = (dropped_correct_n / len(correct) * 100) if correct else float("nan")
        print("  {:<10.2f} {:>10} {:>9.1%} {:>9.1f}% {:>9.1f}%".format(
            cutoff, len(kept), len(kept) / n, kept_correct_pct, dropped_correct_pct))
        sweep_rows.append((cutoff, len(kept), round(len(kept) / n, 4),
                           round(kept_correct_pct, 2), round(dropped_correct_pct, 2)))
    print()
    return (n, len(correct), len(halluc), mean_conf_correct, mean_conf_halluc), sweep_rows


def main():
    run_id = sys.argv[1]
    splits = sys.argv[2:] or ["val_unseen"]
    allow_list = rollout.load_allow_list()

    all_records = []
    for split in splits:
        recs = replay_claim_confidence(run_id, split, allow_list)
        if recs is None:
            print("skip {} / {} (traces.jsonl/traces.json not found)".format(run_id, split))
            continue
        all_records.extend(recs)
        print("replayed {} / {}: {} claims with confidence".format(run_id, split, len(recs)))
    print()
    summary, sweep_rows = summarize(run_id, all_records)
    if summary is None:
        return

    os.makedirs(ANALYSIS_DIR, exist_ok=True)
    safe_run_id = run_id.replace("/", "_")
    csv_path = os.path.join(ANALYSIS_DIR, "perceiver_confidence_calibration_{}.csv".format(safe_run_id))
    n, n_correct, n_halluc, mean_conf_correct, mean_conf_halluc = summary
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["run_id", "n_claims", "n_correct", "n_hallucinated",
                   "mean_confidence_correct", "mean_confidence_hallucinated"])
        w.writerow([run_id, n, n_correct, n_halluc,
                   round(mean_conf_correct, 4) if mean_conf_correct is not None else "",
                   round(mean_conf_halluc, 4) if mean_conf_halluc is not None else ""])
        w.writerow([])
        w.writerow(["cutoff", "kept_n", "kept_frac", "kept_correct_pct", "dropped_correct_pct"])
        for row in sweep_rows:
            w.writerow(row)
    print("CSV -> " + csv_path)


if __name__ == "__main__":
    main()
