"""
measure_perception_miss.py -- ground-truth PERCEPTION MISS rate for V6
(grounding-split): landmarks that were actually VISIBLE in the frame but NOT
extracted by the perceiver. Previously "not computable" (existing traces only
log cited/reported landmarks, never the full visible-instance ground truth).

## Step 0 decision: REPLAY, not re-run

V6 traces (outputs/v6*/.../traces.jsonl) already log per-step agent_pose
(position + heading_deg) for every step, across all 6 existing V6 run/split
combinations (verified: 0 missing poses anywhere). So this re-teleports the
habitat agent to each ALREADY-LOGGED pose and reads the semantic+depth
sensors directly -- ZERO perceiver/reasoner/DashScope API calls, zero
re-navigation. V6's actual decisions are never touched; this only adds
ground-truth logging on top of a completed run.

This is also the ONLY way to guarantee "byte-for-byte the same decisions":
vlm_client.py's own docstring says the API seed is a "best-effort" hint, not
a determinism guarantee -- a live re-run is not guaranteed reproducible, so
it could not satisfy that constraint even in principle. Replay sidesteps the
question entirely by never calling the model again.

## Replay fidelity, verified empirically before writing this (see branch notes)
  - position: exact round-trip (rounded-to-3-decimals log -> teleport -> re-read: identical)
  - semantic: 99.8% exact pixel match against a live-navigated frame at the
    same pose (rich, 195-category frame) -- the ~0.2% gap is edge/anti-
    aliasing pixels, immaterial for aggregate category-presence stats
  - depth: matches to ~3.6e-5 mean error, AFTER a real finding -- raw
    `sim.get_sensor_observations()` depth is in true meters, but
    `env.step()`'s wrapped obs (what the ORIGINAL run and all existing
    verifier/spatial_rules code actually consumes) divides by max_depth=10.0
    despite the sensor config's `normalize_depth: False`. This script applies
    the same /10.0 so median_depth_m matches the established convention --
    see MAX_DEPTH_M below. (Whether that convention is itself "correct" in an
    absolute sense is a separate, pre-existing question, out of scope here --
    this script just stays consistent with what the rest of the codebase
    already assumes obs["depth"] means.)

## No re-navigation
Only habitat_sim.Agent.set_state() + get_sensor_observations() are called.
env.step() is used ONLY to select the correct episode (reset-until-episode_id-
matches, the same pattern scripts/run_vln.py's --manifest already uses) --
never to move the agent within an episode.

  python scripts/measure_perception_miss.py --smoke --run v6_qwen3vlplus_seed100_percqwen3vlflash --split val_unseen
  python scripts/measure_perception_miss.py            # full run, all V6 variants x both splits (NOT run yet -- see branch notes)
"""

import argparse
import json
import math
import os
import sys
from collections import defaultdict

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(_PROJECT_ROOT, "src"))
sys.path.insert(0, _PROJECT_ROOT)
os.chdir(os.path.join(_PROJECT_ROOT, "habitat-lab"))

import numpy as np  # noqa: E402

from vln_grounding import rollout  # noqa: E402
from vln_grounding import metrics as M  # noqa: E402
from vln_grounding.semantic_support import build_id2name, candidate_categories  # noqa: E402
from vln_grounding.spatial_rules import THR  # noqa: E402

ANALYSIS_DIR = os.path.join(_PROJECT_ROOT, "analysis")

# Confirmed empirically (see module docstring): env.step()'s wrapped depth obs
# -- what verify_step()/spatial_rules.py have always consumed -- is the raw
# sim-level meters divided by this. Matches semantic_env.py's sensor config
# ("max_depth": 10.0). Replay must apply the same division to stay consistent
# with the rest of the pipeline's units.
MAX_DEPTH_M = 10.0

TAU_PIX = THR.visible_pix_frac  # 0.005 -- the SAME frozen LSR visibility threshold

V6_RUNS = [
    ("v6_qwen3vlplus_seed100", "V6"),
    ("v6_qwen3vlplus_seed100_percqwen3vlflash", "V6 (perc=flash)"),
    ("v6_qwen3vlplus_seed100_percqwen3vlplus", "V6 (perc=plus)"),
]


def _teleport_and_observe(env, position, heading_deg, return_rgb=False):
    """Zero navigation: directly sets the agent's pose and reads sensors.
    Returns (semantic[H,W] uint, depth[H,W] float32 in the SAME units
    obs["depth"] uses elsewhere in this codebase -- see MAX_DEPTH_M), plus
    rgb[H,W,C] uint8 as a third element when return_rgb=True."""
    import habitat_sim
    from habitat_sim.utils.common import quat_from_angle_axis

    agent = env.sim.get_agent(0)
    state = habitat_sim.AgentState()
    state.position = np.array(position, dtype=np.float32)
    state.rotation = quat_from_angle_axis(math.radians(heading_deg), np.array([0.0, 1.0, 0.0]))
    agent.set_state(state, reset_sensors=True)

    raw = env.sim.get_sensor_observations()
    sem = np.asarray(raw["semantic"])
    if sem.ndim == 3:
        sem = sem[..., 0]
    depth = np.asarray(raw["depth"]).astype(np.float32)
    if depth.ndim == 3:
        depth = depth[..., 0]
    depth = depth / MAX_DEPTH_M
    if return_rgb:
        return sem, depth, np.asarray(raw["rgb"])
    return sem, depth


def visible_instance_table(sem, depth, id2name, allow_list, tau_pix=TAU_PIX):
    """[{raw_category, canonical_names, pixel_fraction, median_depth_m}] for
    every RAW ground-truth category whose aggregate pixel fraction >= tau_pix
    (aggregated across all instance ids sharing that category name -- e.g.
    two separate chairs both count toward "chair"). canonical_names is the
    SAME candidate_categories() vocabulary mapping the perceiver's own
    landmarks go through -- both directions of this comparison use the
    identical function, so a vocab mismatch (raw MP3D name vs allow-list
    name using different code paths) cannot silently make everything look
    "missed"."""
    ids, counts = np.unique(sem, return_counts=True)
    total = int(sem.size)
    px_by_name = defaultdict(int)
    ids_by_name = defaultdict(list)
    for inst_id, px in zip(ids.tolist(), counts.tolist()):
        name = id2name.get(int(inst_id), "")
        if not name:
            continue
        px_by_name[name] += px
        ids_by_name[name].append(int(inst_id))

    table = []
    for name, px in px_by_name.items():
        frac = px / total if total else 0.0
        if frac < tau_pix:
            continue
        mask = np.isin(sem, ids_by_name[name])
        vals = depth[mask]
        vals = vals[vals > 0]
        med_depth = round(float(np.median(vals)), 3) if vals.size else None
        canon = candidate_categories(name, allow_list)
        table.append({
            "raw_category": name,
            "canonical_names": sorted(canon),
            "pixel_fraction": round(frac, 5),
            "median_depth_m": med_depth,
        })
    return table


def perceiver_canonical_set(perceiver_block, allow_list):
    """Union of candidate_categories() over every landmark the perceiver
    emitted this step. Same vocabulary function as the ground-truth side."""
    out = set()
    if not isinstance(perceiver_block, dict):
        return out
    for lm in perceiver_block.get("landmarks", []) or []:
        if not isinstance(lm, dict):
            continue
        name = lm.get("canonical_name") or lm.get("raw_name") or ""
        out |= candidate_categories(name, allow_list)
    return out


def step_miss_recall(visible_table, perceiver_set):
    """Only entries with a NON-EMPTY canonical mapping are auto-verifiable
    (an off-allow-list raw category is skipped, not counted as "missed" --
    same "not auto-verifiable" convention LSR/PSR already use elsewhere)."""
    checkable = [v for v in visible_table if v["canonical_names"]]
    extracted, missed = [], []
    for v in checkable:
        if set(v["canonical_names"]) & perceiver_set:
            extracted.append(v)
        else:
            missed.append(v)
    return checkable, extracted, missed


def replay_run(run_id, split, allow_list, smoke_episodes=None, verbose=False):
    """Replays every step of every episode in this run/split's traces.jsonl
    (or legacy traces.json for old runs). Returns (per_step_records,
    summary_dict). per_step_records carries enough detail for auditing (raw
    + canonical names on both sides)."""
    traces_path = os.path.join(_PROJECT_ROOT, "outputs", run_id, split, "traces.jsonl")
    if not os.path.exists(traces_path):
        traces_path = os.path.join(_PROJECT_ROOT, "outputs", run_id, split, "traces.json")
    if not os.path.exists(traces_path):
        return [], None
    steps = M.load_steps(traces_path)
    if not steps:
        return [], None

    by_episode = defaultdict(list)
    for s in steps:
        by_episode[str(s["episode_id"])].append(s)
    for eid in by_episode:
        by_episode[eid].sort(key=lambda s: s.get("step_id", 0))

    target_episode_ids = list(by_episode.keys())
    if smoke_episodes is not None:
        target_episode_ids = target_episode_ids[:smoke_episodes]
    targets = set(target_episode_ids)

    env = rollout.build_env(split, max_steps=60, verify=True)
    id2name_cache = {}
    records = []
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
                id2name_cache[scene_id] = build_id2name(env.sim.semantic_scene, key="index")
            id2name = id2name_cache[scene_id]

            if verbose:
                print("== episode {} ({} steps) ==".format(eid, len(by_episode[eid])))

            for s in by_episode[eid]:
                loop_broken = bool((s.get("loop_break") or {}).get("loop_break_fired"))
                pose = s.get("agent_pose") or {}
                pos, heading = pose.get("position"), pose.get("heading_deg")
                if pos is None or heading is None:
                    continue  # shouldn't happen -- verified 0 missing poses beforehand

                sem, depth = _teleport_and_observe(env, pos, heading)
                visible = visible_instance_table(sem, depth, id2name, allow_list)
                perc_set = perceiver_canonical_set(s.get("perceiver"), allow_list)
                checkable, extracted, missed = step_miss_recall(visible, perc_set)

                # precision (== PSR, computed independently here for the same-step
                # audit trail rather than re-reading perceiver.psr): of what the
                # perceiver claimed (already allow-list-filtered), how much is real.
                visible_canonical_all = {n for v in checkable for n in v["canonical_names"]}
                perc_correct = perc_set & visible_canonical_all

                rec = {
                    "episode_id": eid, "step_id": s.get("step_id"),
                    "loop_break_excluded": loop_broken,
                    "visible": visible, "checkable_n": len(checkable),
                    "extracted_n": len(extracted), "missed_n": len(missed),
                    "missed_categories": [m["raw_category"] for m in missed],
                    "extracted_categories": [e["raw_category"] for e in extracted],
                    "perceiver_canonical": sorted(perc_set),
                    "perceiver_checkable_n": len(perc_set),
                    "perceiver_correct_n": len(perc_correct),
                }
                records.append(rec)

                if verbose:
                    vis_c = sorted({n for v in checkable for n in v["canonical_names"]})
                    print("  step {:3d}  visible={}  extracted(perceiver)={}  MISSED={}".format(
                        s.get("step_id"), vis_c, sorted(perc_set),
                        [m["raw_category"] for m in missed]))
    finally:
        env.close()

    # metrics hygiene: exclude loop-break-forced steps, same as ILA/LSR/GSR
    hygiene_records = [r for r in records if not r["loop_break_excluded"]]
    visible_total = sum(r["checkable_n"] for r in hygiene_records)
    missed_total = sum(r["missed_n"] for r in hygiene_records)
    extracted_total = sum(r["extracted_n"] for r in hygiene_records)
    perc_checkable_total = sum(r["perceiver_checkable_n"] for r in hygiene_records)
    perc_correct_total = sum(r["perceiver_correct_n"] for r in hygiene_records)
    summary = {
        "run_id": run_id, "split": split,
        "steps_replayed": len(records), "steps_excluded_loop_break": len(records) - len(hygiene_records),
        "visible_landmarks_total": visible_total, "missed": missed_total,
        "miss_rate": round(missed_total / visible_total, 4) if visible_total else None,
        "recall": round(extracted_total / visible_total, 4) if visible_total else None,
        "precision": round(perc_correct_total / perc_checkable_total, 4) if perc_checkable_total else None,
    }
    return records, summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true",
                    help="replay only 2 episodes of one run/split and print "
                         "per-step visible/extracted/missed -- no files written")
    ap.add_argument("--run", default="v6_qwen3vlplus_seed100_percqwen3vlflash",
                    help="run_id to use for --smoke")
    ap.add_argument("--split", default="val_unseen", choices=["val_seen", "val_unseen"])
    args = ap.parse_args()

    allow_list = rollout.load_allow_list()
    print("allow_list ({} categories): {}".format(
        len(allow_list) if allow_list else 0, sorted(allow_list) if allow_list else None))
    print("tau_pix (visible_pix_frac):", TAU_PIX)
    print("max_depth_m (obs['depth'] normalization divisor):", MAX_DEPTH_M)
    print()

    if args.smoke:
        print("=== SMOKE: {} / {} (2 episodes, replay only) ===".format(args.run, args.split))
        records, summary = replay_run(args.run, args.split, allow_list,
                                      smoke_episodes=2, verbose=True)
        print()
        print("summary:", json.dumps(summary, indent=2))
        if summary and summary["visible_landmarks_total"] > 0 and summary["missed"] == summary["visible_landmarks_total"]:
            print("\n*** WARNING: 100% miss rate -- this is very likely the vocab-mismatch "
                 "bug (ground-truth categories and perceiver canonical_names not landing "
                 "in the same allow_list vocabulary), NOT a real result. Inspect the "
                 "per-step lines above before trusting this. ***")
        return

    # ---- full run: all V6 variants x both splits ----
    all_summaries = []
    for run_id, cond_label in V6_RUNS:
        for split in ("val_seen", "val_unseen"):
            print("=== {} ({}) / {} ===".format(run_id, cond_label, split))
            records, summary = replay_run(run_id, split, allow_list, verbose=False)
            if summary is None:
                print("  no data (missing/empty traces.jsonl/traces.json) -- skipped")
                continue
            summary["condition_label"] = cond_label
            all_summaries.append(summary)
            print("  ", json.dumps(summary, indent=2).replace("\n", "\n  "))

            if summary["visible_landmarks_total"] > 0 and summary["missed"] == summary["visible_landmarks_total"]:
                print("  *** WARNING: 100% miss rate for this run/split -- likely the "
                     "vocab-mismatch bug, not a real result. ***")

            # self-describing resolved config, dumped into the run dir
            cfg_path = os.path.join(_PROJECT_ROOT, "outputs", run_id, "perception_miss_config.json")
            with open(cfg_path, "w", encoding="utf-8") as f:
                json.dump({
                    "run_id": run_id, "split": split, "method": "replay",
                    "tau_pix": TAU_PIX, "max_depth_m": MAX_DEPTH_M,
                    "semantic_key": "index", "allow_list": sorted(allow_list) if allow_list else None,
                }, f, indent=2)

    # ---- standalone perception_miss_v6.csv ----
    os.makedirs(ANALYSIS_DIR, exist_ok=True)
    csv_path = os.path.join(ANALYSIS_DIR, "perception_miss_v6.csv")
    import csv as _csv
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = _csv.writer(f)
        w.writerow(["run_id", "condition_label", "split", "visible_landmarks_total",
                   "missed", "miss_rate", "recall", "precision",
                   "steps_replayed", "steps_excluded_loop_break"])
        for s in all_summaries:
            w.writerow([s["run_id"], s["condition_label"], s["split"],
                       s["visible_landmarks_total"], s["missed"], s["miss_rate"],
                       s["recall"], s["precision"], s["steps_replayed"],
                       s["steps_excluded_loop_break"]])
    print("\nCSV -> " + csv_path)

    _slot_into_failure_taxonomy(all_summaries)


def _slot_into_failure_taxonomy(summaries):
    """Replaces the 'not computable' perception_miss cells for V6 conditions
    in the existing analysis/failure_taxonomy.csv and .md with real numbers.
    Leaves every other row (V0/V1/V5/V7, all other families/buckets)
    untouched -- this only ever rewrites perception_miss rows for the three
    V6 condition labels."""
    csv_path = os.path.join(ANALYSIS_DIR, "failure_taxonomy.csv")
    if not os.path.exists(csv_path):
        print("\n(analysis/failure_taxonomy.csv not found -- skipping report slot-in; "
             "perception_miss_v6.csv above stands alone.)")
        return

    import csv as _csv
    by_cond_split = {(s["condition_label"], s["split"]): s for s in summaries}

    rows = []
    with open(csv_path, "r", newline="", encoding="utf-8") as f:
        reader = _csv.DictReader(f)
        fieldnames = reader.fieldnames
        for row in reader:
            if row.get("bucket") == "perception_miss" and row.get("family") == "PERCEPTION":
                key = (row["condition"], row["split"])
                s = by_cond_split.get(key)
                if s is not None:
                    row["count"] = s["missed"]
                    row["denominator"] = s["visible_landmarks_total"]
                    row["denominator_desc"] = "visible ground-truth landmarks (replay)"
                    row["pct"] = s["miss_rate"]
                    row["extra"] = "measured via replay, see scripts/measure_perception_miss.py"
            rows.append(row)

    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = _csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)
    print("Updated -> " + csv_path + " (perception_miss rows for V6 conditions replaced)")

    report_path = os.path.join(ANALYSIS_DIR, "failure_taxonomy_report.md")
    if not os.path.exists(report_path):
        return
    with open(report_path, "r", encoding="utf-8") as f:
        text = f.read()

    # The wide pivoted Deliverable-1 tables are fragile to patch cell-by-cell
    # (column order/count varies with which runs happen to be included) --
    # append a standalone results section instead of surgically editing them.

    note = ("\n## Perception miss -- now measured (was \"not computable\")\n\n"
           "Measured via replay (`scripts/measure_perception_miss.py`) -- ground-"
           "truth visible-instance table vs. the perceiver's already-logged "
           "landmark list, at the exact already-logged pose for every step. "
           "Zero perceiver/reasoner/API calls; V6's decisions are untouched.\n\n"
           "| condition | split | visible landmarks | missed | miss_rate | recall | precision |\n"
           "|---|---|---|---|---|---|---|\n")
    for (cond, split), s in sorted(by_cond_split.items()):
        note += "| {} | {} | {} | {} | {} | {} | {} |\n".format(
            cond, split, s["visible_landmarks_total"], s["missed"],
            "{:.1%}".format(s["miss_rate"]) if s["miss_rate"] is not None else "-",
            "{:.1%}".format(s["recall"]) if s["recall"] is not None else "-",
            "{:.1%}".format(s["precision"]) if s["precision"] is not None else "-")
    note += ("\nThe `perception_miss` rows in `failure_taxonomy.csv` have been updated "
            "with these same numbers for the three V6 conditions (every other "
            "condition/bucket/row in that CSV is untouched). The wide pivoted "
            "Deliverable 1 tables further up THIS document are NOT edited in place -- "
            "their column layout is fragile to patch cell-by-cell and depends on "
            "which runs happen to be included -- so their `perception_miss` cells "
            "still literally read \"not computable\"; this section is the source of "
            "truth for the real numbers until that report is regenerated fresh from "
            "the (now-updated) CSV. Every non-V6 condition (V0/V1/V5/V7) has no "
            "perceiver stage at all, so perception_miss genuinely stays not "
            "computable for them -- not an oversight.\n")

    if "## Perception miss -- now measured" not in text:
        text = text.rstrip("\n") + "\n" + note
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(text)
    print("Updated -> " + report_path + " (appended perception_miss results section)")


if __name__ == "__main__":
    main()
