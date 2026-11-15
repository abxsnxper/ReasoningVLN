"""
build_failure_taxonomy.py -- READ-ONLY analysis over EXISTING outputs/ traces.
Runs no episodes, changes no condition/verifier/metric code. Produces:

  analysis/failure_taxonomy_report.md
  analysis/failure_taxonomy.csv

See analysis/failure_taxonomy_report.md's own header for the full method,
inclusion/exclusion list, and the mapping decisions confirmed with the user
before this was written (2026-08-27): unmapped existing labels go in an
"unclassified" bucket rather than being forced into the four families;
missing_stop uses success_radius=3.0m as "recognised goal region"; scope is
qwen3-vl-plus only; V7 (no *_episodes.jsonl) has its per-episode outcome
reconstructed from each episode's last logged step.

  python scripts/build_failure_taxonomy.py
"""

import csv
import json
import os
import sys
from collections import defaultdict

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # sibling report renderer
sys.path.insert(0, os.path.join(_PROJECT_ROOT, "src"))
sys.path.insert(0, _PROJECT_ROOT)

from vln_grounding import metrics as M  # noqa: E402

OUTPUTS_DIR = os.path.join(_PROJECT_ROOT, "outputs")
ANALYSIS_DIR = os.path.join(_PROJECT_ROOT, "analysis")
SUCCESS_RADIUS = M.SUCCESS_RADIUS  # 3.0m -- same threshold the plan's own SR uses

# --------------------------------------------------------------------------- #
# run inclusion / exclusion (confirmed with the user before writing this)
# --------------------------------------------------------------------------- #
# (run_id, condition_label, model_display) -- condition_label is what gets
# reported, separate from the literal directory-name prefix so variants (V6's
# three perceiver ablations, and now the same condition run under a different
# model) can be told apart in the report. model_display is verified per-run
# (config.json where present, else the episode record's own "model" field --
# NOT assumed/hardcoded; see the model-detection check done before this list
# was written). V6's grounding-split runs show "reasoner / perceiver".
INCLUDED_RUNS = [
    ("v0_qwen3vlplus_seed100", "V0", "qwen3-vl-plus"),
    ("v0_kimik26_seed100", "V0 (kimi)", "kimi-k2.6"),
    ("v1_qwen3vlplus_seed100", "V1", "qwen3-vl-plus"),
    ("v1_kimik26_seed100", "V1 (kimi)", "kimi-k2.6"),
    ("v1_qwen38max_seed100", "V1 (qwen3.8-max)", "qwen3.8-max"),
    ("v2_qwen3vlplus_seed100", "V2", "qwen3-vl-plus"),
    ("v5_qwen3vlplus_seed100", "V5", "qwen3-vl-plus"),
    ("v6_qwen3vlplus_seed100", "V6", "qwen3-vl-plus (reasoner) / qwen3-vl-flash (perceiver)"),
    ("v6_qwen3vlplus_seed100_percqwen3vlflash", "V6 (perc=flash)",
     "qwen3-vl-plus (reasoner) / qwen3-vl-flash (perceiver)"),
    ("v6_qwen3vlplus_seed100_percqwen3vlplus", "V6 (perc=plus)",
     "qwen3-vl-plus (reasoner) / qwen3-vl-plus (perceiver)"),
    ("v7_qwen3vlplus_seed100", "V7", "qwen3-vl-plus"),
    ("v7_qwen3vlplus_seed101", "V7 (seed101)", "qwen3-vl-plus"),
]

# run_ids newly added relative to the previous (qwen3-vl-plus-only) report,
# printed at the top of this script's stdout output for an auditable delta.
NEWLY_INCLUDED = [
    "v0_kimik26_seed100", "v1_kimik26_seed100", "v1_qwen38max_seed100",
    "v2_qwen3vlplus_seed100",
]

EXCLUDED_RUNS = [
    ("v6_1_qwen3vlplus_seed100_percqwen3vlflash",
     "V6.1 -- explicitly excluded per task scope (run_id prefix 'v6_1_'); "
     "has no val_unseen run and is not reported here"),
    ("v3_qwen3vlplus_seed100",
     "the NEW plan-V3 (conservative execution gate) -- checked its own "
     "config.json: \"episodes\": 2, and its val_seen traces_episodes.jsonl "
     "has only 2 lines. This is a SMOKE run, not a full run -- excluded per "
     "the explicit rule (include V3 only if it has a full run). No val_unseen "
     "dir exists for it at all."),
    ("v4_qwen3vlplus_seed100",
     "checked, not assumed: diffed against v7_qwen3vlplus_seed100's "
     "config.json and traces.json -- identical in every field except "
     "run_id/condition (\"V4\"->\"V7\"). Confirmed exact duplicate "
     "(pre-renumbering leftover, migrated, never deleted) -- excluded."),
    ("v4_qwen3vlplus_seed101",
     "checked, not assumed: diffed against v7_qwen3vlplus_seed101 the same "
     "way -- identical except run_id/condition. Confirmed exact duplicate, excluded."),
]

# --------------------------------------------------------------------------- #
# label -> family mapping (confirmed with the user before writing this)
# --------------------------------------------------------------------------- #
# existing verify_step() error_label -> (family, bucket_name)
LABEL_FAMILY = {
    "unsupported_landmark": ("PERCEPTION", "hallucinated_landmark"),
    "action_trace_inconsistency": ("REASONING", "wrong_reasoning_action"),
    "premature_stop": ("STOPPING", "premature_stop"),
    # confirmed: none of the following map cleanly to a named family subtype
    # -- reported in a separate UNCLASSIFIED bucket, not forced.
    "wrong_spatial_relation": ("UNCLASSIFIED", "wrong_spatial_relation"),
    "obstacle_ignored": ("UNCLASSIFIED", "obstacle_ignored"),
    "schema_error": ("UNCLASSIFIED", "schema_error"),
    "invalid_frame_reference": ("UNCLASSIFIED", "invalid_frame_reference"),
    "instruction_mismatch": ("UNCLASSIFIED", "instruction_mismatch"),
}

# perception_miss ("relevant landmark visible but NOT extracted by the
# perceiver") is NOT computable from existing traces: the raw semantic mask
# is never persisted to traces.json, only derived scalars (pixel_frac etc.)
# for landmarks that were ALREADY cited/reported. Computing perception_miss
# would require re-deriving ground-truth category presence from the live
# semantic sensor, which is re-running episodes -- explicitly out of scope
# for this read-only task. Reported as "not computable", not invented.
PERCEPTION_MISS_NOTE = (
    "the raw semantic mask is never persisted in traces.json (only derived "
    "per-cited-landmark scalars are), so 'a landmark was visible but never "
    "reported' cannot be reconstructed without re-running episodes against "
    "the live semantic sensor, which is out of scope for this read-only analysis."
)


def discover(run_id: str):
    """Returns {split: (episodes_path_or_None, traces_path)} for a run dir."""
    run_dir = os.path.join(OUTPUTS_DIR, run_id)
    out = {}
    if not os.path.isdir(run_dir):
        return out
    for split in ("val_seen", "val_unseen"):
        split_dir = os.path.join(run_dir, split)
        if not os.path.isdir(split_dir):
            continue
        ep_path = os.path.join(split_dir, "traces_episodes.jsonl")
        tr_path = os.path.join(split_dir, "traces.jsonl")
        if not os.path.exists(tr_path):
            tr_path = os.path.join(split_dir, "traces.json")
        if not os.path.exists(tr_path):
            continue
        out[split] = (ep_path if os.path.exists(ep_path) else None, tr_path)
    return out


def load_steps(traces_path: str):
    return M.load_steps(traces_path)


def episode_outcomes(episodes_path, traces_path, max_steps=60):
    """Returns {episode_id: {"success": bool, "steps": int, "stopped": bool,
    "reconstructed": bool}}. Uses the live episodes.jsonl if present;
    otherwise reconstructs from the LAST step per episode_id in traces.json
    (confirmed method for V7, which has no episodes.jsonl at all)."""
    out = {}
    if episodes_path and os.path.exists(episodes_path):
        for e in M.load_jsonl(episodes_path):
            out[str(e["episode_id"])] = {
                "success": bool(M.r2r_success(e)),
                "steps": e.get("metrics", {}).get("steps"),
                "stopped": bool(e.get("metrics", {}).get("stopped")),
                "reconstructed": False,
            }
        return out
    # reconstruction path (V7)
    steps = load_steps(traces_path)
    by_ep = defaultdict(list)
    for s in steps:
        by_ep[str(s["episode_id"])].append(s)
    for eid, ep_steps in by_ep.items():
        ep_steps.sort(key=lambda s: s.get("step_id", 0))
        last = ep_steps[-1]
        d = last.get("habitat_metrics", {}).get("distance_to_goal")
        out[eid] = {
            # R2R-CE; last step's DTG is pre-action, which equals final DTG when it's a stop
            "success": bool(last.get("action") == "stop" and d is not None and d <= SUCCESS_RADIUS),
            "steps": len(ep_steps),
            "stopped": bool(last.get("action") == "stop"),
            "reconstructed": True,
        }
    return out


# --------------------------------------------------------------------------- #
# Deliverable 1: grouped failure taxonomy
# --------------------------------------------------------------------------- #
def deliverable_1(run_data):
    """run_data: {(condition, split): {"outcomes": {...}, "steps": [...]}}
    Returns (step_rows, episode_rows, family_rollup_rows) -- long/tidy for CSV."""
    step_rows, episode_rows, family_rows = [], [], []

    for (cond, split), d in run_data.items():
        outcomes = d["outcomes"]
        steps = d["steps"]
        failed_ids = {eid for eid, o in outcomes.items() if not o["success"]}
        n_failed_eps = len(failed_ids)

        failed_steps = [s for s in steps if str(s["episode_id"]) in failed_ids]
        n_failed_steps = len(failed_steps)

        # --- per-step: existing error_label -> family/bucket, counted over FAILED episodes' steps
        label_counts = defaultdict(int)
        for s in failed_steps:
            lbl = s.get("error_label")
            if lbl:
                label_counts[lbl] += 1

        family_step_totals = defaultdict(int)
        for lbl, n in label_counts.items():
            fam, bucket = LABEL_FAMILY.get(lbl, ("UNCLASSIFIED", lbl))
            pct = (n / n_failed_steps) if n_failed_steps else None
            step_rows.append({
                "condition": cond, "split": split, "family": fam, "bucket": bucket,
                "source_label": lbl, "level": "step", "count": n,
                "denominator": n_failed_steps, "denominator_desc": "steps in failed episodes",
                "pct": round(pct, 4) if pct is not None else None,
            })
            family_step_totals[fam] += n

        # --- per-step: missing_stop (independently computed, may overlap error_label)
        missing_stop_n = sum(
            1 for s in failed_steps
            if s.get("action") != "stop"
            and (s.get("habitat_metrics", {}).get("distance_to_goal") is not None)
            and s["habitat_metrics"]["distance_to_goal"] <= SUCCESS_RADIUS
        )
        pct = (missing_stop_n / n_failed_steps) if n_failed_steps else None
        step_rows.append({
            "condition": cond, "split": split, "family": "STOPPING", "bucket": "missing_stop",
            "source_label": "(derived: dtg<=3.0m & action!=stop)", "level": "step",
            "count": missing_stop_n, "denominator": n_failed_steps,
            "denominator_desc": "steps in failed episodes",
            "pct": round(pct, 4) if pct is not None else None,
        })
        family_step_totals["STOPPING"] += missing_stop_n

        # --- perception_miss: not computable, recorded as such
        step_rows.append({
            "condition": cond, "split": split, "family": "PERCEPTION", "bucket": "perception_miss",
            "source_label": "(not computable)", "level": "step",
            "count": None, "denominator": n_failed_steps,
            "denominator_desc": "steps in failed episodes", "pct": None,
        })

        # --- per-episode: search_exhaustion
        search_ex_ids = [eid for eid in failed_ids
                        if outcomes[eid]["steps"] is not None and outcomes[eid]["steps"] >= 60
                        and not outcomes[eid]["stopped"]]
        pct_ep = (len(search_ex_ids) / n_failed_eps) if n_failed_eps else None
        episode_rows.append({
            "condition": cond, "split": split, "family": "SEARCH", "bucket": "search_exhaustion",
            "source_label": "(derived: steps>=max_steps & not stopped)", "level": "episode",
            "count": len(search_ex_ids), "denominator": n_failed_eps,
            "denominator_desc": "failed episodes",
            "pct": round(pct_ep, 4) if pct_ep is not None else None,
        })
        family_ep_totals = {"SEARCH": len(search_ex_ids)}

        # --- family-level rollup (the supervisor headline)
        for fam in ("PERCEPTION", "REASONING", "STOPPING", "SEARCH"):
            step_n = family_step_totals.get(fam)
            ep_n = family_ep_totals.get(fam)
            family_rows.append({
                "condition": cond, "split": split, "family": fam,
                "step_count": step_n, "step_denominator": n_failed_steps,
                "step_pct": round(step_n / n_failed_steps, 4) if step_n and n_failed_steps else
                            (0.0 if step_n == 0 and n_failed_steps else None),
                "episode_count": ep_n, "episode_denominator": n_failed_eps,
                "episode_pct": round(ep_n / n_failed_eps, 4) if ep_n and n_failed_eps else
                              (0.0 if ep_n == 0 and n_failed_eps else None),
            })

        # unclassified rollup too
        unclassified_n = sum(v for k, v in label_counts.items()
                             if LABEL_FAMILY.get(k, ("UNCLASSIFIED",))[0] == "UNCLASSIFIED")
        family_rows.append({
            "condition": cond, "split": split, "family": "UNCLASSIFIED",
            "step_count": unclassified_n, "step_denominator": n_failed_steps,
            "step_pct": round(unclassified_n / n_failed_steps, 4) if n_failed_steps else None,
            "episode_count": None, "episode_denominator": None, "episode_pct": None,
        })

    return step_rows, episode_rows, family_rows


# --------------------------------------------------------------------------- #
# Deliverable 2: V6 hallucination decomposition (perceiver vs reasoner)
# --------------------------------------------------------------------------- #
def deliverable_2(run_data):
    rows = []
    v6_conds = [c for c, _ in run_data.keys() if c.startswith("V6") and "V6.1" not in c]
    for (cond, split), d in run_data.items():
        if not cond.startswith("V6"):
            continue
        steps = d["steps"]
        halluc_steps = [s for s in steps if s.get("error_label") == "unsupported_landmark"]
        n_total = len(halluc_steps)
        perceiver_side, reasoner_side, unresolved = 0, 0, 0
        compliant_citations, total_citations = 0, 0

        for s in steps:
            perc_names = set()
            perc = s.get("perceiver")
            if isinstance(perc, dict):
                perc_names = {lm.get("canonical_name") for lm in perc.get("landmarks", [])
                              if isinstance(lm, dict) and lm.get("canonical_name")}
            ev = (s.get("trace") or {}).get("evidence") or []
            for e in ev:
                if not isinstance(e, dict):
                    continue
                cited = (e.get("landmark") or "").strip().lower()
                if not cited:
                    continue
                total_citations += 1
                if cited in perc_names:
                    compliant_citations += 1

        for s in halluc_steps:
            perc = s.get("perceiver")
            perc_names = set()
            if isinstance(perc, dict):
                perc_names = {lm.get("canonical_name") for lm in perc.get("landmarks", [])
                              if isinstance(lm, dict) and lm.get("canonical_name")}
            ev = (s.get("trace") or {}).get("evidence") or []
            cited = None
            for e in ev:
                if isinstance(e, dict) and e.get("landmark"):
                    cited = e["landmark"].strip().lower()
                    break
            if cited is None:
                unresolved += 1
            elif cited in perc_names:
                perceiver_side += 1  # (a) perceiver reported it, but it's not really there
            else:
                reasoner_side += 1   # (b) reasoner cited something the perceiver never reported

        compliance = (compliant_citations / total_citations) if total_citations else None
        rows.append({
            "condition": cond, "split": split,
            "hallucination_steps_total": n_total,
            "perceiver_hallucination_n": perceiver_side,
            "perceiver_hallucination_pct": round(perceiver_side / n_total, 4) if n_total else None,
            "reasoner_fabrication_n": reasoner_side,
            "reasoner_fabrication_pct": round(reasoner_side / n_total, 4) if n_total else None,
            "unresolved_n": unresolved,
            "reasoner_citation_compliance_rate": round(compliance, 4) if compliance is not None else None,
            "total_citations": total_citations,
        })
    return rows


# --------------------------------------------------------------------------- #
# Deliverable 3: perception-vs-reasoning lever (flash vs plus perceiver ablation)
# --------------------------------------------------------------------------- #
def deliverable_3():
    rows = []
    for run_id, label in [("v6_qwen3vlplus_seed100_percqwen3vlflash", "perc=flash"),
                          ("v6_qwen3vlplus_seed100_percqwen3vlplus", "perc=plus")]:
        splits = discover(run_id)
        for split, (ep_path, tr_path) in splits.items():
            if ep_path is None:
                continue
            result = M.process(ep_path, tau_grnd=0.5)
            rows.append({
                "perceiver": label, "split": split, "N": result.get("N"),
                "SR": result.get("SR"), "SPL": result.get("SPL"),
                "PSR": result.get("PSR"), "LSR": result.get("LSR"),
            })
    return rows


def main():
    os.makedirs(ANALYSIS_DIR, exist_ok=True)

    run_data = {}
    cond_model = {}  # condition_label -> model_display, for the new model column
    empty_splits = []  # (cond, split, run_id) -- traces.json exists but has zero step records
    for run_id, cond, model in INCLUDED_RUNS:
        cond_model[cond] = model
        splits = discover(run_id)
        for split, (ep_path, tr_path) in splits.items():
            steps = load_steps(tr_path)
            if not steps:
                empty_splits.append((cond, split, run_id))
                continue  # e.g. v5_qwen3vlplus_seed100/val_seen: traces file is empty (bare "[]" or zero lines)
            outcomes = episode_outcomes(ep_path, tr_path)
            run_data[(cond, split)] = {"outcomes": outcomes, "steps": steps,
                                       "run_id": run_id, "reconstructed":
                                       any(o["reconstructed"] for o in outcomes.values())}

    print("=== Delta vs. previous (qwen3-vl-plus-only) report ===")
    print("Newly included run_ids:", ", ".join(NEWLY_INCLUDED))
    print("v3_qwen3vlplus_seed100 (new plan-V3): EXCLUDED -- smoke run only "
         "(2 episodes per its own config.json, val_seen only, no val_unseen dir).")
    print()

    step_rows, episode_rows, family_rows = deliverable_1(run_data)
    halluc_rows = deliverable_2(run_data)
    ablation_rows = deliverable_3()

    # ---- CSV (long/tidy, all deliverables concatenated with a "deliverable" tag) ----
    csv_path = os.path.join(ANALYSIS_DIR, "failure_taxonomy.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["deliverable", "condition", "model", "split", "family", "bucket", "level",
                   "count", "denominator", "denominator_desc", "pct", "extra"])
        for r in step_rows:
            w.writerow(["1_labels", r["condition"], cond_model.get(r["condition"], ""),
                       r["split"], r["family"], r["bucket"],
                       r["level"], r["count"], r["denominator"], r["denominator_desc"], r["pct"],
                       r["source_label"]])
        for r in episode_rows:
            w.writerow(["1_labels", r["condition"], cond_model.get(r["condition"], ""),
                       r["split"], r["family"], r["bucket"],
                       r["level"], r["count"], r["denominator"], r["denominator_desc"], r["pct"],
                       r["source_label"]])
        for r in family_rows:
            m = cond_model.get(r["condition"], "")
            w.writerow(["1_family_rollup_step", r["condition"], m, r["split"], r["family"], "",
                       "step", r["step_count"], r["step_denominator"], "steps in failed episodes",
                       r["step_pct"], ""])
            w.writerow(["1_family_rollup_episode", r["condition"], m, r["split"], r["family"], "",
                       "episode", r["episode_count"], r["episode_denominator"], "failed episodes",
                       r["episode_pct"], ""])
        for r in halluc_rows:
            m = cond_model.get(r["condition"], "")
            w.writerow(["2_hallucination_decomp", r["condition"], m, r["split"], "PERCEPTION",
                       "perceiver_hallucination", "step", r["perceiver_hallucination_n"],
                       r["hallucination_steps_total"], "hallucination steps",
                       r["perceiver_hallucination_pct"], ""])
            w.writerow(["2_hallucination_decomp", r["condition"], m, r["split"], "PERCEPTION",
                       "reasoner_fabrication", "step", r["reasoner_fabrication_n"],
                       r["hallucination_steps_total"], "hallucination steps",
                       r["reasoner_fabrication_pct"], ""])
            w.writerow(["2_hallucination_decomp", r["condition"], m, r["split"], "PERCEPTION",
                       "citation_compliance_rate", "step", r["total_citations"],
                       r["total_citations"], "all reasoner citations",
                       r["reasoner_citation_compliance_rate"], ""])
        for r in ablation_rows:
            m = "qwen3-vl-plus (reasoner) / qwen3-vl-{} (perceiver)".format(
                r["perceiver"].replace("perc=", ""))
            w.writerow(["3_perceiver_ablation", r["perceiver"], m, r["split"], "", "SR", "episode",
                       r["N"], r["N"], "episodes", r["SR"], ""])
            w.writerow(["3_perceiver_ablation", r["perceiver"], m, r["split"], "", "SPL", "episode",
                       r["N"], r["N"], "episodes", r["SPL"], ""])
            w.writerow(["3_perceiver_ablation", r["perceiver"], m, r["split"], "", "PSR", "step",
                       "", "", "perceiver-support-rate steps", r["PSR"], ""])
            w.writerow(["3_perceiver_ablation", r["perceiver"], m, r["split"], "", "LSR", "step",
                       "", "", "landmark-support-rate steps", r["LSR"], ""])

    print("CSV -> " + csv_path)

    # ---- markdown report ----
    from build_failure_taxonomy_report import render_report  # local helper, same dir
    report_path = os.path.join(ANALYSIS_DIR, "failure_taxonomy_report.md")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(render_report(run_data, step_rows, episode_rows, family_rows,
                              halluc_rows, ablation_rows, INCLUDED_RUNS, EXCLUDED_RUNS,
                              LABEL_FAMILY, PERCEPTION_MISS_NOTE, SUCCESS_RADIUS, empty_splits,
                              cond_model))
    print("Report -> " + report_path)


if __name__ == "__main__":
    main()
