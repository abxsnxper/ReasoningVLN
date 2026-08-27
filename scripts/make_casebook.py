"""
make_casebook.py -- scripted version of the manual per-episode forensics done
throughout this project's V6 (formerly V3) ablation work (the "V3 Failure Survey"). For one
run directory, emits a structured casebook: per-episode outcome, whether the
rotation loop-breaker fired, and whether the model's `active_instruction_span`
ever regresses to an earlier sub-goal (segmentation via
`rollout._segment_subgoals`, applied post-hoc so it works on ANY condition's
traces, not just V6.1's).

  python scripts/make_casebook.py outputs/v6_qwen3vlplus_seed100/val_unseen \
      --out outputs/v6_qwen3vlplus_seed100/val_unseen/casebook

Writes <out>.json (full structured data) and <out>.md (short human summary).
"""

import argparse
import json
import os
import sys
from collections import defaultdict

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(_PROJECT_ROOT, "src"))
sys.path.insert(0, _PROJECT_ROOT)

from vln_grounding import metrics as M    # noqa: E402
from vln_grounding.rollout import _segment_subgoals  # noqa: E402


def _span_subgoal_index(span, subgoals):
    """Index of the subgoal a cited active_instruction_span belongs to, by
    substring match (spans are near-verbatim slices of one subgoal sentence).
    None if the span is empty or doesn't match any subgoal."""
    if not span:
        return None
    s = span.strip().lower()
    if not s:
        return None
    for i, sg in enumerate(subgoals):
        sg_l = sg.strip().lower()
        if s in sg_l or sg_l in s:
            return i
    return None


def analyse_episode(ep, steps):
    instruction = ep.get("instruction", "")
    subgoals = _segment_subgoals(instruction)

    d = ep.get("metrics", {}).get("distance_to_goal")
    success = bool(d is not None and d <= M.SUCCESS_RADIUS)

    steps = sorted(steps, key=lambda s: s.get("step_id", 0))
    loop_break_steps = [s.get("step_id") for s in steps
                        if (s.get("loop_break") or {}).get("loop_break_fired")]

    span_trace = []
    regressions = []
    best_idx = -1
    for s in steps:
        span = (s.get("trace") or {}).get("active_instruction_span")
        idx = _span_subgoal_index(span, subgoals)
        span_trace.append({"step_id": s.get("step_id"), "span": span, "subgoal_index": idx})
        if idx is not None:
            if idx < best_idx:
                regressions.append({"step_id": s.get("step_id"),
                                    "from_subgoal": best_idx, "to_subgoal": idx})
            best_idx = max(best_idx, idx)

    error_counts = defaultdict(int)
    for s in steps:
        el = s.get("error_label")
        if el:
            error_counts[el] += 1

    psr_vals = [s["perceiver"]["psr"] for s in steps
               if isinstance(s.get("perceiver"), dict) and s["perceiver"].get("psr") is not None]

    return {
        "episode_id": ep.get("episode_id"),
        "instruction": instruction,
        "n_subgoals": len(subgoals),
        "n_steps": len(steps),
        "distance_to_goal": d,
        "success_plan": success,
        "loop_break_fired": bool(loop_break_steps),
        "loop_break_step_ids": loop_break_steps,
        "subgoal_regression": bool(regressions),
        "regressions": regressions,
        "final_subgoal_reached": best_idx,
        "error_counts": dict(error_counts),
        "mean_psr": (sum(psr_vals) / len(psr_vals)) if psr_vals else None,
        "span_trace": span_trace,
    }


def build_casebook(episodes_path: str):
    eps = M.load_jsonl(episodes_path)
    traces_path = M.traces_for(episodes_path)
    all_steps = M.load_json_array(traces_path)
    by_ep = defaultdict(list)
    for s in all_steps:
        by_ep[str(s.get("episode_id"))].append(s)

    cases = [analyse_episode(e, by_ep.get(str(e.get("episode_id")), [])) for e in eps]
    cases.sort(key=lambda c: c["episode_id"])

    n = len(cases)
    summary = {
        "n_episodes": n,
        "success_rate_plan": sum(1 for c in cases if c["success_plan"]) / n if n else None,
        "loop_break_rate": sum(1 for c in cases if c["loop_break_fired"]) / n if n else None,
        "subgoal_regression_rate": sum(1 for c in cases if c["subgoal_regression"]) / n if n else None,
        "failed_with_loop_break": [c["episode_id"] for c in cases
                                   if not c["success_plan"] and c["loop_break_fired"]],
        "failed_with_regression": [c["episode_id"] for c in cases
                                   if not c["success_plan"] and c["subgoal_regression"]],
    }
    return {"episodes_path": episodes_path, "traces_path": traces_path,
            "summary": summary, "cases": cases}


def to_markdown(book):
    s = book["summary"]
    lines = [
        "# Casebook: {}".format(book["episodes_path"]),
        "",
        "- episodes: {}".format(s["n_episodes"]),
        "- success rate (plan, DTG-based): {:.2f}".format(s["success_rate_plan"] or 0),
        "- loop-break fired rate: {:.2f}".format(s["loop_break_rate"] or 0),
        "- sub-goal regression rate: {:.2f}".format(s["subgoal_regression_rate"] or 0),
        "",
        "## Failures with loop-break fired: {}".format(s["failed_with_loop_break"] or "none"),
        "## Failures with sub-goal regression: {}".format(s["failed_with_regression"] or "none"),
        "",
        "## Per-episode",
        "",
        "| episode | success | steps | DTG | loop_break | regression | final_subgoal/{}| top error |".format(""),
        "|---|---|---|---|---|---|---|---|",
    ]
    for c in book["cases"]:
        top_err = max(c["error_counts"].items(), key=lambda kv: kv[1])[0] if c["error_counts"] else "-"
        lines.append("| {} | {} | {} | {} | {} | {} | {}/{} | {} |".format(
            c["episode_id"], "Y" if c["success_plan"] else "N", c["n_steps"],
            "{:.2f}".format(c["distance_to_goal"]) if c["distance_to_goal"] is not None else "-",
            "Y" if c["loop_break_fired"] else "-",
            "Y" if c["subgoal_regression"] else "-",
            c["final_subgoal_reached"], c["n_subgoals"], top_err))
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir_or_episodes", help="run dir (containing *_episodes.jsonl) or the file itself")
    ap.add_argument("--out", default=None, help="output path stem (writes <out>.json and <out>.md)")
    args = ap.parse_args()

    target = args.run_dir_or_episodes
    if os.path.isdir(target):
        found = M.discover([target])
        if not found:
            print("no *_episodes.jsonl found under", target)
            return
        episodes_path = found[0]
    else:
        episodes_path = target

    book = build_casebook(episodes_path)
    out = args.out or os.path.splitext(episodes_path)[0] + "_casebook"
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    with open(out + ".json", "w", encoding="utf-8") as f:
        json.dump(book, f, indent=2, ensure_ascii=False)
    with open(out + ".md", "w", encoding="utf-8") as f:
        f.write(to_markdown(book))
    print("wrote", out + ".json", "and", out + ".md")
    print(json.dumps(book["summary"], indent=2))


if __name__ == "__main__":
    main()
