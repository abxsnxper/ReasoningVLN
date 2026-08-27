"""
Aggregate VLN grounding runs into the plan's §6.3 / §6.4 metrics and §6.6 tables.

  python metrics.py --runs outputs
  python metrics.py --runs outputs/v1_qwen3vlplus_seed100/val_unseen
  python metrics.py --episodes a_episodes.jsonl b_episodes.jsonl   # explicit files

For each run it pairs the per-episode file (<stem>_episodes.jsonl) with its
per-step traces (<stem>.json / traces.json in the same dir). Task metrics come
from the episode file; grounding metrics from the verified per-step evaluator.

SR follows the PLAN (§6.3): SR = (1/N) Sum 1[d_i <= d_succ], d_succ = 3.0 m.
This is DTG-based (stop not required). A stricter stop-based SR is also reported
for reference. SPL uses the same DTG-based success (S_i).
"""

import argparse
import csv
import glob
import json
import math
import os
from collections import defaultdict, Counter
from typing import Any, Dict, List, Optional

SUCCESS_RADIUS = 3.0      # d_succ (§6.3)
FORWARD_STEP = 0.25       # m per move_forward (config §4.4)
TAU_GRND = 0.5            # per-episode grounding threshold for GSR/SUR -- FREEZE on pilot
ERROR_LABELS = ["schema_error", "invalid_frame_reference", "unsupported_landmark",
                "wrong_spatial_relation", "instruction_mismatch",
                "action_trace_inconsistency", "obstacle_ignored", "premature_stop"]


# --------------------------------------------------------------------------- #
# loading
# --------------------------------------------------------------------------- #
def load_jsonl(path: str) -> List[Dict[str, Any]]:
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError:
                    pass
    return rows


def load_json_array(path: str) -> List[Dict[str, Any]]:
    if not os.path.exists(path):
        return []
    try:
        return json.load(open(path, "r", encoding="utf-8"))
    except Exception:
        return []


def discover(paths: List[str]) -> List[str]:
    """Return a list of *_episodes.jsonl files under the given dirs/files."""
    found = []
    for p in paths:
        if os.path.isdir(p):
            found += glob.glob(os.path.join(p, "**", "*_episodes.jsonl"),
                               recursive=True)
        elif p.endswith("_episodes.jsonl"):
            found.append(p)
        elif p.endswith(".jsonl"):
            found.append(p)
    return sorted(set(found))


def traces_for(episodes_path: str) -> str:
    """The per-step traces.json paired with an *_episodes.jsonl file."""
    stem = episodes_path[:-len("_episodes.jsonl")] if \
        episodes_path.endswith("_episodes.jsonl") else os.path.splitext(episodes_path)[0]
    cand = stem + ".json"
    if os.path.exists(cand):
        return cand
    sib = os.path.join(os.path.dirname(episodes_path), "traces.json")
    return sib if os.path.exists(sib) else ""


# --------------------------------------------------------------------------- #
# task metrics (§6.3)
# --------------------------------------------------------------------------- #
def path_length(ep: Dict[str, Any]) -> float:
    """Executed path length p_i ~ (# move_forward) * step size."""
    nf = sum(1 for s in ep.get("steps", []) if s.get("action") == "move_forward")
    return nf * FORWARD_STEP


def task_metrics(eps: List[Dict[str, Any]]) -> Dict[str, Any]:
    N = len(eps)
    dtg_succ, stop_succ, spl_terms, dtgs, steps, coll, stops = [], [], [], [], [], [], 0
    fail_calls = total_calls = 0

    for e in eps:
        m = e.get("metrics", {})
        d = m.get("distance_to_goal")
        S = 1.0 if (d is not None and d <= SUCCESS_RADIUS) else 0.0   # PLAN §6.3
        dtg_succ.append(S)
        stop_succ.append(1.0 if m.get("success") == 1.0 else 0.0)     # stored, stop-based
        if d is not None:
            dtgs.append(d)
        L = geo = ep_geo = e.get("geodesic_distance")
        p = path_length(e)
        if S == 1.0 and geo:
            spl_terms.append(geo / max(p, geo))
        else:
            spl_terms.append(0.0)
        steps.append(m.get("steps", 0))
        # last-action stop rate (independent of the buggy 'stopped' flag)
        last = e.get("steps", [])[-1:] or [{}]
        if last[0].get("action") == "stop":
            stops += 1
        # collisions + API failures from steps
        coll.append(sum(1 for s in e.get("steps", []) if s.get("collision")))
        for s in e.get("steps", []):
            total_calls += 1
            if not s.get("parse_ok", True):
                fail_calls += 1

    return {
        "N": N,
        "SR": sum(dtg_succ) / N,                       # plan, DTG-based
        "SR_stop": sum(stop_succ) / N,                 # strict, stop-based
        "SPL": sum(spl_terms) / N,
        "DTG": sum(dtgs) / len(dtgs) if dtgs else None,
        "L": sum(steps) / N,
        "C": sum(coll) / N,
        "StopR": stops / N,
        "FailR": fail_calls / total_calls if total_calls else 0.0,
    }


# --------------------------------------------------------------------------- #
# grounding metrics (§6.4) from the verified per-step evaluator
# --------------------------------------------------------------------------- #
def _step_support(ev: Dict[str, Any]) -> Optional[bool]:
    """Per-step grounding support: True if the auto-verifiable claim holds,
    False if it fails, None if nothing was auto-verifiable this step."""
    lv = ev.get("landmark_visible")
    sr = ev.get("spatial_relation_valid")
    if lv is None and sr is None:
        return None
    if lv is False or sr is False:
        return False
    return True


def _exclude_forced_stops(steps: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Drop V3 spin-breaker steps (`loop_break.loop_break_fired`): the executed
    `stop` there was never a model-authored decision, so it carries no grounding
    signal and must not feed ILA/LSR/SRA/AEC/UAR/GSR/SUR or the error taxonomy.
    No-op for V0/V1/V2 steps, which never carry a `loop_break` block."""
    return [s for s in steps if not (s.get("loop_break") or {}).get("loop_break_fired")]


def grounding_metrics(steps: List[Dict[str, Any]],
                      eps_index: Dict[str, List[Dict[str, Any]]],
                      tau_grnd: float, dtg_success: Dict[str, float]) -> Dict[str, Any]:
    if not steps:
        return {}
    D = _exclude_forced_stops(steps)             # decision steps (V1: every step)
    if not D:
        return {}
    schema_ok = sum(1 for s in D if s["evaluator"].get("schema_valid"))
    # LSR: cited landmark visible / auto-verifiable landmark steps
    lv_av = [s for s in D if s["evaluator"].get("landmark_visible") is not None]
    lsr = (sum(1 for s in lv_av if s["evaluator"]["landmark_visible"]) / len(lv_av)
           if lv_av else None)
    # SRA: relation correct / auto-verifiable relation steps
    sr_av = [s for s in D if s["evaluator"].get("spatial_relation_valid") is not None]
    sra = (sum(1 for s in sr_av if s["evaluator"]["spatial_relation_valid"]) / len(sr_av)
           if sr_av else None)
    # ILA: cited span in instruction / steps with a trace
    ila_d = [s for s in D if s["evaluator"].get("instruction_span_valid") is not None]
    ila = (sum(1 for s in ila_d if s["evaluator"]["instruction_span_valid"]) / len(ila_d)
           if ila_d else None)
    # AEC: action compatible with cited relation / adjudicable steps
    aec_d = [s for s in D if s["evaluator"].get("action_consistent") is not None]
    aec = (sum(1 for s in aec_d if s["evaluator"]["action_consistent"]) / len(aec_d)
           if aec_d else None)
    # UAR: action steps with >=1 critical unsupported claim / all action steps
    unsup = sum(1 for s in D if _step_support(s["evaluator"]) is False)
    uar = unsup / len(D) if D else None
    tpr = schema_ok / len(D)

    # PSR (V3 diagnostic): fraction of the PERCEIVER's emitted landmarks that
    # are actually present in the frame (perceiver.compute_psr, logged per
    # step under s["perceiver"]["psr"]). Same forced-stop exclusion as every
    # other grounding metric (D already has loop_break steps dropped). None
    # for non-V3 steps (no "perceiver" block) -- those are simply skipped, so
    # this is a no-op on V0/V1/V2/V4 runs.
    psr_d = [s for s in D if isinstance(s.get("perceiver"), dict)
             and s["perceiver"].get("psr") is not None]
    psr = (sum(s["perceiver"]["psr"] for s in psr_d) / len(psr_d)) if psr_d else None

    # GSR / SUR need per-episode grounding aggregate g_e
    ge = {}
    for eid, sl in eps_index.items():
        sl = _exclude_forced_stops(sl)
        vals = [_step_support(s["evaluator"]) for s in sl]
        vals = [v for v in vals if v is not None]
        ge[eid] = (sum(1 for v in vals if v) / len(vals)) if vals else None

    N = len(eps_index)
    grounded_success = 0
    succ = [eid for eid in eps_index if dtg_success.get(eid, 0.0) == 1.0]
    sur_num = 0
    for eid in eps_index:
        g = ge.get(eid)
        s_ok = dtg_success.get(eid, 0.0) == 1.0
        if s_ok and g is not None and g >= tau_grnd:
            grounded_success += 1
    for eid in succ:
        g = ge.get(eid)
        if g is None or g < tau_grnd:
            sur_num += 1

    gsr = grounded_success / N if N else None
    sur = (sur_num / len(succ)) if succ else None

    # error taxonomy
    err = Counter(s.get("error_label") for s in D if s.get("error_label"))

    return {"TPR": tpr, "LSR": lsr, "SRA": sra, "ILA": ila, "AEC": aec,
            "UAR": uar, "GSR": gsr, "SUR": sur, "PSR": psr,
            "auto_verifiable_steps": len(lv_av), "psr_steps": len(psr_d),
            "decision_steps": len(D), "errors": dict(err)}


# --------------------------------------------------------------------------- #
# aggregate per run
# --------------------------------------------------------------------------- #
def process(episodes_path: str, tau_grnd: float) -> Dict[str, Any]:
    eps = load_jsonl(episodes_path)
    if not eps:
        return {}
    cond = eps[0].get("run_condition", "?")
    split = eps[0].get("split", "?")
    model = eps[0].get("model", "?")

    task = task_metrics(eps)

    # per-episode DTG-based success, keyed by episode_id (for GSR/SUR)
    dtg_success = {}
    for e in eps:
        d = e.get("metrics", {}).get("distance_to_goal")
        dtg_success[str(e.get("episode_id"))] = \
            1.0 if (d is not None and d <= SUCCESS_RADIUS) else 0.0

    ground = {}
    if cond != "V0":
        steps = load_json_array(traces_for(episodes_path))
        by_ep = defaultdict(list)
        for s in steps:
            by_ep[str(s.get("episode_id"))].append(s)
        ground = grounding_metrics(steps, by_ep, tau_grnd, dtg_success)

    return {"condition": cond, "split": split, "model": model,
            **task, **ground}


# --------------------------------------------------------------------------- #
# printing
# --------------------------------------------------------------------------- #
def f(x, nd=3):
    if x is None:
        return "-"
    if isinstance(x, float):
        return ("{:." + str(nd) + "f}").format(x)
    return str(x)


def print_main(rows):
    print("\n=== Main table (§6.6): task metrics ===")
    cols = [("model", "model", 16), ("condition", "cond", 5),
            ("split", "split", 11), ("N", "N", 4),
            ("SR", "SR", 6), ("SR_stop", "SRstop", 7), ("SPL", "SPL", 6),
            ("DTG", "DTG", 6), ("L", "steps", 6), ("C", "coll", 5),
            ("StopR", "stopR", 6), ("FailR", "failR", 6)]
    head = " ".join(h.ljust(w) for _, h, w in cols)
    print(head); print("-" * len(head))
    for r in rows:
        print(" ".join(f(r.get(k)).ljust(w) for k, _, w in cols))


def print_grounding(rows):
    gr = [r for r in rows if r.get("condition") != "V0"]
    if not gr:
        return
    print("\n=== Grounding table (§6.6): §6.4 metrics (V1+) ===")
    cols = [("model", "model", 16), ("condition", "cond", 5),
            ("split", "split", 11),
            ("TPR", "TPR", 6), ("LSR", "LSR", 6), ("SRA", "SRA", 6),
            ("ILA", "ILA", 6), ("AEC", "AEC", 6), ("UAR", "UAR", 6),
            ("GSR", "GSR", 6), ("SUR", "SUR", 6), ("PSR", "PSR", 6),
            ("auto_verifiable_steps", "AVsteps", 8)]
    head = " ".join(h.ljust(w) for _, h, w in cols)
    print(head); print("-" * len(head))
    for r in gr:
        print(" ".join(f(r.get(k)).ljust(w) for k, _, w in cols))


def print_errors(rows):
    gr = [r for r in rows if r.get("condition") != "V0" and r.get("errors")]
    if not gr:
        return
    print("\n=== Error taxonomy (§6.6): step error labels ===")
    for r in gr:
        tot = sum(r["errors"].values()) or 1
        print("{} {} {}:".format(r.get("model", "?"), r["condition"], r["split"]))
        for lbl in ERROR_LABELS:
            c = r["errors"].get(lbl, 0)
            if c:
                print("   {:<28} {:>5}  ({:.1%})".format(lbl, c, c / tot))


def write_csv(rows, path):
    if not rows:
        return
    keys = [k for k in rows[0].keys() if k != "errors"]
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)
    print("\nCSV -> " + path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="*", default=["outputs"],
                    help="dirs to search for *_episodes.jsonl")
    ap.add_argument("--episodes", nargs="*", default=[],
                    help="explicit *_episodes.jsonl files")
    ap.add_argument("--tau-grnd", type=float, default=TAU_GRND)
    ap.add_argument("--csv", default="results_table.csv")
    args = ap.parse_args()

    files = discover(args.episodes + args.runs)
    if not files:
        print("No *_episodes.jsonl found under:", args.episodes + args.runs)
        return

    rows = []
    for ep_file in files:
        r = process(ep_file, args.tau_grnd)
        if r:
            rows.append(r)
    rows.sort(key=lambda r: (r["condition"], r["split"]))

    print_main(rows)
    print_grounding(rows)
    print_errors(rows)
    write_csv(rows, args.csv)

    print("\nSR = plan §6.3 (final DTG <= {}m). SR_stop = strict stop-based (habitat)."
          .format(SUCCESS_RADIUS))
    print("tau_grnd = {} for GSR/SUR -- FREEZE this on the pilot before final runs."
          .format(args.tau_grnd))
    print("AVsteps = auto-verifiable landmark steps (LSR/SRA denominators).")


if __name__ == "__main__":
    main()