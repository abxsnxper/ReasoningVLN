"""
metrics.py -- library functions for the plan's §6.3 / §6.4 metrics. The CLI
(printing tables, writing CSV, --relabel) lives in scripts/aggregate.py; this
module has no argparse/CLI code of its own.

For each run it pairs the per-episode file (<stem>_episodes.jsonl) with its
per-step traces (<stem>.json / traces.json in the same dir). Task metrics come
from the episode file; grounding metrics from the verified per-step evaluator.

SR is standard R2R-CE: SR = (1/N) Sum 1[agent stopped AND d_i <= d_succ],
d_succ = 3.0 m. "Stopped" = last executed action is stop (not the episode's
`stopped` flag, which misses a stop on the final step). SPL uses the same
success (S_i). SR_hab02 is habitat's own stored Success measure, which runs at
habitat's default 0.2 m radius (never overridden in configs/vln) -- reference only.
"""

import glob
import json
import os
from collections import defaultdict, Counter
from typing import Any, Dict, List, Optional


def _load_frozen(key: str, default: float) -> float:
    """Loads one value from configs/verifier_v1.yaml; falls back to `default`
    (IDENTICAL to that file's value) if the file is missing/unreadable."""
    try:
        import yaml
        _root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        path = os.path.join(_root, "configs", "verifier_v1.yaml")
        with open(path, "r", encoding="utf-8") as f:
            raw = yaml.safe_load(f) or {}
        return raw.get(key, default)
    except Exception:
        return default


SUCCESS_RADIUS = _load_frozen("success_radius", 3.0)   # d_succ (§6.3)
FORWARD_STEP = _load_frozen("forward_step", 0.25)       # m per move_forward (config §4.4)
TAU_GRND = _load_frozen("tau_grnd", 0.5)   # per-episode grounding threshold for GSR/SUR -- FREEZE on pilot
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


def load_steps(path: str) -> List[Dict[str, Any]]:
    """Loads per-step trace records from either traces.jsonl (line-delimited,
    current format) or a legacy traces.json (JSON array, old runs) --
    dispatches on extension so both formats keep working with no data
    migration required."""
    if not os.path.exists(path):
        return []
    if path.endswith(".jsonl"):
        return load_jsonl(path)
    return load_json_array(path)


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
    # outputs/_invalid/ holds quarantined runs (e.g. every API call failed) -- never aggregate them
    found = [f for f in found if "_invalid" not in os.path.normpath(f).split(os.sep)]
    return sorted(set(found))


def traces_for(episodes_path: str) -> str:
    """The per-step traces file paired with an *_episodes.jsonl file --
    traces.jsonl (current format) preferred, traces.json (legacy JSON array,
    old runs) as fallback. Checks <stem>.jsonl/<stem>.json first, then a
    sibling traces.jsonl/traces.json in the same dir."""
    stem = episodes_path[:-len("_episodes.jsonl")] if \
        episodes_path.endswith("_episodes.jsonl") else os.path.splitext(episodes_path)[0]
    d = os.path.dirname(episodes_path)
    for cand in (stem + ".jsonl", stem + ".json",
                os.path.join(d, "traces.jsonl"), os.path.join(d, "traces.json")):
        if os.path.exists(cand):
            return cand
    return ""


# --------------------------------------------------------------------------- #
# task metrics (§6.3)
# --------------------------------------------------------------------------- #
def path_length(ep: Dict[str, Any]) -> float:
    """Executed path length p_i ~ (# move_forward) * step size."""
    nf = sum(1 for s in ep.get("steps", []) if s.get("action") == "move_forward")
    return nf * FORWARD_STEP


def r2r_success(ep: Dict[str, Any]) -> float:
    """Standard R2R-CE success: last executed action is stop AND final DTG <= d_succ."""
    d = ep.get("metrics", {}).get("distance_to_goal")
    last = (ep.get("steps", [])[-1:] or [{}])[0].get("action")
    return 1.0 if (last == "stop" and d is not None and d <= SUCCESS_RADIUS) else 0.0


def task_metrics(eps: List[Dict[str, Any]]) -> Dict[str, Any]:
    N = len(eps)
    dtg_succ, stop_succ, spl_terms, dtgs, steps, osr, stops = [], [], [], [], [], [], 0
    fail_calls = total_calls = 0

    for e in eps:
        m = e.get("metrics", {})
        d = m.get("distance_to_goal")
        S = r2r_success(e)
        dtg_succ.append(S)
        stop_succ.append(1.0 if m.get("success") == 1.0 else 0.0)     # habitat stored, 0.2 m
        if d is not None:
            dtgs.append(d)
        # oracle success: within d_succ at ANY point (step DTGs are pre-action, + final)
        path_d = [s.get("distance_to_goal") for s in e.get("steps", [])] + [d]
        path_d = [x for x in path_d if x is not None]
        osr.append(1.0 if path_d and min(path_d) <= SUCCESS_RADIUS else 0.0)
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
        # API failures from steps. (No collision metric: habitat's vln_r2r task never
        # registers the `collisions` measure, so every logged `collision` is False.)
        for s in e.get("steps", []):
            total_calls += 1
            if not s.get("parse_ok", True):
                fail_calls += 1

    return {
        "N": N,
        "SR": sum(dtg_succ) / N,                       # standard R2R-CE (stop within 3 m)
        "OSR": sum(osr) / N,                           # min DTG <= 3 m at any step
        "SR_hab02": sum(stop_succ) / N,                # habitat stored Success, 0.2 m
        "SPL": sum(spl_terms) / N,
        "DTG": sum(dtgs) / len(dtgs) if dtgs else None,
        "L": sum(steps) / N,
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
    """Drop V6/V6.1 spin-breaker steps (`loop_break.loop_break_fired`): the
    executed `stop` there was never a model-authored decision, so it carries
    no grounding signal and must not feed ILA/LSR/SRA/AEC/UAR/GSR/SUR or the
    error taxonomy. No-op for V0/V1/V5/V7 steps, which never carry a
    `loop_break` block."""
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

    # PSR (V6/V6.1 diagnostic): fraction of the PERCEIVER's emitted landmarks
    # that are actually present in the frame (verifier.compute_psr, logged
    # per step under s["perceiver"]["psr"]). Same forced-stop exclusion as
    # every other grounding metric (D already has loop_break steps dropped).
    # None for non-V6/V6.1 steps (no "perceiver" block) -- simply skipped, so
    # this is a no-op on V0/V1/V5/V7 runs.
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

    # per-episode R2R-CE success, keyed by episode_id (for GSR/SUR)
    dtg_success = {str(e.get("episode_id")): r2r_success(e) for e in eps}

    ground = {}
    if cond != "V0":
        steps = load_steps(traces_for(episodes_path))
        by_ep = defaultdict(list)
        for s in steps:
            by_ep[str(s.get("episode_id"))].append(s)
        ground = grounding_metrics(steps, by_ep, tau_grnd, dtg_success)

    return {"condition": cond, "split": split, "model": model,
            **task, **ground}
