"""
oracle_intervention.py -- CAUSAL test of whether V6's perception errors are
decision-relevant. Reruns the FROZEN REASONER on ground-truth-corrected
perception and checks whether the action changes.

  ACTION-CHANGED   : oracle action != logged action -> the perception error
                     was DECISION-RELEVANT.
  ACTION-UNCHANGED : same action -> the error was COSMETIC (the reasoner's
                     written justification was wrong, but the behaviour was
                     robust to it).

This is the causal counterpart to the correlational DTG-based action-impact
analysis. The ACTION-UNCHANGED fraction is the share of perception errors that
are behaviourally inert (supports the perception/behaviour dissociation,
causally). The ACTION-CHANGED fraction is the UPPER BOUND on how much a
perfect perceiver (e.g. via fine-tuning) could change navigation behaviour --
a simulated perfect-perceiver ceiling.

## Cost
Read-only EXCEPT the reasoner reruns, which are real DashScope calls
(qwen3-vl-plus, text-only -- the frozen reasoner never sees an image).
1-2 calls per sampled step (one schema-only retry, mirroring run_v6_step).
Call counts are printed before and after. No perceiver calls, no new
episodes, no navigation beyond single-action DTG probes.

## Method (per sampled step)
1. Teleport-replay every non-loop-break step of the V6 run (same machinery as
   measure_perception_miss.py: semantic mask, candidate_categories,
   tau_pix=0.005). Keep steps where the perceiver's allow-list landmark set
   != the ground-truth visible allow-list set -- i.e. a hallucination
   (claimed-but-absent), a miss (visible-but-not-claimed), or both.
2. Build the ORACLE perceiver output: exactly the ground-truth visible
   landmark set, in the reasoner's normal schema
   ({raw_name, canonical_name, spatial_hint, confidence}); spatial_hint is
   derived from the mask centroid + median depth, confidence fixed at 0.99.
3. Rerun the reasoner via the existing V6 call path
   (rollout.call_reasoner_v6) -- same model, instruction, step index, action
   history, collision flag, max_tokens, thinking flag -- with the oracle
   landmark list as the ONLY changed input (carried_forward forced False,
   since correct perception is never stale).
4. Compare oracle action to the logged action. Where both actions are
   non-stop, also single-step the sim from the logged pose under each action
   and compare resulting distance_to_goal, to flag whether fixing perception
   would have led to a BETTER move.

  python scripts/oracle_intervention.py --smoke          # 5 steps, prints per-step detail + cost
  python scripts/oracle_intervention.py --n 50           # full run (asks before spending calls)
  python scripts/oracle_intervention.py --n 50 --yes     # full run, no prompt
"""

import argparse
import csv as _csv
import json
import os
import sys
from collections import defaultdict

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(_PROJECT_ROOT, "src"))
sys.path.insert(0, _PROJECT_ROOT)

import numpy as np  # noqa: E402

import measure_perception_miss as pm  # noqa: E402  (chdir into habitat-lab + sys.path)

# vlm_client only auto-loads habitat-lab/.env; this project's key lives in the
# repo-root .env. Load both so `_client()` finds DASHSCOPE_API_KEY.
try:
    from dotenv import load_dotenv  # noqa: E402
    load_dotenv(os.path.join(_PROJECT_ROOT, ".env"))
    load_dotenv(os.path.join(_PROJECT_ROOT, "habitat-lab", ".env"))
except Exception:  # noqa: BLE001
    pass

from vln_grounding import rollout  # noqa: E402
from vln_grounding.rollout import call_reasoner_v6, _reasoner_result_v6  # noqa: E402
from vln_grounding.vlm_client import _extract_json, _client  # noqa: E402
from crop_recheck import diverse_sample  # noqa: E402

ANALYSIS_DIR = os.path.join(_PROJECT_ROOT, "analysis")

RUN_ID = "v6_qwen3vlplus_seed100_percqwen3vlflash"
SPLITS = ("val_seen", "val_unseen")
MAX_STEPS = 60          # V6 config; used only for the "step k/max" line in the prompt
NEAR_DEPTH_M = 1.5      # oracle spatial_hint: median depth (metres) below this -> "near"
DTG_EPS = 1e-3          # min |distance_to_goal| change to call a move better/worse


# --------------------------------------------------------------------------- #
# config
# --------------------------------------------------------------------------- #
def load_reasoner_cfg(run_id):
    with open(os.path.join(_PROJECT_ROOT, "outputs", run_id, "config.json")) as f:
        c = json.load(f)
    return {
        "reasoner_model": c.get("reasoner_model", "qwen3-vl-plus"),
        "handoff_mode": c.get("handoff_mode", "text_list"),
        "max_tokens": int(c.get("max_tokens", 500)),
        "enable_thinking": bool(c.get("enable_thinking", False)),
        "timeout": float(c.get("timeout", 180.0)),
    }


# --------------------------------------------------------------------------- #
# oracle perception
# --------------------------------------------------------------------------- #
def invert_id2name(id2name):
    name2ids = defaultdict(list)
    for i, n in id2name.items():
        if n:
            name2ids[n].append(int(i))
    return name2ids


def build_oracle_landmarks(checkable, sem, depth, name2ids):
    """Ground-truth visible landmark list in the reasoner's normal schema.
    `checkable` = pm.visible_instance_table entries with a non-empty canonical
    mapping (same set used to decide the step has an error). One landmark per
    distinct canonical name, prominence-ordered, with a mask-derived
    spatial_hint."""
    W = sem.shape[1]
    per_canon = {}  # canonical -> (pixel_fraction, hint)
    for v in checkable:
        ids = name2ids.get(v["raw_category"], [])
        if ids:
            mask = np.isin(sem, ids)
            xs = np.where(mask)[1]
            cx = float(xs.mean()) / W if xs.size else 0.5
        else:
            cx = 0.5
        # centroid picks left/front/right; genuinely-close objects become "near".
        # median_depth_m is stored in the codebase's normalised units
        # (raw metres / MAX_DEPTH_M -- see measure_perception_miss.py), so
        # convert back before comparing against a metre threshold.
        md = v.get("median_depth_m")
        md_m = None if md is None else md * pm.MAX_DEPTH_M
        if cx < 0.34:
            hint = "left"
        elif cx > 0.66:
            hint = "right"
        else:
            hint = "front"
        if md_m is not None and md_m < NEAR_DEPTH_M:
            hint = "near"
        for cn in v["canonical_names"]:
            prev = per_canon.get(cn)
            if prev is None or v["pixel_fraction"] > prev[0]:
                per_canon[cn] = (v["pixel_fraction"], hint)

    out = []
    for cn, (frac, hint) in sorted(per_canon.items(), key=lambda kv: -kv[1][0]):
        out.append({"raw_name": cn, "canonical_name": cn,
                    "spatial_hint": hint, "confidence": 0.99})
    return out


# --------------------------------------------------------------------------- #
# phase 1: build the pool (no API calls)
# --------------------------------------------------------------------------- #
def build_pool(run_id, splits, allow_list, verbose=False):
    pool = []
    per_split_counts = defaultdict(lambda: defaultdict(int))
    for split in splits:
        traces_path = os.path.join(_PROJECT_ROOT, "outputs", run_id, split, "traces.jsonl")
        if not os.path.exists(traces_path):
            traces_path = os.path.join(_PROJECT_ROOT, "outputs", run_id, split, "traces.json")
        if not os.path.exists(traces_path):
            continue
        steps = pm.M.load_steps(traces_path)
        by_ep = defaultdict(list)
        for s in steps:
            by_ep[str(s["episode_id"])].append(s)
        for eid in by_ep:
            by_ep[eid].sort(key=lambda s: s.get("step_id", 0))

        # collision flag per (episode, step) from the episode JSONL
        coll = {}
        ep_jsonl = os.path.join(_PROJECT_ROOT, "outputs", run_id, split, "traces_episodes.jsonl")
        if os.path.exists(ep_jsonl):
            with open(ep_jsonl, encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        ep = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    for st in ep.get("steps", []):
                        coll[(str(ep.get("episode_id")), st.get("step"))] = bool(st.get("collision"))

        env = rollout.build_env(split, max_steps=60, verify=True)
        id2name_cache, name2ids_cache = {}, {}
        targets = set(by_ep.keys())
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
                    name2ids_cache[scene_id] = invert_id2name(id2name_cache[scene_id])
                id2name = id2name_cache[scene_id]
                name2ids = name2ids_cache[scene_id]

                history = []
                for s in by_ep[eid]:
                    action = s.get("action")
                    if (s.get("loop_break") or {}).get("loop_break_fired"):
                        history.append(action)
                        continue
                    pose = s.get("agent_pose") or {}
                    pos, heading = pose.get("position"), pose.get("heading_deg")
                    if pos is None or heading is None:
                        history.append(action)
                        continue

                    sem, depth = pm._teleport_and_observe(env, pos, heading)
                    visible = pm.visible_instance_table(sem, depth, id2name, allow_list)
                    perc_set = pm.perceiver_canonical_set(s.get("perceiver"), allow_list)
                    checkable, extracted, missed = pm.step_miss_recall(visible, perc_set)

                    visible_canon = {n for v in checkable for n in v["canonical_names"]}
                    missed_canon = {n for v in missed for n in v["canonical_names"]}
                    claimed_extra = perc_set - visible_canon  # hallucinated allow-list claims

                    if claimed_extra or missed_canon:
                        if claimed_extra and missed_canon:
                            etype = "both"
                        elif claimed_extra:
                            etype = "hallucination"
                        else:
                            etype = "miss"
                        cat = sorted(claimed_extra)[0] if claimed_extra else sorted(missed_canon)[0]
                        per_split_counts[split][etype] += 1
                        pool.append({
                            "run_id": run_id, "split": split, "episode_id": eid,
                            "step_id": s.get("step_id"), "category": cat, "error_type": etype,
                            "instruction": s.get("instruction", ""),
                            "history": list(history),
                            "collided": coll.get((eid, s.get("step_id")), False),
                            "orig_action": action,
                            "orig_carried_forward": bool((s.get("perceiver") or {}).get("carried_forward")),
                            "orig_landmarks": sorted(perc_set),
                            "orig_landmarks_raw": [
                                lm.get("canonical_name") or lm.get("raw_name")
                                for lm in (s.get("perceiver") or {}).get("landmarks", [])
                                if isinstance(lm, dict)],
                            "oracle_landmarks": build_oracle_landmarks(checkable, sem, depth, name2ids),
                            "dtg_before": (s.get("habitat_metrics") or {}).get("distance_to_goal"),
                            "pos": list(pos), "heading_deg": heading,
                            "hallucinated_cats": sorted(claimed_extra),
                            "missed_cats": sorted(missed_canon),
                        })
                    history.append(action)
        finally:
            env.close()
    return pool, per_split_counts


# --------------------------------------------------------------------------- #
# phase 2: rerun the reasoner on oracle perception (+ DTG probe)
# --------------------------------------------------------------------------- #
def _fmt_lms(lms):
    return ";".join("{}({})".format(l["canonical_name"], l["spatial_hint"]) for l in lms) or "(none)"


def rerun(sample, cfg, do_dtg=True, verbose=False):
    client = _client()
    by_split_ep = defaultdict(list)
    for c in sample:
        by_split_ep[(c["split"], c["episode_id"])].append(c)

    results = []
    for split in sorted({k[0] for k in by_split_ep}):
        split_eps = {eid for (sp, eid) in by_split_ep if sp == split}

        if not do_dtg:
            for eid in split_eps:
                _process_episode(None, None, by_split_ep[(split, eid)], cfg, client,
                                 results, verbose, do_dtg=False)
            continue

        env = rollout.build_env(split, max_steps=60, verify=True)
        action_names = rollout.resolve_action_names(env)
        try:
            # one ordered forward pass over the episode iterator, like
            # measure_perception_miss.replay_run -- reset-until-match per target
            found = 0
            for _ in range(len(env.episodes)):
                if found >= len(split_eps):
                    break
                env.reset()
                eid = str(env.current_episode.episode_id)
                if eid not in split_eps:
                    continue
                found += 1
                _process_episode(env, action_names, by_split_ep[(split, eid)], cfg,
                                 client, results, verbose, do_dtg=True)
        finally:
            env.close()

    return results, sum(r["n_reasoner_calls"] for r in results)


def _call_reasoner_once(client, cfg, c, landmarks, carried_forward):
    """Mirrors run_v6_step's Stage 2: up to 2 attempts, break on parseable
    JSON with an 'action'. Returns (action, confidence, active_span, n_calls,
    parse_ok, raw)."""
    raw, latency, n = "", 0.0, 0
    for _attempt in range(2):
        r, dt = call_reasoner_v6(
            client, cfg["reasoner_model"], c["instruction"], c["step_id"], MAX_STEPS,
            c["history"], c["collided"], landmarks, carried_forward,
            cfg["handoff_mode"], cfg["max_tokens"], cfg["timeout"], cfg["enable_thinking"])
        raw = r
        latency += dt
        n += 1
        obj = _extract_json(raw)
        if obj is not None and "action" in obj:
            break
    res = _reasoner_result_v6(raw, latency, cfg["reasoner_model"])
    return res.action, res.confidence, (res.trace or {}).get("active_instruction_span", ""), n, res.parse_ok, raw


def _dtg_after(env, action_names, pos, heading_deg, action, dtg_before):
    """Single-step the sim from the logged pose under `action`; return the
    resulting distance_to_goal. `stop` doesn't move, so returns dtg_before."""
    if action == "stop":
        return dtg_before
    try:
        pm._teleport_and_observe(env, pos, heading_deg)
        env.step(action_names.get(action) or action)
        return rollout.get_metric(env.get_metrics(), "distance_to_goal")
    except Exception as e:  # noqa: BLE001 -- probe must never abort the run
        return None


def _process_episode(env, action_names, cases, cfg, client, results, verbose, do_dtg):
    for c in cases:
        oracle_action, oconf, ospan, n1, ok, oraw = _call_reasoner_once(
            client, cfg, c, c["oracle_landmarks"], carried_forward=False)
        changed = (oracle_action != c["orig_action"])

        dtg_orig_next = dtg_oracle_next = oracle_better = None
        if do_dtg and env is not None:
            db = c["dtg_before"]
            dtg_orig_next = _dtg_after(env, action_names, c["pos"], c["heading_deg"],
                                       c["orig_action"], db)
            dtg_oracle_next = _dtg_after(env, action_names, c["pos"], c["heading_deg"],
                                         oracle_action, db)
            if dtg_orig_next is not None and dtg_oracle_next is not None:
                if abs(dtg_oracle_next - dtg_orig_next) <= DTG_EPS:
                    oracle_better = None  # tie / no meaningful difference
                else:
                    oracle_better = dtg_oracle_next < dtg_orig_next

        rec = {
            "run_id": c["run_id"], "split": c["split"], "episode_id": c["episode_id"],
            "step_id": c["step_id"], "error_type": c["error_type"],
            "original_action": c["orig_action"], "oracle_action": oracle_action,
            "action_changed": changed,
            "original_landmarks": ";".join(c["orig_landmarks"]) or "(none)",
            "oracle_landmarks": _fmt_lms(c["oracle_landmarks"]),
            "hallucinated_cats": ";".join(c["hallucinated_cats"]),
            "missed_cats": ";".join(c["missed_cats"]),
            "orig_carried_forward": c["orig_carried_forward"],
            "dtg_before": _round(c["dtg_before"]),
            "dtg_original_next": _round(dtg_orig_next),
            "dtg_oracle_next": _round(dtg_oracle_next),
            "oracle_better": oracle_better,
            "oracle_confidence": oconf,
            "oracle_active_span": ospan,
            "oracle_parse_ok": ok,
            "n_reasoner_calls": n1,
        }
        results.append(rec)
        if verbose:
            print("\n  {}/{}  ep {} step {}".format(c["run_id"], c["split"],
                                                    c["episode_id"], c["step_id"]))
            print("    error_type        : {}".format(c["error_type"]))
            print("      hallucinated    : [{}]".format(";".join(c["hallucinated_cats"]) or "-"))
            print("      missed          : [{}]".format(";".join(c["missed_cats"]) or "-"))
            print("    original landmarks: [{}]".format(";".join(c["orig_landmarks"]) or "(none)"))
            print("    oracle landmarks  : [{}]".format(_fmt_lms(c["oracle_landmarks"])))
            print("    original action   : {}".format(c["orig_action"]))
            print("    oracle action     : {}   -> CHANGED? {}".format(oracle_action, changed))
            if do_dtg:
                print("    dtg  before={} | original_next={} | oracle_next={} | oracle_better={}".format(
                    _round(c["dtg_before"]), _round(dtg_orig_next), _round(dtg_oracle_next), oracle_better))


def _round(x, n=3):
    return None if x is None else round(float(x), n)


# --------------------------------------------------------------------------- #
# summary
# --------------------------------------------------------------------------- #
def summarize(results):
    n = len(results)
    if not n:
        print("no results")
        return
    changed = sum(1 for r in results if r["action_changed"])
    print("\n" + "=" * 72)
    print("ORACLE INTERVENTION SUMMARY  (n = {} sampled error steps)".format(n))
    print("=" * 72)
    print("\nHeadline -- does correcting perception change the action?")
    print("  ACTION-CHANGED   (decision-relevant) : {:>4} / {}  ({:.1%})".format(
        changed, n, changed / n))
    print("  ACTION-UNCHANGED (cosmetic error)    : {:>4} / {}  ({:.1%})".format(
        n - changed, n, (n - changed) / n))

    print("\nBy error_type:")
    by_t = defaultdict(list)
    for r in results:
        by_t[r["error_type"]].append(r)
    for t in ("hallucination", "miss", "both"):
        rs = by_t.get(t, [])
        if rs:
            ch = sum(1 for r in rs if r["action_changed"])
            print("  {:<13} n={:<4} ACTION-CHANGED {:>3}/{:<3} ({:.1%})".format(
                t, len(rs), ch, len(rs), ch / len(rs)))

    print("\nBy split:")
    by_s = defaultdict(list)
    for r in results:
        by_s[r["split"]].append(r)
    for s in SPLITS:
        rs = by_s.get(s, [])
        if rs:
            ch = sum(1 for r in rs if r["action_changed"])
            print("  {:<12} n={:<4} ACTION-CHANGED {:>3}/{:<3} ({:.1%})".format(
                s, len(rs), ch, len(rs), ch / len(rs)))

    ch_rs = [r for r in results if r["action_changed"]]
    graded = [r for r in ch_rs if r["oracle_better"] is not None]
    if ch_rs:
        print("\nDTG direction of the ACTION-CHANGED cases (single-action sim probe):")
        better = sum(1 for r in graded if r["oracle_better"])
        worse = sum(1 for r in graded if r["oracle_better"] is False)
        ties = sum(1 for r in ch_rs if r["oracle_better"] is None
                   and r["dtg_oracle_next"] is not None and r["dtg_original_next"] is not None)
        missing = len(ch_rs) - better - worse - ties
        print("  oracle move BETTER (dtg decreased vs original) : {}/{}".format(better, len(ch_rs)))
        print("  oracle move WORSE                              : {}/{}".format(worse, len(ch_rs)))
        print("  tie (|dtg diff| <= {}m)                        : {}/{}".format(DTG_EPS, ties, len(ch_rs)))
        if missing:
            print("  DTG probe unavailable (sim step failed)        : {}/{}".format(missing, len(ch_rs)))

    print("\nInterpretation:")
    print("  - ACTION-UNCHANGED fraction ({:.1%}) = perception errors that are COSMETIC:".format(
        (n - changed) / n))
    print("    the reasoner's explanation was wrong but its behaviour was robust to the")
    print("    error -- causal support for the perception/behaviour dissociation.")
    print("  - ACTION-CHANGED fraction ({:.1%}) = UPPER BOUND on how much fixing perception".format(
        changed / n))
    print("    (e.g. fine-tuning) could change navigation behaviour: a simulated")
    print("    perfect-perceiver ceiling on this error-step population.")
    cf = sum(1 for r in results if r["orig_carried_forward"])
    if cf:
        print("  - note: {} sampled step(s) had carried_forward=True originally; the oracle".format(cf))
        print("    rerun sets carried_forward=False (correct perception is never stale).")


# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default=RUN_ID)
    ap.add_argument("--splits", nargs="+", default=list(SPLITS), choices=list(SPLITS))
    ap.add_argument("--n", type=int, default=50, help="target sample size (error steps)")
    ap.add_argument("--smoke", action="store_true", help="5 steps, per-step detail, then stop")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--yes", action="store_true", help="skip the pre-spend confirmation")
    ap.add_argument("--no-dtg", action="store_true", help="skip the single-action DTG sim probe")
    ap.add_argument("--out", default=os.path.join(ANALYSIS_DIR, "oracle_intervention.csv"))
    args = ap.parse_args()

    cfg = load_reasoner_cfg(args.run)
    allow_list = rollout.load_allow_list()
    print("run: {}".format(args.run))
    print("reasoner: {}  (handoff={}, max_tokens={}, enable_thinking={}, timeout={}s)".format(
        cfg["reasoner_model"], cfg["handoff_mode"], cfg["max_tokens"],
        cfg["enable_thinking"], cfg["timeout"]))
    print("allow_list: {} cats   tau_pix: {}".format(
        len(allow_list) if allow_list else 0, pm.TAU_PIX))

    print("\n[phase 1] building the error-step pool (teleport-replay, ZERO API calls) ...")
    pool, per_split_counts = build_pool(args.run, args.splits, allow_list)
    print("pool: {} steps with a perception error "
          "(perceiver landmark set != ground-truth visible set)".format(len(pool)))
    for split in args.splits:
        c = per_split_counts.get(split, {})
        print("  {:<12} hallucination={} miss={} both={}".format(
            split, c.get("hallucination", 0), c.get("miss", 0), c.get("both", 0)))
    if not pool:
        print("empty pool -- nothing to do.")
        return

    n_target = 5 if args.smoke else args.n
    n_target = min(n_target, len(pool))
    sample = diverse_sample(pool, n_target, seed=args.seed)
    print("\nsample: {} steps, spanning {} episodes and {} error categories".format(
        len(sample), len({c["episode_id"] for c in sample}), len({c["category"] for c in sample})))
    et = defaultdict(int)
    for c in sample:
        et[c["error_type"]] += 1
    print("  error_type mix: " + ", ".join("{}={}".format(k, et[k]) for k in sorted(et)))

    lo, hi = len(sample), len(sample) * 2
    print("\n=== API COST ===")
    print("  reasoner reruns: {}-{} DashScope calls ({} sampled steps x 1-2 attempts each)".format(
        lo, hi, len(sample)))
    print("  each call: text-only {} chat completion, ~1-2k input tokens, <={} output, temp 0, "
          "no image".format(cfg["reasoner_model"], cfg["max_tokens"]))
    print("  DTG probe: {} (sim only, no API)".format("disabled" if args.no_dtg else "enabled"))

    if not args.smoke and not args.yes:
        if input("\nProceed with up to {} reasoner API calls? [y/N] ".format(hi)).strip().lower() != "y":
            print("aborted -- no API calls made.")
            return

    print("\n[phase 2] rerunning the reasoner on oracle perception ...")
    results, n_calls = rerun(sample, cfg, do_dtg=not args.no_dtg, verbose=args.smoke)

    print("\nactual reasoner API calls made: {}".format(n_calls))

    if args.smoke:
        print("\n(smoke mode -- 5 steps shown above, no CSV written. "
              "Re-run with --n 50 for the full sample.)")
        summarize(results)
        return

    os.makedirs(ANALYSIS_DIR, exist_ok=True)
    cols = ["run_id", "split", "episode_id", "step_id", "error_type",
            "original_action", "oracle_action", "action_changed",
            "original_landmarks", "oracle_landmarks",
            "hallucinated_cats", "missed_cats", "orig_carried_forward",
            "dtg_before", "dtg_original_next", "dtg_oracle_next", "oracle_better",
            "oracle_confidence", "oracle_active_span", "oracle_parse_ok", "n_reasoner_calls"]
    with open(args.out, "w", newline="", encoding="utf-8") as f:
        w = _csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in results:
            w.writerow(r)
    print("CSV -> {}  ({} rows)".format(args.out, len(results)))

    summarize(results)


if __name__ == "__main__":
    main()
