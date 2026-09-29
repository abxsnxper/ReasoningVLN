"""
hallucination_action_impact.py -- does hallucination actually DRIVE navigation?

A perceiver hallucination only MATTERS if the agent acted on it. This measures,
per step over V6 traces: was the landmark the REASONER CITED as justification for
its action a HALLUCINATED one (claimed but ground truth says not visible)?

READ-ONLY over existing V6 traces. Zero new episodes, zero navigation, zero
API/model calls. It reuses:
  - the teleport-replay + ground-truth visible-instance labeling from
    scripts/measure_perception_miss.py (imported as `pm`) -- the SAME
    `visible_instance_table` / `candidate_categories` / tau_pix=0.005 used by
    every other hallucination analysis in analysis/;
  - the citation parsing from scripts/build_failure_taxonomy.py::deliverable_2
    (the 91-96% "reasoner citation compliance" number): the cited landmark for a
    step is the first `trace.evidence[*].landmark` entry, lowercased/stripped.

## Per step
1. teleport to the step's already-logged agent_pose, read the semantic mask,
   build the ground-truth visible canonical-category set (tau_pix=0.005).
2. cited landmark := first trace.evidence[*].landmark (same as deliverable_2).
   "none" / "(none perceived)" / "" / missing  -> treated as NO CITATION.
   A trailing '(raw: "...")' annotation is stripped before canonicalizing.
3. classify:
     ACTION-ON-HALLUCINATION : cited landmark canonicalizes into the allow-list
                               AND none of its canonical categories are in the
                               ground-truth visible set  -> the action was
                               justified by something that wasn't there.
     ACTION-ON-REAL          : cited landmark canon intersects the visible set.
     NO-CITATION             : action cited no specific landmark (ungrounded,
                               e.g. move_forward "none perceived") -> a
                               hallucination did not drive it.
     CITED-OFF-ALLOWLIST     : cited a noun that doesn't map to any auto-
                               verifiable category (e.g. "wall", "floor") ->
                               not classifiable REAL vs HALLUCINATED. Reported
                               separately; not in the headline denominator's
                               3-way split beyond its own row.
4. metrics hygiene: loop_break_fired steps are EXCLUDED entirely (same as
   ILA/LSR/GSR/perception_miss).

## DTG cross-tab
dtg_before := this step's habitat_metrics.distance_to_goal.
dtg_after  := the next step's distance_to_goal in the same episode; for the last
              step, the episode's final metrics.distance_to_goal from
              traces_episodes.jsonl; else None.
dtg_improved := dtg_after < dtg_before - EPS  (progress).
dtg_worsened := dtg_after > dtg_before + EPS  (wrong move).
turn actions don't move the agent, so dtg is unchanged -> neutral.

  python scripts/hallucination_action_impact.py                 # primary run, both splits
  python scripts/hallucination_action_impact.py --all-v6        # all 3 V6 perceiver conditions
  python scripts/hallucination_action_impact.py --run <run_id> --split val_seen
"""

import argparse
import csv as _csv
import json
import os
import re
import sys
from collections import Counter, defaultdict

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(_PROJECT_ROOT, "src"))
sys.path.insert(0, _PROJECT_ROOT)

import measure_perception_miss as pm  # noqa: E402  (also does os.chdir into habitat-lab)
from vln_grounding import rollout  # noqa: E402
from vln_grounding.semantic_support import candidate_categories  # noqa: E402

ANALYSIS_DIR = os.path.join(_PROJECT_ROOT, "analysis")

PRIMARY_RUN = "v6_qwen3vlplus_seed100_percqwen3vlflash"
ALL_V6_RUNS = [
    "v6_qwen3vlplus_seed100_percqwen3vlflash",
    "v6_qwen3vlplus_seed100_percqwen3vlplus",
    "v6_qwen3vlplus_seed100",
]
SPLITS = ("val_seen", "val_unseen")

EPS = 1e-4          # |DTG change| below this is "neutral" (e.g. a pure turn)
MEANINGFUL_DTG = 0.10  # a secondary, stricter cut: change of at least ~0.4 of a
                       # forward step, to separate real backsliding from a
                       # near-blocked shuffle

# cited-landmark strings that mean "the reasoner named nothing specific"
_NONE_RE = re.compile(r"^\(?\s*none\b", re.IGNORECASE)
# trailing annotation the reasoner sometimes appends, e.g.
#   counter (raw: "countertop", front, confidence 0.98)
_RAW_ANNOT_RE = re.compile(r"\s*\(raw:.*$", re.IGNORECASE)


def cited_landmark_raw(step):
    """First trace.evidence[*].landmark -- identical rule to
    build_failure_taxonomy.deliverable_2 (the citation-compliance number)."""
    ev = (step.get("trace") or {}).get("evidence") or []
    for e in ev:
        if isinstance(e, dict) and e.get("landmark"):
            return str(e["landmark"]).strip()
    return None


def clean_cited(raw):
    return _RAW_ANNOT_RE.sub("", raw).strip()


def visible_canonical_set(sem, depth, id2name, allow_list):
    """Ground-truth visible canonical categories at this pose -- reuses
    pm.visible_instance_table (tau_pix=0.005), same as measure_perception_miss
    and hallucination_view_dependence."""
    table = pm.visible_instance_table(sem, depth, id2name, allow_list)
    return {n for v in table for n in v["canonical_names"]}


def load_episode_final_dtg(run_id, split):
    """episode_id -> final metrics.distance_to_goal, for the last step's dtg_after."""
    path = os.path.join(_PROJECT_ROOT, "outputs", run_id, split, "traces_episodes.jsonl")
    out = {}
    if not os.path.exists(path):
        return out
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                ep = json.loads(line)
            except json.JSONDecodeError:
                continue
            m = ep.get("metrics") or {}
            if m.get("distance_to_goal") is not None:
                out[str(ep.get("episode_id"))] = float(m["distance_to_goal"])
    return out


def classify_step(step, visible_set, perc_canon, allow_list):
    """-> (classification, cited_raw, cited_canon_sorted, cited_is_hallucination,
           cited_in_perceiver)"""
    raw = cited_landmark_raw(step)
    if raw is None or _NONE_RE.match(raw):
        return "NO-CITATION", (raw or ""), "", None, None

    cleaned = clean_cited(raw)
    canon = candidate_categories(cleaned, allow_list)
    if not canon:
        return "CITED-OFF-ALLOWLIST", raw, "", None, None

    cited_in_perceiver = bool(canon & perc_canon)
    if canon & visible_set:
        return "ACTION-ON-REAL", raw, "|".join(sorted(canon)), False, cited_in_perceiver
    return "ACTION-ON-HALLUCINATION", raw, "|".join(sorted(canon)), True, cited_in_perceiver


def process_run_split(run_id, split, allow_list):
    traces_path = os.path.join(_PROJECT_ROOT, "outputs", run_id, split, "traces.jsonl")
    if not os.path.exists(traces_path):
        traces_path = os.path.join(_PROJECT_ROOT, "outputs", run_id, split, "traces.json")
    if not os.path.exists(traces_path):
        return []
    steps = pm.M.load_steps(traces_path)
    if not steps:
        return []

    by_episode = defaultdict(list)
    for s in steps:
        by_episode[str(s["episode_id"])].append(s)
    for eid in by_episode:
        by_episode[eid].sort(key=lambda s: s.get("step_id", 0))

    # dtg_after lookup: (episode_id, step_id) -> dtg_before of the next step
    next_dtg = {}
    for eid, ep_steps in by_episode.items():
        for a, b in zip(ep_steps, ep_steps[1:]):
            db = (b.get("habitat_metrics") or {}).get("distance_to_goal")
            next_dtg[(eid, a.get("step_id"))] = None if db is None else float(db)
    final_dtg = load_episode_final_dtg(run_id, split)

    targets = set(by_episode.keys())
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
                id2name_cache[scene_id] = pm.build_id2name(env.sim.semantic_scene, key="index")
            id2name = id2name_cache[scene_id]
            ep_steps = by_episode[eid]

            for s in ep_steps:
                if (s.get("loop_break") or {}).get("loop_break_fired"):
                    continue  # metrics hygiene: excluded entirely
                pose = s.get("agent_pose") or {}
                pos, heading = pose.get("position"), pose.get("heading_deg")
                if pos is None or heading is None:
                    continue

                sem, depth = pm._teleport_and_observe(env, pos, heading)
                visible_set = visible_canonical_set(sem, depth, id2name, allow_list)
                perc_canon = pm.perceiver_canonical_set(s.get("perceiver"), allow_list)

                cls, cited_raw, cited_canon, cited_is_h, cited_in_perc = classify_step(
                    s, visible_set, perc_canon, allow_list)

                all_ev_lms = [str(e["landmark"]).strip() for e in
                              ((s.get("trace") or {}).get("evidence") or [])
                              if isinstance(e, dict) and e.get("landmark")]

                step_id = s.get("step_id")
                dtg_before = (s.get("habitat_metrics") or {}).get("distance_to_goal")
                dtg_before = None if dtg_before is None else float(dtg_before)
                dtg_after = next_dtg.get((eid, step_id))
                if dtg_after is None and step_id == ep_steps[-1].get("step_id"):
                    dtg_after = final_dtg.get(eid)

                dtg_delta = dtg_improved = dtg_worsened = None
                if dtg_before is not None and dtg_after is not None:
                    dtg_delta = dtg_after - dtg_before
                    dtg_improved = dtg_delta < -EPS
                    dtg_worsened = dtg_delta > EPS

                records.append({
                    "run_id": run_id, "split": split,
                    "episode_id": eid, "step_id": step_id,
                    "cited_landmark": cited_raw,
                    "cited_canonical": cited_canon,
                    "cited_is_hallucination": cited_is_h,
                    "cited_in_perceiver": cited_in_perc,
                    # the original V6 verifier's own per-step check on the SAME
                    # cited landmark at the SAME tau_pix -- the LSR primitive.
                    # Used below only as an independent agreement cross-check.
                    "evaluator_landmark_visible": (s.get("evaluator") or {}).get("landmark_visible"),
                    "action": s.get("action"),
                    "dtg_before": None if dtg_before is None else round(dtg_before, 4),
                    "dtg_after": None if dtg_after is None else round(dtg_after, 4),
                    "dtg_delta": None if dtg_delta is None else round(dtg_delta, 4),
                    "dtg_improved": dtg_improved,
                    "dtg_worsened": dtg_worsened,
                    "classification": cls,
                    "error_label": s.get("error_label"),
                    "evidence_landmarks_all": ";".join(all_ev_lms),
                    "gt_visible": ";".join(sorted(visible_set)),
                    "perceiver_claimed": ";".join(sorted(perc_canon)),
                })
    finally:
        env.close()
    return records


def summarize(records, title):
    n = len(records)
    print("\n" + "=" * 78)
    print(title + "  (steps after loop-break hygiene: {})".format(n))
    print("=" * 78)
    if not n:
        print("  no steps")
        return

    by_cls = Counter(r["classification"] for r in records)
    print("\n-- action classification (share of all hygiene-passing steps) --")
    for cls in ("ACTION-ON-HALLUCINATION", "ACTION-ON-REAL", "NO-CITATION",
                "CITED-OFF-ALLOWLIST"):
        k = by_cls.get(cls, 0)
        print("  {:<26} {:>5} / {:<5} ({:5.1%})".format(cls, k, n, k / n))

    # independent cross-check: our replay-based label vs the ORIGINAL V6
    # verifier's landmark_visible on the same cited landmark (same tau_pix).
    pairs = [(r["classification"], r["evaluator_landmark_visible"]) for r in records
             if r["classification"] in ("ACTION-ON-HALLUCINATION", "ACTION-ON-REAL")
             and r["evaluator_landmark_visible"] is not None]
    if pairs:
        agree = sum(1 for c, lv in pairs
                    if (c == "ACTION-ON-HALLUCINATION") == (lv is False))
        print("\n-- cross-check vs original V6 verifier.landmark_visible "
              "(same cited landmark, same tau_pix) --")
        print("  agreement on {} steps with both labels: {:.1%}".format(
            len(pairs), agree / len(pairs)))

    # 3-way split among steps where a hallucinated-vs-real judgement is possible
    verdict = [r for r in records if r["classification"] in
               ("ACTION-ON-HALLUCINATION", "ACTION-ON-REAL", "NO-CITATION")]
    vn = len(verdict)
    if vn:
        print("\n-- among the {} steps with a verifiable citation status "
              "(excl. CITED-OFF-ALLOWLIST) --".format(vn))
        for cls in ("ACTION-ON-HALLUCINATION", "ACTION-ON-REAL", "NO-CITATION"):
            k = sum(1 for r in verdict if r["classification"] == cls)
            print("  {:<26} {:>5} / {:<5} ({:5.1%})".format(cls, k, vn, k / vn))

    aoh = [r for r in records if r["classification"] == "ACTION-ON-HALLUCINATION"]
    aoh_dtg = [r for r in aoh if r["dtg_delta"] is not None]
    print("\n-- of ACTION-ON-HALLUCINATION steps: did the next state get worse? --")
    print("  ACTION-ON-HALLUCINATION steps ............. {}".format(len(aoh)))
    print("  ... with a measurable DTG change .......... {}".format(len(aoh_dtg)))
    if aoh_dtg:
        worse = sum(1 for r in aoh_dtg if r["dtg_worsened"])
        better = sum(1 for r in aoh_dtg if r["dtg_improved"])
        neutral = len(aoh_dtg) - worse - better
        print("  ... worsened DTG (hallucination plausibly hurt) .. {:>4} ({:5.1%})".format(
            worse, worse / len(aoh_dtg)))
        print("  ... improved DTG (harmless / lucky) ............... {:>4} ({:5.1%})".format(
            better, better / len(aoh_dtg)))
        print("  ... neutral DTG (turn / no position change) ...... {:>4} ({:5.1%})".format(
            neutral, neutral / len(aoh_dtg)))

        # position-changing actions only -- turns can't move DTG, so restricting
        # to move_forward is the sharper "acting on it actually hurt" test
        mv = [r for r in aoh_dtg if r["action"] == "move_forward"]
        if mv:
            mw = sum(1 for r in mv if r["dtg_worsened"])
            mb = sum(1 for r in mv if r["dtg_improved"])
            print("  ... [move_forward only: {} steps] worsened {} ({:.1%}) / "
                  "improved {} ({:.1%})".format(
                      len(mv), mw, mw / len(mv), mb, mb / len(mv)))

    # headline: fraction of ALL hygiene-passing steps that were BOTH
    # driven by a hallucination AND worsened progress
    both = sum(1 for r in aoh if r["dtg_worsened"])
    both_big = sum(1 for r in aoh if r["dtg_delta"] is not None and r["dtg_delta"] > MEANINGFUL_DTG)
    print("\n  >>> HEADLINE: {} / {} = {:.1%} of ALL actions were BOTH "
          "driven by a hallucination AND worsened DTG".format(both, n, both / n))
    print("      (stricter cut, DTG worsened by >{:.2f}m: {} / {} = {:.1%})".format(
        MEANINGFUL_DTG, both_big, n, both_big / n))

    verifiable = [r for r in records if r["cited_is_hallucination"] is not None]
    if verifiable:
        introduced = sum(1 for r in verifiable if r["cited_in_perceiver"] is False)
        print("      cited-landmark source (over {} steps citing an auto-verifiable "
              "category): {} = {:.1%} also appear in the perceiver's own landmark "
              "list; {} reasoner-introduced. After synonym-normalisation the reasoner "
              "does not invent landmarks -- it propagates the perceiver's (a stricter "
              "exact-string match is what the 91-96% citation-compliance number uses)."
              .format(len(verifiable), len(verifiable) - introduced,
                      (len(verifiable) - introduced) / len(verifiable), introduced))


def print_examples(records, per_bucket=5):
    """A spread of ACTION-ON-HALLUCINATION steps -- some that worsened DTG, some
    that improved it, one per distinct episode -- printed with the FULL evidence
    landmark list and the ground-truth visible set so the citation pick and the
    hallucination label can both be eyeballed."""
    aoh = [r for r in records if r["classification"] == "ACTION-ON-HALLUCINATION"
           and r["dtg_delta"] is not None]

    def spread(pool):
        # one row per episode, preferring the largest-magnitude DTG move so the
        # examples are unambiguous rather than near-blocked shuffles
        by_ep, out = set(), []
        for r in sorted(pool, key=lambda r: -abs(r["dtg_delta"])):
            ep = (r["run_id"], r["split"], r["episode_id"])
            if ep in by_ep:
                continue
            by_ep.add(ep)
            out.append(r)
            if len(out) >= per_bucket:
                break
        return sorted(out, key=lambda r: (r["split"], int(r["episode_id"]), r["step_id"]))

    print("\n" + "=" * 78)
    print("EXAMPLE ACTION-ON-HALLUCINATION steps (sanity-check the citation parsing)")
    print("=" * 78)
    for label, pool in [("hallucination plausibly HURT (DTG worsened)",
                         [r for r in aoh if r["dtg_worsened"]]),
                        ("hallucination was HARMLESS / lucky (DTG improved)",
                         [r for r in aoh if r["dtg_improved"]])]:
        print("\n--- {} ---".format(label))
        for r in spread(pool):
            print("  {} / {}  ep {} step {}".format(
                r["run_id"], r["split"], r["episode_id"], r["step_id"]))
            print("    reasoner evidence landmarks : [{}]   -> CITED: '{}' (canon: {})".format(
                r["evidence_landmarks_all"], r["cited_landmark"], r["cited_canonical"]))
            print("    perceiver claimed (canon)   : [{}]".format(r["perceiver_claimed"]))
            print("    ground-truth visible (canon): [{}]   <- cited landmark NOT in here => hallucination".format(
                r["gt_visible"]))
            print("    action = {:<13}  DTG {:.3f} -> {:.3f}  (delta {:+.3f}, {})".format(
                str(r["action"]), r["dtg_before"], r["dtg_after"], r["dtg_delta"],
                "WORSE" if r["dtg_worsened"] else "better"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default=None, help="single run_id (default: primary flash-perceiver run)")
    ap.add_argument("--split", default=None, choices=list(SPLITS))
    ap.add_argument("--all-v6", action="store_true",
                    help="process all 3 V6 perceiver conditions instead of just the primary run")
    ap.add_argument("--out", default=os.path.join(ANALYSIS_DIR, "hallucination_action_impact.csv"))
    args = ap.parse_args()

    allow_list = rollout.load_allow_list()
    print("allow_list ({} cats)  tau_pix={}  EPS(dtg)={}".format(
        len(allow_list) if allow_list else 0, pm.TAU_PIX, EPS))

    if args.run:
        runs = [args.run]
    elif args.all_v6:
        runs = ALL_V6_RUNS
    else:
        runs = [PRIMARY_RUN]
    splits = [args.split] if args.split else list(SPLITS)

    all_records = []
    for run_id in runs:
        for split in splits:
            print("\n>>> replaying {} / {} ...".format(run_id, split))
            recs = process_run_split(run_id, split, allow_list)
            print("    {} steps recorded".format(len(recs)))
            all_records.extend(recs)

    os.makedirs(ANALYSIS_DIR, exist_ok=True)
    cols = ["run_id", "split", "episode_id", "step_id", "cited_landmark",
            "cited_canonical", "cited_is_hallucination", "cited_in_perceiver",
            "evaluator_landmark_visible", "action", "dtg_before", "dtg_after",
            "dtg_delta", "dtg_improved", "dtg_worsened", "classification", "error_label",
            "evidence_landmarks_all", "gt_visible", "perceiver_claimed"]
    with open(args.out, "w", newline="", encoding="utf-8") as f:
        w = _csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in all_records:
            w.writerow(r)
    print("\nCSV -> {}  ({} rows)".format(args.out, len(all_records)))

    # ---- summaries ----
    for run_id in runs:
        for split in splits:
            recs = [r for r in all_records if r["run_id"] == run_id and r["split"] == split]
            if recs:
                summarize(recs, "{} / {}".format(run_id, split))

    if len(runs) == 1:
        recs = [r for r in all_records if r["run_id"] == runs[0]]
        if len({r["split"] for r in recs}) > 1:
            summarize(recs, "{} / BOTH SPLITS COMBINED".format(runs[0]))
        print_examples(recs)
    else:
        summarize(all_records, "ALL RUNS / ALL SPLITS COMBINED")
        print_examples(all_records)


if __name__ == "__main__":
    main()
