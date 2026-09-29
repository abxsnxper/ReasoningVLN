"""
hallucination_view_dependence.py -- when the perceiver hallucinates a
landmark (claims a category NOT in the ground-truth visible set), does it
stop claiming that category from a DIFFERENT viewpoint (view-dependent), or
does it persist across viewpoints (view-stable)?

Context: crop_recheck.py found 72% of hallucinations survive even on an
isolated crop with all surrounding context removed -- suggesting a baked-in
prior rather than context-driven confabulation. This test changes the
VIEWPOINT instead (perturbing yaw around the same position), which changes
geometry/lighting/occlusion more than a crop does. If most hallucinations
are view-stable too, that's converging evidence the failure is largely
input-invariant, not an artifact of one particular frame.

READ-ONLY except for the re-query itself, which makes real DashScope API
calls (that's the point -- it tests the live model's behavior on a new
render, not something derivable from existing logs). Frame/mask retrieval,
hallucination classification, and pose lookup all reuse the existing
teleport-replay machinery -- zero new episodes, zero navigation, zero
change to V6.

## Method
1. Replay V6 traces (measure_perception_miss.py's teleport-replay) to find
   claimed landmarks whose canonical category is NOT in the ground-truth
   visible set at the step's already-logged pose -- i.e. hallucinations.
   Sample RANDOMLY across distinct (episode_id, category) groups, seed-fixed
   (crop_recheck.py's diverse_sample), so a handful of near-duplicate frames
   from one object/episode can't dominate a small sample.
2. For each sampled case, render 4 alternate viewpoints at the SAME position
   via yaw offsets [-30, -15, +15, +30] degrees (_teleport_and_observe /
   AgentState + get_sensor_observations -- zero navigation).
3. Re-query the SAME perceiver model (read from the run's config.json) on
   each alternate-view RGB frame, full perceiver prompt (not a focused
   yes/no -- this tests the actual extraction behavior, not just a
   verification check). Record whether the hallucinated category is still
   claimed.
4. Check ground truth at each alternate view too: did the object genuinely
   become visible from that angle? Distinguishes "object appeared when
   turning" (RESOLVED-REAL, not a true hallucination at the original pose)
   from "hallucination persisted with nothing there" (the real phenomenon
   under test).

## Classification (per case)
  RESOLVED-REAL   : genuinely visible at >=1 alternate angle (never a "pure"
                     hallucination to begin with -- excluded from the
                     dependence question)
  VIEW-STABLE      : still claimed at >=50% of alternate angles despite
                     genuine absence at all of them
  VIEW-DEPENDENT   : claimed at <50% of alternate angles despite genuine
                     absence -- active re-validation from another angle
                     WOULD often catch it

  python scripts/hallucination_view_dependence.py <run_id> <split> --smoke 5
  python scripts/hallucination_view_dependence.py <run_id> <split> --n-cases 40
"""

import argparse
import json
import os
import sys
from collections import defaultdict

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(_PROJECT_ROOT, "src"))
sys.path.insert(0, _PROJECT_ROOT)

import numpy as np  # noqa: E402

from vln_grounding import rollout  # noqa: E402
from vln_grounding.semantic_support import candidate_categories  # noqa: E402
from vln_grounding.vlm_client import _client, Perceiver  # noqa: E402
import measure_perception_miss as pm  # noqa: E402
from owlvit_frame_sanity_check import teleport_and_observe_with_rgb  # noqa: E402
from crop_recheck import get_perceiver_model, diverse_sample  # noqa: E402

ANALYSIS_DIR = os.path.join(_PROJECT_ROOT, "analysis")
YAW_OFFSETS_DEG = [-30, -15, 15, 30]
STABLE_FRAC_THRESHOLD = 0.5  # >=50% of alternate angles still claimed -> VIEW-STABLE


def genuinely_visible_set(sem, depth, id2name, allow_list):
    table = pm.visible_instance_table(sem, depth, id2name, allow_list)
    return {n for v in table for n in v["canonical_names"]}


def perceiver_claimed_set(landmarks, allow_list):
    out = set()
    for lm in landmarks or []:
        name = (lm.get("canonical_name") or lm.get("raw_name") or "") if isinstance(lm, dict) else ""
        out |= candidate_categories(name, allow_list)
    return out


def build_halluc_pool(run_id, splits, allow_list):
    """Replay-only (zero API calls): every claimed landmark whose canonical
    category is NOT in the ground-truth visible set at its logged pose.
    Stores pose (not rgb) -- alternate views are rendered fresh in the
    query phase, since this phase must visit every step but the query
    phase only touches the small sampled subset."""
    pool = []
    for split in splits:
        traces_path = os.path.join(_PROJECT_ROOT, "outputs", run_id, split, "traces.jsonl")
        if not os.path.exists(traces_path):
            traces_path = os.path.join(_PROJECT_ROOT, "outputs", run_id, split, "traces.json")
        if not os.path.exists(traces_path):
            continue
        steps = pm.M.load_steps(traces_path)
        by_episode = defaultdict(list)
        for s in steps:
            by_episode[str(s["episode_id"])].append(s)
        for eid in by_episode:
            by_episode[eid].sort(key=lambda s: s.get("step_id", 0))

        env = rollout.build_env(split, max_steps=60, verify=True)
        id2name_cache = {}
        targets = set(by_episode.keys())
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
                ep_steps = by_episode[eid]
                scene_id = str(env.current_episode.scene_id)
                if scene_id not in id2name_cache:
                    id2name_cache[scene_id] = pm.build_id2name(env.sim.semantic_scene, key="index")
                id2name = id2name_cache[scene_id]

                for s in ep_steps:
                    if (s.get("loop_break") or {}).get("loop_break_fired"):
                        continue
                    pose = s.get("agent_pose") or {}
                    if pose.get("position") is None or pose.get("heading_deg") is None:
                        continue
                    landmarks = (s.get("perceiver") or {}).get("landmarks") or []
                    if not landmarks:
                        continue

                    sem, depth = pm._teleport_and_observe(env, pose["position"], pose["heading_deg"])
                    visible_set = genuinely_visible_set(sem, depth, id2name, allow_list)

                    for lm in landmarks:
                        if not isinstance(lm, dict):
                            continue
                        claimed = lm.get("canonical_name") or lm.get("raw_name") or ""
                        canon = candidate_categories(claimed, allow_list)
                        if not canon:
                            continue  # off-allow-list, not auto-verifiable
                        if canon & visible_set:
                            continue  # real, not a hallucination
                        cat = sorted(canon)[0]  # deterministic pick, same convention as crop_recheck.py
                        pool.append({
                            "run_id": run_id, "split": split, "episode_id": eid,
                            "step_id": s.get("step_id"), "category": cat,
                            "position": pose["position"], "heading_deg": pose["heading_deg"],
                        })
        finally:
            env.close()
    return pool


def query_cases(cases, model, allow_list, client, verbose=False):
    """cases: list of pool dicts (already sampled). Groups by (split,
    episode_id) so each episode is only visited once, and visits target
    episodes via a SINGLE forward pass over each split's episode iterator
    (same pattern as measure_perception_miss.replay_run) rather than
    reset-until-match per target in sample-shuffled order -- the sample is
    deliberately scattered across episodes/scenes for diversity, and
    reset-seeking scene A -> scene Z -> scene B (out of iterator order)
    forces a full Habitat-sim renderer reconfigure on nearly every jump
    (visible as a ~10s PluginManager/Renderer reload burst per hop). A
    single ordered pass touches each scene's reconfigure cost at most once
    regardless of sample order."""
    perceiver = Perceiver(model=model, client=client)
    by_split_ep = defaultdict(list)
    for c in cases:
        by_split_ep[(c["split"], c["episode_id"])].append(c)

    results = []
    for split in {k[0] for k in by_split_ep}:
        env = rollout.build_env(split, max_steps=60, verify=True)
        id2name_cache = {}
        targets = {eid for (spl, eid) in by_split_ep if spl == split}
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
                ep_cases = by_split_ep[(split, eid)]
                scene_id = str(env.current_episode.scene_id)
                if scene_id not in id2name_cache:
                    id2name_cache[scene_id] = pm.build_id2name(env.sim.semantic_scene, key="index")
                id2name = id2name_cache[scene_id]

                for case in ep_cases:
                    case_id = "{}_{}_{}_{}".format(case["run_id"], eid, case["step_id"], case["category"])
                    angle_results = []

                    if verbose:
                        _, _, orig_rgb = teleport_and_observe_with_rgb(
                            env, case["position"], case["heading_deg"])

                    for offset in YAW_OFFSETS_DEG:
                        heading = case["heading_deg"] + offset
                        sem, depth, rgb = teleport_and_observe_with_rgb(env, case["position"], heading)
                        visible_set = genuinely_visible_set(sem, depth, id2name, allow_list)
                        genuinely_visible = case["category"] in visible_set

                        pr = perceiver.perceive(rgb)
                        claimed_set = perceiver_claimed_set(pr.landmarks, allow_list)
                        still_claimed = case["category"] in claimed_set

                        entry = {"offset_deg": offset, "still_claimed": still_claimed,
                                "genuinely_visible": genuinely_visible}
                        if verbose:
                            entry["pixel_diff"] = float(np.abs(
                                rgb.astype(np.int16) - orig_rgb.astype(np.int16)).mean())
                        angle_results.append(entry)

                    n_angles = len(angle_results)
                    n_still_claimed = sum(1 for a in angle_results if a["still_claimed"])
                    ever_genuinely_visible = any(a["genuinely_visible"] for a in angle_results)

                    if ever_genuinely_visible:
                        classification = "RESOLVED-REAL"
                    elif (n_still_claimed / n_angles) >= STABLE_FRAC_THRESHOLD:
                        classification = "VIEW-STABLE"
                    else:
                        classification = "VIEW-DEPENDENT"

                    results.append({
                        "case_id": case_id, "category": case["category"],
                        "n_angles": n_angles, "n_angles_still_claimed": n_still_claimed,
                        "ever_genuinely_visible": ever_genuinely_visible,
                        "classification": classification,
                        "episode_id": eid, "step_id": case["step_id"], "split": split,
                        "angle_detail": angle_results,
                    })
        finally:
            env.close()
    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_id")
    ap.add_argument("split", nargs="+")
    ap.add_argument("--smoke", type=int, default=None, help="number of cases for a quick eyeball check")
    ap.add_argument("--n-cases", type=int, default=40)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    allow_list = rollout.load_allow_list()
    model = get_perceiver_model(args.run_id)
    print("perceiver model for re-query: {}".format(model))
    print("yaw offsets (deg): {}".format(YAW_OFFSETS_DEG))

    print("building hallucination pool (replay only, zero API calls) ...")
    pool = build_halluc_pool(args.run_id, args.split, allow_list)
    print("pool: {} hallucinated claimed-landmark instances found".format(len(pool)))

    n = args.smoke if args.smoke else args.n_cases
    n = min(n, len(pool))
    sample = diverse_sample(pool, n, seed=args.seed)
    print()
    print("sample spans {} distinct episodes, {} distinct categories".format(
        len({c["episode_id"] for c in sample}), len({c["category"] for c in sample})))

    n_calls = len(sample) * len(YAW_OFFSETS_DEG)
    print()
    print("=== sample: {} cases x {} angles = {} perceiver API calls ===".format(
        len(sample), len(YAW_OFFSETS_DEG), n_calls))
    print("(cost: check current DashScope per-call pricing for '{}' on your console -- "
         "not fabricating a $ estimate here; these are full perceiver-prompt vision "
         "calls, same cost profile as a normal V6 perceive() step)".format(model))
    if not args.smoke:
        confirm = input("Proceed with {} live API calls? [y/N] ".format(n_calls)).strip().lower()
        if confirm != "y":
            print("Aborted -- no API calls made.")
            return

    client = _client()
    results = query_cases(sample, model, allow_list, client, verbose=bool(args.smoke))

    if args.smoke:
        print()
        print("=== smoke detail ===")
        for r in results:
            print("case {} (category={}, ep={})".format(r["case_id"], r["category"], r["episode_id"]))
            for a in r["angle_detail"]:
                print("  offset={:+4d}deg  still_claimed={:<5}  genuinely_visible={:<5}  pixel_diff={:.1f}".format(
                    a["offset_deg"], str(a["still_claimed"]), str(a["genuinely_visible"]), a["pixel_diff"]))
            print("  -> n_angles={} n_still_claimed={} ever_genuinely_visible={} classification={}".format(
                r["n_angles"], r["n_angles_still_claimed"], r["ever_genuinely_visible"], r["classification"]))
            print()
        min_diff = min(a["pixel_diff"] for r in results for a in r["angle_detail"])
        print("min mean-abs-pixel-diff across all rendered angles vs. original: {:.1f} "
             "(near 0 would mean the teleport didn't actually change the view -- "
             "sanity-check this before trusting the full run)".format(min_diff))

    os.makedirs(ANALYSIS_DIR, exist_ok=True)
    csv_path = os.path.join(ANALYSIS_DIR, "hallucination_view_dependence.csv")
    import csv as csv_mod
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv_mod.DictWriter(f, fieldnames=["case_id", "category", "n_angles",
                                              "n_angles_still_claimed", "ever_genuinely_visible",
                                              "classification", "episode_id", "step_id", "split"])
        w.writeheader()
        for r in results:
            w.writerow({k: r[k] for k in w.fieldnames})
    print()
    print("CSV -> " + csv_path)

    n_total = len(results)
    by_class = defaultdict(int)
    for r in results:
        by_class[r["classification"]] += 1
    print()
    print("=== summary ({} cases) ===".format(n_total))
    for cls in ("VIEW-STABLE", "VIEW-DEPENDENT", "RESOLVED-REAL"):
        k = by_class.get(cls, 0)
        print("{:<16} {:>4} / {:<4} ({:.1%})".format(cls, k, n_total, k / n_total if n_total else 0))


if __name__ == "__main__":
    main()
