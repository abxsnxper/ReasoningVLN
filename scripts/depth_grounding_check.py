"""
depth_grounding_check.py -- of the VIEW-STABLE hallucinations (the ~30%
residual from hallucination_view_dependence.py that survived both cropping
and viewpoint change), how many can be caught by cross-checking against
DEPTH geometry -- an independent physical signal the VLM's prior can't
argue with? A claimed near-object in empty space / at max range is a hard
contradiction regardless of the model's confidence.

READ-ONLY, zero API calls (pure geometry against the already-logged pose --
this is free). Reuses the teleport-replay machinery from
measure_perception_miss.py (RGB + semantic + DEPTH, zero navigation).

## Input
analysis/hallucination_view_dependence.csv, rows with classification ==
VIEW-STABLE. That CSV only carries case_id/category/episode_id/step_id/
split (not pose or spatial_hint) -- both are recovered here by looking the
step back up in the run's own traces.json (agent_pose + the matching
landmark's spatial_hint), the same source hallucination_view_dependence.py
itself read from.

## Method
1. Teleport to the case's ORIGINAL pose (the one the hallucination was
   claimed at -- not a perturbed angle) and read depth.
2. Map spatial_hint -> a TIGHT frame region: outer third of width for
   left/right, center third for near/front, middle 60% of height either
   way (excludes floor/ceiling, which are near-to-mid depth in almost
   every indoor frame and would make "entirely empty" unreachable
   regardless of the claim). No usable hint -> region is UNCHECKABLE, not
   silently widened to "probably fine". (Deliberately narrower than
   crop_recheck.py's half-frame crop_bbox_from_hint -- that mapping is
   tuned to generously CONTAIN an object for a crop re-query; here a
   region wide enough to catch unrelated near geometry could never
   register as empty. A first smoke pass with the wide mapping confirmed
   this empirically: 0/5 DEPTH-CONTRADICTED, frac_near_mid 0.66-0.96 on
   every case.)
3. Classify the region's depth (in real meters -- depth from
   _teleport_and_observe is already normalized by MAX_DEPTH_M, multiplied
   back out here):
     - "near-to-mid" pixel: 0 < depth_m < near_mid_max_m
     - DEPTH-CONTRADICTED: fraction of NON-near-to-mid pixels >= empty_frac_min
       (region is essentially entirely far/empty -- no near surface at all)
     - DEPTH-CONSISTENT: otherwise (there IS near-to-mid geometry in the
       region, so depth cannot rule the claim out even if the category is
       wrong)
   depth == 0 counts as far/empty (a sensor no-return, e.g. looking through
   a doorway/window to outside) -- conservative, since it can only ever push
   a case toward CONSISTENT-not-CONTRADICTED being harder to reach... no:
   toward CONTRADICTED being easier. See the printed caveat: this can only
   ever catch "claimed near object, region is geometrically empty" -- it
   CANNOT catch "claimed table, it's actually a cabinet" (wrong category,
   real geometry). That's a category-grounding problem, not a depth one.

Both thresholds (near_mid_max_m, empty_frac_min) are config params, reported
at 2 preset settings (STRICT/LENIENT) so the headline number isn't
cherry-picked to one arbitrary cutoff.

## Output
analysis/depth_grounding_check.csv (case_id, category, region, depth_stats,
classification -- classification computed at the STRICT preset; the
STRICT-vs-LENIENT sensitivity breakdown is printed, not duplicated as CSV
columns).

  python scripts/depth_grounding_check.py <run_id> --smoke 5
  python scripts/depth_grounding_check.py <run_id>
"""

import argparse
import csv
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
import measure_perception_miss as pm  # noqa: E402

ANALYSIS_DIR = os.path.join(_PROJECT_ROOT, "analysis")
VIEW_DEP_CSV = os.path.join(ANALYSIS_DIR, "hallucination_view_dependence.csv")
MAX_DEPTH_M = pm.MAX_DEPTH_M  # 10.0 -- see measure_perception_miss.py's module docstring

PRESETS = [
    ("strict", dict(near_mid_max_m=3.0, empty_frac_min=0.95)),
    ("lenient", dict(near_mid_max_m=5.0, empty_frac_min=0.85)),
]
DEFAULT_PRESET = "strict"  # what gets persisted as the CSV's classification column


def load_view_stable_cases(csv_path):
    rows = []
    with open(csv_path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["classification"] == "VIEW-STABLE":
                rows.append(r)
    return rows


def lookup_pose_and_hint(run_id, cases):
    """For each case, look up agent_pose + the matching landmark's
    spatial_hint from the run's traces.json -- the same source
    hallucination_view_dependence.py's pool itself came from. `category`
    match uses candidate_categories(), same vocabulary function used
    everywhere else in this codebase, so a raw_name/canonical_name mismatch
    can't silently drop the hint."""
    allow_list = rollout.load_allow_list()
    by_split = defaultdict(list)
    for c in cases:
        by_split[c["split"]].append(c)

    out = []
    for split, split_cases in by_split.items():
        traces_path = os.path.join(_PROJECT_ROOT, "outputs", run_id, split, "traces.jsonl")
        if not os.path.exists(traces_path):
            traces_path = os.path.join(_PROJECT_ROOT, "outputs", run_id, split, "traces.json")
        steps = pm.M.load_steps(traces_path)
        index = {(str(s["episode_id"]), s.get("step_id")): s for s in steps}
        for c in split_cases:
            key = (c["episode_id"], int(c["step_id"]))
            s = index.get(key)
            if s is None:
                continue
            pose = s.get("agent_pose") or {}
            landmarks = (s.get("perceiver") or {}).get("landmarks") or []
            hint = None
            for lm in landmarks:
                if not isinstance(lm, dict):
                    continue
                name = lm.get("canonical_name") or lm.get("raw_name") or ""
                if c["category"] in candidate_categories(name, allow_list):
                    hint = lm.get("spatial_hint")
                    break
            item = dict(c)
            item["position"] = pose.get("position")
            item["heading_deg"] = pose.get("heading_deg")
            item["spatial_hint"] = hint
            out.append(item)
    return out


def determine_region(hint, shape):
    """None -> UNCHECKABLE (no usable hint). Otherwise a TIGHT region: the
    outer third of width for left/right, the center third for near/front,
    and (either way) the middle 60% of height -- excludes floor and
    ceiling, which are near-to-mid depth in almost every indoor frame and
    would otherwise make "entirely empty" nearly unreachable regardless of
    whether the claimed object is really there.

    Deliberately NOT crop_recheck.py's crop_bbox_from_hint (half-frame,
    full height) -- that mapping is tuned to generously CONTAIN a real
    object for a crop re-query (missing the object is the failure mode to
    avoid there). Here the failure mode is the opposite: a region wide
    enough to contain unrelated near geometry (a wall, the floor, some
    other piece of furniture) can never register as "empty" even when the
    claimed object plainly isn't in it. A smoke test with the wide mapping
    confirmed this empirically (0/5 DEPTH-CONTRADICTED, frac_near_mid
    0.66-0.96 on every case) before this tighter mapping replaced it."""
    if not hint:
        return None
    h, w = shape
    hint = str(hint).strip().lower()
    if hint == "left":
        x0, x1 = 0.0, 1.0 / 3
    elif hint == "right":
        x0, x1 = 2.0 / 3, 1.0
    else:  # "near", "front", "center", or any other token -> center third
        x0, x1 = 1.0 / 3, 2.0 / 3
    y0, y1 = 0.2, 0.8  # middle 60% of height
    return (int(x0 * w), int(y0 * h), int(x1 * w), int(y1 * h))


def classify_region(depth_m_region, near_mid_max_m, empty_frac_min):
    total = depth_m_region.size
    if total == 0:
        return "UNCHECKABLE", {"min": None, "median": None, "max": None, "frac_near_mid": None}
    near_mask = (depth_m_region > 0) & (depth_m_region < near_mid_max_m)
    frac_near = float(near_mask.sum()) / total
    frac_far = 1.0 - frac_near
    stats = {
        "min": round(float(depth_m_region.min()), 3),
        "median": round(float(np.median(depth_m_region)), 3),
        "max": round(float(depth_m_region.max()), 3),
        "frac_near_mid": round(frac_near, 3),
    }
    classification = "DEPTH-CONTRADICTED" if frac_far >= empty_frac_min else "DEPTH-CONSISTENT"
    return classification, stats


def run_depth_check(cases):
    """cases must already carry position/heading_deg/spatial_hint (from
    lookup_pose_and_hint). Single forward pass per split's episode iterator
    (not reset-until-match per target) -- see hallucination_view_dependence.py's
    query_cases docstring for why that ordering matters (avoids repeated
    Habitat-sim scene reconfigure thrash when targets are visited out of
    the iterator's natural order)."""
    usable = [c for c in cases if c["position"] is not None and c["heading_deg"] is not None]
    by_split_ep = defaultdict(list)
    for c in usable:
        by_split_ep[(c["split"], c["episode_id"])].append(c)

    results = []
    for split in {k[0] for k in by_split_ep}:
        env = rollout.build_env(split, max_steps=60, verify=True)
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
                for c in by_split_ep[(split, eid)]:
                    sem, depth = pm._teleport_and_observe(env, c["position"], c["heading_deg"])
                    shape = depth.shape
                    box = determine_region(c["spatial_hint"], shape)

                    if box is None:
                        results.append({
                            "case_id": c["case_id"], "category": c["category"],
                            "region": "full_frame(no_spatial_hint)",
                            "depth_stats": "", "classification": "UNCHECKABLE",
                            "per_preset": {name: ("UNCHECKABLE", None) for name, _ in PRESETS},
                        })
                        continue

                    x0, y0, x1, y1 = box
                    depth_m_region = depth[y0:y1, x0:x1] * MAX_DEPTH_M
                    per_preset = {name: classify_region(depth_m_region, **params)
                                 for name, params in PRESETS}
                    default_cls, default_stats = per_preset[DEFAULT_PRESET]
                    results.append({
                        "case_id": c["case_id"], "category": c["category"],
                        "region": "hint={} box={}".format(c["spatial_hint"], box),
                        "depth_stats": "min={} median={} max={} frac_near_mid={}".format(
                            default_stats["min"], default_stats["median"],
                            default_stats["max"], default_stats["frac_near_mid"]),
                        "classification": default_cls,
                        "per_preset": per_preset,
                    })
        finally:
            env.close()

    # unusable cases (missing pose in traces.json -- shouldn't happen, but don't drop silently)
    for c in cases:
        if c not in usable:
            results.append({
                "case_id": c["case_id"], "category": c["category"],
                "region": "n/a(missing pose)", "depth_stats": "", "classification": "UNCHECKABLE",
                "per_preset": {name: ("UNCHECKABLE", None) for name, _ in PRESETS},
            })
    return results


def print_smoke_detail(results):
    print()
    print("=== smoke detail ===")
    for r in results:
        print("case {} (category={})".format(r["case_id"], r["category"]))
        print("  region: {}".format(r["region"]))
        print("  depth (m): {}".format(r["depth_stats"] or "n/a"))
        for name, (cls, _stats) in r["per_preset"].items():
            print("  [{}] classification: {}".format(name, cls))
        print()


def print_summary(results):
    n = len(results)
    print()
    print("=== summary ({} view-stable cases) ===".format(n))
    n_unchk = sum(1 for r in results if r["classification"] == "UNCHECKABLE")
    print("UNCHECKABLE (no usable spatial_hint): {} / {}".format(n_unchk, n))
    print()
    print("depth-contradiction rate by preset (of ALL view-stable cases, UNCHECKABLE counted "
         "as NOT contradicted -- depth can't help there either):")
    for name, params in PRESETS:
        k = sum(1 for r in results if r["per_preset"][name][0] == "DEPTH-CONTRADICTED")
        print("  {:<8} (near_mid_max_m={}, empty_frac_min={}): {} / {} ({:.1%})".format(
            name, params["near_mid_max_m"], params["empty_frac_min"], k, n, k / n if n else 0))
    print()
    print("CAVEAT: DEPTH-CONTRADICTED only ever means 'claimed a near object, but the region "
         "is geometrically empty/far' -- it is a hard-geometry check, not a category check. "
         "A DEPTH-CONSISTENT case can still be a hallucination (e.g. claimed 'table', region "
         "genuinely has a cabinet's geometry) -- depth cannot catch mislabeled-real-object "
         "hallucinations; that needs category-level grounding, not geometry.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_id")
    ap.add_argument("--view-dependence-csv", default=VIEW_DEP_CSV)
    ap.add_argument("--smoke", type=int, default=None,
                    help="process only the first N view-stable cases for a quick eyeball check")
    args = ap.parse_args()

    print("preset thresholds:")
    for name, params in PRESETS:
        print("  {}: {}".format(name, params))
    print("default preset for CSV classification column: {}".format(DEFAULT_PRESET))

    cases = load_view_stable_cases(args.view_dependence_csv)
    print()
    print("VIEW-STABLE cases in {}: {}".format(args.view_dependence_csv, len(cases)))
    if args.smoke:
        cases = cases[:args.smoke]
        print("--smoke: using first {} of them".format(len(cases)))

    cases = lookup_pose_and_hint(args.run_id, cases)
    n_with_hint = sum(1 for c in cases if c.get("spatial_hint"))
    print("recovered pose + spatial_hint from traces.json -- {} / {} have a usable spatial_hint".format(
        n_with_hint, len(cases)))

    results = run_depth_check(cases)

    if args.smoke:
        print_smoke_detail(results)

    os.makedirs(ANALYSIS_DIR, exist_ok=True)
    csv_path = os.path.join(ANALYSIS_DIR, "depth_grounding_check.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["case_id", "category", "region", "depth_stats", "classification"])
        w.writeheader()
        for r in results:
            w.writerow({k: r[k] for k in w.fieldnames})
    print()
    print("CSV -> " + csv_path)

    print_summary(results)


if __name__ == "__main__":
    main()
