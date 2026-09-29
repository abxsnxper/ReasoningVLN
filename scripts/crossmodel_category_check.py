"""
crossmodel_category_check.py -- of the VIEW-STABLE hallucination residual
(survived crop re-verification, viewpoint change, AND depth-geometry
cross-check -- see hallucination_view_dependence.py / depth_grounding_check.py),
does an INDEPENDENT model with a different training prior (OWLv2, an
open-vocabulary detector) also claim the VLM's category at that location?

If OWLv2 disagrees, the VLM's category prior is the outlier -- a cross-model
check could FILTER these hallucinations without any fine-tuning. If OWLv2
agrees, both models share the same wrong prior (or ground truth itself
missed something) -- only fine-tuning (retraining on grounded examples)
would fix that, since a second opinion from a differently-trained model
wouldn't help either.

READ-ONLY, OFFLINE: no training, no V6 changes, no DashScope/API calls.
Reuses OWLv2 (google/owlv2-base-patch16-ensemble) and its query-phrasing map
from detector_perceiver_comparison.py, and the teleport-replay machinery
from measure_perception_miss.py.

## Method
1. Teleport to each VIEW-STABLE case's pose (same _teleport_and_observe /
   teleport_and_observe_with_rgb as every other diagnostic this session).
2. Run OWLv2 ONCE per frame over the full allow_list vocabulary (same
   query-phrasing, same batched-query pattern as detector_perceiver_comparison.py
   -- not a narrower single-category query, so the SAME per-frame call also
   answers "did the detector find anything sensible in this frame at all",
   used for the DETECTOR-UNRELIABLE check below).
3. Per case, "OWLv2 detected category C" is DETECTION-ANYWHERE-IN-FRAME
   (category present above threshold somewhere in the image), NOT box
   overlap -- OWLv2's box localization on this domain was already
   established to be unreliable (detector_perceiver_comparison.py); this
   test is about category IDENTITY, not location. Detector labels are
   expanded through the SAME candidate_categories() vocabulary mapping used
   everywhere else in this codebase (a "chair" detection also counts as
   evidence for "seating"), so a synonym mismatch can't manufacture a false
   disagreement.
4. Swept at 3 thresholds (0.05, 0.1, 0.2) since OWLv2's confidence runs low
   on Habitat renders (established in the earlier detector-comparison work)
   -- reported at each, not cherry-picked to one.

## Classification (per case, per threshold)
  DETECTOR-UNRELIABLE : the frame's best detection (ANY category, not just
                         the queried one) never clears --unreliable-floor
                         (default 0.1) -- the detector isn't giving usable
                         signal on this specific frame at all, independent
                         of what it thinks about the target category.
  CROSS-CONFIRMED      : OWLv2's score for the VLM's claimed category clears
                         the threshold -- both models agree it's there.
                         Cross-checked against the ground-truth semantic
                         mask (mask_says_present column) to distinguish
                         "both models share the same wrong prior" (mask
                         says absent) from "ground truth itself missed it"
                         (mask says present).
  CROSS-DISAGREED      : OWLv2's score never clears the threshold -- an
                         independent model disagrees with the VLM's claim.
                         A cross-model filter WOULD catch this hallucination.

## Output
analysis/crossmodel_category_check.csv (case_id, category, owlv2_detected,
owlv2_score, mask_says_present, classification, threshold) -- one row per
(case, threshold).

  python scripts/crossmodel_category_check.py <run_id> --smoke 5
  python scripts/crossmodel_category_check.py <run_id>
"""

import argparse
import csv
import os
import sys
from collections import defaultdict

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(_PROJECT_ROOT, "src"))
sys.path.insert(0, _PROJECT_ROOT)

import torch  # noqa: E402

from vln_grounding import rollout  # noqa: E402
from vln_grounding.semantic_support import candidate_categories  # noqa: E402
import measure_perception_miss as pm  # noqa: E402
from owlvit_frame_sanity_check import teleport_and_observe_with_rgb  # noqa: E402
from detector_perceiver_comparison import (  # noqa: E402
    load_detector, raw_detections, ground_truth_canonical_masks,
)

ANALYSIS_DIR = os.path.join(_PROJECT_ROOT, "analysis")
VIEW_DEP_CSV = os.path.join(ANALYSIS_DIR, "hallucination_view_dependence.csv")
THRESHOLDS = [0.05, 0.1, 0.2]
DEFAULT_UNRELIABLE_FLOOR = 0.1


def load_view_stable_cases(csv_path):
    rows = []
    with open(csv_path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["classification"] == "VIEW-STABLE":
                rows.append(r)
    return rows


def lookup_pose(run_id, cases):
    """Recovers agent_pose for each case from the run's traces.json -- the
    same source hallucination_view_dependence.py's pool itself came from."""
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
            item = dict(c)
            item["position"] = pose.get("position")
            item["heading_deg"] = pose.get("heading_deg")
            out.append(item)
    return out


def per_category_max_score(dets, allow_list):
    """canonical_name -> highest detection score whose candidate_categories()
    expansion includes that name (same vocabulary-alignment convention as
    detector_perceiver_comparison.py -- a 'chair' detection also counts as
    evidence for 'seating')."""
    out = defaultdict(float)
    for label, score, _box in dets:
        for c in candidate_categories(label, allow_list):
            if score > out[c]:
                out[c] = score
    return out


def run_check(cases, allow_list, unreliable_floor):
    usable = [c for c in cases if c["position"] is not None and c["heading_deg"] is not None]
    by_split_ep = defaultdict(list)
    for c in usable:
        by_split_ep[(c["split"], c["episode_id"])].append(c)

    sorted_cats = sorted(allow_list)
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    print("device: {}   thresholds: {}   unreliable_floor: {}".format(device, THRESHOLDS, unreliable_floor))
    processor, model = load_detector(device)
    print("detector loaded: google/owlv2-base-patch16-ensemble")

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
                scene_id = str(env.current_episode.scene_id)
                if scene_id not in id2name_cache:
                    id2name_cache[scene_id] = pm.build_id2name(env.sim.semantic_scene, key="index")
                id2name = id2name_cache[scene_id]

                for c in by_split_ep[(split, eid)]:
                    sem, depth, rgb = teleport_and_observe_with_rgb(env, c["position"], c["heading_deg"])
                    gt_masks = ground_truth_canonical_masks(sem, depth, id2name, allow_list)
                    mask_says_present = c["category"] in gt_masks

                    dets = raw_detections(processor, model, device, rgb, sorted_cats,
                                          min_score=min(THRESHOLDS))
                    cat_scores = per_category_max_score(dets, allow_list)
                    owlv2_score = round(cat_scores.get(c["category"], 0.0), 4)
                    frame_max_score = max(cat_scores.values()) if cat_scores else 0.0
                    is_unreliable = frame_max_score < unreliable_floor

                    for t in THRESHOLDS:
                        detected = owlv2_score >= t
                        if is_unreliable:
                            cls = "DETECTOR-UNRELIABLE"
                        elif detected:
                            cls = "CROSS-CONFIRMED"
                        else:
                            cls = "CROSS-DISAGREED"
                        results.append({
                            "case_id": c["case_id"], "category": c["category"],
                            "owlv2_detected": detected, "owlv2_score": owlv2_score,
                            "mask_says_present": mask_says_present,
                            "classification": cls, "threshold": t,
                        })
        finally:
            env.close()

    for c in cases:
        if c not in usable:
            for t in THRESHOLDS:
                results.append({
                    "case_id": c["case_id"], "category": c["category"],
                    "owlv2_detected": "", "owlv2_score": "", "mask_says_present": "",
                    "classification": "DETECTOR-UNRELIABLE", "threshold": t,
                })
    return results


def print_smoke_detail(results):
    print()
    print("=== smoke detail ===")
    by_case = defaultdict(list)
    for r in results:
        by_case[r["case_id"]].append(r)
    for case_id, rows in by_case.items():
        r0 = rows[0]
        print("case {} (category={})".format(case_id, r0["category"]))
        print("  mask_says_present: {}".format(r0["mask_says_present"]))
        for r in sorted(rows, key=lambda x: x["threshold"]):
            print("  threshold={:<5} owlv2_score={:<7} detected={:<5} classification={}".format(
                r["threshold"], r["owlv2_score"], str(r["owlv2_detected"]), r["classification"]))
        print()


def print_summary(results, n_cases):
    print()
    print("=== summary ({} cases x {} thresholds = {} rows) ===".format(
        n_cases, len(THRESHOLDS), len(results)))
    for t in THRESHOLDS:
        rows_t = [r for r in results if r["threshold"] == t]
        n = len(rows_t)
        n_confirmed = sum(1 for r in rows_t if r["classification"] == "CROSS-CONFIRMED")
        n_disagreed = sum(1 for r in rows_t if r["classification"] == "CROSS-DISAGREED")
        n_unreliable = sum(1 for r in rows_t if r["classification"] == "DETECTOR-UNRELIABLE")
        n_confirmed_mask_absent = sum(1 for r in rows_t if r["classification"] == "CROSS-CONFIRMED"
                                      and r["mask_says_present"] is False)
        n_confirmed_mask_present = sum(1 for r in rows_t if r["classification"] == "CROSS-CONFIRMED"
                                       and r["mask_says_present"] is True)
        print("threshold={}".format(t))
        print("  CROSS-DISAGREED (catchable by cross-model filter): {} / {} ({:.1%})".format(
            n_disagreed, n, n_disagreed / n if n else 0))
        print("  CROSS-CONFIRMED (shared prior -- needs fine-tuning): {} / {} ({:.1%})"
             "  [mask says absent: {}, mask says present (gt missed it): {}]".format(
             n_confirmed, n, n_confirmed / n if n else 0,
             n_confirmed_mask_absent, n_confirmed_mask_present))
        print("  DETECTOR-UNRELIABLE (no usable signal this frame): {} / {} ({:.1%})".format(
            n_unreliable, n, n_unreliable / n if n else 0))
        print()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_id")
    ap.add_argument("--view-dependence-csv", default=VIEW_DEP_CSV)
    ap.add_argument("--unreliable-floor", type=float, default=DEFAULT_UNRELIABLE_FLOOR)
    ap.add_argument("--smoke", type=int, default=None,
                    help="process only the first N view-stable cases for a quick eyeball check")
    args = ap.parse_args()

    allow_list = rollout.load_allow_list()
    cases = load_view_stable_cases(args.view_dependence_csv)
    print("VIEW-STABLE cases in {}: {}".format(args.view_dependence_csv, len(cases)))
    if args.smoke:
        cases = cases[:args.smoke]
        print("--smoke: using first {} of them".format(len(cases)))

    cases = lookup_pose(args.run_id, cases)
    n_ok = sum(1 for c in cases if c["position"] is not None)
    print("recovered pose from traces.json -- {} / {} usable".format(n_ok, len(cases)))

    results = run_check(cases, allow_list, args.unreliable_floor)

    if args.smoke:
        print_smoke_detail(results)

    os.makedirs(ANALYSIS_DIR, exist_ok=True)
    csv_path = os.path.join(ANALYSIS_DIR, "crossmodel_category_check.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["case_id", "category", "owlv2_detected", "owlv2_score",
                                          "mask_says_present", "classification", "threshold"])
        w.writeheader()
        for r in results:
            w.writerow(r)
    print()
    print("CSV -> " + csv_path)

    print_summary(results, len(cases))


if __name__ == "__main__":
    main()
