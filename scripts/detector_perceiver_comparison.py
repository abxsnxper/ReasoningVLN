"""
detector_perceiver_comparison.py -- OFFLINE head-to-head: does an open-
vocabulary DETECTOR (OWL-ViT) ground better than the VLM perceiver? Reuses
the exact teleport-replay ground truth from measure_perception_miss.py, over
the SAME logged frames/poses the VLM perceiver's traces already cover.
READ-ONLY: no training, no changes to the live V6 loop, no API calls.

## Vocabulary + visibility alignment (the part that silently breaks if done
## carelessly -- see module-level notes below)

The detector is queried with the allow_list category names directly (its
text prompts ARE the 21 allow-list terms). Its predicted label is then run
through the SAME candidate_categories(label, allow_list) expansion the VLM
side and the ground-truth side both already use (semantic_support.py) --
e.g. a "chair" detection expands to {chair, seating, stool} exactly like a
VLM claim of "chair" would. Skipping this step would make a detector
prediction of "chair" register as a miss against ground truth labeled
"seating" even when they're the same real object -- the bug class the task
spec explicitly warned about.

"Found" is defined the same way for a canonical category on both the VLM
side (already-established: claimed canonical name in the perceiver's
landmark list) and the detector side: a detection whose (expanded) canonical
set includes that category, whose score clears --conf-threshold, AND whose
bounding box overlaps (any pixel intersection) the ground-truth semantic
mask REGION for that same canonical category (unioned across every raw
MP3D category that also expands into it, via the identical
candidate_categories() call ground truth uses). Ground truth visibility
itself is unchanged: pixel_fraction of that unioned mask >= TAU_PIX (0.005,
the frozen LSR threshold), computed at the CANONICAL level (not per raw
category) since that's the level both sides are being compared at.

  KMP_DUPLICATE_LIB_OK=TRUE python scripts/detector_perceiver_comparison.py \
      <run_id> <split> [--thresholds 0.1,0.2,0.3] [--smoke N]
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

import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402
from transformers import Owlv2Processor, Owlv2ForObjectDetection  # noqa: E402

from vln_grounding import rollout  # noqa: E402
from vln_grounding.semantic_support import candidate_categories, norm_noun  # noqa: E402
import measure_perception_miss as pm  # noqa: E402
from owlvit_frame_sanity_check import teleport_and_observe_with_rgb  # noqa: E402

ANALYSIS_DIR = os.path.join(_PROJECT_ROOT, "analysis")
DEFAULT_THRESHOLDS = [0.1, 0.2, 0.3]

# Natural-language query phrasing per allow_list category -- CLIP-family text
# encoders (which OWLv2 is built on) respond better to fluent phrases than to
# the raw category token itself (e.g. "tv_monitor" has an underscore and
# isn't a real word; "seating"/"shelving" are supercategory nouns rarely
# used the way MP3D uses them). The RETURNED label is still the canonical
# category name (indexed back from sorted_cats), so this only changes what
# the detector is asked to look for, not the vocabulary it reports in.
QUERY_PHRASING = {
    "tv_monitor": "a television or monitor screen",
    "seating": "a chair, bench, or couch",
    "shelving": "a shelf or bookshelf",
    "counter": "a kitchen counter or countertop",
    "picture": "a picture frame or painting on the wall",
    "plant": "a potted plant",
    "sofa": "a sofa or couch",
    "stairs": "a staircase",
}


def query_text(category):
    return QUERY_PHRASING.get(category, "a photo of a {}".format(category))


def load_detector(device):
    processor = Owlv2Processor.from_pretrained("google/owlv2-base-patch16-ensemble")
    model = Owlv2ForObjectDetection.from_pretrained("google/owlv2-base-patch16-ensemble").to(device)
    model.eval()
    return processor, model


def raw_detections(processor, model, device, rgb, sorted_cats, min_score=0.02):
    """Runs the detector ONCE per frame at a low floor score; per-threshold
    filtering happens downstream so we don't re-run inference per threshold."""
    img = Image.fromarray(rgb.astype(np.uint8))
    queries = [[query_text(c) for c in sorted_cats]]
    inputs = processor(text=queries, images=img, return_tensors="pt").to(device)
    with torch.no_grad():
        outputs = model(**inputs)
    target_sizes = torch.tensor([img.size[::-1]]).to(device)
    results = processor.post_process_object_detection(
        outputs, threshold=min_score, target_sizes=target_sizes)[0]
    dets = []
    for score, label_idx, box in zip(results["scores"].tolist(), results["labels"].tolist(),
                                     results["boxes"].tolist()):
        dets.append((sorted_cats[label_idx], float(score), box))  # box: [xmin,ymin,xmax,ymax]
    return dets


def ground_truth_canonical_masks(sem, depth, id2name, allow_list, tau_pix=pm.TAU_PIX):
    """canonical_name -> (mask[H,W] bool, pixel_fraction), unioned across
    every RAW category that expands into that canonical name via
    candidate_categories() -- same vocabulary function the VLM/detector
    sides use, so nothing here can silently mismatch."""
    sem = np.asarray(sem)
    ids, counts = np.unique(sem, return_counts=True)
    px_by_name = defaultdict(int)
    ids_by_name = defaultdict(list)
    for inst_id, px in zip(ids.tolist(), counts.tolist()):
        name = id2name.get(int(inst_id), "")
        if not name:
            continue
        px_by_name[name] += px
        ids_by_name[name].append(int(inst_id))

    canon_ids = defaultdict(list)  # canonical_name -> list of raw instance ids
    for name, ids_list in ids_by_name.items():
        for c in candidate_categories(name, allow_list):
            canon_ids[c].extend(ids_list)

    total = int(sem.size)
    out = {}
    for c, id_list in canon_ids.items():
        mask = np.isin(sem, id_list)
        frac = mask.sum() / total if total else 0.0
        if frac >= tau_pix:
            out[c] = (mask, float(frac))
    return out


def box_to_mask(box, shape):
    h, w = shape
    xmin, ymin, xmax, ymax = box
    x0, x1 = max(0, int(round(xmin))), min(w, int(round(xmax)))
    y0, y1 = max(0, int(round(ymin))), min(h, int(round(ymax)))
    mask = np.zeros(shape, dtype=bool)
    if x1 > x0 and y1 > y0:
        mask[y0:y1, x0:x1] = True
    return mask


def detector_canonical_masks(dets, allow_list, shape, conf_threshold):
    """canonical_name -> unioned box mask, over detections that clear
    conf_threshold, expanded through candidate_categories() like the VLM
    side (a 'chair' detection also counts toward 'seating'/'stool')."""
    out = defaultdict(lambda: np.zeros(shape, dtype=bool))
    for label, score, box in dets:
        if score < conf_threshold:
            continue
        canon = candidate_categories(label, allow_list)
        if not canon:
            continue
        bm = box_to_mask(box, shape)
        for c in canon:
            out[c] |= bm
    return dict(out)


def vlm_canonical_masks_membership(perceiver_block, allow_list):
    """Same convention as measure_perception_miss.perceiver_canonical_set:
    just the set of canonical names claimed (no spatial mask -- the VLM
    perceiver never outputs a box, so its 'found' check is set-membership,
    not overlap; this matches how it's been measured everywhere else this
    session)."""
    out = set()
    if not isinstance(perceiver_block, dict):
        return out
    for lm in perceiver_block.get("landmarks", []) or []:
        if not isinstance(lm, dict):
            continue
        name = lm.get("canonical_name") or lm.get("raw_name") or ""
        out |= candidate_categories(name, allow_list)
    return out


def update_gt_stats(gt_stats, gt_masks, found_fn):
    for c, (mask, frac) in gt_masks.items():
        gt_stats[c]["visible_n"] += 1
        if found_fn(c, mask):
            gt_stats[c]["extracted_n"] += 1
        else:
            gt_stats[c]["missed_n"] += 1


def update_claim_stats(claim_stats, claimed_categories, correct_fn):
    for c in claimed_categories:
        claim_stats[c]["claimed_n"] += 1
        if correct_fn(c):
            claim_stats[c]["correct_n"] += 1
        else:
            claim_stats[c]["hallucinated_n"] += 1


def summarize(stats_dict, kind):
    n_total = sum(v["visible_n"] if kind == "gt" else v["claimed_n"] for v in stats_dict.values())
    if kind == "gt":
        n_missed = sum(v["missed_n"] for v in stats_dict.values())
        rate = n_missed / n_total if n_total else None
        return {"n": n_total, "miss_rate": rate}
    else:
        n_halluc = sum(v["hallucinated_n"] for v in stats_dict.values())
        rate = n_halluc / n_total if n_total else None
        return {"n": n_total, "hallucination_rate": rate}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_id")
    ap.add_argument("split", nargs="+", help="one or more splits, e.g. val_seen val_unseen")
    ap.add_argument("--thresholds", default=",".join(str(t) for t in DEFAULT_THRESHOLDS))
    ap.add_argument("--smoke", type=int, default=None, help="limit to this many episodes")
    args = ap.parse_args()
    thresholds = [float(t) for t in args.thresholds.split(",")]

    allow_list = rollout.load_allow_list()
    sorted_cats = sorted(allow_list)
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    print("device: {}   thresholds: {}   allow_list ({} cats): {}".format(
        device, thresholds, len(allow_list), sorted_cats))
    processor, model = load_detector(device)
    print("detector loaded: google/owlv2-base-patch16-ensemble")
    print()

    # gt_stats / vlm_claim_stats: split -> category -> counters (threshold-independent)
    # det_gt_stats / det_claim_stats: mode -> threshold -> split -> category -> counters
    # mode "overlap": box must spatially overlap the ground-truth pixel region (strict, per spec)
    # mode "imagelevel": category detected anywhere in frame above threshold, box location ignored
    #   (matches what the reasoner actually consumes -- no coordinates, just category + coarse hint)
    MODES = ("overlap", "imagelevel")
    gt_stats = {s: defaultdict(lambda: defaultdict(int)) for s in args.split}
    vlm_claim_stats = {s: defaultdict(lambda: defaultdict(int)) for s in args.split}
    det_gt_stats = {m: {t: {s: defaultdict(lambda: defaultdict(int)) for s in args.split}
                        for t in thresholds} for m in MODES}
    det_claim_stats = {m: {t: {s: defaultdict(lambda: defaultdict(int)) for s in args.split}
                           for t in thresholds} for m in MODES}

    n_frames_total = {s: 0 for s in args.split}

    for split in args.split:
        traces_path = os.path.join(_PROJECT_ROOT, "outputs", args.run_id, split, "traces.jsonl")
        if not os.path.exists(traces_path):
            traces_path = os.path.join(_PROJECT_ROOT, "outputs", args.run_id, split, "traces.json")
        if not os.path.exists(traces_path):
            print("skip {} (no traces.jsonl/traces.json)".format(split))
            continue
        steps = pm.M.load_steps(traces_path)
        by_episode = defaultdict(list)
        for s in steps:
            by_episode[str(s["episode_id"])].append(s)
        for eid in by_episode:
            by_episode[eid].sort(key=lambda s: s.get("step_id", 0))
        episode_ids = list(by_episode.keys())
        if args.smoke:
            episode_ids = episode_ids[:args.smoke]
        targets = set(episode_ids)

        env = rollout.build_env(split, max_steps=60, verify=True)
        id2name_cache = {}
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

                for s in by_episode[eid]:
                    if (s.get("loop_break") or {}).get("loop_break_fired"):
                        continue
                    pose = s.get("agent_pose") or {}
                    if pose.get("position") is None:
                        continue

                    sem, depth, rgb = teleport_and_observe_with_rgb(
                        env, pose["position"], pose["heading_deg"])
                    gt_masks = ground_truth_canonical_masks(sem, depth, id2name, allow_list)
                    n_frames_total[split] += 1

                    # --- VLM side (threshold-independent, set-membership) ---
                    vlm_set = vlm_canonical_masks_membership(s.get("perceiver"), allow_list)
                    update_gt_stats(gt_stats[split], gt_masks, lambda c, m: c in vlm_set)
                    update_claim_stats(vlm_claim_stats[split], vlm_set, lambda c: c in gt_masks)

                    # --- detector side (one inference call, filtered per threshold) ---
                    dets = raw_detections(processor, model, device, rgb, sorted_cats,
                                          min_score=min(thresholds))
                    shape = sem.shape if sem.ndim == 2 else sem.shape[:2]
                    for t in thresholds:
                        det_masks = detector_canonical_masks(dets, allow_list, shape, t)
                        claimed = [c for c, m in det_masks.items() if m.any()]
                        claimed_set = set(claimed)

                        # -- overlap mode: box must spatially intersect the gt mask --
                        def found_overlap(c, gt_mask, _dm=det_masks):
                            dm = _dm.get(c)
                            return dm is not None and bool((gt_mask & dm).any())
                        update_gt_stats(det_gt_stats["overlap"][t][split], gt_masks, found_overlap)
                        update_claim_stats(
                            det_claim_stats["overlap"][t][split], claimed,
                            lambda c, _gt=gt_masks, _dm=det_masks: c in _gt and
                            bool((_gt[c][0] & _dm[c]).any()))

                        # -- imagelevel mode: category present anywhere above threshold --
                        update_gt_stats(det_gt_stats["imagelevel"][t][split], gt_masks,
                                       lambda c, _m, _claimed=claimed_set: c in _claimed)
                        update_claim_stats(
                            det_claim_stats["imagelevel"][t][split], claimed,
                            lambda c, _gt=gt_masks: c in _gt)
        finally:
            env.close()
        print("replayed {} / {}: {} frames".format(args.run_id, split, n_frames_total[split]))

    print()
    print("=== Overall (pooled across requested splits) ===")
    print("{:<28} {:>8} {:>12} {:>8} {:>12}".format(
        "system", "n_gt", "miss_rate", "n_claim", "halluc_rate"))

    def pool(stats_by_split):
        pooled = defaultdict(lambda: defaultdict(int))
        for split_stats in stats_by_split.values():
            for cat, counters in split_stats.items():
                for k, v in counters.items():
                    pooled[cat][k] += v
        return pooled

    vlm_gt_pooled = pool(gt_stats)
    vlm_claim_pooled = pool(vlm_claim_stats)
    vlm_gt_summary = summarize(vlm_gt_pooled, "gt")
    vlm_claim_summary = summarize(vlm_claim_pooled, "claim")
    print("{:<28} {:>8} {:>11.1%} {:>8} {:>11.1%}".format(
        "VLM perceiver", vlm_gt_summary["n"], vlm_gt_summary["miss_rate"] or 0,
        vlm_claim_summary["n"], vlm_claim_summary["hallucination_rate"] or 0))

    overall_rows = [("VLM perceiver", "-", "-", vlm_gt_summary["n"], vlm_gt_summary["miss_rate"],
                     vlm_claim_summary["n"], vlm_claim_summary["hallucination_rate"])]
    for mode in MODES:
        for t in thresholds:
            det_gt_pooled = pool(det_gt_stats[mode][t])
            det_claim_pooled = pool(det_claim_stats[mode][t])
            gt_sum = summarize(det_gt_pooled, "gt")
            claim_sum = summarize(det_claim_pooled, "claim")
            label = "OWLv2 ({}, thr={})".format(mode, t)
            print("{:<28} {:>8} {:>11.1%} {:>8} {:>11.1%}".format(
                label, gt_sum["n"], gt_sum["miss_rate"] or 0, claim_sum["n"],
                claim_sum["hallucination_rate"] or 0))
            overall_rows.append((label, mode, t, gt_sum["n"], gt_sum["miss_rate"],
                                claim_sum["n"], claim_sum["hallucination_rate"]))

    os.makedirs(ANALYSIS_DIR, exist_ok=True)
    safe_run_id = args.run_id.replace("/", "_")
    overall_csv = os.path.join(ANALYSIS_DIR, "detector_vs_perceiver_overall_{}.csv".format(safe_run_id))
    with open(overall_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["system", "mode", "threshold", "n_ground_truth", "miss_rate", "recall",
                   "n_claimed", "hallucination_rate", "precision"])
        for label, mode, t, n_gt, miss, n_claim, halluc in overall_rows:
            recall = (1 - miss) if miss is not None else None
            precision = (1 - halluc) if halluc is not None else None
            w.writerow([label, mode, t, n_gt, round(miss, 4) if miss is not None else "",
                       round(recall, 4) if recall is not None else "",
                       n_claim, round(halluc, 4) if halluc is not None else "",
                       round(precision, 4) if precision is not None else ""])
    print()
    print("CSV -> " + overall_csv)

    # --- per-category breakdown, at the DEFAULT (middle) threshold, BOTH modes ---
    default_t = thresholds[len(thresholds) // 2]
    cat_csv = os.path.join(ANALYSIS_DIR, "detector_vs_perceiver_by_category_{}.csv".format(safe_run_id))
    det_gt_pooled = {m: pool(det_gt_stats[m][default_t]) for m in MODES}
    det_claim_pooled = {m: pool(det_claim_stats[m][default_t]) for m in MODES}
    all_cats = sorted(set(vlm_gt_pooled) | set(vlm_claim_pooled)
                      | set(det_gt_pooled["overlap"]) | set(det_claim_pooled["overlap"])
                      | set(det_gt_pooled["imagelevel"]) | set(det_claim_pooled["imagelevel"]))
    with open(cat_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["category",
                   "vlm_visible_n", "vlm_miss_rate", "vlm_claimed_n", "vlm_halluc_rate",
                   "detector_overlap_visible_n", "detector_overlap_miss_rate",
                   "detector_overlap_claimed_n", "detector_overlap_halluc_rate",
                   "detector_imagelevel_visible_n", "detector_imagelevel_miss_rate",
                   "detector_imagelevel_claimed_n", "detector_imagelevel_halluc_rate"])
        for c in all_cats:
            vg, vc = vlm_gt_pooled.get(c, {}), vlm_claim_pooled.get(c, {})
            v_miss = vg.get("missed_n", 0) / vg["visible_n"] if vg.get("visible_n") else None
            v_hal = vc.get("hallucinated_n", 0) / vc["claimed_n"] if vc.get("claimed_n") else None
            row = [c, vg.get("visible_n", 0), round(v_miss, 4) if v_miss is not None else "",
                  vc.get("claimed_n", 0), round(v_hal, 4) if v_hal is not None else ""]
            for m in MODES:
                dg, dc = det_gt_pooled[m].get(c, {}), det_claim_pooled[m].get(c, {})
                d_miss = dg.get("missed_n", 0) / dg["visible_n"] if dg.get("visible_n") else None
                d_hal = dc.get("hallucinated_n", 0) / dc["claimed_n"] if dc.get("claimed_n") else None
                row += [dg.get("visible_n", 0), round(d_miss, 4) if d_miss is not None else "",
                       dc.get("claimed_n", 0), round(d_hal, 4) if d_hal is not None else ""]
            w.writerow(row)
    print("CSV -> " + cat_csv + "  (detector columns use threshold={}, both modes)".format(default_t))


if __name__ == "__main__":
    main()
