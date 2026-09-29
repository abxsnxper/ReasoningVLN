"""
set_of_marks.py -- does REGION-CONSTRAINED prompting (Set-of-Marks: numbered,
ground-truth-perfect regions drawn from the Habitat semantic sensor) reduce
the VLM perceiver's hallucinations while preserving real detections, compared
to the existing free-form "list what you see" perceiver on the SAME frames?

Region source: the Habitat semantic sensor itself (per-instance mask, >=TAU_PIX
pixel fraction) -- NOT a learned segmenter. SLIC/SAM/MobileSAM are all
unavailable on this machine without a new install (checked: no scikit-image,
no segment_anything, no ultralytics); more importantly, ground-truth regions
remove segmenter quality as a confound -- this diagnostic tests region-
constraint itself, not a segmenter's accuracy.

## Framing: why MISLABEL is its own classification, not folded into "hallucination"
Because every region is ground-truth-real, a Set-of-Marks hallucination can
ONLY happen one way: attaching a real category to a real region that is
actually something else (e.g. claiming "table" -> mark 3, when mark 3's true
category is "cabinet"). It CANNOT invent an object with no region behind it at
all -- unlike the free-form baseline, where a hallucination can be a pure
invention with no real region anywhere near it. So every (frame, category)
pair is classified into exactly one of:
  CORRECT-CLAIM      : ground truth present, SoM attached a mark (recall win)
  MISSED             : ground truth present, SoM said none (recall loss)
  MISLABEL           : ground truth ABSENT, SoM attached a mark anyway -- BY
                        CONSTRUCTION this is the only way a SoM hallucination
                        can occur (every mark is a real, qualifying instance,
                        so claiming an absent category onto any mark is
                        necessarily attaching it to a real-but-different
                        object). MISLABEL count == SoM's hallucination count,
                        exactly -- there is no separate "pure invention"
                        bucket possible under region-constrained prompting.
                        That equivalence is the whole point of this design.
  CORRECT-REJECTION  : ground truth absent, SoM correctly said none

READ-only except the Step-2 perceiver query, which makes real DashScope API
calls -- ONE call per sampled FRAME (all allow-list categories are asked in a
single structured query per frame, cheaper per unit of information than the
free-form baseline's own per-step call or crop_recheck's per-landmark calls).
Reuses the teleport-replay machinery from measure_perception_miss.py.

  python scripts/set_of_marks.py <run_id> <split> [<split> ...] --smoke 5
  python scripts/set_of_marks.py <run_id> <split> [<split> ...] --n-frames 30
"""

import argparse
import base64
import io
import json
import os
import sys
from collections import defaultdict

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(_PROJECT_ROOT, "src"))
sys.path.insert(0, _PROJECT_ROOT)

import numpy as np  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402

from vln_grounding import rollout  # noqa: E402
from vln_grounding.semantic_support import candidate_categories  # noqa: E402
from vln_grounding.vlm_client import _client, _extract_json  # noqa: E402
import measure_perception_miss as pm  # noqa: E402
from owlvit_frame_sanity_check import teleport_and_observe_with_rgb  # noqa: E402
from detector_perceiver_comparison import ground_truth_canonical_masks  # noqa: E402
from crop_recheck import get_perceiver_model, diverse_sample  # noqa: E402

ANALYSIS_DIR = os.path.join(_PROJECT_ROOT, "analysis")
MARK_RADIUS_PX = 9
MAX_REGIONS = 20  # safety cap so marks stay legible / prompt stays bounded
IMG_SIZE = 512

SOM_SYSTEM = (
    "You are a focused visual grounding module. You are given an image with "
    "NUMBERED regions marked on it (a red circle with a white number). For "
    "each landmark category listed, decide whether that category is present "
    "in ONE of the numbered regions. You must NEVER claim a category is "
    "present outside a numbered region -- your only choices for each "
    "category are a region number or \"none\". Respond with JSON only."
)
SOM_TEMPLATE = (
    "This image has {n_marks} numbered regions (1 to {n_marks}). "
    "For EACH of the following landmark categories, respond with the region "
    "number that contains it, or \"none\" if it is not present in any "
    "numbered region: {categories}. "
    "Respond with ONLY this JSON object, one entry per category listed: "
    "{{\"assignments\": {{\"<category>\": <region_number_or_\"none\">, ...}}}}"
)


def frame_regions(sem, id2name, allow_list, tau_pix=pm.TAU_PIX, max_regions=MAX_REGIONS):
    """One region PER INSTANCE (not per category name -- two separate chairs
    get two separate marks, each with its own sensible centroid; merging
    same-named-but-disjoint instances into one mask would place a mark at a
    meaningless average location between them). Ordered left-to-right by
    centroid x for deterministic numbering. Capped to max_regions largest
    (by pixel fraction) if a frame has more than that -- flagged by the
    caller when it happens."""
    ids, counts = np.unique(sem, return_counts=True)
    total = int(sem.size)
    candidates = []
    for inst_id, px in zip(ids.tolist(), counts.tolist()):
        name = id2name.get(int(inst_id), "")
        if not name:
            continue
        frac = px / total if total else 0.0
        if frac < tau_pix:
            continue
        mask = (sem == inst_id)
        ys, xs = np.where(mask)
        cy, cx = float(ys.mean()), float(xs.mean())
        canon = candidate_categories(name, allow_list)
        candidates.append({"instance_id": inst_id, "raw_name": name, "canonical": canon,
                          "pixel_fraction": round(frac, 5), "centroid": (cx, cy)})
    capped = len(candidates) > max_regions
    if capped:
        candidates.sort(key=lambda r: -r["pixel_fraction"])
        candidates = candidates[:max_regions]
    candidates.sort(key=lambda r: r["centroid"][0])
    for i, r in enumerate(candidates):
        r["mark"] = i + 1
    return candidates, capped


def draw_marks(rgb, regions):
    img = Image.fromarray(rgb.astype(np.uint8)).convert("RGB")
    draw = ImageDraw.Draw(img)
    try:
        font = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 16)
    except Exception:
        font = ImageFont.load_default()
    for r in regions:
        cx, cy = r["centroid"]
        rad = MARK_RADIUS_PX
        draw.ellipse([cx - rad, cy - rad, cx + rad, cy + rad],
                    fill=(220, 30, 30), outline=(255, 255, 255), width=2)
        text = str(r["mark"])
        try:
            draw.text((cx, cy), text, fill=(255, 255, 255), font=font, anchor="mm")
        except TypeError:  # older Pillow without anchor support
            bbox = draw.textbbox((0, 0), text, font=font)
            tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
            draw.text((cx - tw / 2, cy - th / 2), text, fill=(255, 255, 255), font=font)
    return img.resize((IMG_SIZE, IMG_SIZE))


def encode_marked(img, quality=90):
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=quality)
    return base64.b64encode(buf.getvalue()).decode()


def query_som(client, model, b64, n_marks, categories, timeout=90.0):
    resp = client.chat.completions.create(
        model=model, temperature=0, max_tokens=600, timeout=timeout,
        messages=[
            {"role": "system", "content": SOM_SYSTEM},
            {"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + b64}},
                {"type": "text", "text": SOM_TEMPLATE.format(n_marks=n_marks, categories=", ".join(categories))},
            ]},
        ],
    )
    raw = resp.choices[0].message.content
    obj = _extract_json(raw)
    assignments = {}
    if obj is not None and isinstance(obj.get("assignments"), dict):
        for cat, val in obj["assignments"].items():
            cat_norm = str(cat).strip().lower()
            if isinstance(val, str) and val.strip().lower() in ("none", "null", ""):
                assignments[cat_norm] = None
            else:
                try:
                    assignments[cat_norm] = int(val)
                except (TypeError, ValueError):
                    assignments[cat_norm] = None
    return assignments, raw


def build_frame_pool(run_id, splits, allow_list):
    """Replay-only (zero API calls): every step with >=2 qualifying regions,
    carrying the free-form perceiver's already-logged claims for that exact
    step so both sides are scored on the SAME frame."""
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
        try:
            found = 0
            targets = set(by_episode.keys())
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
                    freeform_landmarks = (s.get("perceiver") or {}).get("landmarks") or []

                    sem, _depth = pm._teleport_and_observe(env, pose["position"], pose["heading_deg"])
                    regions, _capped = frame_regions(sem, id2name, allow_list)
                    if len(regions) < 2:
                        continue  # degenerate frame, not useful for SoM

                    freeform_set = set()
                    for lm in freeform_landmarks:
                        if not isinstance(lm, dict):
                            continue
                        name = lm.get("canonical_name") or lm.get("raw_name") or ""
                        freeform_set |= candidate_categories(name, allow_list)

                    pool.append({
                        "run_id": run_id, "split": split, "episode_id": eid,
                        "category": eid,  # dummy key so diverse_sample groups purely by episode
                        "step_id": s.get("step_id"), "position": pose["position"],
                        "heading_deg": pose["heading_deg"], "n_regions": len(regions),
                        "freeform_claimed": sorted(freeform_set),
                    })
        finally:
            env.close()
    return pool


def process_frames(sample, allow_list, model, client, verbose=False):
    sorted_cats = sorted(allow_list)
    by_split_ep = defaultdict(list)
    for item in sample:
        by_split_ep[(item["split"], item["episode_id"])].append(item)

    results = []
    smoke_detail = []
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

                for item in by_split_ep[(split, eid)]:
                    sem, depth, rgb = teleport_and_observe_with_rgb(env, item["position"], item["heading_deg"])
                    regions, capped = frame_regions(sem, id2name, allow_list)
                    gt_masks = ground_truth_canonical_masks(sem, depth, id2name, allow_list)
                    gt_present = set(gt_masks.keys())

                    marked_img = draw_marks(rgb, regions)
                    b64 = encode_marked(marked_img)
                    assignments, raw = query_som(client, model, b64, len(regions), sorted_cats)

                    frame_id = "{}_{}_{}".format(eid, item["step_id"], item["split"])
                    mark_true_cat = {r["mark"]: r["canonical"] for r in regions}
                    freeform_set = set(item["freeform_claimed"])

                    frame_rows = []
                    for cat in sorted_cats:
                        gt_flag = cat in gt_present
                        freeform_flag = cat in freeform_set
                        mark = assignments.get(cat)
                        som_flag = mark is not None and mark in mark_true_cat
                        if mark is not None and mark not in mark_true_cat:
                            mark = None  # model referenced a mark number that doesn't exist -- treat as none
                            som_flag = False
                        if gt_flag and som_flag:
                            cls = "CORRECT-CLAIM"
                        elif gt_flag and not som_flag:
                            cls = "MISSED"
                        elif not gt_flag and som_flag:
                            cls = "MISLABEL"
                        else:
                            cls = "CORRECT-REJECTION"
                        mark_true = mark_true_cat.get(mark, set()) if mark else set()
                        gt_pixel_fraction = gt_masks[cat][1] if gt_flag else ""
                        row = {
                            "frame_id": frame_id, "category": cat,
                            "ground_truth": "present" if gt_flag else "absent",
                            "gt_pixel_fraction": gt_pixel_fraction,
                            "freeform_claim": "yes" if freeform_flag else "no",
                            "som_claim": "yes" if som_flag else "no",
                            "som_mark": mark if mark else "",
                            "som_mark_true_category": ",".join(sorted(mark_true)) if mark_true else "",
                            "correct": (som_flag == gt_flag),
                            "som_classification": cls,
                            "n_regions": len(regions), "regions_capped": capped,
                            "episode_id": eid, "step_id": item["step_id"], "split": split,
                        }
                        results.append(row)
                        frame_rows.append(row)

                    if verbose:
                        smoke_detail.append({
                            "frame_id": frame_id, "regions": regions,
                            "freeform_claimed": sorted(freeform_set), "assignments": assignments,
                            "rows": frame_rows,
                        })
        finally:
            env.close()
    return results, smoke_detail


def print_smoke_detail(smoke_detail):
    print()
    print("=== smoke detail ===")
    for d in smoke_detail:
        print("frame {}  ({} regions)".format(d["frame_id"], len(d["regions"])))
        for r in d["regions"]:
            print("  mark {:<3} raw={:<20} canonical={}".format(
                r["mark"], r["raw_name"], sorted(r["canonical"]) or "(off allow-list)"))
        print("  freeform claimed: {}".format(d["freeform_claimed"]))
        print("  SoM assignments : {}".format(
            {k: v for k, v in d["assignments"].items() if v is not None} or "(all none)"))
        interesting = [r for r in d["rows"] if r["som_classification"] != "CORRECT-REJECTION"
                      or r["freeform_claim"] == "yes"]
        for r in interesting:
            print("    {:<12} gt={:<8} freeform={:<4} som={:<4} mark={:<4} classification={}".format(
                r["category"], r["ground_truth"], r["freeform_claim"], r["som_claim"],
                r["som_mark"], r["som_classification"]))
        print()


def print_summary(results):
    n = len(results)
    n_absent = sum(1 for r in results if r["ground_truth"] == "absent")
    n_present = sum(1 for r in results if r["ground_truth"] == "present")

    freeform_halluc_n = sum(1 for r in results if r["ground_truth"] == "absent" and r["freeform_claim"] == "yes")
    freeform_recall_n = sum(1 for r in results if r["ground_truth"] == "present" and r["freeform_claim"] == "yes")
    som_halluc_n = sum(1 for r in results if r["ground_truth"] == "absent" and r["som_claim"] == "yes")
    som_recall_n = sum(1 for r in results if r["ground_truth"] == "present" and r["som_claim"] == "yes")
    n_mislabel = sum(1 for r in results if r["som_classification"] == "MISLABEL")

    print()
    print("=== summary ({} (frame, category) pairs: {} absent, {} present) ===".format(n, n_absent, n_present))
    print()
    print("{:<12} {:>18} {:>10}".format("", "hallucination_rate", "recall"))
    print("{:<12} {:>18} {:>10}".format(
        "freeform", "{:.1%} ({}/{})".format(freeform_halluc_n / n_absent if n_absent else 0, freeform_halluc_n, n_absent),
        "{:.1%}".format(freeform_recall_n / n_present if n_present else 0)))
    print("{:<12} {:>18} {:>10}".format(
        "SoM", "{:.1%} ({}/{})".format(som_halluc_n / n_absent if n_absent else 0, som_halluc_n, n_absent),
        "{:.1%}".format(som_recall_n / n_present if n_present else 0)))
    print()
    print("MISLABEL count: {} -- by construction this EQUALS SoM's hallucination count ({}) exactly; "
         "every SoM hallucination is a mislabel, there is no pure-invention bucket possible "
         "under region-constrained prompting.".format(n_mislabel, som_halluc_n))
    print()

    # crop-recheck-style headline metrics: performance on the SPECIFIC pairs
    # freeform already got wrong / already got right, not the full absent/present universe.
    freeform_halluc_pairs = [r for r in results if r["ground_truth"] == "absent" and r["freeform_claim"] == "yes"]
    freeform_correct_pairs = [r for r in results if r["ground_truth"] == "present" and r["freeform_claim"] == "yes"]
    hallucination_reduction = (sum(1 for r in freeform_halluc_pairs if r["som_claim"] == "no") / len(freeform_halluc_pairs)
                               if freeform_halluc_pairs else None)
    recall_preservation = (sum(1 for r in freeform_correct_pairs if r["som_claim"] == "yes") / len(freeform_correct_pairs)
                           if freeform_correct_pairs else None)
    print("crop-recheck-style headline (of freeform's OWN hallucinated/correct pairs specifically):")
    print("  hallucination_reduction (freeform-hallucinated -> SoM says none) : {} (n={})".format(
        "{:.1%}".format(hallucination_reduction) if hallucination_reduction is not None else "n/a",
        len(freeform_halluc_pairs)))
    print("  recall_preservation     (freeform-correct -> SoM still claims)  : {} (n={})".format(
        "{:.1%}".format(recall_preservation) if recall_preservation is not None else "n/a",
        len(freeform_correct_pairs)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_id")
    ap.add_argument("split", nargs="+")
    ap.add_argument("--smoke", type=int, default=None, help="number of frames for a quick eyeball check")
    ap.add_argument("--n-frames", type=int, default=30)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    allow_list = rollout.load_allow_list()
    model = get_perceiver_model(args.run_id)
    print("perceiver model for SoM query: {}".format(model))
    print("mark cap per frame: {}".format(MAX_REGIONS))

    print("building frame pool (replay only, zero API calls) ...")
    pool = build_frame_pool(args.run_id, args.split, allow_list)
    print("pool: {} frames with >=2 qualifying regions".format(len(pool)))

    n = args.smoke if args.smoke else args.n_frames
    n = min(n, len(pool))
    sample = diverse_sample(pool, n, seed=args.seed)
    print()
    print("sample spans {} distinct episodes".format(len({c["episode_id"] for c in sample})))

    n_calls = len(sample)  # ONE SoM call per frame -- all categories asked together
    print()
    print("=== sample: {} frames = {} perceiver API calls ===".format(len(sample), n_calls))
    print("(cost: check current DashScope per-call pricing for '{}' on your console -- "
         "not fabricating a $ estimate here; {} vision calls at {}x{}, ~600 max_tokens "
         "output each)".format(model, n_calls, IMG_SIZE, IMG_SIZE))
    if not args.smoke:
        confirm = input("Proceed with {} live API calls? [y/N] ".format(n_calls)).strip().lower()
        if confirm != "y":
            print("Aborted -- no API calls made.")
            return

    client = _client()
    results, smoke_detail = process_frames(sample, allow_list, model, client, verbose=bool(args.smoke))

    if args.smoke:
        print_smoke_detail(smoke_detail)

    os.makedirs(ANALYSIS_DIR, exist_ok=True)
    csv_path = os.path.join(ANALYSIS_DIR, "set_of_marks.csv")
    import csv as csv_mod
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv_mod.DictWriter(f, fieldnames=["frame_id", "category", "ground_truth", "gt_pixel_fraction",
                                              "freeform_claim", "som_claim", "som_mark", "som_mark_true_category",
                                              "correct", "som_classification", "n_regions", "regions_capped",
                                              "episode_id", "step_id", "split"])
        w.writeheader()
        for r in results:
            w.writerow(r)
    print()
    print("CSV -> " + csv_path)

    print_summary(results)


if __name__ == "__main__":
    main()
