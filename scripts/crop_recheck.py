"""
crop_recheck.py -- does re-querying the VLM on a CROP around a claimed
landmark (instead of the full frame) improve accuracy? Tests whether
removing surrounding context exposes context-driven hallucinations while
preserving real detections.

READ-ONLY except for the crop re-query itself, which makes real DashScope
API calls (that's the whole point -- it's testing the live model's
behavior on a cropped input, not something derivable from existing logs).
Everything else (frame/mask retrieval, real/hallucinated classification,
crop region selection) reuses the existing teleport-replay machinery --
zero new episodes, zero navigation.

## Method
1. Replay V6 traces (measure_perception_miss.py's teleport-replay) to get,
   per step: RGB frame, ground-truth semantic mask, and the perceiver's
   already-logged claimed landmarks.
2. Classify each claimed landmark as REAL (canonical name in the
   ground-truth visible set) or HALLUCINATED (not visible) -- identical
   logic to perception_category_breakdown.py's hallucination check.
3. Crop region:
   - REAL: bounding box of the ACTUAL ground-truth mask pixels for that
     canonical category (via detector_perceiver_comparison.py's
     ground_truth_canonical_masks), padded by --pad-frac.
   - HALLUCINATED: no mask region exists (nothing is there). Falls back to
     a region implied by the claim's own spatial_hint (left/right/front/
     near), padded generously since this is inherently less precise than a
     real mask -- logged as crop_type="hint" vs "mask" in the output so
     this imprecision is visible, not hidden.
4. Re-query the SAME perceiver model (read from the run's config.json) on
   just the crop: "Is there a <category> in this image?" -> yes/no +
   confidence, JSON-only.

## The two headline numbers (both must be high for this to be useful)
- hallucination_reduction = P(crop says "no" | ground truth = hallucinated)
- recall_preservation     = P(crop says "yes" | ground truth = real)

  python scripts/crop_recheck.py <run_id> <split> --smoke 10
  python scripts/crop_recheck.py <run_id> <split> --n-real 50 --n-halluc 50
"""

import argparse
import base64
import io
import json
import os
import random
import sys
import time
from collections import defaultdict

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(_PROJECT_ROOT, "src"))
sys.path.insert(0, _PROJECT_ROOT)

import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

from vln_grounding import rollout  # noqa: E402
from vln_grounding.semantic_support import candidate_categories  # noqa: E402
from vln_grounding.vlm_client import _client, _extract_json  # noqa: E402
import measure_perception_miss as pm  # noqa: E402
from owlvit_frame_sanity_check import teleport_and_observe_with_rgb  # noqa: E402

ANALYSIS_DIR = os.path.join(_PROJECT_ROOT, "analysis")
DEFAULT_PAD_FRAC = 0.2
MIN_CROP_SIDE_PX = 32  # crops smaller than this on either side get blown up to
                       # 384x384 and go blurry -- flagged, not silently trusted

RECHECK_SYSTEM = (
    "You are a focused visual verification module. You see a single cropped "
    "image region. Answer only about what is ACTUALLY visible in this crop -- "
    "never infer from typical room layouts, never guess. Respond with JSON only."
)
RECHECK_TEMPLATE = (
    'Is there a {category} visible in this image? '
    'Respond with ONLY this JSON object: '
    '{{"answer": "yes"|"no", "confidence": 0.0}}'
)


def get_perceiver_model(run_id):
    cfg_path = os.path.join(_PROJECT_ROOT, "outputs", run_id, "config.json")
    if os.path.exists(cfg_path):
        with open(cfg_path) as f:
            cfg = json.load(f)
        m = cfg.get("perceiver_model")
        if m:
            return m
    return "qwen3-vl-flash"  # v6.yaml default, fallback


def crop_bbox_from_mask(mask, pad_frac):
    ys, xs = np.where(mask)
    if ys.size == 0:
        return None
    h, w = mask.shape
    x0, x1, y0, y1 = int(xs.min()), int(xs.max()), int(ys.min()), int(ys.max())
    pw = int(round((x1 - x0 + 1) * pad_frac))
    ph = int(round((y1 - y0 + 1) * pad_frac))
    return (max(0, x0 - pw), max(0, y0 - ph), min(w, x1 + 1 + pw), min(h, y1 + 1 + ph))


def crop_bbox_from_hint(hint, shape, pad_frac):
    h, w = shape
    hint = (hint or "").strip().lower()
    if hint == "left":
        x0, x1 = 0.0, 0.5
    elif hint == "right":
        x0, x1 = 0.5, 1.0
    elif hint == "near":
        x0, x1 = 0.15, 0.85
    else:  # "front", "center", None, or anything unrecognized -- most conservative fallback
        x0, x1 = 0.25, 0.75
    y0, y1 = 0.0, 1.0
    bw, bh = (x1 - x0) * w, (y1 - y0) * h
    px, py = bw * pad_frac, bh * pad_frac
    return (max(0, int((x0 * w) - px)), max(0, int((y0 * h) - py)),
           min(w, int((x1 * w) + px)), min(h, int((y1 * h) + py)))


def encode_crop(rgb, box):
    x0, y0, x1, y1 = box
    crop = rgb[y0:y1, x0:x1]
    if crop.size == 0:
        return None
    img = Image.fromarray(crop.astype(np.uint8)).resize((384, 384))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=85)
    return base64.b64encode(buf.getvalue()).decode()


def recheck_crop(client, model, b64, category, timeout=60.0):
    resp = client.chat.completions.create(
        model=model, temperature=0, max_tokens=100, timeout=timeout,
        messages=[
            {"role": "system", "content": RECHECK_SYSTEM},
            {"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + b64}},
                {"type": "text", "text": RECHECK_TEMPLATE.format(category=category)},
            ]},
        ],
    )
    raw = resp.choices[0].message.content
    obj = _extract_json(raw)
    if obj is None:
        return None, None, raw
    ans = str(obj.get("answer", "")).strip().lower()
    ans = "yes" if ans.startswith("y") else ("no" if ans.startswith("n") else None)
    conf = obj.get("confidence")
    try:
        conf = float(conf) if conf is not None else None
    except (TypeError, ValueError):
        conf = None
    return ans, conf, raw


def diverse_sample(pool, n, seed=42):
    """Random, seed-fixed selection that spreads across DISTINCT
    (episode_id, category) groups first -- one item per group before ever
    taking a second from the same group -- so near-duplicate frames of one
    object (same episode, same category, adjacent steps) can't dominate a
    small sample. Falls back to reusing groups only if more items are
    needed than there are distinct groups."""
    rng = random.Random(seed)
    groups = defaultdict(list)
    for item in pool:
        groups[(item["episode_id"], item["category"])].append(item)
    for items in groups.values():
        rng.shuffle(items)
    group_keys = list(groups.keys())
    rng.shuffle(group_keys)

    sample = []
    idx = defaultdict(int)
    active = list(group_keys)
    while len(sample) < n and active:
        next_active = []
        for k in active:
            if len(sample) >= n:
                break
            items = groups[k]
            i = idx[k]
            if i < len(items):
                sample.append(items[i])
                idx[k] = i + 1
                if i + 1 < len(items):
                    next_active.append(k)
        active = next_active
    return sample[:n]


def build_candidate_pool(run_id, splits, allow_list, pad_frac):
    """Replays every step (NO API calls) and returns two lists of candidates:
    (real_candidates, halluc_candidates), each item a dict with everything
    needed for the recheck step (rgb, category, crop box, crop_type, ...)."""
    real, halluc = [], []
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
            for eid, ep_steps in by_episode.items():
                env.reset()
                while str(env.current_episode.episode_id) != eid:
                    env.reset()
                scene_id = str(env.current_episode.scene_id)
                if scene_id not in id2name_cache:
                    id2name_cache[scene_id] = pm.build_id2name(env.sim.semantic_scene, key="index")
                id2name = id2name_cache[scene_id]

                for s in ep_steps:
                    if (s.get("loop_break") or {}).get("loop_break_fired"):
                        continue
                    pose = s.get("agent_pose") or {}
                    if pose.get("position") is None:
                        continue
                    landmarks = (s.get("perceiver") or {}).get("landmarks") or []
                    if not landmarks:
                        continue

                    sem, depth, rgb = teleport_and_observe_with_rgb(
                        env, pose["position"], pose["heading_deg"])
                    from detector_perceiver_comparison import ground_truth_canonical_masks
                    gt_masks = ground_truth_canonical_masks(sem, depth, id2name, allow_list)
                    visible_set = set(gt_masks.keys())
                    shape = sem.shape if sem.ndim == 2 else sem.shape[:2]

                    for lm in landmarks:
                        if not isinstance(lm, dict):
                            continue
                        claimed = lm.get("canonical_name") or lm.get("raw_name") or ""
                        canon = candidate_categories(claimed, allow_list)
                        if not canon:
                            continue  # off-allow-list, not auto-verifiable
                        hit = canon & visible_set
                        item = {
                            "run_id": run_id, "split": split, "episode_id": eid,
                            "step_id": s.get("step_id"), "rgb": rgb,
                        }
                        if hit:
                            cat = sorted(hit)[0]  # deterministic pick
                            box = crop_bbox_from_mask(gt_masks[cat][0], pad_frac)
                            if box is None:
                                continue
                            cw, ch = box[2] - box[0], box[3] - box[1]
                            item.update(category=cat, ground_truth="real",
                                       crop_type="mask", box=box, crop_w=cw, crop_h=ch,
                                       small_crop=(cw < MIN_CROP_SIDE_PX or ch < MIN_CROP_SIDE_PX))
                            real.append(item)
                        else:
                            cat = sorted(canon)[0]
                            box = crop_bbox_from_hint(lm.get("spatial_hint"), shape, pad_frac)
                            cw, ch = box[2] - box[0], box[3] - box[1]
                            item.update(category=cat, ground_truth="hallucinated",
                                       crop_type="hint", box=box, crop_w=cw, crop_h=ch,
                                       small_crop=(cw < MIN_CROP_SIDE_PX or ch < MIN_CROP_SIDE_PX))
                            halluc.append(item)
        finally:
            env.close()
    return real, halluc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_id")
    ap.add_argument("split", nargs="+")
    ap.add_argument("--pad-frac", type=float, default=DEFAULT_PAD_FRAC)
    ap.add_argument("--smoke", type=int, default=None,
                    help="total sample size for a quick eyeball check (split ~evenly real/halluc)")
    ap.add_argument("--n-real", type=int, default=50)
    ap.add_argument("--n-halluc", type=int, default=50)
    args = ap.parse_args()

    allow_list = rollout.load_allow_list()
    model = get_perceiver_model(args.run_id)
    print("perceiver model for recheck: {}".format(model))
    print("pad_frac: {}".format(args.pad_frac))

    print("building candidate pool (replay only, zero API calls) ...")
    real_pool, halluc_pool = build_candidate_pool(args.run_id, args.split, allow_list, args.pad_frac)
    print("pool: {} real, {} hallucinated claimed landmarks found".format(
        len(real_pool), len(halluc_pool)))

    if args.smoke:
        n_real = min(args.smoke // 2, len(real_pool))
        n_halluc = min(args.smoke - n_real, len(halluc_pool))
    else:
        n_real = min(args.n_real, len(real_pool))
        n_halluc = min(args.n_halluc, len(halluc_pool))

    real_sample = diverse_sample(real_pool, n_real)
    halluc_sample = diverse_sample(halluc_pool, n_halluc)
    sample = real_sample + halluc_sample
    print()
    print("real sample spans {} distinct episodes, {} distinct categories".format(
        len({it["episode_id"] for it in real_sample}), len({it["category"] for it in real_sample})))
    print("halluc sample spans {} distinct episodes, {} distinct categories".format(
        len({it["episode_id"] for it in halluc_sample}), len({it["category"] for it in halluc_sample})))
    n_small_real = sum(1 for it in real_sample if it["small_crop"])
    if n_small_real:
        print("WARNING: {}/{} real-landmark crops are SMALL (<{}px on a side) -- "
             "recall on these is at risk of being a blur artifact, not a real result".format(
             n_small_real, len(real_sample), MIN_CROP_SIDE_PX))
    print()
    print("=== sample: {} real + {} hallucinated = {} API calls ===".format(
        n_real, n_halluc, len(sample)))
    print("(cost: check current DashScope per-call pricing for '{}' on your console -- "
         "not fabricating a $ estimate here; this is {} vision calls at 384x384, "
         "~100 max_tokens output each)".format(model, len(sample)))
    if not args.smoke:
        confirm = input("Proceed with {} live API calls? [y/N] ".format(len(sample))).strip().lower()
        if confirm != "y":
            print("Aborted -- no API calls made.")
            return

    client = _client()
    rows = []
    for i, item in enumerate(sample):
        b64 = encode_crop(item["rgb"], item["box"])
        if b64 is None:
            continue
        ans, conf, raw = recheck_crop(client, model, b64, item["category"])
        correct = (ans == "yes") if item["ground_truth"] == "real" else (ans == "no")
        row = {
            "landmark_category": item["category"], "ground_truth": item["ground_truth"],
            "crop_type": item["crop_type"], "crop_w_px": item["crop_w"], "crop_h_px": item["crop_h"],
            "small_crop": item["small_crop"], "full_frame_claim": "yes",
            "crop_recheck_answer": ans, "confidence": conf, "correct": correct,
            "episode_id": item["episode_id"], "step_id": item["step_id"], "split": item["split"],
        }
        rows.append(row)
        if args.smoke:
            print("{:<12} {:<12} {:<6} crop={:>3}x{:<3}px{:<2} ep={:<6} full=yes  crop={:<4} correct={}".format(
                item["category"], item["ground_truth"], item["crop_type"],
                item["crop_w"], item["crop_h"], "!" if item["small_crop"] else "",
                item["episode_id"], str(ans), correct))
        time.sleep(0.05)

    os.makedirs(ANALYSIS_DIR, exist_ok=True)
    csv_path = os.path.join(ANALYSIS_DIR, "crop_recheck.csv")
    import csv as csv_mod
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv_mod.DictWriter(f, fieldnames=["landmark_category", "ground_truth", "crop_type",
                                              "crop_w_px", "crop_h_px", "small_crop",
                                              "full_frame_claim", "crop_recheck_answer",
                                              "confidence", "correct", "episode_id", "step_id", "split"])
        w.writeheader()
        for r in rows:
            w.writerow(r)
    print()
    print("CSV -> " + csv_path)

    real_rows = [r for r in rows if r["ground_truth"] == "real"]
    halluc_rows = [r for r in rows if r["ground_truth"] == "hallucinated"]

    def rate(rows_subset, ans):
        n = len(rows_subset)
        if n == 0:
            return None, 0
        k = sum(1 for r in rows_subset if r["crop_recheck_answer"] == ans)
        return k / n, n

    print()
    print("=== 2x2 summary ===")
    r_yes, r_n = rate(real_rows, "yes")
    r_no, _ = rate(real_rows, "no")
    h_yes, h_n = rate(halluc_rows, "yes")
    h_no, _ = rate(halluc_rows, "no")
    print("{:<14} {:>8} {:>10} {:>10}".format("ground_truth", "n", "crop=yes", "crop=no"))
    print("{:<14} {:>8} {:>9.1%} {:>9.1%}".format("real", r_n, r_yes or 0, r_no or 0))
    print("{:<14} {:>8} {:>9.1%} {:>9.1%}".format("hallucinated", h_n, h_yes or 0, h_no or 0))
    print()
    print("hallucination_reduction (halluc -> crop says no): {}".format(
        "{:.1%}".format(h_no) if h_no is not None else "n/a"))
    print("recall_preservation     (real -> crop says yes)  : {}".format(
        "{:.1%}".format(r_yes) if r_yes is not None else "n/a"))


if __name__ == "__main__":
    main()
