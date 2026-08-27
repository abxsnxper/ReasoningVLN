"""
check_assets.py -- run this before trusting a real run. Consolidates what
used to be three separate ad-hoc scripts (habitat-lab/check_qwencloud.py,
habitat-lab/probe_semantics.py, scripts/scan_categories.py) into one
"is everything actually wired up correctly" sanity pass:

  1. DASHSCOPE_API_KEY is set.
  2. habitat-lab/ data files (R2R dataset, scenes) are reachable.
  3. The semantic sensor's id->category keying is correct (rotates the agent
     a full circle, picks the richest frame, prints both keyings' names so
     you can confirm which one looks sensible -- pass --sem-key accordingly).
  4. configs/verifier_v1.yaml's landmark_categories are real categories that
     actually appear somewhere in the split you're about to run (a fresh,
     multi-scene version of the old dump_categories.py/scan_categories.py).
  5. The model you're about to use as a VISION model actually reads images
     (not just a text-only model id that silently ignores the frame).

  python scripts/check_assets.py --split val_unseen --model qwen3-vl-plus
"""

import argparse
import os
import sys
from collections import Counter

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(_PROJECT_ROOT, "src"))
sys.path.insert(0, _PROJECT_ROOT)
os.chdir(os.path.join(_PROJECT_ROOT, "habitat-lab"))

import numpy as np

from vln_grounding.vlm_client import VLMClient
from vln_grounding.semantic_support import build_id2name
from vln_grounding import rollout


def check_api_key():
    print("\n=== 1. DASHSCOPE_API_KEY ===")
    key = os.environ.get("DASHSCOPE_API_KEY", "").strip()
    if key:
        print("OK -- set ({} chars)".format(len(key)))
    else:
        print("FAIL -- not set. export DASHSCOPE_API_KEY=sk-... (or add to habitat-lab/.env)")
    return bool(key)


def check_data_files():
    print("\n=== 2. habitat-lab data files ===")
    ok = True
    for p in ("data/datasets/vln/mp3d/r2r/v1/val_seen/val_seen.json.gz",
             "data/datasets/vln/mp3d/r2r/v1/val_unseen/val_unseen.json.gz",
             "data/scene_datasets/", "allow_list.json"):
        exists = os.path.exists(p)
        print(("OK  " if exists else "MISS"), p)
        ok = ok and exists
    return ok


def check_semantic_keying(split: str, turns: int = 24):
    print("\n=== 3. semantic sensor id->category keying ===")
    env = rollout.build_env(split, 300, verify=True)
    try:
        obs = env.reset()
        if "semantic" not in obs:
            print("FAIL -- semantic sensor not enabled (build_env_with_semantics failed)")
            return None
        scene = env.sim.semantic_scene
        id2name_idx = build_id2name(scene, key="index")
        id2name_suf = build_id2name(scene, key="id_suffix")

        space = env.action_space
        keys = list(space.spaces.keys()) if hasattr(space, "spaces") else list(space)
        turn = next((k for k in keys if "turn_right" in k.lower()), keys[0])

        best, best_n = None, -1
        for t in range(turns):
            sem = np.asarray(obs["semantic"])
            if sem.ndim == 3:
                sem = sem[..., 0]
            ids = Counter(sem.flatten().tolist())
            if len(ids) > best_n:
                best_n, best = len(ids), (t, ids)
            obs = env.step(turn)

        t, ids = best
        print("richest frame at turn {} ({} unique ids)".format(t, len(ids)))
        idx_hits = suf_hits = 0
        for i, _ in ids.most_common(15):
            ni, ns = id2name_idx.get(i, "<none>"), id2name_suf.get(i, "<none>")
            idx_hits += 1 if ni not in ("", "<none>", None) else 0
            suf_hits += 1 if ns not in ("", "<none>", None) else 0
            print("  id {:>5}  index={:<16} id_suffix={:<16}".format(i, repr(ni), repr(ns)))
        print("named: index={}/{}  id_suffix={}/{}".format(
            idx_hits, min(len(ids), 15), suf_hits, min(len(ids), 15)))
        return "index" if idx_hits >= suf_hits else "id_suffix"
    finally:
        env.close()


def check_category_coverage(split: str, episodes: int = 5):
    print("\n=== 4. landmark_categories coverage across scenes ===")
    allow_list = rollout.load_allow_list()
    print("configured landmark_categories:", sorted(allow_list) if allow_list else None)
    env = rollout.build_env(split, 60, verify=True)
    try:
        seen_scenes = set()
        all_cats = set()
        for i in range(min(episodes, len(env.episodes))):
            env.reset()
            sid = str(getattr(env.current_episode, "scene_id", "?"))
            if sid in seen_scenes:
                continue
            seen_scenes.add(sid)
            id2name = build_id2name(env.sim.semantic_scene, key="index")
            all_cats |= {n for n in id2name.values() if n}
        covered = sorted((allow_list or set()) & all_cats)
        missing = sorted((allow_list or set()) - all_cats)
        print("{} scene(s) scanned: {}/{} configured categories present, missing: {}".format(
            len(seen_scenes), len(covered), len(allow_list or []), missing or "none"))
    finally:
        env.close()


def check_vision(model: str):
    print("\n=== 5. vision capability: {} ===".format(model))
    client = VLMClient(model=model, condition="V0", enable_thinking=False)
    img = np.zeros((256, 256, 3), np.uint8)
    img[:, :128] = [255, 0, 0]   # red LEFT
    img[:, 128:] = [0, 0, 255]   # blue RIGHT
    r = client.act(img, "describe what colors you see, left and right", 0, 60, [], False)
    txt = (r.raw_text or "").lower()
    sees_colors = ("red" in txt and "blue" in txt)
    print("parse_ok:", r.parse_ok, "| raw (first 300 chars):", (r.raw_text or "")[:300])
    print("VERDICT:", "PASS -- reads the image" if sees_colors else
         "SUSPECT -- doesn't clearly describe red/blue; check raw above")
    return sees_colors


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="val_unseen", choices=["val_seen", "val_unseen"])
    ap.add_argument("--model", default="qwen3-vl-plus", help="vision model to probe in check 5")
    ap.add_argument("--skip-vision", action="store_true", help="skip check 5 (no API call)")
    args = ap.parse_args()

    ok_key = check_api_key()
    ok_data = check_data_files()
    sem_key = check_semantic_keying(args.split)
    check_category_coverage(args.split)
    if not args.skip_vision and ok_key:
        check_vision(args.model)

    print("\n=== summary ===")
    print("DASHSCOPE_API_KEY:", "OK" if ok_key else "FAIL")
    print("data files:", "OK" if ok_data else "FAIL")
    print("recommended --sem-key:", sem_key or "<could not determine>")
    print("\nRun scripts/run_vln.py with --sem-key {} once you've reviewed the above."
         .format(sem_key or "index"))


if __name__ == "__main__":
    main()
