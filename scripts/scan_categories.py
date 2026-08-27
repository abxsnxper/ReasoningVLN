"""
scripts/scan_categories.py -- union the real MP3D semantic category set across
MULTIPLE scenes (not just the one scene dump_categories.py happens to sample),
so allow_list.json can be reviewed/expanded against real ground truth instead
of guessing category names.

Read-only: does not write allow_list.json itself (dump_categories.py already
owns that file). Prints the unioned category list and, for reference, which
of those categories dump_categories.py's SYNONYMS dict already knows how to
map to -- i.e. candidates you could add to allow_list.json after review.

  python scripts/scan_categories.py --split val_unseen --episodes 40
"""

import argparse
import json
import os
import sys

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _PROJECT_ROOT)
os.chdir(os.path.join(_PROJECT_ROOT, "habitat-lab"))  # same convention as run_vln.py

from semantic_env import build_env_with_semantics  # noqa: E402
from semantic_support import build_id2name, SYNONYMS  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", default="val_unseen", choices=["val_seen", "val_unseen"])
    ap.add_argument("--episodes", type=int, default=40)
    ap.add_argument("--max-steps", type=int, default=60)
    ap.add_argument("--sem-key", default="index", choices=["index", "id_suffix"])
    args = ap.parse_args()

    env = build_env_with_semantics(args.split, args.max_steps)
    total = min(args.episodes, len(env.episodes))

    all_cats = set()
    seen_scenes = set()
    per_scene = {}

    try:
        for i in range(total):
            obs = env.reset()
            scene_id = str(getattr(env.current_episode, "scene_id", "?"))
            if scene_id in seen_scenes:
                continue  # same building already scanned via an earlier episode
            seen_scenes.add(scene_id)

            id2name = build_id2name(env.sim.semantic_scene, key=args.sem_key)
            cats = sorted({n for n in id2name.values() if n})
            per_scene[scene_id] = cats
            all_cats |= set(cats)
            print("[{}/{}] scene={} -> {} categories".format(
                i + 1, total, os.path.basename(scene_id), len(cats)))
    finally:
        env.close()

    all_cats = sorted(all_cats)
    print("\n=== {} distinct scenes scanned, {} distinct categories total ===".format(
        len(seen_scenes), len(all_cats)))
    print(all_cats)

    known = set()
    for vals in SYNONYMS.values():
        known |= vals
    mappable = sorted(c for c in all_cats if c in known)
    print("\n=== categories with an existing SYNONYMS entry ({}) ===".format(len(mappable)))
    print(mappable)

    current_allow = set(json.load(open("allow_list.json"))) if os.path.exists("allow_list.json") else set()
    new_candidates = sorted(c for c in mappable if c not in current_allow)
    print("\n=== mappable categories NOT currently in allow_list.json ({}) ===".format(
        len(new_candidates)))
    print(new_candidates)

    out_path = os.path.join(_PROJECT_ROOT, "scripts", "category_scan_{}.json".format(args.split))
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({"scenes_scanned": len(seen_scenes), "all_categories": all_cats,
                  "mappable": mappable, "new_candidates": new_candidates,
                  "per_scene": per_scene}, f, indent=2)
    print("\nWrote {}".format(out_path))


if __name__ == "__main__":
    main()
