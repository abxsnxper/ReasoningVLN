"""
Generates the frozen episode-ID manifests under manifests/ from the live R2R
episode iterator, so every run (smoke/dev/final) uses the exact same episode
set from here on, instead of "first N episodes of whatever the iterator
currently returns."

  python scripts/build_manifest.py

Writes manifests/smoke_5.json (5, val_unseen), manifests/dev_20.json (20,
val_unseen), manifests/final_80.json (40 val_seen + 40 val_unseen -- mirrors
the two 40-episode comparisons already run this session). Each manifest is
a JSON list of {"episode_id": ..., "split": ...} objects, consumed by
scripts/run_vln.py's --manifest flag.
"""

import json
import os
import sys

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(_PROJECT_ROOT, "src"))
sys.path.insert(0, _PROJECT_ROOT)
os.chdir(os.path.join(_PROJECT_ROOT, "habitat-lab"))

from vln_grounding import rollout  # noqa: E402


def episode_ids(split: str, n: int):
    env = rollout.build_env(split, max_steps=60, verify=False)  # no semantic sensor needed
    try:
        n = min(n, len(env.episodes))
        ids = []
        for _ in range(n):
            env.reset()
            ids.append(str(env.current_episode.episode_id))
        return ids
    finally:
        env.close()


def write_manifest(path: str, entries):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(entries, f, indent=2)
    print("wrote {} ({} episodes)".format(path, len(entries)))


def main():
    manifests_dir = os.path.join(_PROJECT_ROOT, "manifests")

    smoke_ids = episode_ids("val_unseen", 5)
    write_manifest(os.path.join(manifests_dir, "smoke_5.json"),
                   [{"episode_id": e, "split": "val_unseen"} for e in smoke_ids])

    dev_ids = episode_ids("val_unseen", 20)
    write_manifest(os.path.join(manifests_dir, "dev_20.json"),
                   [{"episode_id": e, "split": "val_unseen"} for e in dev_ids])

    final_seen = episode_ids("val_seen", 40)
    final_unseen = episode_ids("val_unseen", 40)
    write_manifest(os.path.join(manifests_dir, "final_80.json"),
                   [{"episode_id": e, "split": "val_seen"} for e in final_seen] +
                   [{"episode_id": e, "split": "val_unseen"} for e in final_unseen])


if __name__ == "__main__":
    main()
