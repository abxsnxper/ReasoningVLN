"""
make_multiscene_manifest.py -- val_unseen manifest spread across scenes.

The default seed-100 draw of 40 val_unseen episodes is all one scene
(x8F5xyUWy9e) where every perceiver scores 0/40, so SR can't separate
anything. This samples N episodes per scene (fixed seed) instead.

  python scripts/make_multiscene_manifest.py            # 4/scene -> manifests/unseen_multiscene_44.json
  python scripts/make_multiscene_manifest.py --per-scene 3
"""

import argparse
import gzip
import json
import os
import random
from collections import defaultdict

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# same file run_vln.py loads (configs/vln/r2r_grounding.yaml data_path_template)
DATA = os.path.join(_ROOT, "habitat-lab", "data", "datasets", "vln", "mp3d", "r2r", "v1",
                    "val_unseen", "val_unseen.json.gz")

ap = argparse.ArgumentParser()
ap.add_argument("--per-scene", type=int, default=4)
ap.add_argument("--seed", type=int, default=100)
args = ap.parse_args()

by_scene = defaultdict(list)
for e in json.load(gzip.open(DATA))["episodes"]:
    by_scene[e["scene_id"].split("/")[-2]].append(str(e["episode_id"]))

rng = random.Random(args.seed)
manifest = []
for scene in sorted(by_scene):
    for eid in rng.sample(sorted(by_scene[scene]), min(args.per_scene, len(by_scene[scene]))):
        manifest.append({"episode_id": eid, "split": "val_unseen", "scene": scene})

assert len({m["scene"] for m in manifest}) == len(by_scene)
out = os.path.join(_ROOT, "manifests", "unseen_multiscene_{}.json".format(len(manifest)))
json.dump(manifest, open(out, "w"), indent=1)
print("wrote {} episodes across {} scenes -> {}".format(len(manifest), len(by_scene), out))
