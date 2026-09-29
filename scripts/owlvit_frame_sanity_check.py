"""
owlvit_frame_sanity_check.py -- one-off sanity check (NOT the full comparison
pipeline): run OWL-ViT on a handful of real replayed frames and print its
detections side by side with ground truth (from the same teleport-replay
machinery as measure_perception_miss.py) and the VLM perceiver's own logged
claims for that exact frame. Read-only, zero API calls, zero training.

  KMP_DUPLICATE_LIB_OK=TRUE python scripts/owlvit_frame_sanity_check.py <run_id> <split> [n_frames]
"""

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
from transformers import OwlViTProcessor, OwlViTForObjectDetection  # noqa: E402

from vln_grounding import rollout  # noqa: E402
import measure_perception_miss as pm  # noqa: E402


def teleport_and_observe_with_rgb(env, position, heading_deg):
    import habitat_sim
    import math
    from habitat_sim.utils.common import quat_from_angle_axis

    agent = env.sim.get_agent(0)
    state = habitat_sim.AgentState()
    state.position = np.array(position, dtype=np.float32)
    state.rotation = quat_from_angle_axis(math.radians(heading_deg), np.array([0.0, 1.0, 0.0]))
    agent.set_state(state, reset_sensors=True)

    raw = env.sim.get_sensor_observations()
    sem = np.asarray(raw["semantic"])
    if sem.ndim == 3:
        sem = sem[..., 0]
    depth = np.asarray(raw["depth"]).astype(np.float32)
    if depth.ndim == 3:
        depth = depth[..., 0]
    depth = depth / pm.MAX_DEPTH_M
    rgb = np.asarray(raw["rgb"])[..., :3]  # drop alpha if present
    return sem, depth, rgb


def main():
    run_id = sys.argv[1]
    split = sys.argv[2]
    n_frames = int(sys.argv[3]) if len(sys.argv) > 3 else 5

    allow_list = rollout.load_allow_list()
    print("allow_list:", sorted(allow_list))

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    print("loading owlvit-base-patch32 on {} ...".format(device))
    processor = OwlViTProcessor.from_pretrained("google/owlvit-base-patch32")
    model = OwlViTForObjectDetection.from_pretrained("google/owlvit-base-patch32").to(device)
    model.eval()
    queries = [["a photo of a {}".format(c) for c in sorted(allow_list)]]

    traces_path = os.path.join(_PROJECT_ROOT, "outputs", run_id, split, "traces.jsonl")
    if not os.path.exists(traces_path):
        traces_path = os.path.join(_PROJECT_ROOT, "outputs", run_id, split, "traces.json")
    steps = pm.M.load_steps(traces_path)
    by_episode = defaultdict(list)
    for s in steps:
        by_episode[str(s["episode_id"])].append(s)
    for eid in by_episode:
        by_episode[eid].sort(key=lambda s: s.get("step_id", 0))

    env = rollout.build_env(split, max_steps=60, verify=True)
    found_n = 0
    id2name_cache = {}
    try:
        for eid, ep_steps in by_episode.items():
            if found_n >= n_frames:
                break
            env.reset()
            while str(env.current_episode.episode_id) != eid:
                env.reset()
            scene_id = str(env.current_episode.scene_id)
            if scene_id not in id2name_cache:
                id2name_cache[scene_id] = pm.build_id2name(env.sim.semantic_scene, key="index")
            id2name = id2name_cache[scene_id]

            for s in ep_steps:
                if found_n >= n_frames:
                    break
                if (s.get("loop_break") or {}).get("loop_break_fired"):
                    continue
                pose = s.get("agent_pose") or {}
                if pose.get("position") is None:
                    continue

                sem, depth, rgb = teleport_and_observe_with_rgb(env, pose["position"], pose["heading_deg"])
                visible = pm.visible_instance_table(sem, depth, id2name, allow_list)
                gt_cats = sorted({n for v in visible for n in v["canonical_names"]})
                if not gt_cats:
                    continue  # skip empty-ground-truth frames -- not informative for this check

                found_n += 1
                vlm_landmarks = [(lm.get("canonical_name") or lm.get("raw_name"))
                                for lm in (s.get("perceiver") or {}).get("landmarks", []) or []]

                img = Image.fromarray(rgb.astype(np.uint8))
                inputs = processor(text=queries, images=img, return_tensors="pt").to(device)
                with torch.no_grad():
                    outputs = model(**inputs)
                target_sizes = torch.tensor([img.size[::-1]]).to(device)
                results = processor.post_process_object_detection(
                    outputs, threshold=0.05, target_sizes=target_sizes)[0]

                sorted_cats = sorted(allow_list)
                dets = []
                for score, label_idx in zip(results["scores"].tolist(), results["labels"].tolist()):
                    dets.append((sorted_cats[label_idx], round(score, 3)))
                dets.sort(key=lambda x: -x[1])

                print("--- episode {} step {} ---".format(eid, s["step_id"]))
                print("  ground truth (>=0.5% pixels): {}".format(gt_cats))
                print("  VLM perceiver claimed        : {}".format(vlm_landmarks))
                print("  OWL-ViT top detections (score>=0.05): {}".format(dets[:10]))
                print()
    finally:
        env.close()


if __name__ == "__main__":
    main()
