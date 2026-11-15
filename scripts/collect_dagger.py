"""
collect_dagger.py -- one DAgger iteration for the fine-tuned 4B reasoner (reasoner_ft).
R2R-CE TRAIN episodes only. At every step the agent sees the exact eval prompt (ground-truth
perception, --region-line, --progress-memory, "Current step: t/150"); the model's action is
recorded, the EXPERT action from that pose is recorded as the label (ShortestPathFollower, goal
radius 0.5 m -- same settings as scripts/build_reasoner_sft_dataset.py), and a seeded coin decides
who acts: expert with probability BETA, else the model. Loop-breakers are not used (so mid-spin
states are recorded); episodes are capped at MAX_STEPS. Every visited state is kept (blocked
forward moves are flagged, not dropped). The unannotated-area episode filter is applied at
aggregation time, as in the original build.

Episodes: the 9 episodes of the one train scene the original build never used, then train episodes
the original build never used, seeded order. Asserted: no val_unseen (incl. multiscene) scene.

  python scripts/collect_dagger.py --n-episodes 400 --shard 0 --n-shards 4      (one worker)
"""
import argparse
import gzip
import json
import os
import random
import sys
import time

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(_PROJECT_ROOT, "src"))
import build_reasoner_sft_dataset as SFT  # noqa: E402  (chdirs into habitat-lab; prompt/label helpers)

import numpy as np  # noqa: E402
from vln_grounding import rollout  # noqa: E402
from vln_grounding.semantic_support import build_id2name, region_at  # noqa: E402
from vln_grounding.verifier import GroundTruthPerceiver  # noqa: E402
from vln_grounding.vlm_client import (_client, _create_chat_completion, _extract_json,  # noqa: E402
                                      normalise_action)

MODEL, BETA, MAX_STEPS, SEED = "reasoner_ft", 0.5, 60, 0
OUT_DIR = os.path.join(_PROJECT_ROOT, "data", "reasoner_dagger", "collected")


def episode_order(env):
    meta = json.load(open(os.path.join(SFT.OUT_DIR, "raw_pool_meta.json")))
    used = {r["episode_id"] for r in meta["reached"]}
    used_sc = {r["scene"] for r in meta["reached"]}
    cand = [e for e in env.episodes if str(e.episode_id) not in used]
    rng = random.Random(SEED)
    rng.shuffle(cand)
    cand.sort(key=lambda e: SFT.scene_name(e) in used_sc)  # stable: unused-scene episodes first
    return cand


def model_action(client, messages):
    raw = ""
    try:
        resp = _create_chat_completion(client, timeout=60.0, max_retries=2, model=MODEL, temperature=0,
                                       max_tokens=200, messages=messages[:2])
        raw = resp.choices[0].message.content or ""
    except Exception as exc:  # noqa: BLE001
        raw = "api_error: " + str(exc)[:150]
    obj = _extract_json(raw) or {}
    act, valid = normalise_action(obj.get("action"))
    ok = bool(obj.get("action")) and valid
    return (act if ok else None), raw


def collect(episodes, shard, out_path, log):
    flags = {"region": True, "memory": True}
    gt, allow, id2name_cache = GroundTruthPerceiver(), rollout.load_allow_list(), {}
    client = _client("wenxiao")
    rng = random.Random(SEED * 1000 + shard)
    t0, n_states = time.time(), 0
    with gzip.open(out_path, "at", encoding="utf-8") as fh:
        for k, ep in enumerate(episodes, 1):
            assert SFT.scene_name(ep) not in SFT.FORBIDDEN_SCENES, SFT.scene_name(ep)
            rollout.load_episode(SFT_env[0], ep)
            env = SFT_env[0]
            id2name = id2name_cache.setdefault(SFT.scene_name(ep), build_id2name(env.sim.semantic_scene, key="index"))
            follower = SFT.follower_for(env)
            goal = ep.goals[0].position
            history, trail, end = [], [], "cap"
            for t in range(MAX_STEPS):
                raw_obs = env.sim.get_sensor_observations()
                sem, depth = SFT._sem_depth(raw_obs)
                lms = gt.perceive(None, sem, depth, id2name, allow).landmarks
                pos = env.sim.get_agent(0).get_state().position
                dtg = env.get_metrics()["distance_to_goal"]
                region = region_at(env.sim.semantic_scene.regions, pos)[0]
                a_exp = SFT.next_action(follower, goal)
                if a_exp is None:
                    end = "expert_cannot_plan"
                    break
                label = SFT.ACTIONS[int(a_exp)]
                ex = SFT.make_example("C_dagger", MODEL, ep, t, dtg, label, ep.instruction.instruction_text,
                                      history, trail, lms, region, flags, sem, depth)
                a_mod, raw = model_action(client, ex["messages"])
                acted = "expert" if rng.random() < BETA else "model"
                executed = label if acted == "expert" else (a_mod or "turn_right")  # invalid model output: rollout fallback
                ex.update({"model_action": a_mod, "model_raw": raw[:200], "acted": acted, "executed": executed,
                           "beta": BETA, "seed": SEED, "shard": shard})
                trail.append((t, lms))
                if executed == "stop":
                    ex["blocked"] = False
                    fh.write(json.dumps(ex, ensure_ascii=False) + "\n")
                    n_states += 1
                    end = "stop_by_" + acted
                    break
                env.step({v: k for k, v in SFT.ACTIONS.items()}[executed])
                moved = float(np.linalg.norm(np.array(env.sim.get_agent(0).get_state().position) - np.array(pos)))
                ex["blocked"] = executed == "move_forward" and moved < SFT.BLOCKED_M
                fh.write(json.dumps(ex, ensure_ascii=False) + "\n")
                n_states += 1
                history.append(executed)
            fh.flush()
            final = env.get_metrics()["distance_to_goal"]
            log.write(json.dumps({"episode_id": str(ep.episode_id), "scene": SFT.scene_name(ep), "steps": len(history) + (end.startswith("stop")),
                                  "end": end, "final_dtg": round(float(final), 3), "start_geodesic": round(float(ep.info["geodesic_distance"]), 3),
                                  "elapsed_s": round(time.time() - t0, 1), "states_so_far": n_states}) + "\n")
            log.flush()


SFT_env = [None]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-episodes", type=int, default=400)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--n-shards", type=int, default=1)
    a = ap.parse_args()
    os.makedirs(OUT_DIR, exist_ok=True)
    env = rollout.build_env("train", MAX_STEPS + 10, verify=True)
    SFT_env[0] = env
    import glob
    done = {json.loads(l)["episode_id"] for f in glob.glob(os.path.join(OUT_DIR, "shard*_episodes.jsonl")) for l in open(f)}
    eps = [e for e in episode_order(env)[:a.n_episodes] if str(e.episode_id) not in done]  # resume: skip finished episodes
    mine = [e for i, e in enumerate(eps) if i % a.n_shards == a.shard]
    mine.sort(key=lambda e: e.scene_id)  # group by scene: fewer reloads
    out = os.path.join(OUT_DIR, "shard{}.jsonl.gz".format(a.shard))
    with open(os.path.join(OUT_DIR, "shard{}_episodes.jsonl".format(a.shard)), "a") as log:
        collect(mine, a.shard, out, log)
    env.close()


if __name__ == "__main__":
    main()
