"""
build_reasoner_sft_dataset.py -- supervised data to fine-tune a Qwen3-VL-4B as
the V6 REASONER (text-only, image-blind; same role as qwen3-vl-plus). Step 1 of
exp/reasoner-sft: builds the dataset only, no training.

Input  = exactly the V6 reasoner prompt (REASONER_SYSTEM_V6 + REASONER_TEMPLATE_V6
         via build_reasoner_prompt_v6/format_handoff) with ground-truth perception
         (verifier.GroundTruthPerceiver), plus -- each behind its own flag, same
         flags as run_vln.py -- the --region-line note and the --progress-memory block.
Output = {"action": "<move_forward|turn_left|turn_right|stop>"} only. This reasoner
         emits no evidence trace, so the trace-based grounding/faithfulness metrics
         (LSR, ILA, UAR, judge labels) do not apply to it.

Expert labels: habitat ShortestPathFollower toward the episode goal, VLN-CE action
space (forward 0.25 m, turn 15 deg -- the vln_r2r task config), GOAL_RADIUS = 0.5 m:
the label is STOP once the follower is within 0.5 m of the goal (stricter than the
3 m success radius). stop_on_error=False: if the follower can't plan, the pose is
SKIPPED (the default would emit a false STOP).

Sources (no evaluation data):
  A on-route : R2R-CE TRAIN episodes, expert rolled out from the start (forward
               steps blocked by a collision -- moved < 5 cm -- are dropped).
  B off-route: logged poses of existing complete V6/V6.1 runs on val_seen; label =
               expert action from that pose; memory rebuilt from that run's own
               action history. NOTE: this uses val_seen episodes, so val_seen results
               for a model trained on this data are not clean held-out numbers.
Asserted: no scene from val_unseen (which includes val_unseen_multiscene) is used.

  python scripts/build_reasoner_sft_dataset.py --smoke
  python scripts/build_reasoner_sft_dataset.py            # 2500 train episodes (saves raw_pool.jsonl.gz)
  python scripts/build_reasoner_sft_dataset.py --rebalance   # re-balance from the saved raw pool, no rebuild
"""
import argparse
import gzip
import json
import os
import random
import sys
from collections import Counter, defaultdict

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(_PROJECT_ROOT, "src"))
import measure_perception_miss as pm  # noqa: E402  (chdirs into habitat-lab; replay helpers)

import numpy as np  # noqa: E402
from vln_grounding import metrics as M, rollout  # noqa: E402
from vln_grounding import prompt_builder as pb  # noqa: E402
from vln_grounding.semantic_support import build_id2name, region_at  # noqa: E402
from vln_grounding.verifier import GroundTruthPerceiver  # noqa: E402

OUT_DIR = os.path.join(_PROJECT_ROOT, "data", "reasoner_sft")
GOAL_RADIUS = 0.5          # follower STOP radius (m)
PROMPT_MAX_STEPS = 150     # "Current step: t/150" -- matches the 150-step evaluation budget
MAX_EXPERT_STEPS = 150
BLOCKED_M = 0.05
SEED = 0
ACTIONS = {0: "stop", 1: "move_forward", 2: "turn_left", 3: "turn_right"}
VALSEEN_RUNS = ["v6_qwen3vlplus_seed100_percqwen3vl30ba3b", "v6_qwen3vlplus_seed100_percqwen3vl4b",
                "v6_qwen3vlplus_seed100_percqwen3vl8b", "v6_qwen3vlplus_seed100_percqwen3vlplus",
                "v6_qwen38max_seed100_percqwen3vlflash", "v6_1_qwen3vlplus_seed100_percqwen3vlflash"]
TARGET_MIX = {"stop": 0.15, "move_forward": 0.45, "turns": 0.40}


def scenes_of(split):
    path = os.path.join("data", "datasets", "vln", "mp3d", "r2r", "v1", split, "{}.json.gz".format(split))
    return {e["scene_id"].split("/")[-2] for e in json.load(gzip.open(path))["episodes"]}


FORBIDDEN_SCENES = scenes_of("val_unseen")  # val_unseen_multiscene episodes are val_unseen episodes


def scene_name(ep):
    return ep.scene_id.split("/")[-1].split(".")[0]


def make_example(source, run, ep, step, dtg, label, instruction, history, trail, landmarks, region, flags, sem, depth):
    memory = pb.format_progress_memory(trail, history) if flags["memory"] else ""
    region_note = pb.format_region_note(region) if flags["region"] else ""
    user = pb.build_reasoner_prompt_v6(instruction, step, PROMPT_MAX_STEPS, history, False, landmarks, False,
                                       "text_list", memory_note=memory, region_note=region_note)
    messages = [{"role": "system", "content": pb.REASONER_SYSTEM_V6},
                {"role": "user", "content": user},
                {"role": "assistant", "content": json.dumps({"action": label})}]
    pb.assert_no_image_content(messages)
    return {"source": source, "run": run, "scene": scene_name(ep), "episode_id": str(ep.episode_id),
            "step": step, "dtg": round(float(dtg), 3), "label": label, "region": region,
            # blank-frame diagnostics: 1 semantic id = blank; depth tells wall contact from unannotated mesh
            "n_semantic_ids": int(np.unique(sem).size), "depth_median_m": round(float(np.median(depth)) * pm.MAX_DEPTH_M, 2),
            "blank_reason": blank_reason(sem, depth),
            "messages": messages}


WALL_CONTACT_M = 0.5        # blank frame with median depth below this = pressed against a surface
MAX_UNANNOTATED_FRAC = 0.5  # drop whole episodes with more unannotated-blank steps than this


def blank_reason(sem, depth):
    """none / wall_contact / unannotated: a blank semantic frame (one id) is wall contact if the
    median depth is < WALL_CONTACT_M, otherwise geometry the MP3D semantic mesh does not label."""
    if np.unique(sem).size > 1:
        return "none"
    return "wall_contact" if float(np.median(depth)) * pm.MAX_DEPTH_M < WALL_CONTACT_M else "unannotated"


def episode_filter(examples):
    """Drop episodes (source, run, episode) where > MAX_UNANNOTATED_FRAC of steps are unannotated-blank."""
    by = defaultdict(list)
    for x in examples:
        by[(x["source"], x["run"], x["episode_id"])].append(x)
    drop = {k for k, xs in by.items() if np.mean([x["blank_reason"] == "unannotated" for x in xs]) > MAX_UNANNOTATED_FRAC}
    return [x for x in examples if (x["source"], x["run"], x["episode_id"]) not in drop], drop


def next_action(follower, goal):
    """Expert action, or None when the follower can't plan from here (GreedyFollowerError is
    raised even with stop_on_error=False)."""
    from habitat_sim.errors import GreedyFollowerError
    try:
        return follower.get_next_action(goal)
    except GreedyFollowerError:
        return None


def follower_for(env):
    from habitat.tasks.nav.shortest_path_follower import ShortestPathFollower
    return ShortestPathFollower(env.sim, GOAL_RADIUS, return_one_hot=False, stop_on_error=False)


# --------------------------------------------------------------------------- #
# A: on-route expert rollouts on TRAIN
# --------------------------------------------------------------------------- #
def source_a(env, episodes, flags, log):
    gt, allow, id2name_cache = GroundTruthPerceiver(), rollout.load_allow_list(), {}
    out, reached = [], []
    for k, ep in enumerate(episodes, 1):
        assert scene_name(ep) not in FORBIDDEN_SCENES, scene_name(ep)
        rollout.load_episode(env, ep)
        obs = env.sim.get_sensor_observations()
        id2name = id2name_cache.setdefault(scene_name(ep), build_id2name(env.sim.semantic_scene, key="index"))
        follower = follower_for(env)
        goal = ep.goals[0].position
        instr = ep.instruction.instruction_text
        history, trail, stopped, planning_failed = [], [], False, False
        for t in range(MAX_EXPERT_STEPS):
            sem, depth = _sem_depth(obs)
            lms = gt.perceive(None, sem, depth, id2name, allow).landmarks
            pos = env.sim.get_agent(0).get_state().position
            dtg = env.get_metrics()["distance_to_goal"]
            region = region_at(env.sim.semantic_scene.regions, pos)[0]
            a = next_action(follower, goal)
            if a is None:
                planning_failed = True
                break  # follower can't plan from here: end this episode
            label = ACTIONS[int(a)]
            ex = make_example("A_on_route", "expert", ep, t, dtg, label, instr, history, trail, lms, region, flags,
                              sem, depth)
            trail.append((t, lms))
            if label == "stop":
                out.append(ex)
                stopped = True
                break
            obs_w = env.step(int(a))
            moved = float(np.linalg.norm(np.array(env.sim.get_agent(0).get_state().position) - np.array(pos)))
            if not (label == "move_forward" and moved < BLOCKED_M):
                out.append(ex)  # blocked forward steps are dropped
            history.append(label)
            obs = env.sim.get_sensor_observations()
        final = env.get_metrics()["distance_to_goal"]
        reached.append({"episode_id": str(ep.episode_id), "scene": scene_name(ep), "stopped": stopped,
                        "planning_failed": planning_failed,
                        "steps": len(history) + int(stopped), "final_dtg": round(float(final), 3),
                        "start_geodesic": round(float(ep.info["geodesic_distance"]), 3)})
        if log and k % 50 == 0:
            print("  A: {}/{} episodes, {} examples".format(k, len(episodes), len(out)))
    return out, reached


def _sem_depth(raw):
    """Raw sensor obs -> (semantic[H,W], depth in the rollout's metres/10 units)."""
    sem = np.asarray(raw["semantic"])
    sem = sem[..., 0] if sem.ndim == 3 else sem
    depth = np.asarray(raw["depth"]).astype(np.float32)
    depth = depth[..., 0] if depth.ndim == 3 else depth
    return sem, depth / pm.MAX_DEPTH_M


# --------------------------------------------------------------------------- #
# B: off-route poses from existing val_seen V6 runs
# --------------------------------------------------------------------------- #
def source_b(env, runs, flags, max_episodes=None, log=True):
    gt, allow, id2name_cache = GroundTruthPerceiver(), rollout.load_allow_list(), {}
    env_eps = {str(e.episode_id): e for e in env.episodes}
    out, skipped = [], Counter()
    jobs = []
    for run in runs:
        d = os.path.join(_PROJECT_ROOT, "outputs", run, "val_seen")
        eps = M.load_jsonl(os.path.join(d, "traces_episodes.jsonl"))
        tr = {(str(s["episode_id"]), s["step_id"]): s for s in M.load_steps(M.traces_for(os.path.join(d, "traces_episodes.jsonl")))}
        jobs += [(run, e, tr) for e in (eps[:max_episodes] if max_episodes else eps)]
    jobs.sort(key=lambda j: env_eps[str(j[1]["episode_id"])].scene_id)  # group by scene: fewer scene reloads
    for n, (run, e, tr) in enumerate(jobs, 1):
        if True:
            eid = str(e["episode_id"])
            ep = env_eps[eid]
            assert scene_name(ep) not in FORBIDDEN_SCENES, scene_name(ep)
            rollout.load_episode(env, ep)
            id2name = id2name_cache.setdefault(scene_name(ep), build_id2name(env.sim.semantic_scene, key="index"))
            follower = follower_for(env)
            history, trail = [], []
            for s in e["steps"]:
                pose = tr[(eid, s["step"])]["agent_pose"]
                sem, depth = pm._teleport_and_observe(env, pose["position"], pose["heading_deg"])
                lms = gt.perceive(None, sem, depth, id2name, allow).landmarks
                region = region_at(env.sim.semantic_scene.regions, pose["position"])[0]
                a = next_action(follower, ep.goals[0].position)
                if a is None:
                    skipped["follower_no_path"] += 1
                else:
                    out.append(make_example("B_off_route", run, ep, s["step"], s["distance_to_goal"], ACTIONS[int(a)],
                                            ep.instruction.instruction_text, history, trail, lms, region, flags,
                                            sem, depth))
                trail.append((s["step"], lms))
                history.append(s["action"])  # the RUN's own action, not the expert's
        if log and n % 25 == 0:
            print("  B: {}/{} run-episodes, {} examples so far".format(n, len(jobs), len(out)))
    return out, skipped


# --------------------------------------------------------------------------- #
# balance + split + write
# --------------------------------------------------------------------------- #
NEAR_CAP = 0.25          # near-goal (DTG <= 3 m) non-STOP steps: at most this share of the final set
OFF_ROUTE_SHARE = 0.15   # val_seen off-route steps: this share of the final set
RAW_POOL = os.path.join(OUT_DIR, "raw_pool.jsonl.gz")
RAW_META = os.path.join(OUT_DIR, "raw_pool_meta.json")


def balance(examples, rng):
    """All STOPs fix the total T = STOPs / 0.15. Then: near-goal non-STOP sampled up to NEAR_CAP*T;
    off-route far steps added until off-route is OFF_ROUTE_SHARE*T; on-route far steps fill each
    action class toward TARGET_MIX (forward 45%, turns 40%)."""
    near_goal = lambda x: x["dtg"] <= M.SUCCESS_RADIUS  # noqa: E731
    stops = [x for x in examples if x["label"] == "stop"]
    T = len(stops) / TARGET_MIX["stop"]
    nonstop = [x for x in examples if x["label"] != "stop"]
    near = [x for x in nonstop if near_goal(x)]
    rng.shuffle(near)
    keep = stops + near[:int(round(NEAR_CAP * T))]
    off = [x for x in nonstop if x["source"] == "B_off_route" and not near_goal(x)]
    rng.shuffle(off)
    keep += off[:max(0, int(round(OFF_ROUTE_SHARE * T)) - sum(x["source"] == "B_off_route" for x in keep))]
    for cls, labels in (("move_forward", ("move_forward",)), ("turns", ("turn_left", "turn_right"))):
        want = int(round(TARGET_MIX[cls] * T)) - sum(x["label"] in labels for x in keep)
        pool = [x for x in nonstop if x["source"] == "A_on_route" and not near_goal(x) and x["label"] in labels]
        rng.shuffle(pool)
        keep += pool[:max(0, want)]
    return keep


def balance_selfcheck():
    """Synthetic pool -> the final mix hits the targets when every pool is large enough."""
    rng, xs = random.Random(1), []
    for i in range(2000):
        xs.append({"label": "stop", "dtg": 0.3, "source": "A_on_route"})
    for src, n in (("A_on_route", 60000), ("B_off_route", 8000)):
        for i in range(n):
            xs.append({"label": rng.choice(["move_forward"] * 3 + ["turn_left", "turn_right"]),
                       "dtg": rng.uniform(0, 12), "source": src})
    out = balance(xs, random.Random(0))
    n = len(out)
    near = sum(x["dtg"] <= M.SUCCESS_RADIUS and x["label"] != "stop" for x in out) / n
    off = sum(x["source"] == "B_off_route" for x in out) / n
    st = sum(x["label"] == "stop" for x in out) / n
    fw = sum(x["label"] == "move_forward" for x in out) / n
    assert abs(st - 0.15) < 0.01 and abs(fw - 0.45) < 0.01 and near <= NEAR_CAP + 0.01 and abs(off - OFF_ROUTE_SHARE) < 0.01, \
        (st, fw, near, off)
    print("balance selfcheck ok: n={} stop {:.3f} forward {:.3f} near-goal non-stop {:.3f} off-route {:.3f}".format(
        n, st, fw, near, off))


def split_by_episode(examples, rng, val_frac=0.05):
    keys = sorted({(x["source"], x["run"], x["episode_id"]) for x in examples})
    rng.shuffle(keys)
    val = set(keys[:max(1, int(round(val_frac * len(keys))))])
    tr = [x for x in examples if (x["source"], x["run"], x["episode_id"]) not in val]
    va = [x for x in examples if (x["source"], x["run"], x["episode_id"]) in val]
    return tr, va


def token_lengths(examples):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-VL-8B-Instruct", local_files_only=True)
    return [len(tok.apply_chat_template(x["messages"], tokenize=True)) for x in examples]


def write_stats(raw, final, tr, va, reached, skipped, path, filtered=None, dropped=()):
    L = []
    say = L.append
    say("REASONER SFT DATASET (Qwen3-VL-4B as V6 reasoner; ground-truth perception + region line + progress memory)")
    say("expert: ShortestPathFollower, goal radius {} m; prompt max_steps {}; seed {}".format(GOAL_RADIUS, PROMPT_MAX_STEPS, SEED))
    rs = [r for r in reached]
    say("\nA expert rollouts: {} episodes, stopped within {} m: {}; follower planning failed: {}; final DTG median {:.2f} m".format(
        len(rs), GOAL_RADIUS, sum(r["stopped"] for r in rs), sum(r["planning_failed"] for r in rs),
        float(np.median([r["final_dtg"] for r in rs])) if rs else 0))
    say("B skipped poses: {}".format(dict(skipped)))
    say("episode filter: dropped {} episodes with > {:.0%} unannotated-blank steps ({})".format(
        len(dropped), MAX_UNANNOTATED_FRAC, dict(Counter(k[0] for k in dropped))))
    for name, xs in (("RAW (before episode filter)", raw), ("AFTER episode filter", filtered or []),
                     ("FINAL (balanced)", final), ("TRAIN", tr), ("VAL", va)):
        say("\n{}: {} examples".format(name, len(xs)))
        say("  by source: {}".format(dict(Counter(x["source"] for x in xs))))
        say("  by action: {}".format(dict(Counter(x["label"] for x in xs))))
        say("  near-goal (DTG <= 3 m): {}".format(sum(x["dtg"] <= M.SUCCESS_RADIUS for x in xs)))
        for src in sorted({x["source"] for x in xs}):
            sx = [x for x in xs if x["source"] == src]
            c = Counter(x["blank_reason"] for x in sx)
            say("  {} blank_reason: none {} / wall_contact {} / unannotated {} ({:.1%} unannotated)".format(
                src, c["none"], c["wall_contact"], c["unannotated"], c["unannotated"] / len(sx)))
        say("  scenes: {} ({})".format(len({x["scene"] for x in xs}),
                                      ", ".join("{} {}".format(s, n) for s, n in Counter(x["scene"] for x in xs).most_common())))
    n = len(final)
    say("\nFINAL MIX ({} examples; targets: stop 15 / forward 45 / turns 40 %, near-goal <= {:.0%}, off-route {:.0%})".format(
        n, NEAR_CAP, OFF_ROUTE_SHARE))
    act = Counter("turns" if x["label"] in ("turn_left", "turn_right") else x["label"] for x in final)
    say("  by action:   stop {:.1%} / forward {:.1%} / turns {:.1%}  (turn_left {}, turn_right {})".format(
        act["stop"] / n, act["move_forward"] / n, act["turns"] / n,
        sum(x["label"] == "turn_left" for x in final), sum(x["label"] == "turn_right" for x in final)))
    nr = sum(x["dtg"] <= M.SUCCESS_RADIUS for x in final)
    say("  near/far:    near-goal (DTG <= 3 m) {} ({:.1%}; of which STOP {}) / far {} ({:.1%})".format(
        nr, nr / n, sum(x["label"] == "stop" for x in final), n - nr, 1 - nr / n))
    off = sum(x["source"] == "B_off_route" for x in final)
    say("  on/off-route: on-route {} ({:.1%}) / off-route {} ({:.1%})".format(n - off, 1 - off / n, off, off / n))
    say("  cross-tab (source x near/far x action):")
    ct = Counter((x["source"], "near" if x["dtg"] <= M.SUCCESS_RADIUS else "far", x["label"]) for x in final)
    for k in sorted(ct):
        say("    {:<12} {:<4} {:<12} {}".format(*k, ct[k]))
    try:
        tl = token_lengths(final)
        say("\nprompt+label length (Qwen3-VL tokenizer, chat template): median {} / p95 {} / max {}".format(
            int(np.median(tl)), int(np.percentile(tl, 95)), max(tl)))
    except Exception as exc:  # tokenizer not cached
        say("\ntoken lengths unavailable: {}".format(exc))
    open(path, "w").write("\n".join(L) + "\n")
    print("\n".join(L))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--n-train-episodes", type=int, default=2500)
    ap.add_argument("--no-region-line", action="store_true")
    ap.add_argument("--no-progress-memory", action="store_true")
    ap.add_argument("--selfcheck", action="store_true")
    ap.add_argument("--rebalance", action="store_true",
                    help="skip the build: re-filter/balance/split the saved raw pool (raw_pool.jsonl.gz)")
    a = ap.parse_args()
    flags = {"region": not a.no_region_line, "memory": not a.no_progress_memory}
    rng = random.Random(SEED)
    os.makedirs(OUT_DIR, exist_ok=True)
    if a.selfcheck:
        return balance_selfcheck()
    if a.rebalance:
        raw = [json.loads(l) for l in gzip.open(RAW_POOL, "rt", encoding="utf-8")]
        meta = json.load(open(RAW_META))
        return finish(raw, meta["reached"], Counter(meta["skipped"]), random.Random(SEED + 1))

    env = rollout.build_env("train", MAX_EXPERT_STEPS + 10, verify=True)
    train_eps = list(env.episodes)
    rng.shuffle(train_eps)
    picked = train_eps[:3 if a.smoke else a.n_train_episodes]
    picked.sort(key=lambda e: e.scene_id)  # same random subset, grouped by scene: fewer scene reloads
    A, reached = source_a(env, picked, flags, log=not a.smoke)
    env.close()

    env = rollout.build_env("val_seen", MAX_EXPERT_STEPS + 10, verify=True)
    B, skipped = source_b(env, VALSEEN_RUNS[:1] if a.smoke else VALSEEN_RUNS, flags,
                          max_episodes=1 if a.smoke else None, log=not a.smoke)
    env.close()

    raw = A + B
    assert not ({x["scene"] for x in raw} & FORBIDDEN_SCENES)
    if a.smoke:
        with open(os.path.join(OUT_DIR, "smoke_examples.jsonl"), "w") as fh:
            for x in raw:
                fh.write(json.dumps(x) + "\n")
        for r in reached:
            print("A episode {} ({}): stopped={} after {} actions, final DTG {} m (start geodesic {} m)".format(
                r["episode_id"], r["scene"], r["stopped"], r["steps"], r["final_dtg"], r["start_geodesic"]))
        print("raw examples: A {} / B {}; actions {}; B skipped {}".format(
            len(A), len(B), dict(Counter(x["label"] for x in raw)), dict(skipped)))
        for src in ("A_on_route", "B_off_route"):
            bl = [x for x in raw if x["source"] == src and x["n_semantic_ids"] <= 1]
            print("{}: blank semantic frames {} of {} ({} wall contact, {} unannotated mesh)".format(
                src, len(bl), sum(x["source"] == src for x in raw), sum(x["depth_median_m"] < 0.5 for x in bl),
                sum(x["depth_median_m"] >= 0.5 for x in bl)))
        return

    with gzip.open(RAW_POOL, "wt", encoding="utf-8") as fh:
        for x in raw:
            fh.write(json.dumps(x, ensure_ascii=False) + "\n")
    json.dump({"reached": reached, "skipped": dict(skipped), "flags": flags,
               "n_train_episodes": a.n_train_episodes}, open(RAW_META, "w"))
    finish(raw, reached, skipped, random.Random(SEED + 1))


def finish(raw, reached, skipped, rng):
    """episode filter -> balance -> split by episode -> write train/val, meta, stats."""
    filtered, dropped = episode_filter(raw)
    final = balance(filtered, rng)
    tr, va = split_by_episode(final, rng)
    for name, xs in (("train", tr), ("val", va)):
        with open(os.path.join(OUT_DIR, name + ".jsonl"), "w") as fh:
            for x in xs:
                fh.write(json.dumps({"messages": x["messages"]}, ensure_ascii=False) + "\n")
    with open(os.path.join(OUT_DIR, "all_examples_meta.jsonl"), "w") as fh:
        for x in raw:
            fh.write(json.dumps({k: v for k, v in x.items() if k != "messages"}) + "\n")
    write_stats(raw, final, tr, va, reached, skipped, os.path.join(OUT_DIR, "stats.txt"), filtered, dropped)


if __name__ == "__main__":
    main()
