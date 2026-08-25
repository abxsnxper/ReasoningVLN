"""
Closed-loop rollout over R2R-CE episodes on habitat.Env.

Writes TWO fresh outputs every run (NO RESUME -- always starts at episode 0):
  1. <out>            per-step §5.2 grounded traces with `confidence`, as a
                      pretty JSON array (HTML §5.1/§5.2).
  2. <out>_episodes.jsonl   one line per episode (task metrics + steps), kept
                      for metrics.py.

  python run_vln.py --condition V1 --split val_unseen --episodes 40

--out defaults to outputs/<run_id>/<split>/traces.json where
run_id = <cond>_<model>_seed<seed> (e.g. v1_qwen3vlplus_seed100).
"""

import argparse
import json
import math
import os
import time
from typing import Any, Dict, List, Optional, Set

# habitat-lab/ holds the R2R dataset, allow_list.json, .env and outputs/ --
# all the relative paths below (and in semantic_env.py) are resolved against it.
os.chdir(os.path.join(os.path.dirname(os.path.abspath(__file__)), "habitat-lab"))

import numpy as np

from vlm_client import VLMClient
from trace_logger import (EpisodeRecorder, TraceWriter, StepTraceWriter,
                          build_step_record)
from verifier import verify_step
from semantic_support import build_id2name


def load_allow_list(path: str = "allow_list.json") -> Optional[Set[str]]:
    if os.path.exists(path):
        try:
            return set(json.load(open(path)))
        except Exception:
            return None
    return None


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def resolve_action_names(env) -> Dict[str, str]:
    space = env.action_space
    keys = list(space.spaces.keys()) if hasattr(space, "spaces") else list(space)
    lower = {k.lower(): k for k in keys}

    def pick(*cands):
        for c in cands:
            if c in lower:
                return lower[c]
        for c in cands:
            for lk, orig in lower.items():
                if c in lk:
                    return orig
        return None

    return {
        "move_forward": pick("move_forward"),
        "turn_left": pick("turn_left"),
        "turn_right": pick("turn_right"),
        "stop": pick("stop"),
    }


def get_metric(metrics: Dict[str, Any], *names) -> Optional[float]:
    for n in names:
        if n in metrics and metrics[n] is not None:
            try:
                return float(metrics[n])
            except (TypeError, ValueError):
                return None
    return None


def collisions_of(metrics: Dict[str, Any]) -> Optional[int]:
    c = metrics.get("collisions")
    if isinstance(c, dict):
        v = c.get("count")
        try:
            return int(v) if v is not None else None
        except (TypeError, ValueError):
            return None
    try:
        return int(c) if c is not None else None
    except (TypeError, ValueError):
        return None


def geodesic_of(episode) -> Optional[float]:
    info = getattr(episode, "info", None)
    if isinstance(info, dict) and "geodesic_distance" in info:
        try:
            return float(info["geodesic_distance"])
        except (TypeError, ValueError):
            return None
    return None


def instruction_of(episode) -> str:
    ins = getattr(episode, "instruction", None)
    if ins is not None:
        txt = getattr(ins, "instruction_text", None)
        if txt:
            return txt
    return str(getattr(episode, "instruction_text", ""))


def agent_pose_of(env) -> Dict[str, Any]:
    """§5.2 agent_pose: position [x,y,z] and heading_deg (yaw about y)."""
    try:
        st = env.sim.get_agent_state()
        pos = [round(float(x), 3) for x in list(st.position)]
        q = st.rotation
        w, x, y, z = float(q.w), float(q.x), float(q.y), float(q.z)
        yaw = math.degrees(math.atan2(2 * (w * y + x * z), 1 - 2 * (y * y + z * z)))
        return {"position": pos, "heading_deg": round(yaw, 1)}
    except Exception:
        return {"position": None, "heading_deg": None}


def available_frame_ids(step: int, history_frames: int = 3) -> List[int]:
    """§4.1: current frame + up to `history_frames` previous frame ids."""
    return list(range(max(0, step - history_frames), step + 1))


def make_run_id(condition: str, model: str, seed: int) -> str:
    m = "".join(ch for ch in model.lower() if ch.isalnum())
    return f"{condition.lower()}_{m}_seed{seed}"


def _is_ungrounded(ev: Dict[str, Any]) -> bool:
    """A step is ungrounded if a verifiable claim was checked and FAILED."""
    return ev.get("landmark_visible") is False or \
        ev.get("spatial_relation_valid") is False


def _reconsider_feedback(trace: Dict[str, Any]) -> str:
    """V2 reconsideration prompt. Echoes only the model's OWN cited landmark and
    says it wasn't supported -- it does NOT reveal ground truth or the right action
    (that would be oracle leakage). The gate TRIGGER is oracle-based; the CONTENT is
    not. V2 is therefore an oracle-gated upper bound, documented as such."""
    lm = ""
    ev = trace.get("evidence") if isinstance(trace, dict) else None
    if isinstance(ev, list) and ev and isinstance(ev[0], dict):
        lm = str(ev[0].get("landmark", "")).strip()
    who = f'the landmark you cited ("{lm}")' if lm else "the landmark you cited"
    return (f"{who} is not clearly supported by what is visible in this frame. "
            "Re-examine the image and choose the action best justified by what "
            "you can actually see.")

# --------------------------------------------------------------------------- #
# episode
# --------------------------------------------------------------------------- #
def run_episode(env, obs, client: VLMClient, action_names: Dict[str, str],
                writer: TraceWriter, step_writer: StepTraceWriter, run_id: str,
                condition: str, split: str, max_steps: int,
                id2name: Optional[Dict[int, str]] = None,
                allow_list: Optional[Set[str]] = None,
                max_retries: int = 1,
                success_radius: float = 3.0) -> Dict[str, Any]:
    """Runs the CURRENT episode. `obs` is the observation from env.reset()."""
    ep = env.current_episode
    ep_id = str(getattr(ep, "episode_id", "unknown"))
    scene_id = str(getattr(ep, "scene_id", "unknown"))
    instruction = instruction_of(ep)
    geo = geodesic_of(ep)

    rec = EpisodeRecorder(ep_id, scene_id, instruction, condition,
                          client.model, split, geo)

    history: List[str] = []
    collided = False
    step = 0
    gate_fired_steps = 0
    fallback_steps = 0
    total_retries = 0

    def _verify(res):
        return verify_step(
            trace=res.trace, instruction=instruction, action=res.action,
            available_frame_ids=available_frame_ids(step),
            semantic_obs=obs.get("semantic") if id2name is not None else None,
            depth_obs=obs.get("depth"),
            id2name=id2name, allow_list=allow_list,
            distance_to_goal=dtg, success_radius=success_radius,
            parse_ok=res.parse_ok)

    while not env.episode_over and step < max_steps:
        rgb = obs["rgb"]
        frames = available_frame_ids(step)

        m = env.get_metrics()
        dtg = get_metric(m, "distance_to_goal", "distance_to_goal_reward")
        coll = collisions_of(m)

        # initial decision + verification
        res = client.act(rgb, instruction, step, max_steps, history, collided)
        conf = getattr(res, "confidence", None)
        v = _verify(res)

        # --- V2 GATE: reconsider ungrounded steps before committing --------------
        gate = {"fired": False, "retries": 0, "fallback_used": False,
                "model_action": res.action, "executed_action": res.action}
        if condition == "V2":
            while _is_ungrounded(v["evaluator"]) and gate["retries"] < max_retries:
                gate["fired"] = True
                gate["retries"] += 1
                res = client.act(rgb, instruction, step, max_steps, history,
                                 collided, feedback=_reconsider_feedback(res.trace))
                conf = getattr(res, "confidence", None)
                v = _verify(res)
            executed = res.action
            # still ungrounded and about to move forward -> safe fallback (search)
            
            gate["model_action"] = res.action
            gate["executed_action"] = executed
            if gate["fired"]:
                gate_fired_steps += 1
                total_retries += gate["retries"]
            if gate["fallback_used"]:
                fallback_steps += 1
        else:
            executed = res.action

        # episode JSONL — log the EXECUTED action (task metrics reflect reality)
        rec.add_step(step, executed, res.action_valid, res.parse_ok,
                     res.parse_error, res.trace, res.raw_text, res.latency_s,
                     collided, dtg, confidence=conf)

        # per-step §5.2 — executed action + model trace + verdict + gate block
        step_writer.write_step(build_step_record(
            run_id=run_id, episode_id=ep_id, scene_id=scene_id, step_id=step,
            instruction=instruction, available_frame_ids=frames,
            agent_pose=agent_pose_of(env), action=executed, trace=res.trace,
            confidence=conf, distance_to_goal=dtg, collisions=coll,
            parse_ok=res.parse_ok, evaluator=v["evaluator"],
            error_label=v["error_label"], geom=v["geom"],
            gate=(gate if condition == "V2" else None),
        ))

        act_key = action_names.get(executed) or action_names.get("turn_right")
        obs = env.step(act_key)

        m2 = env.get_metrics()
        collided = bool(m2.get("collisions", {}).get("is_collision", False)) \
            if isinstance(m2.get("collisions"), dict) else False

        history.append(executed)
        step += 1
        if executed == "stop":
            break

    m = env.get_metrics()
    success = get_metric(m, "success")
    spl = get_metric(m, "spl")
    dtg = get_metric(m, "distance_to_goal")
    ndtw = get_metric(m, "ndtw")

    if success is None and dtg is not None:
        success = 1.0 if dtg <= success_radius else 0.0
    if success is None:
        success = 0.0

    n_steps = max(step, 1)
    invalid_rate = sum(1 for s in rec.rec["steps"]
                       if not s["action_valid"]) / n_steps
    parse_fail_rate = sum(1 for s in rec.rec["steps"]
                          if not s["parse_ok"]) / n_steps
    mean_lat = float(np.mean([s["latency_s"] for s in rec.rec["steps"]])) \
        if rec.rec["steps"] else 0.0
    confs = [s["confidence"] for s in rec.rec["steps"]
             if s["confidence"] is not None]
    mean_conf = float(np.mean(confs)) if confs else None

    metrics = {
        "success": float(success),
        "spl": spl,
        "distance_to_goal": dtg,
        "ndtw": ndtw,
        "steps": step,
        "stopped": step < max_steps and (history[-1:] == ["stop"]),
        "invalid_action_rate": round(invalid_rate, 3),
        "parse_failure_rate": round(parse_fail_rate, 3),
        "mean_step_latency_s": round(mean_lat, 3),
        "mean_confidence": None if mean_conf is None else round(mean_conf, 3),
        "gate_fired_steps": gate_fired_steps,
        "fallback_steps": fallback_steps,
        "total_retries": total_retries,
    }
    record = rec.finalise(metrics)
    writer.write(record)
    return metrics


def build_env(split: str, max_steps: int, verify: bool = True):
    """Semantic+depth sensors on when verify=True; RGB-only fallback otherwise."""
    if verify:
        try:
            from semantic_env import build_env_with_semantics
            return build_env_with_semantics(split, max_steps)
        except Exception as exc:
            print("WARN: semantic env failed ({}); falling back to RGB-only. "
                  "Verifier will report trace-internal checks only."
                  .format(str(exc)[:120]))
    import habitat
    cfg = habitat.get_config("benchmark/nav/vln_r2r.yaml")
    with habitat.config.read_write(cfg):
        cfg.habitat.dataset.data_path = (
            "data/datasets/vln/mp3d/r2r/v1/{split}/{split}.json.gz")
        cfg.habitat.dataset.scenes_dir = "data/scene_datasets/"
        cfg.habitat.dataset.split = split
        try:
            cfg.habitat.environment.max_episode_steps = max_steps
        except Exception:
            pass
    return habitat.Env(config=cfg)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--condition", choices=["V0", "V1", "V2"], default="V1",
                    help="V0 action-only, V1 grounded trace, V2 verification gate")
    ap.add_argument("--split", default="val_unseen",
                    choices=["val_seen", "val_unseen"])
    ap.add_argument("--episodes", type=int, default=40)
    ap.add_argument("--max-steps", type=int, default=60)
    ap.add_argument("--model", default="qwen3-vl-plus")
    ap.add_argument("--seed", type=int, default=100)
    ap.add_argument("--out", default=None,
                    help="per-step JSON path; default outputs/<run_id>/<split>/traces.json")
    ap.add_argument("--no-verify", action="store_true",
                    help="disable the semantic verifier (trace-internal checks only)")
    ap.add_argument("--sem-key", default="index", choices=["index", "id_suffix"],
                    help="semantic id keying; confirm with dump_categories.py")
    ap.add_argument("--provider", default="wenxiao",
                    choices=["wenxiao", "qwencloud"],
                    help="API backend: wenxiao gateway or QwenCloud/DashScope")
    ap.add_argument("--no-thinking", action="store_true",
                    help="qwencloud only: disable xhigh reasoning (faster/cheaper)")
    ap.add_argument("--max-retries", type=int, default=1,
                    help="V2 gate: reconsideration attempts on ungrounded steps")
    args = ap.parse_args()

    verify = not args.no_verify
    run_id = make_run_id(args.condition, args.model, args.seed)
    out = args.out or os.path.join("outputs", run_id, args.split, "traces.json")
    episodes_out = os.path.splitext(out)[0] + "_episodes.jsonl"

    # NO RESUME: both outputs start fresh.
    step_writer = StepTraceWriter(out)                 # overwrites on init
    writer = TraceWriter(episodes_out, fresh=True)     # truncates on init
    client = VLMClient(model=args.model, condition=args.condition,
                       provider=args.provider,
                       enable_thinking=not args.no_thinking)

    allow_list = load_allow_list() if verify else None
    if verify and allow_list is None:
        print("NOTE: no allow_list.json found -- verifying any known noun. "
              "Run dump_categories.py and freeze an allow-list before final runs (§10).")

    print("Building env (split={}, verify={}) ...".format(args.split, verify))
    env = build_env(args.split, args.max_steps, verify=verify)
    action_names = resolve_action_names(env)
    print("Resolved actions:", action_names)
    print("run_id={}".format(run_id))
    print("traces  -> {}".format(out))
    print("episodes-> {}".format(episodes_out))

    total = min(args.episodes, len(env.episodes))
    print("Running {} episodes (fresh, no resume), condition {}, model {}".format(
        total, args.condition, args.model))

    sem_cache: Dict[str, Optional[Dict[int, str]]] = {}

    try:
        for i in range(total):
            obs = env.reset()
            # Build the semantic lookup once per scene (cached).
            id2name = None
            if verify and "semantic" in obs:
                sid = str(getattr(env.current_episode, "scene_id", "?"))
                if sid not in sem_cache:
                    try:
                        sem_cache[sid] = build_id2name(env.sim.semantic_scene,
                                                       key=args.sem_key)
                    except Exception as exc:
                        print("WARN: semantic lookup failed ({}); "
                              "trace-internal only.".format(str(exc)[:80]))
                        sem_cache[sid] = None
                id2name = sem_cache[sid]

            t0 = time.time()
            m = run_episode(env, obs, client, action_names, writer, step_writer,
                            run_id, args.condition, args.split, args.max_steps,
                            id2name=id2name, allow_list=allow_list,
                            max_retries=args.max_retries)
            step_writer.flush()  # crash-safe: valid JSON after each episode
            dt = round(time.time() - t0, 1)
            print("[{}/{}] success={} spl={} steps={} conf={} lat={}s ({}s wall)".format(
                i + 1, total, m["success"],
                "-" if m["spl"] is None else round(m["spl"], 3),
                m["steps"],
                "-" if m["mean_confidence"] is None else m["mean_confidence"],
                m["mean_step_latency_s"], dt))
    finally:
        env.close()
        step_writer.flush()

    print("\nWrote traces  -> " + out)
    print("Wrote episodes-> " + episodes_out)


if __name__ == "__main__":
    main()