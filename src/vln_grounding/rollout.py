"""
rollout.py -- the episode-loop library code for every condition (V0-V7,
V6.1). scripts/run_vln.py is a thin CLI wrapper around run_episode() below;
this module has no argparse/CLI code of its own.

Consolidates what used to be run_vln.py's run_episode() + helpers, plus
conditions/v3.py, conditions/v3_1.py, and conditions/v4.py's per-condition
orchestration (the target layout has no conditions/ package -- each
condition's unique logic lives here as clearly-named functions instead).
Prompt text lives in prompt_builder.py; the two rotation loop-breakers and
V5's reconsideration gate live in gate.py; nothing here reimplements them.
"""

import json
import logging
import math
import os
from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

import numpy as np

from vln_grounding import gate
from vln_grounding import prompt_builder as pb
from vln_grounding.schemas import VLMResult
from vln_grounding.trace_logger import (EpisodeRecorder, TraceWriter, StepTraceWriter,
                                        build_step_record)
from vln_grounding.verifier import verify_step, compute_psr
from vln_grounding.semantic_support import region_at
from vln_grounding.vlm_client import (VLMClient, _extract_json, _parse_confidence,
                                      normalise_action, DashScopeCallError,
                                      _create_chat_completion,
                                      DEFAULT_DASHSCOPE_TIMEOUT_S, DEFAULT_DASHSCOPE_MAX_RETRIES)

log = logging.getLogger(__name__)

# --------------------------------------------------------------------------- #
# 2026-08-27 renumbering: real V2/V3/V3_1/V4 became V5/V6/V6_1/V7 so the
# implemented ids match the original plan's numbering. V0/V1 did not move.
#
# 2026-08-27 (later same day): the plan's own V2 (passive verifier) and V3
# (conservative execution gate) were implemented into the now-freed V2/V3
# slots (see rollout.py's run_v2_step/run_v3_step). "V2"/"V3" are therefore
# first-class condition ids again, NOT aliases -- the alias entries for them
# are gone from this table. Only V3_1->V6_1 and V4->V7 remain deprecated (no
# condition claimed those ids), and still resolve with a logged deprecation
# warning rather than a silent no-op or a hard error.
# --------------------------------------------------------------------------- #
CONDITION_ALIASES = {
    "V3_1": "V6_1",
    "V4": "V7",
}


def normalise_condition(condition: str) -> str:
    new = CONDITION_ALIASES.get(condition)
    if new is not None:
        log.warning(
            "condition id '%s' is deprecated (renumbered to match the plan on "
            "2026-08-27); resolving to '%s'. Update callers to pass '%s' "
            "directly.", condition, new, new)
        return new
    return condition


def load_allow_list(path: str = "allow_list.json") -> Optional[Set[str]]:
    """Prefers configs/verifier_v1.yaml's `landmark_categories` (the
    consolidated frozen vocabulary); falls back to the legacy
    habitat-lab/allow_list.json path (`path`, resolved relative to the
    cwd -- run_vln.py chdirs into habitat-lab/ before calling this) if the
    YAML is missing, so an unusual working directory never breaks this."""
    try:
        import yaml
        _root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        yaml_path = os.path.join(_root, "configs", "verifier_v1.yaml")
        with open(yaml_path, "r", encoding="utf-8") as f:
            raw = yaml.safe_load(f) or {}
        cats = raw.get("landmark_categories")
        if cats:
            return set(cats)
    except Exception:
        pass
    if os.path.exists(path):
        try:
            return set(json.load(open(path)))
        except Exception:
            return None
    return None


# --------------------------------------------------------------------------- #
# generic helpers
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


def _sanitise_model_name(model: str) -> str:
    return "".join(ch for ch in model.lower() if ch.isalnum())


def load_episode(env, ep) -> None:
    """Select a specific episode and reset. Uses habitat's public current_episode
    setter: assigning env._episode_iterator is ignored on the FIRST reset after
    the env is built (that reset loads the dataset's first episode instead)."""
    env.current_episode = ep
    env.reset()
    assert str(env.current_episode.episode_id) == str(ep.episode_id), (env.current_episode.episode_id, ep.episode_id)


def make_run_id(condition: str, model: str, seed: int) -> str:
    return "{}_{}_seed{}".format(condition.lower(), _sanitise_model_name(model), seed)


# --------------------------------------------------------------------------- #
# V6/V6.1 config (shared dataclass -- V6.1 needed no new fields for its two
# fixes, both are behavioral, not configurable knobs)
# --------------------------------------------------------------------------- #
@dataclass
class V6Config:
    perceiver_model: str = "qwen3-vl-flash"
    reasoner_model: str = "qwen3-vl-plus"
    # Handoff format seam: only "text_list" is implemented. Future variants
    # (e.g. "marked_image" -- an annotated frame instead of text, or
    # "visual_tokens" -- embeddings instead of text) would be added to
    # prompt_builder.format_handoff(); nothing here assumes text_list is the
    # only possibility, so adding one later doesn't require a rewrite.
    handoff_mode: str = "text_list"
    perceiver_parse_retries: int = 2
    # Opt-in, additive: names dropped from the PERCEIVER's prompt vocabulary
    # only -- never the verifier's ground-truth allow_list (configs/
    # verifier_v1.yaml), which stays untouched so ground-truth measurement
    # can't be corrupted. Empty by default -- byte-identical prompt output to
    # every existing V6/V6.1 run, preserving comparability.
    perceiver_exclude_categories: List[str] = field(default_factory=list)
    rotation_break_threshold: int = 6
    # Additional, separate check alongside rotation_break_threshold above:
    # catches an ALTERNATING turn_left/turn_right dither with zero net
    # position change, which the same-direction-only guard above misses (see
    # gate.oscillation_loop_breaker). Own threshold so it can be tuned
    # independently of the same-direction guard.
    oscillation_threshold: int = 6
    # Set by run_vln.py --rotation-break-threshold: the oscillation guard then fires only on runs
    # containing both turn directions (dithering). False = original any-direction behaviour.
    oscillation_mixed_only: bool = False
    seed: int = 100
    max_tokens: int = 500
    enable_thinking: bool = True
    # Per-attempt request timeout for the perceiver AND reasoner DashScope
    # calls (vlm_client._create_chat_completion enforces this itself, with
    # its own worker-thread hard timeout -- it does not just trust the SDK).
    timeout: float = DEFAULT_DASHSCOPE_TIMEOUT_S
    # Network-layer retries on a timed-out/failed call (exponential backoff);
    # distinct from perceiver_parse_retries above and from the SEPARATE
    # schema-only retry loops in run_v6_step/decision_doubt_resolve, which
    # retry on a bad/unparseable RESPONSE, not a failed call.
    call_max_retries: int = DEFAULT_DASHSCOPE_MAX_RETRIES
    # Dumped for self-description only -- same frozen values the rest of the
    # pipeline (verifier.py / spatial_rules.py / metrics.py) already uses.
    success_radius: float = 3.0
    tau_grnd: float = 0.5

    # --- "decision doubt" verification (additive, off by default;
    # --decision-doubt): AFTER the frozen reasoner picks an action, re-prompt
    # it to reconsider BEFORE the action is executed. Two doubt_mode variants
    # (see rollout.decision_doubt_resolve):
    #   "A" self-reflection -- doubts EVERY step, using only the model's own
    #       decision as context. Expected to mostly re-confirm (this model is
    #       anti-calibrated -- more confident when wrong), which is exactly
    #       what the logged confirm/revise rate is meant to demonstrate.
    #   "B" externally-triggered -- doubts ONLY when an independent signal
    #       (never the model's own confidence) suggests something is off: a
    #       stuck turn-loop (>= stuck_turn_threshold consecutive turns, any
    #       direction) or a cited landmark the instruction never mentions.
    decision_doubt: bool = False
    doubt_mode: str = "A"
    stuck_turn_threshold: int = 4
    # --progress-memory (V6 only, off by default): adds prompt_builder.
    # format_progress_memory() -- the agent's own action + landmark history --
    # to the reasoner prompt. Off -> byte-identical V6 prompt.
    progress_memory: bool = False
    # --region-line (V6 only, off by default): adds "Current room/region: <MP3D
    # region category>" (semantic_support.region_at at the agent position). Off ->
    # byte-identical V6 prompt.
    region_line: bool = False
    # --route-cue (V6 only, off by default; ORACLE diagnostic): adds "Route direction
    # (from the map): <ahead|left|right|behind>" from route_direction(). Off ->
    # byte-identical V6 prompt.
    route_cue: bool = False
    # --route-cue-rule (implies route_cue): also appends prompt_builder.ROUTE_CUE_RULE to the
    # Rules list, telling the reasoner to act on the cue. Off -> byte-identical V6 prompt.
    route_cue_rule: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def load_v6_config(path: Optional[str] = None, **overrides: Any) -> V6Config:
    cfg = V6Config()
    if path and os.path.exists(path):
        import yaml
        with open(path, "r", encoding="utf-8") as f:
            raw = yaml.safe_load(f) or {}
        for k, v in raw.items():
            if hasattr(cfg, k):
                setattr(cfg, k, v)
    for k, v in overrides.items():
        if v is not None and hasattr(cfg, k):
            setattr(cfg, k, v)
    return cfg


def dump_v6_config(run_dir: str, run_id: str, cfg: V6Config, condition: str = "V6",
                   extra: Optional[Dict[str, Any]] = None) -> str:
    """Writes the fully-resolved V6/V6.1 config (both model names,
    handoff_mode, all thresholds, + any extra run params) to
    <run_dir>/config.json."""
    os.makedirs(run_dir, exist_ok=True)
    path = os.path.join(run_dir, "config.json")
    payload = {"run_id": run_id, "condition": condition, **cfg.to_dict(), **(extra or {})}
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    return path


# --------------------------------------------------------------------------- #
ROUTE_LOOKAHEAD_M = 0.5   # --route-cue: first shortest-path point at least this far along the path
ROUTE_AHEAD_DEG, ROUTE_BEHIND_DEG = 30.0, 150.0


def route_direction(position, heading_deg: float, path_points) -> str:
    """ahead / left / right / behind: the angle between the agent's heading (yaw about +y,
    agent_pose_of convention: forward = (-sin, -cos) in x/z) and the first point of the
    geodesic shortest path >= ROUTE_LOOKAHEAD_M along it (the goal if the path is shorter).
    |angle| <= 30 deg ahead, 30-150 left/right, > 150 behind. "unknown" without a path."""
    pts = [np.asarray(p, dtype=float) for p in (path_points or [])]
    if len(pts) < 2:
        return "unknown"
    along, target = 0.0, pts[-1]
    for a, b in zip(pts[:-1], pts[1:]):
        along += float(np.linalg.norm(b - a))
        if along >= ROUTE_LOOKAHEAD_M:
            target = b
            break
    d = target - np.asarray(position, dtype=float)
    if abs(d[0]) < 1e-6 and abs(d[2]) < 1e-6:
        return "ahead"
    want = math.degrees(math.atan2(-d[0], -d[2]))
    diff = (want - heading_deg + 180.0) % 360.0 - 180.0   # + = target to the left
    if abs(diff) <= ROUTE_AHEAD_DEG:
        return "ahead"
    if abs(diff) > ROUTE_BEHIND_DEG:
        return "behind"
    return "left" if diff > 0 else "right"


def route_cue_at(env) -> str:
    """route_direction() for the agent's current pose and the current episode's goal."""
    import habitat_sim
    pose = agent_pose_of(env)
    sp = habitat_sim.ShortestPath()
    sp.requested_start = np.array(pose["position"], dtype=np.float32)
    sp.requested_end = np.array(env.current_episode.goals[0].position, dtype=np.float32)
    if not env.sim.pathfinder.find_path(sp):
        return "unknown"
    return route_direction(pose["position"], pose["heading_deg"], sp.points)


# V6 Stage 2: frozen reasoner call + result parsing
# --------------------------------------------------------------------------- #
def call_reasoner_v6(client: Any, model: str, instruction: str, step: int,
                     max_steps: int, history: List[str], collided: bool,
                     landmarks: List[Dict[str, Any]], carried_forward: bool,
                     handoff_mode: str, max_tokens: int, timeout: float,
                     enable_thinking: bool,
                     call_max_retries: int = DEFAULT_DASHSCOPE_MAX_RETRIES,
                     memory_note: str = "", region_note: str = "", route_note: str = "",
                     route_rule: str = ""
                     ) -> Tuple[str, float]:
    """Raises DashScopeCallError (from vlm_client._create_chat_completion) if
    every timeout/error retry is exhausted -- callers (run_v6_step) catch it
    and fall through to the same empty-response fallback a bad parse already
    produces, so a dead call degrades instead of hanging or crashing."""
    import time
    prompt = pb.build_reasoner_prompt_v6(instruction, step, max_steps, history,
                                         collided, landmarks, carried_forward, handoff_mode,
                                         memory_note=memory_note, region_note=region_note,
                                         route_note=route_note, route_rule=route_rule)
    messages = [
        {"role": "system", "content": pb.REASONER_SYSTEM_V6},
        {"role": "user", "content": prompt},  # plain string -- no image_url block, ever
    ]
    pb.assert_no_image_content(messages)  # un-bypassable scientific control

    t0 = time.time()
    kwargs = dict(
        model=model, temperature=0, max_tokens=max_tokens,
        messages=messages, extra_body={"enable_thinking": enable_thinking},
    )
    resp = _create_chat_completion(client, timeout=timeout, max_retries=call_max_retries, **kwargs)
    return resp.choices[0].message.content, time.time() - t0


def _reasoner_result_v6(raw: str, latency: float, model: str) -> VLMResult:
    """Parses the reasoner's response into the SAME VLMResult/trace shape V1
    uses, reusing vlm_client's own helpers for identical fallback semantics."""
    obj = _extract_json(raw) or {}
    action, valid = normalise_action(obj.get("action"))
    parse_ok = bool(obj) and "action" in obj
    confidence = _parse_confidence(obj.get("confidence"))
    trace = {
        "active_instruction_span": obj.get("active_instruction_span", ""),
        "evidence": obj.get("evidence", []),
        "navigation_state": obj.get("navigation_state", {}),
        "action": action,
        "confidence": confidence,
    }
    return VLMResult(action=action, action_valid=valid, trace=trace,
                     raw_text=raw, parse_ok=parse_ok,
                     parse_error=(None if parse_ok else "json_unparseable_or_no_action"),
                     latency_s=round(latency, 3), model=model, confidence=confidence)


def _evidence_landmark_names(trace: Dict[str, Any]) -> List[str]:
    out = []
    for e in (trace.get("evidence") or []):
        if isinstance(e, dict) and e.get("landmark"):
            out.append(str(e["landmark"]))
    return out


def _instruction_mentions_any(instruction: str, names: List[str]) -> bool:
    instr_lower = instruction.lower()
    return any(str(n).lower().strip() in instr_lower for n in names if str(n).strip())


def call_decision_doubt_v6(client: Any, model: str, instruction: str, step: int,
                           max_steps: int, history: List[str], collided: bool,
                           landmarks: List[Dict[str, Any]], carried_forward: bool,
                           handoff_mode: str, max_tokens: int, timeout: float,
                           enable_thinking: bool, original_action: str,
                           original_confidence: Optional[float],
                           evidence: List[Dict[str, Any]],
                           doubt_reason: str,
                           call_max_retries: int = DEFAULT_DASHSCOPE_MAX_RETRIES
                           ) -> Tuple[str, float]:
    """Raises DashScopeCallError if every timeout/error retry is exhausted --
    decision_doubt_resolve catches it and treats the doubt call the same as a
    bad parse (result unchanged, nothing to revise to)."""
    import time
    prompt = pb.build_decision_doubt_prompt_v6(
        instruction, step, max_steps, history, collided, landmarks, carried_forward,
        handoff_mode, original_action, original_confidence, evidence, doubt_reason)
    messages = [
        {"role": "system", "content": pb.DECISION_DOUBT_SYSTEM_V6},
        {"role": "user", "content": prompt},  # plain string -- no image_url block, ever
    ]
    pb.assert_no_image_content(messages)  # same modality-decoupling control as the primary call

    t0 = time.time()
    kwargs = dict(
        model=model, temperature=0, max_tokens=max_tokens,
        messages=messages, extra_body={"enable_thinking": enable_thinking},
    )
    resp = _create_chat_completion(client, timeout=timeout, max_retries=call_max_retries, **kwargs)
    return resp.choices[0].message.content, time.time() - t0


def decision_doubt_resolve(reasoner_client: Any, cfg: V6Config, instruction: str,
                           step: int, max_steps: int, history: List[str], collided: bool,
                           landmarks: List[Dict[str, Any]], carried_forward: bool,
                           result: VLMResult) -> Tuple[VLMResult, Dict[str, Any]]:
    """"Doubt the decision": called AFTER the frozen reasoner has already
    produced `result` (rollout.py's run_v6_step, via _reasoner_result_v6), but
    BEFORE run_episode executes it via env.step -- the same decision seam
    V3's execution gate (gate.v3_execution_gate) already substitutes actions
    at. Returns (final_result, block); final_result is `result` unchanged
    when nothing is triggered, or the re-prompted reasoner's own output when
    triggered ("use the revised action" -- even a re-confirmation of the same
    action is adopted verbatim, since it's a fresh, fully-parsed VLMResult).

    doubt_mode "A" (self-reflection, the naive version): ALWAYS re-prompts,
    telling the model only its own prior decision. This is expected to
    mostly re-confirm rather than catch errors, because this model's
    confidence is anti-calibrated (measured elsewhere in this project: HIGHER
    confidence when WRONG) -- so self-doubt has no independent signal to
    correct itself with. The logged confirm/revise rate is the number that
    tests this claim empirically, not an assumption baked into the code.

    doubt_mode "B" (externally-triggered, the version expected to help):
    re-prompts ONLY when an INDEPENDENT signal (never the model's own
    confidence) suggests something is off:
      - "stuck_turn": the chosen action is ANOTHER turn after already
        cfg.stuck_turn_threshold+ consecutive turns (any direction -- reuses
        gate._consecutive_turns(same_direction_only=False), the same
        any-direction counter V6.1's loop-breaker uses, so a spinning agent
        that alternates turn_left/turn_right is caught too, not just a
        same-direction spin).
      - "instruction_inconsistent": every landmark the reasoner cited as
        evidence is absent from the instruction text -- it may be grounding
        on something irrelevant to the actual task.
    If neither fires, `result` is returned completely untouched and zero
    extra calls are made.

    Cost: at most ONE extra reasoner call (a text-only re-prompt, same
    image-blind modality-decoupling control as the primary call) -- NEVER an
    env.step, so the step/max_steps budget is untouched regardless of
    doubt_mode or how often it triggers.
    """
    trace = result.trace if isinstance(result.trace, dict) else {}
    evidence = trace.get("evidence", []) or []

    block: Dict[str, Any] = {
        "enabled": True, "mode": cfg.doubt_mode, "triggered": False, "signal": None,
        "original_action": result.action, "original_confidence": result.confidence,
        "revised_action": result.action, "changed": False,
        "extra_reasoner_calls": 0, "env_step_calls": 0,
        # JSON-safe copy of the PRE-doubt trace (same shape as VLMResult.trace
        # elsewhere in this pipeline) -- lets run_episode compare grounding
        # (verify_step's landmark_visible) before vs. after doubt for the
        # FAITHFULNESS metric, without re-calling any model.
        "original_trace": dict(trace),
    }

    if cfg.doubt_mode == "A":
        block["triggered"] = True
        block["signal"] = "self_reflection"
        doubt_reason = (
            "You chose action \"{}\" based on the evidence above. Reconsider -- "
            "is this action correct given what the perception module actually "
            "reported? Confirm or revise.").format(result.action)
    elif cfg.doubt_mode == "B":
        n_turns = gate._consecutive_turns(history, same_direction_only=False)
        is_turn = result.action in ("turn_left", "turn_right")
        landmark_names = _evidence_landmark_names(trace)
        instruction_ok = (not landmark_names) or _instruction_mentions_any(instruction, landmark_names)

        if is_turn and n_turns >= cfg.stuck_turn_threshold:
            block["triggered"] = True
            block["signal"] = "stuck_turn"
            doubt_reason = (
                "You've turned {} times in a row without making forward progress "
                "-- your perception or reasoning may be wrong. Reconsider your "
                "action; prefer move_forward if the perceived landmarks support "
                "it.").format(n_turns)
        elif landmark_names and not instruction_ok:
            block["triggered"] = True
            block["signal"] = "instruction_inconsistent"
            doubt_reason = (
                "The instruction does not mention {} -- the landmark(s) you cited "
                "may not be relevant to this task. Reconsider your action."
            ).format(", ".join(sorted(set(landmark_names))))
        else:
            return result, block
    else:
        raise ValueError(
            "V6Config.doubt_mode must be 'A' or 'B', got {!r}".format(cfg.doubt_mode))

    raw = ""
    latency = 0.0
    for _attempt in range(2):  # one schema-only retry, same convention as the primary call
        try:
            raw, dt = call_decision_doubt_v6(
                reasoner_client, cfg.reasoner_model, instruction, step, max_steps,
                history, collided, landmarks, carried_forward, cfg.handoff_mode,
                cfg.max_tokens, cfg.timeout, cfg.enable_thinking,
                result.action, result.confidence, evidence, doubt_reason,
                cfg.call_max_retries)
            latency += dt
        except DashScopeCallError as exc:  # every timeout/error retry exhausted
            raw = "api_error: " + str(exc)[:120]
            continue
        obj = _extract_json(raw)
        if obj is not None and "action" in obj:
            break
    revised = _reasoner_result_v6(raw, latency, cfg.reasoner_model)

    block["revised_action"] = revised.action
    block["changed"] = (revised.action != result.action)
    block["extra_reasoner_calls"] = 1

    return revised, block


def run_v6_step(perceiver: Any, reasoner_client: Any, cfg: V6Config,
                instruction: str, step: int, max_steps: int,
                history: List[str], collided: bool, rgb: Any,
                semantic_obs: Any, depth_obs: Any, id2name: Any,
                allow_list: Any, trail: Optional[List[Any]] = None,
                region: Optional[str] = None, route: Optional[str] = None
                ) -> Tuple[VLMResult, Dict[str, Any], Optional[Dict[str, Any]]]:
    """Returns (result, perceiver_block, loop_break_block).

    `perceiver` is any object exposing .perceive(rgb) -> PerceiverResult
    (vlm_client.Perceiver in production; a stub in tests). `reasoner_client`
    is any OpenAI-compatible client object.

    `trail` (per-episode list, owned by run_episode) collects (step, landmarks)
    for cfg.progress_memory; untouched when that's off. `region` (MP3D region
    category at the agent position, from run_episode) is used for cfg.region_line;
    `route` (route_cue_at, from run_episode) for cfg.route_cue.
    """
    fired = gate.rotation_loop_breaker(history, cfg.rotation_break_threshold,
                                       cfg.reasoner_model, same_direction_only=True)
    if fired is not None:
        return fired
    # Second, additional check: catches an ALTERNATING turn_left/turn_right
    # dither (zero net position change) that the same-direction-only guard
    # above misses -- see gate.oscillation_loop_breaker's docstring.
    fired = gate.oscillation_loop_breaker(history, cfg.oscillation_threshold, cfg.reasoner_model,
                                          mixed_only=cfg.oscillation_mixed_only)
    if fired is not None:
        return fired

    # --- Stage 1: perceiver (the ONLY stage that sees the image) -----------
    if getattr(perceiver, "needs_semantics", False):  # verifier.GroundTruthPerceiver
        p = perceiver.perceive(rgb, semantic_obs=semantic_obs, depth_obs=depth_obs,
                               id2name=id2name, allow_list=allow_list)
    else:
        p = perceiver.perceive(rgb)
    psr, psr_detail = compute_psr(p.landmarks, semantic_obs, depth_obs, id2name, allow_list)
    perceiver_block = {
        "landmarks": p.landmarks, "raw_text": p.raw_text,
        "carried_forward": p.carried_forward, "psr": psr, "psr_detail": psr_detail,
    }

    memory_note = ""
    if cfg.progress_memory and trail is not None:
        memory_note = pb.format_progress_memory(trail, history)  # earlier steps only
        trail.append((step, p.landmarks))
        perceiver_block["memory_note"] = memory_note
    region_note = pb.format_region_note(region or "none") if cfg.region_line else ""
    if region_note:
        perceiver_block["region"] = region or "none"
    route_note = pb.format_route_note(route or "unknown") if cfg.route_cue else ""
    route_rule = pb.ROUTE_CUE_RULE if (cfg.route_cue and cfg.route_cue_rule) else ""
    if route_note:
        perceiver_block["route"] = route or "unknown"

    # --- Stage 2: frozen reasoner (NEVER sees the image) --------------------
    raw = ""
    latency = 0.0
    for _attempt in range(2):  # one schema-only retry, mirrors V1's vlm_client.act()
        try:
            raw, dt = call_reasoner_v6(
                reasoner_client, cfg.reasoner_model, instruction, step, max_steps,
                history, collided, p.landmarks, p.carried_forward, cfg.handoff_mode,
                cfg.max_tokens, cfg.timeout, cfg.enable_thinking, cfg.call_max_retries,
                memory_note=memory_note, region_note=region_note, route_note=route_note,
                route_rule=route_rule)
            latency += dt
        except DashScopeCallError as exc:  # every timeout/error retry exhausted
            raw = "api_error: " + str(exc)[:120]
            continue
        obj = _extract_json(raw)
        if obj is not None and "action" in obj:
            break
        # loop retries once
    result = _reasoner_result_v6(raw, latency, cfg.reasoner_model)

    # --- "Decision doubt": AFTER the reasoner picks an action, BEFORE
    # run_episode executes it -- re-prompt to reconsider. Off by default --
    # byte-identical behavior to every existing V6 run when cfg.decision_doubt
    # is False. --------------------------------------------------------------
    if cfg.decision_doubt:
        result, decision_doubt_block = decision_doubt_resolve(
            reasoner_client, cfg, instruction, step, max_steps, history, collided,
            p.landmarks, p.carried_forward, result)
        perceiver_block["decision_doubt"] = decision_doubt_block

    return result, perceiver_block, None


# --------------------------------------------------------------------------- #
# V6.1: V6 + explicit sub-goal progress memory
# --------------------------------------------------------------------------- #
def _segment_subgoals(instruction: str) -> List[str]:
    """Splits an instruction into ordered sub-goal clauses. Sentence- and
    newline-delimited. Each returned piece is a literal substring of
    `instruction` (just whitespace-trimmed) -- no punctuation is inserted --
    so it stays valid for verifier.py's instruction_span_valid check."""
    import re
    parts = re.split(r"(?<=[.!?])\s+|\n+", instruction.strip())
    parts = [p.strip() for p in parts if p.strip()]
    return parts if parts else [instruction.strip()]


class SubgoalTracker:
    """Per-EPISODE state (construct fresh per episode, never reused across
    episodes): which sub-goal the reasoner is currently working on. The
    pointer only advances, and only when the reasoner itself signals it
    completed the CURRENT sub-goal on the step that gets executed."""

    def __init__(self, instruction: str):
        self.subgoals = _segment_subgoals(instruction)
        self.index = 0

    def current(self) -> str:
        return self.subgoals[self.index]

    def total(self) -> int:
        return len(self.subgoals)

    def advance_if_complete(self, subgoal_complete: bool) -> None:
        if subgoal_complete and self.index < len(self.subgoals) - 1:
            self.index += 1


def call_reasoner_v6_1(client: Any, model: str, instruction: str, current_subgoal: str,
                       sg_num: int, sg_total: int, step: int, max_steps: int,
                       history: List[str], collided: bool, landmarks: List[Dict[str, Any]],
                       carried_forward: bool, handoff_mode: str, max_tokens: int,
                       timeout: float, enable_thinking: bool,
                       call_max_retries: int = DEFAULT_DASHSCOPE_MAX_RETRIES
                       ) -> Tuple[str, float]:
    """Raises DashScopeCallError if every timeout/error retry is exhausted --
    run_v6_1_step catches it, same convention as run_v6_step."""
    import time
    prompt = pb.build_reasoner_prompt_v6_1(instruction, current_subgoal, sg_num, sg_total,
                                           step, max_steps, history, collided, landmarks,
                                           carried_forward, handoff_mode)
    messages = [
        {"role": "system", "content": pb.REASONER_SYSTEM_V6_1},
        {"role": "user", "content": prompt},
    ]
    pb.assert_no_image_content(messages)  # un-bypassable scientific control (same as V6)

    t0 = time.time()
    kwargs = dict(
        model=model, temperature=0, max_tokens=max_tokens,
        messages=messages, extra_body={"enable_thinking": enable_thinking},
    )
    resp = _create_chat_completion(client, timeout=timeout, max_retries=call_max_retries, **kwargs)
    return resp.choices[0].message.content, time.time() - t0


def _reasoner_result_v6_1(raw: str, latency: float, model: str,
                          current_subgoal: str) -> Tuple[VLMResult, bool]:
    obj = _extract_json(raw) or {}
    action, valid = normalise_action(obj.get("action"))
    parse_ok = bool(obj) and "action" in obj
    confidence = _parse_confidence(obj.get("confidence"))
    span = obj.get("active_instruction_span") or current_subgoal
    trace = {
        "active_instruction_span": span,
        "evidence": obj.get("evidence", []),
        "navigation_state": obj.get("navigation_state", {}),
        "action": action,
        "confidence": confidence,
    }
    result = VLMResult(action=action, action_valid=valid, trace=trace,
                       raw_text=raw, parse_ok=parse_ok,
                       parse_error=(None if parse_ok else "json_unparseable_or_no_action"),
                       latency_s=round(latency, 3), model=model, confidence=confidence)
    subgoal_complete = bool(obj.get("subgoal_complete") is True)
    return result, subgoal_complete


def run_v6_1_step(perceiver: Any, reasoner_client: Any, cfg: V6Config,
                  tracker: SubgoalTracker, instruction: str, step: int,
                  max_steps: int, history: List[str], collided: bool, rgb: Any,
                  semantic_obs: Any, depth_obs: Any, id2name: Any, allow_list: Any
                  ) -> Tuple[VLMResult, Dict[str, Any], Optional[Dict[str, Any]]]:
    """Mutates `tracker` in place when the reasoner signals it completed the
    current sub-goal -- the caller owns `tracker` and must construct a fresh
    one per episode (see run_episode below)."""
    fired = gate.rotation_loop_breaker(history, cfg.rotation_break_threshold,
                                       cfg.reasoner_model, same_direction_only=False)
    if fired is not None:
        return fired

    p = perceiver.perceive(rgb)
    psr, psr_detail = compute_psr(p.landmarks, semantic_obs, depth_obs, id2name, allow_list)
    perceiver_block = {
        "landmarks": p.landmarks, "raw_text": p.raw_text,
        "carried_forward": p.carried_forward, "psr": psr, "psr_detail": psr_detail,
        "subgoal_index": tracker.index, "subgoal_total": tracker.total(),
        "current_subgoal": tracker.current(),
    }

    current_subgoal = tracker.current()
    raw = ""
    latency = 0.0
    for _attempt in range(2):
        try:
            raw, dt = call_reasoner_v6_1(
                reasoner_client, cfg.reasoner_model, instruction, current_subgoal,
                tracker.index + 1, tracker.total(), step, max_steps, history, collided,
                p.landmarks, p.carried_forward, cfg.handoff_mode, cfg.max_tokens,
                cfg.timeout, cfg.enable_thinking, cfg.call_max_retries)
            latency += dt
        except DashScopeCallError as exc:  # every timeout/error retry exhausted
            raw = "api_error: " + str(exc)[:120]
            continue
        obj = _extract_json(raw)
        if obj is not None and "action" in obj:
            break
    result, subgoal_complete = _reasoner_result_v6_1(raw, latency, cfg.reasoner_model,
                                                      current_subgoal)
    perceiver_block["subgoal_complete"] = subgoal_complete
    tracker.advance_if_complete(subgoal_complete)

    return result, perceiver_block, None


# --------------------------------------------------------------------------- #
# V7: grounded best-of-N with LSR-verifier reranking
# --------------------------------------------------------------------------- #
@dataclass
class V7Config:
    K: int = 5
    temperature: float = 0.7
    seed: int = 100
    model: str = "qwen3-vl-plus"
    max_tokens: int = 500
    enable_thinking: bool = True
    timeout: float = 180.0
    success_radius: float = 3.0
    tau_grnd: float = 0.5

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def load_v7_config(path: Optional[str] = None, **overrides: Any) -> V7Config:
    cfg = V7Config()
    if path and os.path.exists(path):
        import yaml
        with open(path, "r", encoding="utf-8") as f:
            raw = yaml.safe_load(f) or {}
        for k, v in raw.items():
            if hasattr(cfg, k):
                setattr(cfg, k, v)
    for k, v in overrides.items():
        if v is not None and hasattr(cfg, k):
            setattr(cfg, k, v)
    return cfg


def dump_v7_config(run_dir: str, run_id: str, cfg: V7Config,
                   extra: Optional[Dict[str, Any]] = None) -> str:
    os.makedirs(run_dir, exist_ok=True)
    path = os.path.join(run_dir, "config.json")
    payload = {"run_id": run_id, "condition": "V7", **cfg.to_dict(), **(extra or {})}
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    return path


def candidate_lsr(evaluator: Dict[str, Any]) -> float:
    """Scalar LSR score for ONE candidate trace, reusing verify_step's
    `landmark_visible` field. True -> 1.0, False/None -> 0.0."""
    return 1.0 if evaluator.get("landmark_visible") is True else 0.0


def _seed_for(run_seed: int, episode_id: str, step: int, k: int) -> int:
    return hash((int(run_seed), str(episode_id), int(step), int(k))) & 0x7FFFFFFF


def run_v7_step(client: Any, verify: Callable[[Any], Dict[str, Any]],
                rgb: Any, instruction: str, step: int, max_steps: int,
                history: List[str], collided: bool, episode_id: str,
                cfg: V7Config) -> Tuple[Any, Dict[str, Any], Dict[str, Any]]:
    if cfg.K < 1:
        raise ValueError("V7Config.K must be >= 1, got {}".format(cfg.K))

    candidates = []
    for k in range(cfg.K):
        seed_k = _seed_for(cfg.seed, episode_id, step, k)
        res = client.act(rgb, instruction, step, max_steps, history, collided,
                         temperature=cfg.temperature, seed=seed_k)
        v = verify(res)
        lsr = candidate_lsr(v["evaluator"])
        candidates.append((res, v, lsr, seed_k))

    lsr_values = [c[2] for c in candidates]
    best = max(lsr_values)
    selected_index = lsr_values.index(best)  # first-max: deterministic tie-break
    sel_res, sel_v, _sel_lsr, _sel_seed = candidates[selected_index]

    v7_meta = {
        "K": cfg.K,
        "temperature": cfg.temperature,
        "candidate_lsr": lsr_values,
        "selected_index": selected_index,
        "lsr_spread": round(max(lsr_values) - min(lsr_values), 6),
        "forward_passes": cfg.K,
        "seeds": [c[3] for c in candidates],
    }
    return sel_res, sel_v, v7_meta


# --------------------------------------------------------------------------- #
# V2: plan §6.2 passive verifier. Model output IDENTICAL to V1 (same
# prompt_builder.build_v0_v1_prompt/VLMClient path -- both only special-case
# condition=="V0", so "V2" already renders the V1 grounded-trace template and
# full schema with zero new prompt code). verify_step runs every step and its
# full evaluator block is logged, same as V1/V5. The executed action is
# ALWAYS the model's own action -- log-only, no gate, no substitution. See
# run_episode()'s V2 branch for the `assert executed == res.action` this
# guarantees at the code level, not just by convention.
#
# No dedicated run_v2_step() helper: this is exactly V0/V1's existing
# "else" branch body (call, verify, execute verbatim), so it's written
# inline in run_episode() rather than duplicating that shape in a function
# nothing else would call.
# --------------------------------------------------------------------------- #
@dataclass
class V2Config:
    # No runtime-tunable behavior -- V2 has no gate/thresholds to configure.
    # Dumped for self-description only, same frozen values the rest of the
    # pipeline already uses (verifier.py / spatial_rules.py / metrics.py).
    success_radius: float = 3.0
    tau_grnd: float = 0.5

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def load_v2_config(path: Optional[str] = None, **overrides: Any) -> V2Config:
    cfg = V2Config()
    if path and os.path.exists(path):
        import yaml
        with open(path, "r", encoding="utf-8") as f:
            raw = yaml.safe_load(f) or {}
        for k, v in raw.items():
            if hasattr(cfg, k):
                setattr(cfg, k, v)
    for k, v in overrides.items():
        if v is not None and hasattr(cfg, k):
            setattr(cfg, k, v)
    return cfg


def dump_v2_config(run_dir: str, run_id: str, cfg: V2Config,
                   extra: Optional[Dict[str, Any]] = None) -> str:
    os.makedirs(run_dir, exist_ok=True)
    path = os.path.join(run_dir, "config.json")
    payload = {"run_id": run_id, "condition": "V2", **cfg.to_dict(), **(extra or {})}
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    return path


# --------------------------------------------------------------------------- #
# V3: plan §5.5/§6.2 conservative execution gate. Same V1-identical trace +
# verifier as V2, plus gate.v3_execution_gate -- see that function's
# docstring in gate.py for the full case-by-case rationale and the spin-loop
# safety argument. run_v3_step here only owns the loop-breaker pre-check
# (mirroring run_v6_step's exact pattern); the gate call itself needs the
# `verify`/`act_with_feedback` closures that only exist inside run_episode's
# loop, same reason V5's gate is invoked inline there rather than from a
# separate helper -- so run_v3_step is deliberately thin.
# --------------------------------------------------------------------------- #
@dataclass
class V3Config:
    stop_threshold: float = 3.0        # plan's own threshold, independent of success_radius
    clearance_threshold: float = 0.35  # matches spatial_rules.THR.clear_corridor_min_m
    rotation_break_threshold: int = 6  # safety-net loop-breaker (same-direction guard, like V6's)
    # Dumped for self-description only, same frozen values the rest of the
    # pipeline (verifier.py / spatial_rules.py / metrics.py) already uses.
    success_radius: float = 3.0
    tau_grnd: float = 0.5

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def load_v3_config(path: Optional[str] = None, **overrides: Any) -> V3Config:
    cfg = V3Config()
    if path and os.path.exists(path):
        import yaml
        with open(path, "r", encoding="utf-8") as f:
            raw = yaml.safe_load(f) or {}
        for k, v in raw.items():
            if hasattr(cfg, k):
                setattr(cfg, k, v)
    for k, v in overrides.items():
        if v is not None and hasattr(cfg, k):
            setattr(cfg, k, v)
    return cfg


def dump_v3_config(run_dir: str, run_id: str, cfg: V3Config,
                   extra: Optional[Dict[str, Any]] = None) -> str:
    os.makedirs(run_dir, exist_ok=True)
    path = os.path.join(run_dir, "config.json")
    payload = {"run_id": run_id, "condition": "V3", **cfg.to_dict(), **(extra or {})}
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    return path


def run_v3_step_loop_break(history: List[str], cfg: V3Config, model: str
                           ) -> Optional[Tuple[VLMResult, Dict[str, Any]]]:
    """Checked BEFORE calling the model for the step -- if it fires, the
    caller must skip the model call and gate.v3_execution_gate entirely for
    this step (same no-substitution-when-forced contract V6/V6.1 have).
    Returns None if the guard doesn't fire. Discards rotation_loop_breaker's
    perceiver_block (a V6/V6.1-specific shape that doesn't apply here -- V3
    has no perceiver, so it's never written into V3's trace records)."""
    fired = gate.rotation_loop_breaker(history, cfg.rotation_break_threshold,
                                       model, same_direction_only=True)
    if fired is None:
        return None
    result, _perceiver_block_unused, loop_break = fired
    return result, loop_break


# --------------------------------------------------------------------------- #
# env
# --------------------------------------------------------------------------- #
def _load_r2r_config() -> Dict[str, Any]:
    """Loads configs/vln/r2r_grounding.yaml; falls back to the historical
    hardcoded values (identical to that file's defaults, and to
    semantic_env.py's own copy of this loader) if it's missing."""
    defaults = {
        "data_path_template": "data/datasets/vln/mp3d/r2r/v1/{split}/{split}.json.gz",
        "scenes_dir": "data/scene_datasets/",
        "base_config": "benchmark/nav/vln_r2r.yaml",
        "rgb_size": 512,
    }
    try:
        import yaml
        _root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        path = os.path.join(_root, "configs", "vln", "r2r_grounding.yaml")
        with open(path, "r", encoding="utf-8") as f:
            raw = yaml.safe_load(f) or {}
        defaults.update({k: v for k, v in raw.items() if v is not None})
    except Exception:
        pass
    return defaults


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
    r2r_cfg = _load_r2r_config()
    cfg = habitat.get_config(r2r_cfg["base_config"])
    with habitat.config.read_write(cfg):
        cfg.habitat.dataset.data_path = r2r_cfg["data_path_template"]
        cfg.habitat.dataset.scenes_dir = r2r_cfg["scenes_dir"]
        cfg.habitat.dataset.split = split
        try:
            cfg.habitat.environment.max_episode_steps = max_steps
        except Exception:
            pass
    return habitat.Env(config=cfg)


# --------------------------------------------------------------------------- #
# episode
# --------------------------------------------------------------------------- #
def run_episode(env, obs, client: VLMClient, action_names: Dict[str, str],
                writer: TraceWriter, step_writer: StepTraceWriter, run_id: str,
                condition: str, split: str, max_steps: int,
                id2name: Optional[Dict[int, str]] = None,
                allow_list: Optional[Set[str]] = None,
                max_retries: int = 1,
                success_radius: float = 3.0,
                v7_cfg: Optional[V7Config] = None,
                v7_verbose: bool = False,
                v6_cfg: Optional[V6Config] = None,
                perceiver: Optional[Any] = None,
                reasoner_client: Any = None,
                v6_verbose: bool = False,
                v6_1_cfg: Optional[V6Config] = None,
                v6_1_verbose: bool = False,
                v3_cfg: Optional[V3Config] = None,
                v3_verbose: bool = False,
                v2_verbose: bool = False,
                collision_feedback: bool = False) -> Dict[str, Any]:
    """Runs the CURRENT episode. `obs` is the observation from env.reset()."""
    condition = normalise_condition(condition)  # only V3_1/V4 are still deprecated aliases
    ep = env.current_episode
    ep_id = str(getattr(ep, "episode_id", "unknown"))
    scene_id = str(getattr(ep, "scene_id", "unknown"))
    instruction = instruction_of(ep)
    geo = geodesic_of(ep)

    # V6/V6.1 have two models (perceiver + reasoner) -- the reasoner is the
    # one that decides, so it's what gets recorded as "the model" for this
    # run, same as what make_run_id() already uses for their run_id.
    if condition in ("V6", "V6_1"):
        model_label = (v6_1_cfg if condition == "V6_1" else v6_cfg).reasoner_model
    else:
        model_label = client.model
    rec = EpisodeRecorder(ep_id, scene_id, instruction, condition,
                          model_label, split, geo)

    # V6.1: fresh per-episode sub-goal tracker -- must never persist across episodes.
    tracker = SubgoalTracker(instruction) if condition == "V6_1" else None

    history: List[str] = []
    v6_trail: List[Any] = []  # V6 --progress-memory: (step, landmarks), per episode
    collided = False
    step = 0
    gate_fired_steps = 0
    fallback_steps = 0
    total_retries = 0

    # --- "decision doubt" episode-level accumulators (V6 + --decision-doubt
    # only; stay at their zero defaults, and are cheap to carry, for every
    # other condition and for V6 with decision_doubt off). See rollout.py's
    # decision_doubt_resolve() for the per-step block these summarise. -------
    dd_steps_triggered = 0
    dd_confirmed = 0       # triggered, but revised_action == original_action
    dd_revised = 0         # triggered AND revised_action != original_action
    dd_extra_reasoner_calls = 0
    dd_env_step_calls = 0  # invariant, logged as a sanity check: always 0 by design
    dd_signal_counts: Dict[str, int] = {}
    # FAITHFULNESS: ground-truth landmark_visible (verify_step, same check LSR
    # uses) on the PRE-doubt trace vs. the POST-doubt (final, executed) trace,
    # for triggered steps where both sides are auto-verifiable. No extra model
    # calls -- both are checks against the already-available semantic/depth obs.
    dd_faith_considered = 0
    dd_faith_before_grounded = 0
    dd_faith_after_grounded = 0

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

        # --- V7: grounded best-of-N with LSR-verifier reranking -------------------
        v7_meta = None
        if condition == "V7":
            res, v, v7_meta = run_v7_step(
                client=client, verify=_verify, rgb=rgb, instruction=instruction,
                step=step, max_steps=max_steps, history=history, collided=collided,
                episode_id=ep_id, cfg=v7_cfg)
            conf = getattr(res, "confidence", None)
            executed = res.action
            gate_block = {"fired": False, "retries": 0, "fallback_used": False,
                          "model_action": res.action, "executed_action": res.action}
            if v7_verbose:
                print("  step {:3d}  K={}  selected={}  spread={:.3f}  LSRs={}".format(
                    step, v7_meta["K"], v7_meta["selected_index"],
                    v7_meta["lsr_spread"], v7_meta["candidate_lsr"]))
        # --- V6: grounding-split (perceiver -> frozen reasoner, image-blind) -----
        elif condition == "V6":
            res, perceiver_block, loop_break_block = run_v6_step(
                perceiver=perceiver, reasoner_client=reasoner_client, cfg=v6_cfg,
                instruction=instruction, step=step, max_steps=max_steps,
                history=history, collided=collided, rgb=rgb,
                semantic_obs=obs.get("semantic") if id2name is not None else None,
                depth_obs=obs.get("depth"), id2name=id2name, allow_list=allow_list,
                trail=v6_trail,
                region=(region_at(env.sim.semantic_scene.regions,
                                  env.sim.get_agent(0).get_state().position)[0]
                        if v6_cfg.region_line else None),
                route=route_cue_at(env) if v6_cfg.route_cue else None)
            conf = getattr(res, "confidence", None)
            executed = res.action
            v = _verify(res)

            # --- decision-doubt cost/outcome accumulation (no-op unless
            # v6_cfg.decision_doubt is set -- perceiver_block then carries no
            # "decision_doubt" key at all, see run_v6_step) -------------------
            dd_block = perceiver_block.get("decision_doubt")
            if dd_block is not None:
                dd_extra_reasoner_calls += dd_block["extra_reasoner_calls"]
                dd_env_step_calls += dd_block["env_step_calls"]  # always 0, see docstring
                if dd_block["triggered"]:
                    dd_steps_triggered += 1
                    dd_signal_counts[dd_block["signal"]] = \
                        dd_signal_counts.get(dd_block["signal"], 0) + 1
                    if dd_block["changed"]:
                        dd_revised += 1
                    else:
                        dd_confirmed += 1

                    # FAITHFULNESS: ground-truth landmark_visible before vs.
                    # after, on a triggered step only (nothing to compare
                    # otherwise). `v` (already computed above, on the FINAL
                    # executed `res`) is the "after" side; `v_before` reruns
                    # the SAME check against the pre-doubt trace -- no extra
                    # model call, just a semantic-mask check.
                    v_before = verify_step(
                        trace=dd_block["original_trace"], instruction=instruction,
                        action=dd_block["original_action"],
                        available_frame_ids=frames,
                        semantic_obs=obs.get("semantic") if id2name is not None else None,
                        depth_obs=obs.get("depth"), id2name=id2name, allow_list=allow_list,
                        distance_to_goal=dtg, success_radius=success_radius, parse_ok=True)
                    lv_before = v_before["evaluator"].get("landmark_visible")
                    lv_after = v["evaluator"].get("landmark_visible")
                    if lv_before is not None and lv_after is not None:
                        dd_faith_considered += 1
                        dd_faith_before_grounded += int(bool(lv_before))
                        dd_faith_after_grounded += int(bool(lv_after))
                    dd_block["landmark_visible_before"] = lv_before
                    dd_block["landmark_visible_after"] = lv_after
                # V3's gate pattern reused for the decision seam: "fired" ==
                # triggered, model_action/executed_action == before/after.
                gate_block = {"fired": dd_block["triggered"], "retries": 0,
                              "fallback_used": False,
                              "model_action": dd_block["original_action"],
                              "executed_action": dd_block["revised_action"]}
            else:
                gate_block = {"fired": False, "retries": 0, "fallback_used": False,
                              "model_action": res.action, "executed_action": res.action}

            if v6_verbose:
                lm_names = [lm.get("canonical_name") for lm in perceiver_block["landmarks"]]
                psr = perceiver_block["psr"]
                extra = ""
                if dd_block is not None:
                    if dd_block["triggered"]:
                        extra = ("  [DECISION-DOUBT mode={} signal={}] original={} "
                                 "revised={} changed={} extra_reasoner_calls={} "
                                 "env_step_calls={}").format(
                            dd_block["mode"], dd_block["signal"], dd_block["original_action"],
                            dd_block["revised_action"], dd_block["changed"],
                            dd_block["extra_reasoner_calls"], dd_block["env_step_calls"])
                    else:
                        extra = "  [DECISION-DOUBT mode={}] not triggered this step".format(
                            dd_block["mode"])
                print("  step {:3d}  landmarks={}  PSR={}  action={}  landmark_visible={}"
                     "{}{}".format(
                    step, lm_names, "-" if psr is None else round(psr, 3), executed,
                    v["evaluator"].get("landmark_visible"),
                    "  [LOOP-BREAK]" if loop_break_block else "", extra))
        # --- V6.1: V6 + sub-goal memory + alternating-turn-aware loop-breaker ----
        elif condition == "V6_1":
            res, perceiver_block, loop_break_block = run_v6_1_step(
                perceiver=perceiver, reasoner_client=reasoner_client, cfg=v6_1_cfg,
                tracker=tracker, instruction=instruction, step=step, max_steps=max_steps,
                history=history, collided=collided, rgb=rgb,
                semantic_obs=obs.get("semantic") if id2name is not None else None,
                depth_obs=obs.get("depth"), id2name=id2name, allow_list=allow_list)
            conf = getattr(res, "confidence", None)
            executed = res.action
            v = _verify(res)
            gate_block = {"fired": False, "retries": 0, "fallback_used": False,
                          "model_action": res.action, "executed_action": res.action}
            if v6_1_verbose:
                lm_names = [lm.get("canonical_name") for lm in perceiver_block["landmarks"]]
                psr = perceiver_block["psr"]
                sg = "{}/{}".format(perceiver_block.get("subgoal_index", 0) + 1,
                                    perceiver_block.get("subgoal_total", 1))
                print("  step {:3d}  subgoal={}  landmarks={}  PSR={}  action={}  "
                     "landmark_visible={}{}".format(
                    step, sg, lm_names, "-" if psr is None else round(psr, 3), executed,
                    v["evaluator"].get("landmark_visible"),
                    "  [LOOP-BREAK]" if loop_break_block else ""))
        # --- V2: passive verifier -- log-only, NEVER alters the executed action --
        elif condition == "V2":
            res = client.act(rgb, instruction, step, max_steps, history, collided)
            conf = getattr(res, "confidence", None)
            v = _verify(res)
            executed = res.action
            assert executed == res.action, \
                "V2 is log-only and must never alter the executed action"
            gate_block = None
            loop_break_block = None
            if v2_verbose:
                ev = v["evaluator"]
                print("  step {:3d}  action={}  schema_valid={}  landmark_visible={}  "
                     "spatial_relation_valid={}  instruction_span_valid={}  "
                     "action_consistent={}  executed==model_action: {}".format(
                    step, executed, ev["schema_valid"], ev["landmark_visible"],
                    ev["spatial_relation_valid"], ev["instruction_span_valid"],
                    ev["action_consistent"], executed == res.action))
        # --- V3: conservative execution gate (retry_once/block_and_continue/safe_rotate) --
        elif condition == "V3":
            fired = run_v3_step_loop_break(history, v3_cfg, client.model)
            if fired is not None:
                res, loop_break_block = fired
                conf = None
                executed = res.action
                v = _verify(res)
                gate_block = None
                if v3_verbose:
                    print("  step {:3d}  [LOOP-BREAK] consecutive_turns={} threshold={} "
                         "-> forced stop".format(
                        step, loop_break_block["consecutive_turns"],
                        loop_break_block["threshold"]))
            else:
                res = client.act(rgb, instruction, step, max_steps, history, collided)
                conf = getattr(res, "confidence", None)
                v = _verify(res)

                def _act_with_feedback(feedback, _rgb=rgb, _instr=instruction, _step=step,
                                       _max=max_steps, _hist=history, _coll=collided):
                    return client.act(_rgb, _instr, _step, _max, _hist, _coll, feedback=feedback)

                res, v, executed, gate_block = gate.v3_execution_gate(
                    res, v, _act_with_feedback, _verify, dtg,
                    v3_cfg.stop_threshold, v3_cfg.clearance_threshold)
                loop_break_block = None
                if gate_block["fired"]:
                    gate_fired_steps += 1
                if gate_block["retried"]:
                    total_retries += 1
                if v3_verbose:
                    if gate_block["fired"]:
                        print("  step {:3d}  GATE[{}]  {}  before={}  after={}".format(
                            step, gate_block["case"], gate_block["reason"],
                            gate_block["model_action"], gate_block["executed_action"]))
                    else:
                        print("  step {:3d}  action={}  gate: no override (dtg={} "
                             "clearance={})".format(
                            step, executed, gate_block["distance_to_goal"],
                            gate_block["central_clearance_m"]))
        else:
            # initial decision + verification
            res = client.act(rgb, instruction, step, max_steps, history, collided)
            conf = getattr(res, "confidence", None)
            v = _verify(res)

            # --- V5 GATE: reconsider ungrounded steps before committing --------------
            gate_block = {"fired": False, "retries": 0, "fallback_used": False,
                          "model_action": res.action, "executed_action": res.action}
            if condition == "V5":
                def _act_with_feedback(feedback, _rgb=rgb, _instr=instruction, _step=step,
                                       _max=max_steps, _hist=history, _coll=collided):
                    return client.act(_rgb, _instr, _step, _max, _hist, _coll, feedback=feedback)
                res, v, gate_block = gate.v5_reconsideration_gate(
                    res, v, _act_with_feedback, _verify, max_retries)
                executed = res.action
                if gate_block["fired"]:
                    gate_fired_steps += 1
                    total_retries += gate_block["retries"]
                if gate_block["fallback_used"]:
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
            gate=(gate_block if condition in ("V5", "V3") else None),
            v4=(v7_meta if condition == "V7" else None),
            perceiver=(perceiver_block if condition in ("V6", "V6_1") else None),
            loop_break=(loop_break_block if condition in ("V6", "V6_1", "V3") else None),
        ))

        act_key = action_names.get(executed) or action_names.get("turn_right")
        if collision_feedback:
            pos_before = np.array(env.sim.get_agent(0).get_state().position)
        obs = env.step(act_key)

        if collision_feedback:
            # vln_r2r.yaml has no "collisions" measurement, so the metric path
            # below is always False. Blocked = a 0.25 m forward step that moved
            # < 5 cm (wall-pushing), which feeds the prompt's collision note.
            moved = float(np.linalg.norm(
                np.array(env.sim.get_agent(0).get_state().position) - pos_before))
            collided = executed == "move_forward" and moved < 0.05
        else:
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
        "navigation_error": dtg,  # NE: final distance to goal, same value/units as distance_to_goal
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
    if condition == "V6" and v6_cfg is not None and v6_cfg.decision_doubt:
        # COST: extra reasoner calls spent, and the by-design zero env.step
        # cost (a re-prompt, never a real action).
        # A confirm/revise split for the whole episode -- for doubt_mode "A"
        # this IS the key number the design asks for: a high confirm_rate
        # empirically shows self-doubt doesn't correct this (anti-calibrated)
        # model, rather than assuming it up front.
        # FAITHFULNESS: fraction of triggered, auto-verifiable steps where the
        # cited landmark was actually grounded (verify_step's landmark_visible),
        # before vs. after doubt.
        metrics.update({
            "decision_doubt_enabled": True,
            "decision_doubt_mode": v6_cfg.doubt_mode,
            "decision_doubt_steps_triggered": dd_steps_triggered,
            "decision_doubt_confirmed": dd_confirmed,
            "decision_doubt_revised": dd_revised,
            "decision_doubt_confirm_rate": (round(dd_confirmed / dd_steps_triggered, 4)
                                            if dd_steps_triggered else None),
            "decision_doubt_revise_rate": (round(dd_revised / dd_steps_triggered, 4)
                                           if dd_steps_triggered else None),
            "decision_doubt_extra_reasoner_calls": dd_extra_reasoner_calls,
            "decision_doubt_env_step_calls": dd_env_step_calls,  # invariant: always 0
            "decision_doubt_signal_counts": dict(dd_signal_counts),
            "decision_doubt_faithfulness_considered": dd_faith_considered,
            "decision_doubt_faithfulness_before_rate": (
                round(dd_faith_before_grounded / dd_faith_considered, 4)
                if dd_faith_considered else None),
            "decision_doubt_faithfulness_after_rate": (
                round(dd_faith_after_grounded / dd_faith_considered, 4)
                if dd_faith_considered else None),
        })
    record = rec.finalise(metrics)
    writer.write(record)
    return metrics
