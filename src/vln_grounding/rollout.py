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
from vln_grounding.vlm_client import (VLMClient, _extract_json, _parse_confidence,
                                      normalise_action)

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
    seed: int = 100
    max_tokens: int = 500
    enable_thinking: bool = True
    timeout: float = 180.0
    # Dumped for self-description only -- same frozen values the rest of the
    # pipeline (verifier.py / spatial_rules.py / metrics.py) already uses.
    success_radius: float = 3.0
    tau_grnd: float = 0.5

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
# V6 Stage 2: frozen reasoner call + result parsing
# --------------------------------------------------------------------------- #
def call_reasoner_v6(client: Any, model: str, instruction: str, step: int,
                     max_steps: int, history: List[str], collided: bool,
                     landmarks: List[Dict[str, Any]], carried_forward: bool,
                     handoff_mode: str, max_tokens: int, timeout: float,
                     enable_thinking: bool) -> Tuple[str, float]:
    import time
    prompt = pb.build_reasoner_prompt_v6(instruction, step, max_steps, history,
                                         collided, landmarks, carried_forward, handoff_mode)
    messages = [
        {"role": "system", "content": pb.REASONER_SYSTEM_V6},
        {"role": "user", "content": prompt},  # plain string -- no image_url block, ever
    ]
    pb.assert_no_image_content(messages)  # un-bypassable scientific control

    t0 = time.time()
    kwargs = dict(
        model=model, temperature=0, max_tokens=max_tokens, timeout=timeout,
        messages=messages, extra_body={"enable_thinking": enable_thinking},
    )
    resp = client.chat.completions.create(**kwargs)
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


def run_v6_step(perceiver: Any, reasoner_client: Any, cfg: V6Config,
                instruction: str, step: int, max_steps: int,
                history: List[str], collided: bool, rgb: Any,
                semantic_obs: Any, depth_obs: Any, id2name: Any,
                allow_list: Any) -> Tuple[VLMResult, Dict[str, Any], Optional[Dict[str, Any]]]:
    """Returns (result, perceiver_block, loop_break_block).

    `perceiver` is any object exposing .perceive(rgb) -> PerceiverResult
    (vlm_client.Perceiver in production; a stub in tests). `reasoner_client`
    is any OpenAI-compatible client object.
    """
    fired = gate.rotation_loop_breaker(history, cfg.rotation_break_threshold,
                                       cfg.reasoner_model, same_direction_only=True)
    if fired is not None:
        return fired

    # --- Stage 1: perceiver (the ONLY stage that sees the image) -----------
    p = perceiver.perceive(rgb)
    psr, psr_detail = compute_psr(p.landmarks, semantic_obs, depth_obs, id2name, allow_list)
    perceiver_block = {
        "landmarks": p.landmarks, "raw_text": p.raw_text,
        "carried_forward": p.carried_forward, "psr": psr, "psr_detail": psr_detail,
    }

    # --- Stage 2: frozen reasoner (NEVER sees the image) --------------------
    raw = ""
    latency = 0.0
    for _attempt in range(2):  # one schema-only retry, mirrors V1's vlm_client.act()
        raw, dt = call_reasoner_v6(
            reasoner_client, cfg.reasoner_model, instruction, step, max_steps,
            history, collided, p.landmarks, p.carried_forward, cfg.handoff_mode,
            cfg.max_tokens, cfg.timeout, cfg.enable_thinking)
        latency += dt
        obj = _extract_json(raw)
        if obj is not None and "action" in obj:
            break
        # loop retries once
    result = _reasoner_result_v6(raw, latency, cfg.reasoner_model)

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
                       timeout: float, enable_thinking: bool) -> Tuple[str, float]:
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
        model=model, temperature=0, max_tokens=max_tokens, timeout=timeout,
        messages=messages, extra_body={"enable_thinking": enable_thinking},
    )
    resp = client.chat.completions.create(**kwargs)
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
        raw, dt = call_reasoner_v6_1(
            reasoner_client, cfg.reasoner_model, instruction, current_subgoal,
            tracker.index + 1, tracker.total(), step, max_steps, history, collided,
            p.landmarks, p.carried_forward, cfg.handoff_mode, cfg.max_tokens,
            cfg.timeout, cfg.enable_thinking)
        latency += dt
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
                v2_verbose: bool = False) -> Dict[str, Any]:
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
                depth_obs=obs.get("depth"), id2name=id2name, allow_list=allow_list)
            conf = getattr(res, "confidence", None)
            executed = res.action
            v = _verify(res)
            gate_block = {"fired": False, "retries": 0, "fallback_used": False,
                          "model_action": res.action, "executed_action": res.action}
            if v6_verbose:
                lm_names = [lm.get("canonical_name") for lm in perceiver_block["landmarks"]]
                psr = perceiver_block["psr"]
                print("  step {:3d}  landmarks={}  PSR={}  action={}  landmark_visible={}"
                     "{}".format(
                    step, lm_names, "-" if psr is None else round(psr, 3), executed,
                    v["evaluator"].get("landmark_visible"),
                    "  [LOOP-BREAK]" if loop_break_block else ""))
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
