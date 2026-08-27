"""
conditions/v3.py -- V3: grounding-split (modality-decoupling), NavGPT-style.

V3 is ADDITIVE. It does not alter V0/V1/V2/V4 dispatch or decide() behaviour
in run_vln.py -- it is a new branch. Stage 1 (perceiver.py) looks at the raw
frame and extracts a structured landmark list; Stage 2 (this module's frozen
reasoner) produces the grounded trace + action from ONLY the instruction, the
perceiver's landmark list, and action history. The reasoner NEVER sees the
raw image -- that is the experiment's core scientific control, and it is
enforced in code by assert_no_image_content(), called unconditionally on
every reasoner call's ACTUAL outgoing messages (not trusted from the caller).

The reasoner's output uses the SAME trace schema as V1 (active_instruction_span
/ evidence / navigation_state / action / confidence), so verifier.verify_step
and metrics.py's grounding_metrics() are reused completely UNCHANGED -- V3
does not redefine LSR/ILA/GSR. Verification itself happens the same way it
does for V0/V1/V2/V4: run_vln.py's `_verify` closure calls verify_step() on
whatever this module returns; this module never calls verify_step itself.
"""

import json
import os
import time
from dataclasses import asdict, dataclass
from typing import Any, Callable, Dict, List, Optional, Tuple

from vlm_client import VLMResult, _extract_json, _parse_confidence, normalise_action
from perceiver import compute_psr

# --------------------------------------------------------------------------- #
# config
# --------------------------------------------------------------------------- #
@dataclass
class V3Config:
    perceiver_model: str = "qwen3-vl-flash"
    reasoner_model: str = "qwen3-vl-plus"
    # Handoff format seam: only "text_list" is implemented. Future variants
    # (e.g. "marked_image" -- an annotated frame instead of text, or
    # "visual_tokens" -- embeddings instead of text) would be added to
    # _format_handoff() below; nothing here assumes text_list is the only
    # possibility, so adding one later doesn't require a rewrite.
    handoff_mode: str = "text_list"
    perceiver_parse_retries: int = 2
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


def dump_config(run_dir: str, run_id: str, cfg: V3Config,
                extra: Optional[Dict[str, Any]] = None) -> str:
    """Writes the fully-resolved V3 config (both model names, handoff_mode,
    all thresholds, + any extra run params) to <run_dir>/config.json."""
    os.makedirs(run_dir, exist_ok=True)
    path = os.path.join(run_dir, "config.json")
    payload = {"run_id": run_id, "condition": "V3", **cfg.to_dict(), **(extra or {})}
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    return path


# --------------------------------------------------------------------------- #
# Stage 2: frozen reasoner -- text-only, NEVER the image
# --------------------------------------------------------------------------- #
REASONER_SYSTEM = (
    "You are a navigation reasoning module for an indoor agent. You do NOT "
    "see the camera frame directly -- you only receive a structured landmark "
    "list from a separate perception module, the instruction, and the recent "
    "action history. Reason ONLY from that list; never assume an object is "
    "present because the instruction mentions it or because you'd expect it "
    "there. Respond with JSON only -- no prose, no markdown fences."
)

REASONER_TEMPLATE = """Instruction: "{instruction}"

Current step: {step}/{max_steps}
Recent actions: {history}
{collision_note}Perceived landmarks this step (from a separate vision module, NOT your own sight):
{landmark_list}
{carried_forward_note}Available actions: move_forward (0.25m), turn_left (15 deg), turn_right (15 deg), stop

Return ONLY this JSON object:
{{
  "active_instruction_span": "the part of the instruction you are executing now",
  "evidence": [
    {{"frame_id": {step}, "landmark": "the canonical_name of a perceived landmark you are using, verbatim", "visual_relation": "left|right|front|near", "description": "brief: why this landmark matters for the current instruction"}}
  ],
  "navigation_state": {{"progress": "in_progress|near_goal|arrived", "obstacle_ahead": true|false, "uncertain": true|false}},
  "action": "one of: move_forward, turn_left, turn_right, stop",
  "confidence": <a single number from 0.0 to 1.0 = how sure you are in this action>
}}

Rules:
- Cite ONLY landmarks that appear in the perceived list above -- use their canonical_name exactly, and cite frame_id {step}.
- If the perceived list is empty or has nothing relevant, say so via "uncertain": true and prefer turning to search over moving blindly.
- Do not move_forward if the perceived list flags an obstacle immediately ahead.
- stop only when the instruction's destination is reached.
- confidence must reflect real certainty: low when the list is sparse, stale (carried forward), or you are guessing.
"""


def assert_no_image_content(messages: List[Dict[str, Any]]) -> None:
    """The scientific control: the frozen reasoner must NEVER see the raw
    frame. Called unconditionally on the ACTUAL outgoing messages right
    before every reasoner API call -- not trusted from the caller, so it
    can't be silently bypassed by a future edit that adds an image block.
    """
    for m in messages:
        content = m.get("content")
        if not isinstance(content, list):
            continue
        for block in content:
            if not isinstance(block, dict):
                continue
            btype = block.get("type")
            if btype == "image_url" or "image_url" in block or \
                    (isinstance(btype, str) and btype.startswith("image")):
                raise RuntimeError(
                    "V3 reasoner call blocked an image content block -- the "
                    "frozen reasoner must NEVER see the raw frame. This is "
                    "the modality-decoupling control; refusing to send.")


def _format_handoff(landmarks: List[Dict[str, Any]], mode: str) -> str:
    if mode != "text_list":
        # Extension point for future handoff variants (marked_image,
        # visual_tokens, ...) -- not implemented yet, fail loudly rather than
        # silently falling back to text_list under a different config name.
        raise NotImplementedError(
            "handoff_mode={!r} is not implemented -- only 'text_list' exists "
            "today (see conditions/v3.py's _format_handoff).".format(mode))
    if not landmarks:
        return "(none perceived)"
    lines = []
    for lm in landmarks:
        conf = lm.get("confidence")
        conf_s = "{:.2f}".format(conf) if isinstance(conf, (int, float)) else "?"
        lines.append("- {} (raw: \"{}\", {}, confidence {})".format(
            lm.get("canonical_name") or lm.get("raw_name") or "?",
            lm.get("raw_name") or "?",
            lm.get("spatial_hint") or "position unknown",
            conf_s))
    return "\n".join(lines)


def call_reasoner(client: Any, model: str, instruction: str, step: int,
                  max_steps: int, history: List[str], collided: bool,
                  landmarks: List[Dict[str, Any]], carried_forward: bool,
                  handoff_mode: str, max_tokens: int, timeout: float,
                  enable_thinking: bool) -> Tuple[str, float]:
    """Stage 2 API call. Builds a TEXT-ONLY message list (instruction +
    landmark list + history -- never the image), asserts that control right
    before sending, and returns (raw_text, latency_s)."""
    recent = history[-5:] if history else []
    collision_note = ("NOTE: last move caused a collision; do not repeat it.\n"
                      if collided else "")
    carried_forward_note = (
        "NOTE: the perception module failed to parse this step; the landmark "
        "list above is CARRIED FORWARD from the last successful perception "
        "and may be stale.\n" if carried_forward else "")
    prompt = REASONER_TEMPLATE.format(
        instruction=instruction, step=step, max_steps=max_steps,
        history=str(recent) if recent else "none yet",
        collision_note=collision_note,
        landmark_list=_format_handoff(landmarks, handoff_mode),
        carried_forward_note=carried_forward_note,
    )
    messages = [
        {"role": "system", "content": REASONER_SYSTEM},
        {"role": "user", "content": prompt},  # plain string -- no image_url block, ever
    ]
    assert_no_image_content(messages)  # un-bypassable scientific control

    t0 = time.time()
    kwargs = dict(
        model=model, temperature=0, max_tokens=max_tokens, timeout=timeout,
        messages=messages, extra_body={"enable_thinking": enable_thinking},
    )
    resp = client.chat.completions.create(**kwargs)
    return resp.choices[0].message.content, time.time() - t0


def _reasoner_result(raw: str, latency: float, model: str) -> VLMResult:
    """Parses the reasoner's response into the SAME VLMResult/trace shape
    V1 uses -- one schema-only retry is the caller's job (see run_v3_step);
    this just does the parse-or-fallback, reusing vlm_client's own helpers
    (normalise_action, _parse_confidence) for identical fallback semantics."""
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


# --------------------------------------------------------------------------- #
# rotation loop-breaker -- STOP-only, no action substitution
# --------------------------------------------------------------------------- #
def _consecutive_same_turns(history: List[str]) -> int:
    """Length of the trailing run of the SAME turn action (turn_left or
    turn_right) in `history`, broken by move_forward, stop, or a switch to
    the other turn direction. 0 if the last action wasn't a turn."""
    if not history:
        return 0
    last = history[-1]
    if last not in ("turn_left", "turn_right"):
        return 0
    n = 0
    for a in reversed(history):
        if a == last:
            n += 1
        else:
            break
    return n


def _forced_stop_result(model: str, threshold: int, n_turns: int
                        ) -> Tuple[VLMResult, Dict[str, Any], Dict[str, Any]]:
    """V2's mistake was substituting a DIFFERENT action when ungrounded,
    which caused spin-loops of its own. V3's loop-breaker does the opposite:
    it never picks an alternative action, it only ever emits stop."""
    trace = {
        "active_instruction_span": "",
        "evidence": [],
        "navigation_state": {"progress": "in_progress", "obstacle_ahead": False,
                             "uncertain": True},
        "action": "stop",
        "confidence": None,
    }
    result = VLMResult(action="stop", action_valid=True, trace=trace, raw_text="",
                       parse_ok=True, parse_error=None, latency_s=0.0,
                       model=model, confidence=None)
    perceiver_block = {"landmarks": [], "raw_text": "", "carried_forward": False,
                       "psr": None, "psr_detail": []}
    loop_break = {"loop_break_fired": True, "consecutive_turns": n_turns,
                 "threshold": threshold}
    return result, perceiver_block, loop_break


# --------------------------------------------------------------------------- #
# orchestration: Stage 1 -> Stage 2, per step
# --------------------------------------------------------------------------- #
def run_v3_step(perceiver: Any, reasoner_client: Any, cfg: V3Config,
                instruction: str, step: int, max_steps: int,
                history: List[str], collided: bool, rgb: Any,
                semantic_obs: Any, depth_obs: Any, id2name: Any,
                allow_list: Any) -> Tuple[VLMResult, Dict[str, Any], Optional[Dict[str, Any]]]:
    """Returns (result, perceiver_block, loop_break_block).

    `perceiver` is any object exposing .perceive(rgb) -> PerceiverResult
    (perceiver.Perceiver in production; a stub in tests). `reasoner_client`
    is any OpenAI-compatible client object (production: vlm_client._client();
    tests: a stub whose .chat.completions.create(**kwargs) is stubbed).
    """
    # --- upfront guard: rotation loop-breaker, STOP-only, no substitution ---
    n_turns = _consecutive_same_turns(history)
    if n_turns >= cfg.rotation_break_threshold:
        return _forced_stop_result(cfg.reasoner_model, cfg.rotation_break_threshold, n_turns)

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
    result = None
    for _attempt in range(2):  # one schema-only retry, mirrors V1's vlm_client.act()
        raw, dt = call_reasoner(
            reasoner_client, cfg.reasoner_model, instruction, step, max_steps,
            history, collided, p.landmarks, p.carried_forward, cfg.handoff_mode,
            cfg.max_tokens, cfg.timeout, cfg.enable_thinking)
        latency += dt
        obj = _extract_json(raw)
        if obj is not None and "action" in obj:
            break
        # loop retries once
    result = _reasoner_result(raw, latency, cfg.reasoner_model)

    return result, perceiver_block, None
