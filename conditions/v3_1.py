"""
conditions/v3_1.py -- V3.1: V3's grounding-split, plus two reasoner-side fixes
identified from the V3 failure survey (episodes 229, 9, 32, 973, 1799, 1800):

  1. Explicit sub-goal progress memory. V3's reasoner re-derives "which part
     of the instruction am I on" from scratch every step, with nothing
     persistent -- it was repeatedly seen re-selecting or jumping between
     already-completed spans instead of advancing monotonically. V3.1 splits
     the instruction into ordered sub-goals ONCE per episode (SubgoalTracker)
     and tells the reasoner explicitly which one it's currently on; the
     pointer only ever advances, and only when the reasoner itself signals
     (via a new `subgoal_complete` field) that it finished the CURRENT one.

  2. A rotation loop-breaker that also catches alternating turns. V3's guard
     only fires on N consecutive SAME-direction turns; episode 973 dithered
     turn_right/turn_left for 48 of 60 steps and never tripped it. V3.1's
     guard fires on N consecutive turns of EITHER direction with no
     intervening move_forward -- a strict superset of V3's original check,
     same STOP-only response (no action substitution, per the same V2
     lesson V3's guard was already built around).

V3.1 is ADDITIVE: it does not modify conditions/v3.py, perceiver.py, or
run_vln.py's V0/V1/V2/V3/V4 dispatch. It reuses V3's own reusable pieces
(assert_no_image_content, _format_handoff, the perceiver stage, the V1 trace
schema) unchanged, so verifier.verify_step and metrics.py's grounding
functions work on V3.1 exactly as they do on V3 -- no redefinition.
"""

import json
import os
import re
import time
from typing import Any, Dict, List, Optional, Tuple

from vlm_client import VLMResult, _extract_json, _parse_confidence, normalise_action
from conditions.v3 import (V3Config, assert_no_image_content, _format_handoff,
                           _forced_stop_result)
from perceiver import compute_psr

# --------------------------------------------------------------------------- #
# config -- reuses V3Config as-is (no new fields needed for these two fixes)
# --------------------------------------------------------------------------- #
def load_v3_1_config(path: Optional[str] = None, **overrides: Any) -> V3Config:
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
    os.makedirs(run_dir, exist_ok=True)
    path = os.path.join(run_dir, "config.json")
    payload = {"run_id": run_id, "condition": "V3.1", **cfg.to_dict(), **(extra or {})}
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    return path


# --------------------------------------------------------------------------- #
# fix 1: explicit sub-goal progress memory
# --------------------------------------------------------------------------- #
def _segment_subgoals(instruction: str) -> List[str]:
    """Splits an instruction into ordered sub-goal clauses. Sentence- and
    newline-delimited -- a simple, transparent heuristic that matches both
    patterns seen in the R2R instructions surveyed (period-separated
    sentences, e.g. episode 229/310; newline-separated step lists, e.g.
    episode 9). Each returned piece is a literal substring of `instruction`
    (just whitespace-trimmed), so it stays valid for verifier.py's
    instruction_span_valid check with no extra work -- so this must split
    WITHOUT inserting any punctuation that isn't already in the text (an
    earlier version replaced newlines with ". " before splitting, which
    injected a period no substring check would ever find -- fixed here by
    splitting on newlines directly instead)."""
    parts = re.split(r"(?<=[.!?])\s+|\n+", instruction.strip())
    parts = [p.strip() for p in parts if p.strip()]
    return parts if parts else [instruction.strip()]


class SubgoalTracker:
    """Per-EPISODE state (construct fresh per episode, never reused across
    episodes): which sub-goal the reasoner is currently working on. The
    pointer only advances, and only when the reasoner itself signals it
    completed the CURRENT sub-goal on the step that gets executed -- this is
    the explicit memory V3 never had."""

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


# --------------------------------------------------------------------------- #
# fix 2: rotation loop-breaker that also catches alternating turns
# --------------------------------------------------------------------------- #
def _consecutive_turns(history: List[str]) -> int:
    """Length of the trailing run of ANY turn action (turn_left OR
    turn_right, in any mix), broken by move_forward or stop. A strict
    superset of V3's same-direction-only check: a run of 6 same-direction
    turns is also a run of 6 any-direction turns, so this catches everything
    V3's guard caught plus the alternating-dither case it missed (episode
    973: 25 turn_right / 23 turn_left interleaved, 48 of 60 steps, V3's
    guard never fired)."""
    n = 0
    for a in reversed(history):
        if a in ("turn_left", "turn_right"):
            n += 1
        else:
            break
    return n


# --------------------------------------------------------------------------- #
# Stage 2: frozen reasoner, sub-goal-aware -- text-only, NEVER the image
# --------------------------------------------------------------------------- #
REASONER_SYSTEM = (
    "You are a navigation reasoning module for an indoor agent. You do NOT "
    "see the camera frame directly -- you only receive a structured landmark "
    "list from a separate perception module, the instruction, and the recent "
    "action history. Reason ONLY from that list; never assume an object is "
    "present because the instruction mentions it or because you'd expect it "
    "there. Respond with JSON only -- no prose, no markdown fences."
)

REASONER_TEMPLATE = """Full instruction: "{instruction}"

You are currently working on sub-goal {sg_num} of {sg_total} -- focus ONLY on
completing this part before anything else:
  "{current_subgoal}"

Current step: {step}/{max_steps}
Recent actions: {history}
{collision_note}Perceived landmarks this step (from a separate vision module, NOT your own sight):
{landmark_list}
{carried_forward_note}Available actions: move_forward (0.25m), turn_left (15 deg), turn_right (15 deg), stop

Return ONLY this JSON object:
{{
  "active_instruction_span": "{current_subgoal}",
  "evidence": [
    {{"frame_id": {step}, "landmark": "the canonical_name of a perceived landmark you are using, verbatim", "visual_relation": "left|right|front|near", "description": "brief: why this landmark matters for the CURRENT sub-goal"}}
  ],
  "navigation_state": {{"progress": "in_progress|near_goal|arrived", "obstacle_ahead": true|false, "uncertain": true|false}},
  "action": "one of: move_forward, turn_left, turn_right, stop",
  "confidence": <a single number from 0.0 to 1.0 = how sure you are in this action>,
  "subgoal_complete": <true only if you have JUST finished the CURRENT sub-goal above and are ready to move to the next one; false if you are still working on it>
}}

Rules:
- Cite ONLY landmarks that appear in the perceived list above -- use their canonical_name exactly, and cite frame_id {step}.
- If the perceived list is empty or has nothing relevant to the CURRENT sub-goal, say so via "uncertain": true and prefer turning to search over moving blindly.
- Do not move_forward if the perceived list flags an obstacle immediately ahead.
- subgoal_complete must reflect the CURRENT sub-goal only -- do not set it true just because you can see something related to a LATER part of the instruction.
- stop (the action) only when the instruction's FINAL destination is reached -- not merely the current sub-goal.
- confidence must reflect real certainty: low when the list is sparse, stale (carried forward), or you are guessing.
"""


def call_reasoner(client: Any, model: str, instruction: str, current_subgoal: str,
                  sg_num: int, sg_total: int, step: int, max_steps: int,
                  history: List[str], collided: bool, landmarks: List[Dict[str, Any]],
                  carried_forward: bool, handoff_mode: str, max_tokens: int,
                  timeout: float, enable_thinking: bool) -> Tuple[str, float]:
    """Same call shape as conditions.v3.call_reasoner, with the current
    sub-goal injected and a `subgoal_complete` field requested. Still
    text-only, still asserts the image-blind control right before sending."""
    recent = history[-5:] if history else []
    collision_note = ("NOTE: last move caused a collision; do not repeat it.\n"
                      if collided else "")
    carried_forward_note = (
        "NOTE: the perception module failed to parse this step; the landmark "
        "list above is CARRIED FORWARD from the last successful perception "
        "and may be stale.\n" if carried_forward else "")
    prompt = REASONER_TEMPLATE.format(
        instruction=instruction, sg_num=sg_num, sg_total=sg_total,
        current_subgoal=current_subgoal, step=step, max_steps=max_steps,
        history=str(recent) if recent else "none yet",
        collision_note=collision_note,
        landmark_list=_format_handoff(landmarks, handoff_mode),
        carried_forward_note=carried_forward_note,
    )
    messages = [
        {"role": "system", "content": REASONER_SYSTEM},
        {"role": "user", "content": prompt},  # plain string -- no image_url block, ever
    ]
    assert_no_image_content(messages)  # un-bypassable scientific control (reused from V3)

    t0 = time.time()
    kwargs = dict(
        model=model, temperature=0, max_tokens=max_tokens, timeout=timeout,
        messages=messages, extra_body={"enable_thinking": enable_thinking},
    )
    resp = client.chat.completions.create(**kwargs)
    return resp.choices[0].message.content, time.time() - t0


def _reasoner_result(raw: str, latency: float, model: str,
                     current_subgoal: str) -> Tuple[VLMResult, bool]:
    """Parses the reasoner's response into the SAME V1-schema VLMResult V3
    uses, plus the new subgoal_complete signal (returned separately -- it's
    orchestration state, not part of the scored trace)."""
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
    subgoal_complete = bool(obj.get("subgoal_complete") is True)  # default False if absent/unparseable
    return result, subgoal_complete


# --------------------------------------------------------------------------- #
# orchestration: Stage 1 -> Stage 2, per step
# --------------------------------------------------------------------------- #
def run_v3_1_step(perceiver: Any, reasoner_client: Any, cfg: V3Config,
                  tracker: SubgoalTracker, instruction: str, step: int,
                  max_steps: int, history: List[str], collided: bool, rgb: Any,
                  semantic_obs: Any, depth_obs: Any, id2name: Any, allow_list: Any
                  ) -> Tuple[VLMResult, Dict[str, Any], Optional[Dict[str, Any]]]:
    """Returns (result, perceiver_block, loop_break_block). Mutates `tracker`
    in place when the reasoner signals it completed the current sub-goal --
    the caller owns `tracker` and must construct a fresh one per episode."""
    # --- upfront guard: rotation loop-breaker, now alternating-turn-aware ---
    n_turns = _consecutive_turns(history)
    if n_turns >= cfg.rotation_break_threshold:
        return _forced_stop_result(cfg.reasoner_model, cfg.rotation_break_threshold, n_turns)

    # --- Stage 1: perceiver (the ONLY stage that sees the image) -----------
    p = perceiver.perceive(rgb)
    psr, psr_detail = compute_psr(p.landmarks, semantic_obs, depth_obs, id2name, allow_list)
    perceiver_block = {
        "landmarks": p.landmarks, "raw_text": p.raw_text,
        "carried_forward": p.carried_forward, "psr": psr, "psr_detail": psr_detail,
        "subgoal_index": tracker.index, "subgoal_total": tracker.total(),
        "current_subgoal": tracker.current(),
    }

    # --- Stage 2: frozen reasoner, sub-goal-aware (NEVER sees the image) ---
    current_subgoal = tracker.current()
    raw = ""
    latency = 0.0
    subgoal_complete = False
    for _attempt in range(2):  # one schema-only retry, mirrors V1/V3
        raw, dt = call_reasoner(
            reasoner_client, cfg.reasoner_model, instruction, current_subgoal,
            tracker.index + 1, tracker.total(), step, max_steps, history, collided,
            p.landmarks, p.carried_forward, cfg.handoff_mode, cfg.max_tokens,
            cfg.timeout, cfg.enable_thinking)
        latency += dt
        obj = _extract_json(raw)
        if obj is not None and "action" in obj:
            break
    result, subgoal_complete = _reasoner_result(raw, latency, cfg.reasoner_model, current_subgoal)
    perceiver_block["subgoal_complete"] = subgoal_complete
    tracker.advance_if_complete(subgoal_complete)

    return result, perceiver_block, None
