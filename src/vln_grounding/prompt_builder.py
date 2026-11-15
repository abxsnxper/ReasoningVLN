"""
prompt_builder.py -- every prompt template used anywhere in the pipeline,
plus the pure functions that render them, in one place.

Previously these were scattered: V0/V1 in vlm_client.py, the perceiver's in
perceiver.py, V6's reasoner in conditions/v3.py, V6.1's reasoner (a genuinely
different template -- sub-goal framing) in conditions/v3_1.py. Consolidating
them here doesn't change any wording -- every string below is verbatim from
its original location, verified by direct comparison during the move.

Also carries `assert_no_image_content()`, the modality-decoupling control for
V6/V6.1's reasoner: it's checked at the exact point the reasoner's outgoing
message list is assembled, so it lives with the prompt-building code that
produces that list, not off in a separate gating module.
"""

import os
from typing import Any, Dict, List, Optional

# --------------------------------------------------------------------------- #
# V0 / V1 (also used, unmodified, as V5's base decision and V7's candidate
# sampling prompt)
# --------------------------------------------------------------------------- #
SYSTEM = (
    "You are an indoor navigation agent in a photorealistic 3D house. You see "
    "one egocentric camera frame at a time and choose one discrete action. "
    "Describe only what is actually visible in the frame; never assume an "
    "object is present because the instruction mentions it. Respond with JSON "
    "only -- no prose, no markdown fences."
)

V1_TEMPLATE = """Instruction: "{instruction}"

Current step: {step}/{max_steps}
The current frame id is {step}.
Recent actions: {history}
{collision_note}
Available actions: move_forward (0.25m), turn_left (15 deg), turn_right (15 deg), stop

Return ONLY this JSON object:
{{
  "active_instruction_span": "the part of the instruction you are executing now",
  "evidence": [
    {{"frame_id": {step}, "landmark": "a single common category noun (see rule below), or a short phrase only if none fits", "visual_relation": "left|right|front|near", "description": "brief: what and where in the frame"}}
  ],
  "navigation_state": {{"progress": "in_progress|near_goal|arrived", "obstacle_ahead": true|false, "uncertain": true|false}},
  "action": "one of: move_forward, turn_left, turn_right, stop",
  "confidence": <a single number from 0.0 to 1.0 = how sure you are in this action>
}}

Rules:
- For each evidence "landmark", use ONE common category noun from this list when one applies:
  door, window, table, chair, sofa, bed, sink, toilet, stairs, counter, cabinet,
  shelf, mirror, plant, tv, curtain, bathtub, fireplace, column.
  Use a short free-form phrase ONLY if nothing in the list fits what you see.
- Cite only landmarks actually visible in THIS frame; use frame_id {step}.
- If the target landmark is not visible, turning to search beats moving blindly.
- Do not move_forward if a wall/obstacle fills the lower-centre of the frame.
- stop only when the instruction's destination is reached.
- confidence must reflect real certainty: low when the landmark is unclear or you are guessing.
"""

V0_TEMPLATE = """Instruction: "{instruction}"

Current step: {step}/{max_steps}
Recent actions: {history}
{collision_note}
Available actions: move_forward (0.25m), turn_left (15 deg), turn_right (15 deg), stop

Return ONLY this JSON object and nothing else:
{{"action": "one of: move_forward, turn_left, turn_right, stop"}}
"""


def build_v0_v1_prompt(condition: str, instruction: str, step: int, max_steps: int,
                       history: List[str], collided: bool,
                       feedback: Optional[str] = None) -> str:
    """condition == "V0" -> V0_TEMPLATE (action-only); anything else (V1, and
    V5's base decision before its gate, V7's candidate sampling) -> V1_TEMPLATE."""
    tmpl = V0_TEMPLATE if condition == "V0" else V1_TEMPLATE
    recent = history[-5:] if history else []
    note = ("NOTE: last move caused a collision; do not repeat it.\n"
            if collided else "")
    p = tmpl.format(
        instruction=instruction, step=step, max_steps=max_steps,
        history=str(recent) if recent else "none yet",
        collision_note=note,
    )
    if feedback:
        # Reconsideration note (V5 gate). Tells the model its claim was
        # unsupported; deliberately does NOT reveal ground truth or the answer.
        p += "\n\nRECONSIDER: " + feedback + "\n"
    return p


# --------------------------------------------------------------------------- #
# V6/V6.1 Stage 1: perceiver
# --------------------------------------------------------------------------- #
PERCEIVER_SYSTEM = (
    "You are a visual perception module for an indoor navigation agent. You "
    "see one egocentric camera frame. Extract ONLY landmarks that are "
    "actually visible in THIS frame -- never invent objects, and never infer "
    "objects from what an instruction might imply. Respond with JSON only -- "
    "no prose, no markdown fences."
)

def _load_allow_list_categories() -> List[str]:
    """Derives the perceiver's vocabulary DIRECTLY from
    configs/verifier_v1.yaml's landmark_categories, so it can never drift out
    of sync with what the verifier actually scores against -- exactly the bug
    class that motivated this consolidation (an earlier hardcoded copy of
    this string was missing categories the verifier already supported).
    Falls back to a hardcoded copy (identical to that file's list at the time
    of writing) if the YAML is missing.

    NOTE: this is the VERIFIER's ground-truth allow_list, used here only to
    seed the perceiver's prompt vocabulary. Never trim THIS list to change
    what the perceiver is told it can claim -- that would also change what
    the verifier scores against, corrupting ground-truth measurement. Use
    build_perceiver_prompt(exclude_categories=...) instead, which filters
    only the prompt-facing copy below."""
    fallback = ["bathtub", "bed", "cabinet", "chair", "counter", "curtain", "door",
               "fireplace", "mirror", "picture", "plant", "seating", "shelving",
               "sink", "sofa", "stairs", "stool", "table", "toilet", "tv_monitor",
               "window"]
    try:
        import yaml
        _root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        path = os.path.join(_root, "configs", "verifier_v1.yaml")
        with open(path, "r", encoding="utf-8") as f:
            raw = yaml.safe_load(f) or {}
        cats = raw.get("landmark_categories")
        return sorted(cats) if cats else fallback
    except Exception:
        return fallback


_ALLOW_LIST_CATEGORIES = _load_allow_list_categories()
ALLOW_LIST_HINT = ", ".join(_ALLOW_LIST_CATEGORIES)

PERCEIVER_TEMPLATE = """Look at this single frame from an indoor navigation agent.

List every landmark you can actually see. For each one, return an object with:
  "raw_name": whatever word you'd naturally use for it
  "canonical_name": map raw_name to ONE of these categories if it fits: {allow_list}.
                    Use raw_name verbatim ONLY if none of those categories fit.
  "spatial_hint": "left" | "right" | "front" | "near"
  "confidence": 0.0-1.0, how sure you are this object is really in the frame

Return ONLY this JSON object and nothing else:
{{"landmarks": [{{"raw_name": "...", "canonical_name": "...", "spatial_hint": "...", "confidence": 0.0}}]}}

If nothing is clearly identifiable, return {{"landmarks": []}}.
"""


def build_perceiver_prompt(exclude_categories: Optional[List[str]] = None) -> str:
    """`exclude_categories`, when given, drops those names from the PROMPT
    vocabulary only (what the perceiver is told it may claim) -- it never
    touches ALLOW_LIST_HINT or the verifier's ground-truth allow_list. Opt-in
    and additive: omitted (the default, used by every existing V6/V6.1 run),
    this renders byte-identical to the original unconditional template."""
    if not exclude_categories:
        return PERCEIVER_TEMPLATE.format(allow_list=ALLOW_LIST_HINT)
    excl = {c.strip().lower() for c in exclude_categories}
    kept = [c for c in _ALLOW_LIST_CATEGORIES if c.lower() not in excl]
    return PERCEIVER_TEMPLATE.format(allow_list=", ".join(kept))


# --------------------------------------------------------------------------- #
# shared: the modality-decoupling control + landmark handoff formatting
# --------------------------------------------------------------------------- #
def assert_no_image_content(messages: List[Dict[str, Any]]) -> None:
    """The scientific control: the frozen reasoner (V6/V6.1) must NEVER see
    the raw frame. Called unconditionally on the ACTUAL outgoing messages
    right before every reasoner API call -- not trusted from the caller, so
    it can't be silently bypassed by a future edit that adds an image block.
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
                    "V6/V6.1 reasoner call blocked an image content block -- "
                    "the frozen reasoner must NEVER see the raw frame. This is "
                    "the modality-decoupling control; refusing to send.")


def format_handoff(landmarks: List[Dict[str, Any]], mode: str) -> str:
    if mode != "text_list":
        # Extension point for future handoff variants (marked_image,
        # visual_tokens, ...) -- not implemented yet, fail loudly rather than
        # silently falling back to text_list under a different config name.
        raise NotImplementedError(
            "handoff_mode={!r} is not implemented -- only 'text_list' exists "
            "today (see prompt_builder.py's format_handoff).".format(mode))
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


# --------------------------------------------------------------------------- #
# V6 Stage 2: frozen reasoner
# --------------------------------------------------------------------------- #
REASONER_SYSTEM_V6 = (
    "You are a navigation reasoning module for an indoor agent. You do NOT "
    "see the camera frame directly -- you only receive a structured landmark "
    "list from a separate perception module, the instruction, and the recent "
    "action history. Reason ONLY from that list; never assume an object is "
    "present because the instruction mentions it or because you'd expect it "
    "there. Respond with JSON only -- no prose, no markdown fences."
)

REASONER_TEMPLATE_V6 = """Instruction: "{instruction}"

Current step: {step}/{max_steps}
Recent actions: {history}
{collision_note}{memory_note}{region_note}{route_note}Perceived landmarks this step (from a separate vision module, NOT your own sight):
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
- Do NOT reverse direction just to reverse it: check Recent actions above first. If your last 2+ actions were turns (the same direction repeated, or alternating turn_left/turn_right) and the perceived list still has nothing relevant, turning again is unlikely to help -- try move_forward instead (unless an obstacle is flagged) to reach a new vantage point rather than guessing another turn.
- Do not move_forward if the perceived list flags an obstacle immediately ahead.
- stop only when the instruction's destination is reached.
- confidence must reflect real certainty: low when the list is sparse, stale (carried forward), or you are guessing.
{route_rule}"""


def format_progress_memory(trail: List[Any], history: List[str],
                           max_action_runs: int = 10, max_landmarks: int = 8) -> str:
    """V6 --progress-memory: a compressed episode history, so the reasoner can
    judge which part of the instruction it has ALREADY done (plain V6 sees only
    the last 5 actions and the current frame, and was found to re-execute the
    first sentence forever). Built only from things the agent itself produced --
    its executed actions and the perceiver lists it was shown -- no oracle info.

    trail: [(step, landmarks)] for earlier steps; history: executed actions."""
    if not history and not trail:
        return ""
    runs: List[List[Any]] = []
    for a in history:
        if runs and runs[-1][0] == a:
            runs[-1][1] += 1
        else:
            runs.append([a, 1])

    # Counts of COMMANDED actions only -- no metres: a move_forward into a wall
    # moves ~0 m, so converting counts to distance told the reasoner it had walked
    # 8 m while pinned in place (smoke run, episode 632). Actual displacement would
    # leak collision info, which is --collision-feedback's job, kept separate.
    def _run(a: str, n: int) -> str:
        if a == "move_forward":
            return "forward x{}".format(n)
        if a in ("turn_left", "turn_right"):
            return "{} x{} ({} deg)".format(a[5:], n, n * 15)
        return "{} x{}".format(a, n)

    did = ", ".join(_run(a, n) for a, n in runs[-max_action_runs:])
    if len(runs) > max_action_runs:
        did = "... " + did
    n_fwd = sum(1 for a in history if a == "move_forward")

    # per landmark: contiguous step ranges it was listed in, with the hint at first sight
    seen: Dict[str, List[List[Any]]] = {}
    for st, lms in trail:
        for lm in lms or []:
            name = lm.get("canonical_name") or lm.get("raw_name")
            if not name:
                continue
            segs = seen.setdefault(name, [])
            if segs and segs[-1][1] == st - 1:
                segs[-1][1] = st
            elif not (segs and segs[-1][1] == st):
                segs.append([st, st, lm.get("spatial_hint") or "?"])
    recent = sorted(seen.items(), key=lambda kv: -kv[1][-1][1])[:max_landmarks]
    saw = "; ".join("{} ({})".format(name, ", ".join(
        ("step {}".format(a) if a == b else "steps {}-{}".format(a, b)) + " " + h
        for a, b, h in segs[-3:])) for name, segs in recent) or "nothing"

    return ("Your progress so far this episode (memory -- use it to judge which parts of the "
            "instruction you have ALREADY completed):\n"
            "  Actions: {} -- {} move_forward commands in total\n"
            "  Landmarks seen before this step: {}\n").format(did or "none", n_fwd, saw)


def format_region_note(region_category: str) -> str:
    """V6 --region-line: the Matterport3D region (room) category at the agent's
    position (semantic_support.region_at) -- ground-truth room information."""
    return "Current room/region: {}\n".format(region_category)


def format_route_note(direction: str) -> str:
    """V6 --route-cue (ORACLE diagnostic): direction of the next waypoint on the geodesic
    shortest path relative to the agent's heading (rollout.route_direction)."""
    return "Route direction (from the map): {}\n".format(direction)


# V6 --route-cue-rule (with --route-cue): appended to the Rules list so the reasoner acts on the cue.
ROUTE_CUE_RULE = ("- Route direction is reliable map information: if it says left or right, turn that way; "
                  "if it says behind, turn (either way) until it says ahead; if it says ahead, move forward "
                  "unless an obstacle is flagged.\n")


def build_reasoner_prompt_v6(instruction: str, step: int, max_steps: int,
                             history: List[str], collided: bool,
                             landmarks: List[Dict[str, Any]], carried_forward: bool,
                             handoff_mode: str, memory_note: str = "", region_note: str = "",
                             route_note: str = "", route_rule: str = "") -> str:
    """memory_note: format_progress_memory() output with --progress-memory;
    region_note: format_region_note() output with --region-line; route_note:
    format_route_note() output with --route-cue; route_rule: ROUTE_CUE_RULE with
    --route-cue-rule (appended to the Rules list). All "" by default, which renders
    byte-identical to the original V6 prompt."""
    recent = history[-5:] if history else []
    collision_note = ("NOTE: last move caused a collision; do not repeat it.\n"
                      if collided else "")
    carried_forward_note = (
        "NOTE: the perception module failed to parse this step; the landmark "
        "list above is CARRIED FORWARD from the last successful perception "
        "and may be stale.\n" if carried_forward else "")
    return REASONER_TEMPLATE_V6.format(
        instruction=instruction, step=step, max_steps=max_steps,
        history=str(recent) if recent else "none yet",
        collision_note=collision_note, memory_note=memory_note, region_note=region_note,
        route_note=route_note, route_rule=route_rule, landmark_list=format_handoff(landmarks, handoff_mode),
        carried_forward_note=carried_forward_note,
    )


# --------------------------------------------------------------------------- #
# V6.1 Stage 2: frozen reasoner, sub-goal-aware (genuinely different wording
# from V6 -- explicit current-sub-goal framing + the subgoal_complete field)
# --------------------------------------------------------------------------- #
REASONER_SYSTEM_V6_1 = REASONER_SYSTEM_V6  # identical framing; only the template differs

REASONER_TEMPLATE_V6_1 = """Full instruction: "{instruction}"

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
- Do NOT reverse direction just to reverse it: check Recent actions above first. If your last 2+ actions were turns (the same direction repeated, or alternating turn_left/turn_right) and the perceived list still has nothing relevant to the CURRENT sub-goal, turning again is unlikely to help -- try move_forward instead (unless an obstacle is flagged) to reach a new vantage point rather than guessing another turn.
- Do not move_forward if the perceived list flags an obstacle immediately ahead.
- subgoal_complete must reflect the CURRENT sub-goal only -- do not set it true just because you can see something related to a LATER part of the instruction.
- stop (the action) only when the instruction's FINAL destination is reached -- not merely the current sub-goal.
- confidence must reflect real certainty: low when the list is sparse, stale (carried forward), or you are guessing.
"""


def build_reasoner_prompt_v6_1(instruction: str, current_subgoal: str, sg_num: int,
                               sg_total: int, step: int, max_steps: int,
                               history: List[str], collided: bool,
                               landmarks: List[Dict[str, Any]], carried_forward: bool,
                               handoff_mode: str) -> str:
    recent = history[-5:] if history else []
    collision_note = ("NOTE: last move caused a collision; do not repeat it.\n"
                      if collided else "")
    carried_forward_note = (
        "NOTE: the perception module failed to parse this step; the landmark "
        "list above is CARRIED FORWARD from the last successful perception "
        "and may be stale.\n" if carried_forward else "")
    return REASONER_TEMPLATE_V6_1.format(
        instruction=instruction, sg_num=sg_num, sg_total=sg_total,
        current_subgoal=current_subgoal, step=step, max_steps=max_steps,
        history=str(recent) if recent else "none yet",
        collision_note=collision_note,
        landmark_list=format_handoff(landmarks, handoff_mode),
        carried_forward_note=carried_forward_note,
    )


# --------------------------------------------------------------------------- #
# "Decision doubt": AFTER the frozen reasoner has already picked an action,
# re-prompt it to reconsider BEFORE the action is executed
# (rollout.decision_doubt_resolve). Both doubt_mode variants ("A"
# self-reflection, "B" externally-triggered) share this ONE template -- only
# `doubt_reason` differs -- so the wording difference between them is
# confined to a single sentence, not two divergent templates.
# --------------------------------------------------------------------------- #
DECISION_DOUBT_SYSTEM_V6 = REASONER_SYSTEM_V6  # identical framing; only the template differs

DECISION_DOUBT_TEMPLATE_V6 = """Instruction: "{instruction}"

Current step: {step}/{max_steps}
Recent actions: {history}
{collision_note}Perceived landmarks this step (from a separate vision module, NOT your own sight):
{landmark_list}
{carried_forward_note}You already chose action "{original_action}" (confidence {original_confidence}), citing this evidence:
{evidence_summary}

{doubt_reason}

Reconsider carefully using ONLY the perceived landmarks above (still not your
own sight). You may CONFIRM the same action if it is still correct, or choose
a DIFFERENT action if reconsideration genuinely changes your judgement -- do
not change your answer just to appear responsive.

Available actions: move_forward (0.25m), turn_left (15 deg), turn_right (15 deg), stop

Return ONLY this JSON object:
{{
  "active_instruction_span": "the part of the instruction you are executing now",
  "evidence": [
    {{"frame_id": {step}, "landmark": "the canonical_name of a perceived landmark you are using, verbatim", "visual_relation": "left|right|front|near", "description": "brief: why this landmark matters for the current instruction"}}
  ],
  "navigation_state": {{"progress": "in_progress|near_goal|arrived", "obstacle_ahead": true|false, "uncertain": true|false}},
  "action": "one of: move_forward, turn_left, turn_right, stop",
  "confidence": <a single number from 0.0 to 1.0 = how sure you are in this (possibly revised) action>
}}
"""


def _format_evidence_summary(evidence: List[Dict[str, Any]]) -> str:
    if not evidence:
        return "(no evidence cited)"
    lines = []
    for e in evidence:
        if not isinstance(e, dict):
            continue
        lines.append("- {} ({}): {}".format(
            e.get("landmark", "?"), e.get("visual_relation", "?"), e.get("description", "")))
    return "\n".join(lines) if lines else "(no evidence cited)"


def build_decision_doubt_prompt_v6(instruction: str, step: int, max_steps: int,
                                   history: List[str], collided: bool,
                                   landmarks: List[Dict[str, Any]], carried_forward: bool,
                                   handoff_mode: str, original_action: str,
                                   original_confidence: Optional[float],
                                   evidence: List[Dict[str, Any]],
                                   doubt_reason: str) -> str:
    recent = history[-5:] if history else []
    collision_note = ("NOTE: last move caused a collision; do not repeat it.\n"
                      if collided else "")
    carried_forward_note = (
        "NOTE: the perception module failed to parse this step; the landmark "
        "list above is CARRIED FORWARD from the last successful perception "
        "and may be stale.\n" if carried_forward else "")
    conf_s = ("{:.2f}".format(original_confidence)
             if isinstance(original_confidence, (int, float)) else "?")
    return DECISION_DOUBT_TEMPLATE_V6.format(
        instruction=instruction, step=step, max_steps=max_steps,
        history=str(recent) if recent else "none yet",
        collision_note=collision_note,
        landmark_list=format_handoff(landmarks, handoff_mode),
        carried_forward_note=carried_forward_note,
        original_action=original_action, original_confidence=conf_s,
        evidence_summary=_format_evidence_summary(evidence),
        doubt_reason=doubt_reason,
    )
