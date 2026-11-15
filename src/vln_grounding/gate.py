"""
gate.py -- every mechanism that can override or reconsider the model's
default action, in one place. Four gates, consolidated:

  1. V5's reconsideration gate: re-asks the model (with feedback, no oracle
     leakage) when its own claim fails verification, up to `max_retries`.
  2. V6's rotation loop-breaker: forces STOP after N consecutive SAME-
     direction turns.
  3. V6.1's rotation loop-breaker: forces STOP after N consecutive turns of
     EITHER direction (catches the alternating-dither case V6's guard missed
     -- episode 973: 25 turn_right / 23 turn_left interleaved, 48 of 60
     steps, V6's same-direction-only check never fired).
  4. V3's conservative execution gate: overrides ONLY on schema/frame errors
     (retry_once), a too-early stop (block_and_continue), or forward motion
     into a near obstacle (safe_rotate) -- never on verifier-uncertain, never
     to judge optimality. See `v3_execution_gate` below for the full rationale.
  5. V6's oscillation loop-breaker (`oscillation_loop_breaker`): a SECOND,
     additional check alongside (2) -- (2) only fires on a run of the SAME
     turn direction, so an alternating turn_left/turn_right dither with zero
     net position change slips past it and burns the whole step budget. This
     is (3)'s any-direction counting logic, reused as its own gate with its
     own threshold, so V6 (which still wants (2)'s tighter same-direction
     guard as its primary check) also gets (3)'s broader dither coverage.

(2) and (3) are now ONE function (`rotation_loop_breaker`) with a
`same_direction_only` flag, since (3) is a strict superset of (2) -- a run of
6 same-direction turns is also a run of 6 any-direction turns. This replaces
two near-duplicate implementations with one, parameterized.

V5's mistake (documented at the time) was substituting a DIFFERENT action
when ungrounded, which caused spin-loops of its own -- both rotation
loop-breakers deliberately do the opposite: they never pick an alternative
action, they only ever emit stop. V3's gate DOES substitute (the plan
specifies safe_rotate as a real substitution, unlike V5/V6/V6.1) -- so
rollout.py's run_v3_step wires (2)'s same-direction loop-breaker in as a
safety net ahead of it, to guarantee V3 can't reproduce V5's old bug.
"""

from typing import Any, Callable, Dict, List, Optional, Tuple

from vln_grounding.schemas import VLMResult

# --------------------------------------------------------------------------- #
# gate 1: V5's reconsideration gate
# --------------------------------------------------------------------------- #
def is_ungrounded(evaluator: Dict[str, Any]) -> bool:
    """A step is ungrounded if a verifiable claim was checked and FAILED."""
    return evaluator.get("landmark_visible") is False or \
        evaluator.get("spatial_relation_valid") is False


def reconsider_feedback(trace: Dict[str, Any]) -> str:
    """V5 reconsideration prompt. Echoes only the model's OWN cited landmark
    and says it wasn't supported -- it does NOT reveal ground truth or the
    right action (that would be oracle leakage). The gate TRIGGER is
    oracle-based; the CONTENT is not. V5 is therefore an oracle-gated upper
    bound, documented as such."""
    lm = ""
    ev = trace.get("evidence") if isinstance(trace, dict) else None
    if isinstance(ev, list) and ev and isinstance(ev[0], dict):
        lm = str(ev[0].get("landmark", "")).strip()
    who = 'the landmark you cited ("{}")'.format(lm) if lm else "the landmark you cited"
    return ("{} is not clearly supported by what is visible in this frame. "
           "Re-examine the image and choose the action best justified by what "
           "you can actually see.").format(who)


def v5_reconsideration_gate(res: VLMResult, v: Dict[str, Any],
                            act_with_feedback: Callable[[str], VLMResult],
                            verify: Callable[[VLMResult], Dict[str, Any]],
                            max_retries: int) -> Tuple[VLMResult, Dict[str, Any], Dict[str, Any]]:
    """`act_with_feedback(feedback_text)` re-calls the model with the caller's
    closed-over rgb/instruction/step/history (same pattern run_episode used
    inline before this was extracted). `verify(res)` is the caller's
    verify_step closure. Returns (res, v, gate_block) -- res/v are the FINAL
    (possibly reconsidered) decision and its verification."""
    gate = {"fired": False, "retries": 0, "fallback_used": False,
            "model_action": res.action, "executed_action": res.action}
    while is_ungrounded(v["evaluator"]) and gate["retries"] < max_retries:
        gate["fired"] = True
        gate["retries"] += 1
        res = act_with_feedback(reconsider_feedback(res.trace))
        v = verify(res)
    executed = res.action
    gate["model_action"] = res.action
    gate["executed_action"] = executed
    return res, v, gate


# --------------------------------------------------------------------------- #
# gates 2+3: rotation loop-breaker, unified
# --------------------------------------------------------------------------- #
def _consecutive_turns(history: List[str], same_direction_only: bool) -> int:
    if not history:
        return 0
    if same_direction_only:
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
    # any-direction: a strict superset of the same-direction count above.
    n = 0
    for a in reversed(history):
        if a in ("turn_left", "turn_right"):
            n += 1
        else:
            break
    return n


def forced_stop_result(model: str, threshold: int, n_turns: int, reason: str = "rotation"
                       ) -> Tuple[VLMResult, Dict[str, Any], Dict[str, Any]]:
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
                 "threshold": threshold, "reason": reason}
    return result, perceiver_block, loop_break


def rotation_loop_breaker(history: List[str], threshold: int, model: str,
                          same_direction_only: bool = False
                          ) -> Optional[Tuple[VLMResult, Dict[str, Any], Dict[str, Any]]]:
    """Checked BEFORE calling the perceiver/reasoner for the step -- if it
    fires, returns the forced-stop (result, perceiver_block, loop_break_block)
    tuple and the caller must skip the pipeline entirely for this step
    (proving no action substitution: the model is never even asked).
    Returns None if the guard doesn't fire.

    same_direction_only=True reproduces V6's original guard exactly (episode
    632/1056/1799/1800's rotation spins). same_direction_only=False (V6.1's
    default) also catches alternating dithering (episode 973)."""
    n_turns = _consecutive_turns(history, same_direction_only)
    if n_turns >= threshold:
        return forced_stop_result(model, threshold, n_turns, reason="rotation")
    return None


def oscillation_loop_breaker(history: List[str], threshold: int, model: str, mixed_only: bool = False
                             ) -> Optional[Tuple[VLMResult, Dict[str, Any], Dict[str, Any]]]:
    """V6's blind-spot fix: rotation_loop_breaker(same_direction_only=True)
    (V6's DEFAULT guard) only fires on a run of the SAME turn direction, so an
    alternating turn_left/turn_right dither with zero net position change
    (no intervening move_forward) -- the exact "agent spins in place" failure
    seen in the think-twice and decision-doubt smokes -- burns the whole step
    budget without ever tripping it.

    This is a SEPARATE, additional check (own config knob, own threshold) run
    ALONGSIDE the existing same-direction guard, not a replacement for it --
    same_direction_only=False here counts ANY consecutive turn regardless of
    direction (a strict superset of the same-direction count, see
    _consecutive_turns), so a mixed left/right run with no forward progress
    trips it even when the same-direction guard would not.

    Same STOP-only, no-substitution contract as rotation_loop_breaker (see
    that function's and this module's docstring for why a forced action
    substitution is NOT used here -- V5's old bug). Returns None if the guard
    doesn't fire."""
    n_turns = _consecutive_turns(history, same_direction_only=False)
    # mixed_only (run_vln.py --rotation-break-threshold): fire only on DITHERING -- a trailing turn
    # run that contains both left and right -- so long same-direction turns (e.g. a 12-step, 180-degree
    # turn-around) are governed by the same-direction guard alone. Default False = original behaviour.
    if mixed_only and not {"turn_left", "turn_right"} <= set(history[len(history) - n_turns:]):
        return None
    if n_turns >= threshold:
        return forced_stop_result(model, threshold, n_turns, reason="oscillation")
    return None


# --------------------------------------------------------------------------- #
# gate 4: V3's conservative execution gate (plan §5.5, §6.2)
#
# Deliberately narrow -- fires ONLY on these three objective, directly-
# computable conditions, never on verifier-uncertain (landmark_visible/
# spatial_relation_valid being None or False is NOT a trigger here -- that's
# V5's job, a different gate) and never to second-guess whether an action was
# the OPTIMAL choice:
#   1. schema invalid OR cited an unavailable frame -> retry_once (ONE re-ask,
#      not looped like V5's up-to-max_retries reconsideration)
#   2. stop with distance_to_goal > stop_threshold -> block_and_continue
#      (substitute move_forward -- the model claimed arrival prematurely)
#   3. move_forward with central_clearance_m < clearance_threshold ->
#      safe_rotate (substitute turn_right)
#
# Cases 2/3 are substitutions, not re-asks: the model is never called again,
# so res/v after this function still describe the MODEL's own claim (case 1's
# retry is the one exception -- a genuinely new model call) -- same
# model_action/executed_action split V5's gate already uses (see
# trace_logger.build_step_record's docstring: trace.action may legitimately
# differ from the executed action).
#
# Spin-loop safety is NOT this function's job -- rollout.py's run_v3_step
# checks rotation_loop_breaker(..., same_direction_only=True) BEFORE calling
# this at all, exactly like V6/V6.1 do, so repeated safe_rotate substitutions
# can never accumulate past `threshold` consecutive same-direction turns
# without being forced to STOP. That is what makes this gate safe to
# substitute at all, unlike V5's old mistake of substituting without a net.
# --------------------------------------------------------------------------- #
def v3_execution_gate(res: VLMResult, v: Dict[str, Any],
                      act_with_feedback: Callable[[str], VLMResult],
                      verify: Callable[[VLMResult], Dict[str, Any]],
                      distance_to_goal: Optional[float],
                      stop_threshold: float,
                      clearance_threshold: float,
                      ) -> Tuple[VLMResult, Dict[str, Any], str, Dict[str, Any]]:
    """Returns (res, v, executed_action, gate_block)."""
    block = {
        "fired": False, "case": None, "reason": None, "retried": False,
        "model_action": res.action, "executed_action": res.action,
        "distance_to_goal": distance_to_goal,
        "central_clearance_m": v.get("geom", {}).get("central_clearance_m"),
        "stop_threshold": stop_threshold, "clearance_threshold": clearance_threshold,
    }

    # --- case 1: schema invalid or an unavailable-frame citation -> retry_once
    if v["error_label"] in ("schema_error", "invalid_frame_reference"):
        block["retried"] = True
        feedback = (
            "Your previous response was not valid JSON with a legal action, or "
            "cited a frame_id that is not currently available. Respond with "
            "valid JSON, citing only the frame ids you were given.")
        res = act_with_feedback(feedback)
        v = verify(res)
        block["model_action"] = res.action
        block["executed_action"] = res.action
        block["central_clearance_m"] = v.get("geom", {}).get("central_clearance_m")

    executed = res.action

    # --- case 2: stop called too early -> block_and_continue
    if res.action == "stop" and distance_to_goal is not None \
            and distance_to_goal > stop_threshold:
        block["fired"] = True
        block["case"] = "block_and_continue"
        block["reason"] = ("stop with distance_to_goal={:.2f}m > stop_threshold={:.2f}m"
                           .format(distance_to_goal, stop_threshold))
        executed = "move_forward"

    # --- case 3: forward into a near-obstacle -> safe_rotate
    clearance = block["central_clearance_m"]
    if res.action == "move_forward" and clearance is not None \
            and clearance < clearance_threshold:
        block["fired"] = True
        block["case"] = "safe_rotate"
        block["reason"] = ("move_forward with central_clearance_m={:.3f} < "
                           "clearance_threshold={:.2f}".format(clearance, clearance_threshold))
        executed = "turn_right"

    block["executed_action"] = executed
    return res, v, executed, block
