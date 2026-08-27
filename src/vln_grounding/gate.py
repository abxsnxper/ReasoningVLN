"""
gate.py -- every mechanism that can override or reconsider the model's
default action, in one place. Three existing gates, consolidated:

  1. V2's reconsideration gate: re-asks the model (with feedback, no oracle
     leakage) when its own claim fails verification, up to `max_retries`.
  2. V3's rotation loop-breaker: forces STOP after N consecutive SAME-
     direction turns.
  3. V3.1's rotation loop-breaker: forces STOP after N consecutive turns of
     EITHER direction (catches the alternating-dither case V3's guard missed
     -- episode 973: 25 turn_right / 23 turn_left interleaved, 48 of 60
     steps, V3's same-direction-only check never fired).

(2) and (3) are now ONE function (`rotation_loop_breaker`) with a
`same_direction_only` flag, since (3) is a strict superset of (2) -- a run of
6 same-direction turns is also a run of 6 any-direction turns. This replaces
two near-duplicate implementations with one, parameterized.

V2's mistake (documented at the time) was substituting a DIFFERENT action
when ungrounded, which caused spin-loops of its own -- both rotation
loop-breakers deliberately do the opposite: they never pick an alternative
action, they only ever emit stop.
"""

from typing import Any, Callable, Dict, List, Optional, Tuple

from vln_grounding.schemas import VLMResult

# --------------------------------------------------------------------------- #
# gate 1: V2's reconsideration gate
# --------------------------------------------------------------------------- #
def is_ungrounded(evaluator: Dict[str, Any]) -> bool:
    """A step is ungrounded if a verifiable claim was checked and FAILED."""
    return evaluator.get("landmark_visible") is False or \
        evaluator.get("spatial_relation_valid") is False


def reconsider_feedback(trace: Dict[str, Any]) -> str:
    """V2 reconsideration prompt. Echoes only the model's OWN cited landmark
    and says it wasn't supported -- it does NOT reveal ground truth or the
    right action (that would be oracle leakage). The gate TRIGGER is
    oracle-based; the CONTENT is not. V2 is therefore an oracle-gated upper
    bound, documented as such."""
    lm = ""
    ev = trace.get("evidence") if isinstance(trace, dict) else None
    if isinstance(ev, list) and ev and isinstance(ev[0], dict):
        lm = str(ev[0].get("landmark", "")).strip()
    who = 'the landmark you cited ("{}")'.format(lm) if lm else "the landmark you cited"
    return ("{} is not clearly supported by what is visible in this frame. "
           "Re-examine the image and choose the action best justified by what "
           "you can actually see.").format(who)


def v2_reconsideration_gate(res: VLMResult, v: Dict[str, Any],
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


def forced_stop_result(model: str, threshold: int, n_turns: int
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
                 "threshold": threshold}
    return result, perceiver_block, loop_break


def rotation_loop_breaker(history: List[str], threshold: int, model: str,
                          same_direction_only: bool = False
                          ) -> Optional[Tuple[VLMResult, Dict[str, Any], Dict[str, Any]]]:
    """Checked BEFORE calling the perceiver/reasoner for the step -- if it
    fires, returns the forced-stop (result, perceiver_block, loop_break_block)
    tuple and the caller must skip the pipeline entirely for this step
    (proving no action substitution: the model is never even asked).
    Returns None if the guard doesn't fire.

    same_direction_only=True reproduces V3's original guard exactly (episode
    632/1056/1799/1800's rotation spins). same_direction_only=False (V3.1's
    default) also catches alternating dithering (episode 973)."""
    n_turns = _consecutive_turns(history, same_direction_only)
    if n_turns >= threshold:
        return forced_stop_result(model, threshold, n_turns)
    return None
