"""
tests/test_gate.py -- vln_grounding.gate coverage: V5's reconsideration gate
and the unified rotation loop-breaker (V6's same-direction-only guard, V6.1's
generalized any-direction guard -- now ONE function with a flag, see gate.py's
module docstring for why). Also covers prompt_builder.assert_no_image_content,
the modality-decoupling control every V6/V6.1 reasoner call runs through --
tested here rather than test_rollout.py since it's the same "gate the model's
inputs/outputs" concern as everything else in this file.

No network, no habitat env.

Run with:  python -m unittest tests/test_gate.py
       or: python -m unittest discover -s tests
"""

import os
import sys
import unittest

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(_PROJECT_ROOT, "src"))
sys.path.insert(0, _PROJECT_ROOT)

from vln_grounding import gate  # noqa: E402
from vln_grounding import prompt_builder as pb  # noqa: E402
from vln_grounding.schemas import VLMResult  # noqa: E402


def _vlm_result(action, landmark="door"):
    trace = {
        "active_instruction_span": "go to the kitchen",
        "evidence": [{"frame_id": 0, "landmark": landmark, "visual_relation": "front",
                     "description": "d"}],
        "navigation_state": {"progress": "in_progress", "obstacle_ahead": False,
                             "uncertain": False},
        "action": action,
        "confidence": 0.7,
    }
    return VLMResult(action=action, action_valid=True, trace=trace, raw_text="{}",
                     parse_ok=True, parse_error=None, latency_s=0.01,
                     model="stub", confidence=0.7)


def _verdict(landmark_visible):
    return {"evaluator": {"schema_valid": True, "landmark_visible": landmark_visible,
                          "spatial_relation_valid": None, "instruction_span_valid": True,
                          "action_consistent": True},
           "error_label": ("unsupported_landmark" if landmark_visible is False else None),
           "geom": {}}


# --------------------------------------------------------------------------- #
# gate 1: V5 reconsideration gate
# --------------------------------------------------------------------------- #
class IsUngroundedTest(unittest.TestCase):
    def test_true_when_landmark_or_relation_explicitly_failed(self):
        self.assertTrue(gate.is_ungrounded({"landmark_visible": False}))
        self.assertTrue(gate.is_ungrounded({"spatial_relation_valid": False}))

    def test_false_when_not_auto_verifiable_or_passing(self):
        self.assertFalse(gate.is_ungrounded({"landmark_visible": None}))
        self.assertFalse(gate.is_ungrounded({"landmark_visible": True}))


class ReconsiderFeedbackTest(unittest.TestCase):
    def test_echoes_the_models_own_cited_landmark(self):
        fb = gate.reconsider_feedback({"evidence": [{"landmark": "sofa"}]})
        self.assertIn("sofa", fb)

    def test_never_reveals_ground_truth_or_the_correct_action(self):
        fb = gate.reconsider_feedback({"evidence": [{"landmark": "sofa"}]})
        for leaked in ("move_forward", "turn_left", "turn_right", "the correct action is"):
            self.assertNotIn(leaked, fb)

    def test_handles_missing_evidence_without_crashing(self):
        fb = gate.reconsider_feedback({})
        self.assertIn("landmark", fb)


class V5ReconsiderationGateTest(unittest.TestCase):
    def test_fires_and_retries_until_grounded(self):
        res0 = _vlm_result("move_forward")
        v0 = _verdict(False)                       # ungrounded -> must retry
        reconsidered = _vlm_result("turn_left")

        calls = {"n": 0}

        def act_with_feedback(feedback):
            calls["n"] += 1
            self.assertIn("not clearly supported", feedback)
            return reconsidered

        def verify(res):
            return _verdict(True)                   # grounded on the retry

        res, v, block = gate.v5_reconsideration_gate(
            res0, v0, act_with_feedback, verify, max_retries=2)

        self.assertEqual(calls["n"], 1)
        self.assertTrue(block["fired"])
        self.assertEqual(block["retries"], 1)
        self.assertEqual(res.action, "turn_left")
        self.assertEqual(block["executed_action"], "turn_left")

    def test_stops_at_max_retries_even_if_still_ungrounded(self):
        res0 = _vlm_result("move_forward")
        v0 = _verdict(False)

        def act_with_feedback(feedback):
            return _vlm_result("turn_left")   # keeps coming back ungrounded

        def verify(res):
            return _verdict(False)

        res, v, block = gate.v5_reconsideration_gate(
            res0, v0, act_with_feedback, verify, max_retries=2)

        self.assertEqual(block["retries"], 2)   # never exceeds max_retries
        self.assertTrue(block["fired"])

    def test_does_not_fire_when_already_grounded(self):
        res0 = _vlm_result("move_forward")
        v0 = _verdict(True)

        def act_with_feedback(feedback):
            raise AssertionError("must not reconsider an already-grounded step")

        res, v, block = gate.v5_reconsideration_gate(
            res0, v0, act_with_feedback, lambda r: _verdict(True), max_retries=2)

        self.assertFalse(block["fired"])
        self.assertEqual(block["retries"], 0)
        self.assertEqual(res.action, "move_forward")


# --------------------------------------------------------------------------- #
# gates 2+3: unified rotation loop-breaker
# --------------------------------------------------------------------------- #
class ConsecutiveTurnsTest(unittest.TestCase):
    def test_same_direction_only_counts_trailing_run_of_one_direction(self):
        self.assertEqual(gate._consecutive_turns([], True), 0)
        self.assertEqual(gate._consecutive_turns(["turn_left"] * 4, True), 4)
        self.assertEqual(
            gate._consecutive_turns(["turn_left"] * 3 + ["turn_right"] * 2, True), 2)
        self.assertEqual(
            gate._consecutive_turns(["turn_left"] * 5 + ["move_forward"], True), 0)

    def test_any_direction_catches_alternating_turns(self):
        # episode 973's exact shape -- V6's same-direction-only guard missed
        # this; V6.1's any-direction guard must catch it.
        history = ["turn_right", "turn_left"] * 3
        self.assertEqual(gate._consecutive_turns(history, False), 6)
        self.assertEqual(gate._consecutive_turns(history, True), 1)  # V6's guard: misses it

    def test_any_direction_is_a_superset_of_same_direction(self):
        history = ["turn_left"] * 6
        self.assertEqual(gate._consecutive_turns(history, False),
                         gate._consecutive_turns(history, True))

    def test_broken_by_move_forward_in_both_modes(self):
        history = ["turn_right"] * 5 + ["move_forward"]
        self.assertEqual(gate._consecutive_turns(history, True), 0)
        self.assertEqual(gate._consecutive_turns(history, False), 0)


class OscillationLoopBreakerTest(unittest.TestCase):
    """V6's blind-spot fix: rotation_loop_breaker(same_direction_only=True)
    (V6's own primary guard) misses an alternating turn_left/turn_right
    dither with zero net position change; oscillation_loop_breaker is the
    SEPARATE, additional check that catches it."""

    def test_fires_on_alternating_turns_with_no_forward_progress(self):
        history = ["turn_right", "turn_left"] * 3  # episode 973's exact shape
        fired = gate.oscillation_loop_breaker(history, threshold=6, model="m")
        self.assertIsNotNone(fired)
        result, perceiver_block, loop_break = fired
        self.assertEqual(result.action, "stop")
        self.assertTrue(result.action_valid)
        self.assertTrue(loop_break["loop_break_fired"])
        self.assertEqual(loop_break["consecutive_turns"], 6)
        self.assertEqual(loop_break["threshold"], 6)
        self.assertEqual(loop_break["reason"], "oscillation")
        self.assertEqual(perceiver_block["landmarks"], [])  # no perception call happened

    def test_same_direction_spin_also_fires_any_direction_is_a_superset(self):
        history = ["turn_left"] * 6
        fired = gate.oscillation_loop_breaker(history, threshold=6, model="m")
        self.assertIsNotNone(fired)

    def test_does_not_fire_below_threshold(self):
        history = ["turn_right", "turn_left"] * 2  # only 4 turns
        self.assertIsNone(gate.oscillation_loop_breaker(history, threshold=6, model="m"))

    def test_broken_by_an_intervening_move_forward(self):
        history = ["turn_right", "turn_left", "turn_right", "move_forward",
                  "turn_left", "turn_right"]
        self.assertIsNone(gate.oscillation_loop_breaker(history, threshold=6, model="m"))

    def test_never_substitutes_a_different_action(self):
        history = ["turn_right", "turn_left"] * 4
        fired = gate.oscillation_loop_breaker(history, threshold=6, model="m")
        result, _pb, lb = fired
        self.assertEqual(result.action, "stop")
        self.assertTrue(lb["loop_break_fired"])


class RotationLoopBreakerTest(unittest.TestCase):
    def test_fires_and_returns_a_stop_only_forced_result(self):
        history = ["turn_left"] * 6
        fired = gate.rotation_loop_breaker(history, threshold=6, model="m",
                                           same_direction_only=True)
        self.assertIsNotNone(fired)
        result, perceiver_block, loop_break = fired
        self.assertEqual(result.action, "stop")
        self.assertTrue(result.action_valid)
        self.assertTrue(loop_break["loop_break_fired"])
        self.assertEqual(loop_break["consecutive_turns"], 6)
        self.assertEqual(loop_break["threshold"], 6)
        self.assertEqual(perceiver_block["landmarks"], [])  # no perception call happened

    def test_does_not_fire_below_threshold(self):
        history = ["turn_left"] * 5
        self.assertIsNone(gate.rotation_loop_breaker(history, threshold=6, model="m",
                                                      same_direction_only=True))

    def test_same_direction_only_false_catches_the_alternating_case(self):
        history = ["turn_right", "turn_left"] * 3
        self.assertIsNone(gate.rotation_loop_breaker(history, threshold=6, model="m",
                                                      same_direction_only=True))
        fired = gate.rotation_loop_breaker(history, threshold=6, model="m",
                                           same_direction_only=False)
        self.assertIsNotNone(fired)

    def test_never_substitutes_a_different_action(self):
        for threshold, n in [(6, 6), (6, 9), (3, 3), (1, 1)]:
            history = ["turn_right"] * n
            fired = gate.rotation_loop_breaker(history, threshold=threshold, model="m")
            result, _pb, lb = fired
            self.assertEqual(result.action, "stop")
            self.assertTrue(lb["loop_break_fired"])


# --------------------------------------------------------------------------- #
# modality-decoupling control (the "un-bypassable" image guard)
# --------------------------------------------------------------------------- #
class ImageGuardTest(unittest.TestCase):
    def test_raises_on_image_url_block(self):
        messages = [
            {"role": "system", "content": "you are a reasoner"},
            {"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,xx"}},
                {"type": "text", "text": "what do you see?"},
            ]},
        ]
        with self.assertRaises(RuntimeError):
            pb.assert_no_image_content(messages)

    def test_passes_on_text_only_messages(self):
        messages = [
            {"role": "system", "content": "you are a reasoner"},
            {"role": "user", "content": "plain text, no image"},
        ]
        pb.assert_no_image_content(messages)  # must not raise


class RotationBreakThresholdTest(unittest.TestCase):
    """run_vln.py --rotation-break-threshold 13: the same-direction guard stops at 13; the oscillation
    guard (threshold 6) fires only on turn runs containing both directions. Breakers are applied in
    run_v6_step's order: same-direction first, then oscillation."""
    L, R, F = "turn_left", "turn_right", "move_forward"

    @staticmethod
    def fires(history, rot, osc, mixed_only):
        r = gate.rotation_loop_breaker(history, rot, "m", same_direction_only=True)
        if r is not None:
            return r[2]["reason"]
        o = gate.oscillation_loop_breaker(history, osc, "m", mixed_only=mixed_only)
        return None if o is None else o[2]["reason"]

    def flag_on(self, history):
        return self.fires(history, rot=13, osc=6, mixed_only=True)

    def test_flag_on(self):
        L, R, F = self.L, self.R, self.F
        self.assertIsNone(self.flag_on([L] * 6))
        self.assertIsNone(self.flag_on([L] * 12))
        self.assertEqual(self.flag_on([L] * 13), "rotation")
        self.assertEqual(self.flag_on([L, R, L, R, L, R]), "oscillation")
        self.assertEqual(self.flag_on([L, L, L, L, L, R]), "oscillation")
        self.assertIsNone(self.flag_on([L, R, L, R, L]))          # mixed but only 5 turns
        self.assertIsNone(self.flag_on([R, R, F] + [L] * 12))     # a forward step resets the run

    def test_default_unchanged(self):
        L, R = self.L, self.R
        default = lambda h: self.fires(h, rot=6, osc=6, mixed_only=False)  # noqa: E731
        self.assertEqual(default([L] * 6), "rotation")           # original: same-direction stops at 6
        self.assertEqual(default([L, R, L, R, L, R]), "oscillation")
        self.assertEqual(default([L, L, L, L, L, R]), "oscillation")
        self.assertIsNone(default([L] * 5))
        # the default call path (no mixed_only argument) is identical to mixed_only=False everywhere
        import random
        rng = random.Random(0)
        for _ in range(2000):
            h = [rng.choice([L, R, self.F]) for _ in range(rng.randint(0, 20))]
            a = gate.oscillation_loop_breaker(h, 6, "m")
            b = gate.oscillation_loop_breaker(h, 6, "m", mixed_only=False)
            self.assertEqual(a is None, b is None)
            if a is not None:
                self.assertEqual(a[2], b[2])


if __name__ == "__main__":
    unittest.main()
