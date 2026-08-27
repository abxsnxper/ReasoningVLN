"""
tests/test_v3_1.py -- V3.1 unit tests: the two reasoner-side fixes added on
top of V3 (explicit sub-goal memory, alternating-turn-aware loop-breaker).

No network, no habitat env -- stubbed the same way as test_v3_grounding_split.py.
Covers:
  (a) sub-goal segmentation and the tracker's monotonic-advance-only behaviour
      (never regresses, never overflows past the last sub-goal, only advances
      when the reasoner itself signals completion);
  (b) the generalized loop-breaker fires on alternating turns -- the exact
      gap episode 973 exposed in V3's original same-direction-only guard --
      while still firing on same-direction spins (no regression);
  (c) STOP-only, no action substitution, same invariant V3's guard has;
  (d) V3.1 does not redefine verify_step / grounding scoring, same as V3.

Run with:  python -m unittest tests/test_v3_1.py
"""

import os
import sys
import unittest
from types import SimpleNamespace

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _PROJECT_ROOT)

import numpy as np  # noqa: E402

import verifier  # noqa: E402
import conditions.v3_1 as v31mod  # noqa: E402
from conditions.v3 import V3Config  # noqa: E402
from conditions.v3_1 import (SubgoalTracker, _segment_subgoals, _consecutive_turns,
                             run_v3_1_step)  # noqa: E402
from perceiver import PerceiverResult  # noqa: E402


class _StubOpenAIClient:
    def __init__(self, contents):
        self.contents = contents if isinstance(contents, list) else [contents]
        self.calls = 0
        self.last_kwargs = None
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        self.last_kwargs = kwargs
        content = self.contents[min(self.calls, len(self.contents) - 1)]
        self.calls += 1
        message = SimpleNamespace(content=content)
        choice = SimpleNamespace(message=message)
        return SimpleNamespace(choices=[choice])


class _ExplodingClient:
    def __init__(self):
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        raise AssertionError("reasoner must not be called when the loop-breaker fires")


class _ExplodingPerceiver:
    def perceive(self, rgb):
        raise AssertionError("perceiver must not be called when the loop-breaker fires")


class _StubPerceiver:
    def __init__(self, landmarks):
        self.landmarks = landmarks
        self.calls = 0

    def perceive(self, rgb):
        self.calls += 1
        return PerceiverResult(landmarks=self.landmarks, raw_text="{}", parse_ok=True,
                               carried_forward=False, latency_s=0.01, model="stub")


_DUMMY_RGB = np.zeros((8, 8, 3), dtype=np.uint8)


def _reasoner_json(action, subgoal_complete):
    return ('{{"active_instruction_span":"","evidence":[],"navigation_state":{{}},'
           '"action":"{}","confidence":0.5,"subgoal_complete":{}}}').format(
        action, "true" if subgoal_complete else "false")


# --------------------------------------------------------------------------- #
# (a) sub-goal segmentation + monotonic-advance-only tracker
# --------------------------------------------------------------------------- #
class SubgoalTrackerTest(unittest.TestCase):
    def test_segments_sentences_and_newlines(self):
        self.assertEqual(
            _segment_subgoals("Walk out of the sauna. Walk by the Jacuzzi. Stop."),
            ["Walk out of the sauna.", "Walk by the Jacuzzi.", "Stop."])
        self.assertEqual(
            _segment_subgoals("Go forward one meter\nGo to the chairs\nGo to the door."),
            ["Go forward one meter", "Go to the chairs", "Go to the door."])

    def test_no_sentence_boundary_is_one_subgoal(self):
        self.assertEqual(_segment_subgoals("stop"), ["stop"])

    def test_advances_only_when_signaled_complete(self):
        t = SubgoalTracker("Walk to the door. Turn left. Stop at the table.")
        self.assertEqual(t.index, 0)
        t.advance_if_complete(False)
        self.assertEqual(t.index, 0)  # not signaled -> no advance
        t.advance_if_complete(True)
        self.assertEqual(t.index, 1)
        self.assertEqual(t.current(), "Turn left.")

    def test_never_overflows_past_the_last_subgoal(self):
        t = SubgoalTracker("A. B.")
        t.advance_if_complete(True)
        t.advance_if_complete(True)
        t.advance_if_complete(True)
        self.assertEqual(t.index, 1)  # capped at len(subgoals)-1
        self.assertEqual(t.current(), "B.")

    def test_never_regresses(self):
        # the tracker has no operation that can move the index backward at all
        t = SubgoalTracker("A. B. C.")
        t.advance_if_complete(True)
        self.assertEqual(t.index, 1)
        t.advance_if_complete(False)
        t.advance_if_complete(False)
        self.assertEqual(t.index, 1)  # still 1, not reset or moved


# --------------------------------------------------------------------------- #
# (b) generalized loop-breaker: alternating turns AND same-direction spins
# --------------------------------------------------------------------------- #
class AlternatingTurnGuardTest(unittest.TestCase):
    def test_catches_alternating_turns_v3_original_guard_missed(self):
        # episode 973's exact shape: alternating, no single direction run >= 6
        history = ["turn_right", "turn_left"] * 3
        self.assertEqual(_consecutive_turns(history), 6)

    def test_still_catches_same_direction_spins(self):
        self.assertEqual(_consecutive_turns(["turn_left"] * 6), 6)

    def test_broken_by_move_forward(self):
        self.assertEqual(_consecutive_turns(["turn_right"] * 5 + ["move_forward"]), 0)

    def test_fires_stop_only_on_alternating_turns(self):
        cfg = V3Config(rotation_break_threshold=6)
        history = ["turn_right", "turn_left"] * 3  # 6 alternating turns
        result, perceiver_block, loop_break = run_v3_1_step(
            perceiver=_ExplodingPerceiver(), reasoner_client=_ExplodingClient(),
            cfg=cfg, tracker=SubgoalTracker("Go to the door."), instruction="Go to the door.",
            step=6, max_steps=60, history=history, collided=False, rgb=None,
            semantic_obs=None, depth_obs=None, id2name=None, allow_list=None)
        self.assertEqual(result.action, "stop")
        self.assertTrue(loop_break["loop_break_fired"])
        self.assertEqual(loop_break["consecutive_turns"], 6)

    def test_does_not_fire_below_threshold_and_runs_normally(self):
        cfg = V3Config(rotation_break_threshold=6)
        history = ["turn_right", "turn_left"] * 2  # only 4 alternating turns
        perceiver = _StubPerceiver([])
        reasoner_client = _StubOpenAIClient(_reasoner_json("turn_left", False))
        tracker = SubgoalTracker("Go to the door.")
        result, perceiver_block, loop_break = run_v3_1_step(
            perceiver=perceiver, reasoner_client=reasoner_client, cfg=cfg,
            tracker=tracker, instruction="Go to the door.", step=4, max_steps=60,
            history=history, collided=False, rgb=_DUMMY_RGB, semantic_obs=None,
            depth_obs=None, id2name=None, allow_list=None)
        self.assertIsNone(loop_break)
        self.assertEqual(perceiver.calls, 1)
        self.assertEqual(result.action, "turn_left")


# --------------------------------------------------------------------------- #
# (c) subgoal_complete signal correctly advances the tracker across calls
# --------------------------------------------------------------------------- #
class SubgoalAdvancementIntegrationTest(unittest.TestCase):
    def test_reasoner_signal_advances_tracker_for_the_next_step(self):
        cfg = V3Config(rotation_break_threshold=6)
        tracker = SubgoalTracker("Walk to the door. Turn left at the table.")
        perceiver = _StubPerceiver([{"canonical_name": "door", "raw_name": "door",
                                    "spatial_hint": "front", "confidence": 0.8}])
        reasoner_client = _StubOpenAIClient([
            _reasoner_json("move_forward", True),   # completes sub-goal 1
            _reasoner_json("turn_left", False),      # working on sub-goal 2
        ])
        self.assertEqual(tracker.current(), "Walk to the door.")
        run_v3_1_step(perceiver=perceiver, reasoner_client=reasoner_client, cfg=cfg,
                      tracker=tracker, instruction="Walk to the door. Turn left at the table.",
                      step=0, max_steps=60, history=[], collided=False, rgb=_DUMMY_RGB,
                      semantic_obs=None, depth_obs=None, id2name=None, allow_list=None)
        self.assertEqual(tracker.current(), "Turn left at the table.")
        run_v3_1_step(perceiver=perceiver, reasoner_client=reasoner_client, cfg=cfg,
                      tracker=tracker, instruction="Walk to the door. Turn left at the table.",
                      step=1, max_steps=60, history=["move_forward"], collided=False,
                      rgb=_DUMMY_RGB, semantic_obs=None, depth_obs=None, id2name=None,
                      allow_list=None)
        self.assertEqual(tracker.current(), "Turn left at the table.")  # last -> stays


# --------------------------------------------------------------------------- #
# (d) V3.1 does not redefine grounding scoring
# --------------------------------------------------------------------------- #
class LSRReuseTest(unittest.TestCase):
    def test_v3_1_does_not_redefine_grounding_scoring(self):
        self.assertFalse(hasattr(v31mod, "verify_step"))
        self.assertNotIn("LSR", dir(v31mod))

    def test_verify_step_on_a_v3_1_produced_trace(self):
        fixture_trace = {
            "active_instruction_span": "Walk to the door.",
            "evidence": [{"frame_id": 0, "landmark": "door", "visual_relation": "front",
                         "description": "using the perceived door"}],
            "navigation_state": {"progress": "in_progress", "obstacle_ahead": False,
                                 "uncertain": False},
            "action": "move_forward",
            "confidence": 0.8,
        }
        result = verifier.verify_step(
            trace=fixture_trace, instruction="Walk to the door. Turn left at the table.",
            action="move_forward", available_frame_ids=[0],
            semantic_obs=None, depth_obs=None, id2name=None, allow_list=None,
            distance_to_goal=5.0, success_radius=3.0, parse_ok=True)
        ev = result["evaluator"]
        self.assertTrue(ev["schema_valid"])
        self.assertTrue(ev["instruction_span_valid"])  # sub-goal is a literal substring


if __name__ == "__main__":
    unittest.main()
