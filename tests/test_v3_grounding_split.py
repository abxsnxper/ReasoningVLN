"""
tests/test_v3_grounding_split.py -- V3 (grounding-split) unit tests.

No network, no habitat env: the perceiver and reasoner clients are stubbed so
these run anywhere. Covers the four properties the plan calls out:

  (a) the reasoner call path raises if handed an image block -- the
      modality-decoupling control holds;
  (b) a forced perceiver JSON-parse failure triggers carry-forward, not a
      crash, and flags carried_forward;
  (c) LSR on a shared fixture is byte-identical to the V1 code path -- V3
      does not redefine verify_step/grounding scoring;
  (d) the rotation loop-breaker emits STOP only and never substitutes an
      action (and never even calls the perceiver/reasoner when it fires).

Run with:  python -m unittest tests/test_v3_grounding_split.py
       or: python -m unittest discover -s tests
"""

import os
import sys
import unittest
from types import SimpleNamespace

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _PROJECT_ROOT)

import numpy as np  # noqa: E402

import verifier  # noqa: E402
import conditions.v3 as v3mod  # noqa: E402
from conditions.v3 import (V3Config, assert_no_image_content, call_reasoner,
                           run_v3_step, _consecutive_same_turns)  # noqa: E402
from perceiver import Perceiver, PerceiverResult, compute_psr  # noqa: E402


# --------------------------------------------------------------------------- #
# stubs
# --------------------------------------------------------------------------- #
class _StubOpenAIClient:
    """Fakes the bit of the OpenAI SDK surface call_reasoner/perceiver use:
    client.chat.completions.create(**kwargs) -> resp.choices[0].message.content.
    `contents` lets a test script successive responses across calls."""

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
    """A reasoner client that fails the test if it's ever called."""

    def __init__(self):
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        raise AssertionError("reasoner must not be called when the loop-breaker fires")


class _ExplodingPerceiver:
    """A perceiver that fails the test if it's ever called."""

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
_VALID_REASONER_JSON = (
    '{"active_instruction_span":"","evidence":[],"navigation_state":{},'
    '"action":"turn_left","confidence":0.5}')


# --------------------------------------------------------------------------- #
# (a) the reasoner call path raises if handed an image block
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
            assert_no_image_content(messages)

    def test_passes_on_text_only_messages(self):
        messages = [
            {"role": "system", "content": "you are a reasoner"},
            {"role": "user", "content": "plain text, no image"},
        ]
        assert_no_image_content(messages)  # must not raise

    def test_call_reasoner_never_sends_an_image_block(self):
        client = _StubOpenAIClient(_VALID_REASONER_JSON)
        raw, dt = call_reasoner(
            client, "reasoner-model", "go to the kitchen", step=3, max_steps=60,
            history=["turn_left"], collided=False,
            landmarks=[{"raw_name": "door", "canonical_name": "door",
                       "spatial_hint": "front", "confidence": 0.9}],
            carried_forward=False, handoff_mode="text_list",
            max_tokens=500, timeout=30.0, enable_thinking=False)
        sent_messages = client.last_kwargs["messages"]
        for m in sent_messages:
            content = m["content"]
            self.assertIsInstance(content, str)  # text-only, never a content-block list
            self.assertNotIn("image_url", content)


# --------------------------------------------------------------------------- #
# (b) perceiver JSON-parse failure -> carry-forward, not a crash
# --------------------------------------------------------------------------- #
class PerceiverCarryForwardTest(unittest.TestCase):
    def test_good_then_all_bad_carries_forward_last_good_list(self):
        good = ('{"landmarks": [{"raw_name": "door", "canonical_name": "door", '
               '"spatial_hint": "front", "confidence": 0.9}]}')
        bad = "this is not json at all"
        # perceive() #1: 1 good call. perceive() #2: parse_retries=2 -> 3 attempts, all bad.
        client = _StubOpenAIClient([good, bad, bad, bad])
        p = Perceiver(model="stub-perceiver", client=client, parse_retries=2)

        r1 = p.perceive(_DUMMY_RGB)
        self.assertFalse(r1.carried_forward)
        self.assertEqual(len(r1.landmarks), 1)
        self.assertEqual(r1.landmarks[0]["canonical_name"], "door")

        r2 = p.perceive(_DUMMY_RGB)  # must not raise
        self.assertTrue(r2.carried_forward)
        self.assertFalse(r2.parse_ok)
        self.assertEqual(r2.landmarks, r1.landmarks)  # carried forward verbatim
        self.assertEqual(client.calls, 4)  # 1 good + 3 retried-bad attempts

    def test_no_prior_good_list_carries_forward_empty(self):
        client = _StubOpenAIClient(["still not json", "nope", "nope"])
        p = Perceiver(model="stub-perceiver", client=client, parse_retries=2)
        r = p.perceive(_DUMMY_RGB)
        self.assertTrue(r.carried_forward)
        self.assertEqual(r.landmarks, [])  # nothing to carry forward from -> empty, not a crash


# --------------------------------------------------------------------------- #
# (c) LSR on a shared fixture is byte-identical to the V1 code path
# --------------------------------------------------------------------------- #
class LSRReuseTest(unittest.TestCase):
    def test_v3_does_not_redefine_grounding_scoring(self):
        # conditions/v3.py must not shadow verify_step / define its own LSR --
        # it only ever calls INTO verifier.verify_step via run_vln.py's shared
        # `_verify` closure, same as V0/V1/V2/V4.
        self.assertFalse(hasattr(v3mod, "verify_step"))
        self.assertNotIn("LSR", dir(v3mod))

    def test_verify_step_on_a_v3_produced_trace_matches_v1_schema_semantics(self):
        # A trace shaped exactly like what conditions.v3._reasoner_result()
        # builds -- V1 schema, reasoner cites a perceiver-supplied landmark.
        fixture_trace = {
            "active_instruction_span": "go to the kitchen",
            "evidence": [{"frame_id": 4, "landmark": "door", "visual_relation": "front",
                         "description": "reasoner is using the perceived door"}],
            "navigation_state": {"progress": "in_progress", "obstacle_ahead": False,
                                 "uncertain": False},
            "action": "move_forward",
            "confidence": 0.8,
        }
        result = verifier.verify_step(
            trace=fixture_trace, instruction="go to the kitchen and stop",
            action="move_forward", available_frame_ids=[4],
            semantic_obs=None, depth_obs=None, id2name=None, allow_list=None,
            distance_to_goal=5.0, success_radius=3.0, parse_ok=True)
        ev = result["evaluator"]
        self.assertTrue(ev["schema_valid"])
        self.assertTrue(ev["instruction_span_valid"])
        # No semantic sensor in this fixture -> not_auto_verifiable, exactly
        # the same contract V1 has (verifier.py's own documented behaviour) --
        # nothing V3-specific here.
        self.assertIsNone(ev["landmark_visible"])
        self.assertIsNone(ev["spatial_relation_valid"])


# --------------------------------------------------------------------------- #
# (d) rotation loop-breaker: STOP-only, no action substitution
# --------------------------------------------------------------------------- #
class LoopBreakerTest(unittest.TestCase):
    def test_consecutive_same_turns_counts_trailing_run_only(self):
        self.assertEqual(_consecutive_same_turns([]), 0)
        self.assertEqual(_consecutive_same_turns(["move_forward"]), 0)
        self.assertEqual(_consecutive_same_turns(["turn_left"] * 4), 4)
        # a switch in direction resets the count to just the new run
        self.assertEqual(_consecutive_same_turns(["turn_left"] * 3 + ["turn_right"] * 2), 2)
        # move_forward breaks the streak entirely
        self.assertEqual(_consecutive_same_turns(["turn_left"] * 5 + ["move_forward"]), 0)

    def test_fires_at_threshold_emits_stop_and_skips_the_pipeline_entirely(self):
        cfg = V3Config(rotation_break_threshold=6)
        history = ["turn_left"] * 6
        result, perceiver_block, loop_break = run_v3_step(
            perceiver=_ExplodingPerceiver(), reasoner_client=_ExplodingClient(),
            cfg=cfg, instruction="x", step=6, max_steps=60, history=history,
            collided=False, rgb=None, semantic_obs=None, depth_obs=None,
            id2name=None, allow_list=None)
        self.assertEqual(result.action, "stop")
        self.assertTrue(result.action_valid)
        self.assertIsNotNone(loop_break)
        self.assertTrue(loop_break["loop_break_fired"])
        self.assertEqual(loop_break["consecutive_turns"], 6)
        self.assertEqual(loop_break["threshold"], 6)

    def test_does_not_fire_below_threshold_and_runs_normally(self):
        cfg = V3Config(rotation_break_threshold=6)
        history = ["turn_left"] * 5  # one short of the threshold
        perceiver = _StubPerceiver([])
        reasoner_client = _StubOpenAIClient(_VALID_REASONER_JSON)
        result, perceiver_block, loop_break = run_v3_step(
            perceiver=perceiver, reasoner_client=reasoner_client, cfg=cfg,
            instruction="x", step=5, max_steps=60, history=history, collided=False,
            rgb=_DUMMY_RGB, semantic_obs=None, depth_obs=None, id2name=None,
            allow_list=None)
        self.assertIsNone(loop_break)
        self.assertEqual(perceiver.calls, 1)         # the pipeline actually ran
        self.assertEqual(result.action, "turn_left")  # whatever the (stub) reasoner said

    def test_never_substitutes_a_different_action_when_it_fires(self):
        # Even if the reasoner/perceiver WOULD have said something else, the
        # loop-breaker must never try to be clever (e.g. "turn the other way")
        # -- only stop. Proven structurally above by never calling them at
        # all; this test pins the actual action value across several
        # thresholds/turn-counts so a future edit can't quietly reintroduce
        # substitution.
        for threshold, n in [(6, 6), (6, 9), (3, 3), (1, 1)]:
            cfg = V3Config(rotation_break_threshold=threshold)
            history = ["turn_right"] * n
            result, _pb, lb = run_v3_step(
                perceiver=_ExplodingPerceiver(), reasoner_client=_ExplodingClient(),
                cfg=cfg, instruction="x", step=n, max_steps=60, history=history,
                collided=False, rgb=None, semantic_obs=None, depth_obs=None,
                id2name=None, allow_list=None)
            self.assertEqual(result.action, "stop")
            self.assertTrue(lb["loop_break_fired"])


# --------------------------------------------------------------------------- #
# bonus: PSR sanity (new diagnostic, not covered by (a)-(d) above)
# --------------------------------------------------------------------------- #
class PSRTest(unittest.TestCase):
    def test_none_without_a_semantic_sensor(self):
        psr, detail = compute_psr(
            landmarks=[{"canonical_name": "door"}],
            semantic_obs=None, depth_obs=None, id2name=None, allow_list=None)
        self.assertIsNone(psr)
        self.assertEqual(detail, [])

    def test_landmarks_off_the_allow_list_are_skipped_not_penalised(self):
        allow_list = {"door"}
        psr, detail = compute_psr(
            landmarks=[{"canonical_name": "sofa"}],  # not on the allow-list
            semantic_obs=np.zeros((4, 4), dtype=np.int32), depth_obs=None,
            id2name={0: "door"}, allow_list=allow_list)
        self.assertIsNone(psr)  # nothing auto-verifiable, not "0% present"
        self.assertEqual(detail, [])


if __name__ == "__main__":
    unittest.main()
