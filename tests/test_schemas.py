"""
tests/test_schemas.py -- vln_grounding.schemas coverage (new: previously these
shapes were implicit dict literals, never directly tested) plus
vlm_client.normalise_action, the action-normalization function every
condition's trace ultimately passes through.

No network, no habitat env.

Run with:  python -m unittest tests/test_schemas.py
       or: python -m unittest discover -s tests
"""

import os
import sys
import time
import unittest
from types import SimpleNamespace

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(_PROJECT_ROOT, "src"))
sys.path.insert(0, _PROJECT_ROOT)

from vln_grounding.schemas import ACTION_VOCAB, SCHEMA_VERSION, VLMResult, PerceiverResult  # noqa: E402
from vln_grounding.vlm_client import (normalise_action, _extract_json, _parse_confidence,  # noqa: E402
                                      _create_chat_completion, _call_with_hard_timeout,
                                      DashScopeCallError)


class ActionVocabTest(unittest.TestCase):
    def test_exactly_the_four_legal_actions(self):
        self.assertEqual(ACTION_VOCAB, {"move_forward", "turn_left", "turn_right", "stop"})

    def test_schema_version_is_a_string(self):
        self.assertIsInstance(SCHEMA_VERSION, str)
        self.assertTrue(SCHEMA_VERSION)


class VLMResultTest(unittest.TestCase):
    def test_stores_every_field_verbatim(self):
        r = VLMResult(action="stop", action_valid=True, trace={"action": "stop"},
                     raw_text='{"action":"stop"}', parse_ok=True, parse_error=None,
                     latency_s=0.5, model="qwen3-vl-plus", confidence=0.9)
        self.assertEqual(r.action, "stop")
        self.assertTrue(r.action_valid)
        self.assertEqual(r.trace, {"action": "stop"})
        self.assertTrue(r.parse_ok)
        self.assertIsNone(r.parse_error)
        self.assertEqual(r.model, "qwen3-vl-plus")
        self.assertEqual(r.confidence, 0.9)

    def test_confidence_defaults_to_none(self):
        r = VLMResult(action="stop", action_valid=True, trace={}, raw_text="",
                     parse_ok=True, parse_error=None, latency_s=0.0, model="m")
        self.assertIsNone(r.confidence)


class PerceiverResultTest(unittest.TestCase):
    def test_stores_every_field_verbatim(self):
        lm = [{"raw_name": "door", "canonical_name": "door",
              "spatial_hint": "front", "confidence": 0.8}]
        r = PerceiverResult(landmarks=lm, raw_text="{}", parse_ok=True,
                            carried_forward=False, latency_s=0.1, model="qwen3-vl-flash")
        self.assertEqual(r.landmarks, lm)
        self.assertFalse(r.carried_forward)
        self.assertEqual(r.model, "qwen3-vl-flash")


class NormaliseActionTest(unittest.TestCase):
    def test_exact_matches_pass_through_valid(self):
        for a in ("move_forward", "turn_left", "turn_right", "stop"):
            self.assertEqual(normalise_action(a), (a, True))

    def test_case_and_separator_insensitive(self):
        self.assertEqual(normalise_action("Move-Forward"), ("move_forward", True))
        self.assertEqual(normalise_action("TURN LEFT"), ("turn_left", True))

    def test_known_aliases_map_and_are_valid(self):
        self.assertEqual(normalise_action("forward"), ("move_forward", True))
        self.assertEqual(normalise_action("left"), ("turn_left", True))
        self.assertEqual(normalise_action("halt"), ("stop", True))
        self.assertEqual(normalise_action("done"), ("stop", True))

    def test_substring_match_is_valid_false(self):
        # contains a legal action as a substring but isn't a clean alias --
        # mapped, but flagged invalid so callers can track "model said something
        # weird" separately from "model chose a legal action."
        action, valid = normalise_action("please turn_left now")
        self.assertEqual(action, "turn_left")
        self.assertFalse(valid)

    def test_garbage_falls_back_to_turn_right_invalid(self):
        self.assertEqual(normalise_action("xyzzy"), ("turn_right", False))
        self.assertEqual(normalise_action(None), ("turn_right", False))
        self.assertEqual(normalise_action(123), ("turn_right", False))


class ExtractJsonTest(unittest.TestCase):
    def test_plain_json(self):
        self.assertEqual(_extract_json('{"action": "stop"}'), {"action": "stop"})

    def test_strips_markdown_fences(self):
        self.assertEqual(_extract_json('```json\n{"action": "stop"}\n```'),
                         {"action": "stop"})

    def test_extracts_embedded_object_from_prose(self):
        self.assertEqual(
            _extract_json('Sure, here you go: {"action": "stop"} thanks!'),
            {"action": "stop"})

    def test_unparseable_returns_none(self):
        self.assertIsNone(_extract_json("not json at all"))


class ParseConfidenceTest(unittest.TestCase):
    def test_clamps_into_0_1(self):
        self.assertEqual(_parse_confidence(1.5), 1.0)
        self.assertEqual(_parse_confidence(-0.5), 0.0)
        self.assertEqual(_parse_confidence(0.42), 0.42)

    def test_none_and_garbage_return_none(self):
        self.assertIsNone(_parse_confidence(None))
        self.assertIsNone(_parse_confidence("not a number"))


# --------------------------------------------------------------------------- #
# DashScope call timeout + retry-with-backoff (bug fix: a hung/failed call
# must degrade after bounded retries, never hang or crash the whole rollout).
# --------------------------------------------------------------------------- #
class _FakeClient:
    """Minimal stand-in for the OpenAI client's `.chat.completions.create`
    shape -- `behavior` is a list of callables (or exceptions to raise),
    consumed one per call."""
    def __init__(self, behavior):
        self.behavior = list(behavior)
        self.calls = 0
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        i = min(self.calls, len(self.behavior) - 1)
        self.calls += 1
        step = self.behavior[i]
        if isinstance(step, BaseException):
            raise step
        return step(**kwargs) if callable(step) else step


class CallWithHardTimeoutTest(unittest.TestCase):
    def test_returns_the_function_result_when_fast_enough(self):
        self.assertEqual(_call_with_hard_timeout(lambda: 42, timeout=1.0), 42)

    def test_reraises_the_functions_own_exception(self):
        def _boom():
            raise ValueError("nope")
        with self.assertRaises(ValueError):
            _call_with_hard_timeout(_boom, timeout=1.0)

    def test_raises_timeout_error_when_the_function_never_returns_in_time(self):
        def _slow():
            time.sleep(1.0)
            return "too late"
        with self.assertRaises(TimeoutError):
            _call_with_hard_timeout(_slow, timeout=0.05)


class CreateChatCompletionRetryTest(unittest.TestCase):
    def test_succeeds_on_first_attempt_no_retry(self):
        client = _FakeClient([SimpleNamespace(choices=[SimpleNamespace(
            message=SimpleNamespace(content="ok"))])])
        resp = _create_chat_completion(client, timeout=1.0, max_retries=2,
                                       backoff_base_s=0.001, model="m", messages=[])
        self.assertEqual(resp.choices[0].message.content, "ok")
        self.assertEqual(client.calls, 1)

    def test_retries_on_failure_then_succeeds(self):
        ok = SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="ok"))])
        client = _FakeClient([ConnectionError("transient"), ConnectionError("transient"), ok])
        resp = _create_chat_completion(client, timeout=1.0, max_retries=2,
                                       backoff_base_s=0.001, model="m", messages=[])
        self.assertEqual(resp.choices[0].message.content, "ok")
        self.assertEqual(client.calls, 3)  # 2 failures + 1 success = max_retries+1 attempts

    def test_raises_dashscope_call_error_after_exhausting_retries(self):
        client = _FakeClient([TimeoutError("stuck")])  # every attempt fails the same way
        with self.assertRaises(DashScopeCallError):
            _create_chat_completion(client, timeout=1.0, max_retries=2,
                                    backoff_base_s=0.001, model="m", messages=[])
        self.assertEqual(client.calls, 3)  # max_retries+1 total attempts, then gives up

    def test_a_call_that_never_returns_is_bounded_by_hard_timeout_and_retried(self):
        def _hang(**kwargs):
            time.sleep(1.0)
            return "unreachable"
        client = _FakeClient([_hang, _hang])
        t0 = time.time()
        with self.assertRaises(DashScopeCallError):
            _create_chat_completion(client, timeout=0.05, max_retries=1,
                                    backoff_base_s=0.001, model="m", messages=[])
        elapsed = time.time() - t0
        # bounded: ~2 attempts * 0.05s hard timeout each, not the function's 1.0s sleep
        self.assertLess(elapsed, 0.5)


if __name__ == "__main__":
    unittest.main()
