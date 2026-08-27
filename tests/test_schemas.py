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
import unittest

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(_PROJECT_ROOT, "src"))
sys.path.insert(0, _PROJECT_ROOT)

from vln_grounding.schemas import ACTION_VOCAB, SCHEMA_VERSION, VLMResult, PerceiverResult  # noqa: E402
from vln_grounding.vlm_client import normalise_action, _extract_json, _parse_confidence  # noqa: E402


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


if __name__ == "__main__":
    unittest.main()
