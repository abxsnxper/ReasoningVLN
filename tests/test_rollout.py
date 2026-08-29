"""
tests/test_rollout.py -- vln_grounding.rollout coverage: condition dispatch
(V6/V6.1 perceiver+reasoner pipeline, V7 best-of-N reranking) and the
Perceiver's carry-forward behavior it depends on. Migrates
test_v4_reranking.py's three properties onto the new import paths, plus
SubgoalTracker/segmentation coverage (moved here from test_v3_1.py, since
both classes now live in rollout.py, not a separate conditions/ module) and a
Perceiver carry-forward test (moved from test_v3_grounding_split.py --
Perceiver itself now lives in vlm_client.py, but it's exercised here as part
of the V6 step-dispatch pipeline, same as before).

No network, no habitat env.

Run with:  python -m unittest tests/test_rollout.py
       or: python -m unittest discover -s tests
"""

import logging
import os
import sys
import unittest
from collections import defaultdict
from types import SimpleNamespace

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(_PROJECT_ROOT, "src"))
sys.path.insert(0, _PROJECT_ROOT)

import numpy as np  # noqa: E402

from vln_grounding import rollout  # noqa: E402
from vln_grounding.rollout import (V6Config, V7Config, candidate_lsr, run_v7_step,
                                   run_v6_step, run_v6_1_step, SubgoalTracker,
                                   _segment_subgoals)  # noqa: E402
from vln_grounding.schemas import VLMResult, PerceiverResult  # noqa: E402
from vln_grounding.vlm_client import Perceiver  # noqa: E402
from vln_grounding.trace_logger import build_step_record  # noqa: E402
from vln_grounding import metrics  # noqa: E402


# --------------------------------------------------------------------------- #
# stubs
# --------------------------------------------------------------------------- #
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
_VALID_REASONER_JSON = (
    '{"active_instruction_span":"","evidence":[],"navigation_state":{},'
    '"action":"turn_left","confidence":0.5}')


def _reasoner_json_v6_1(action, subgoal_complete):
    return ('{{"active_instruction_span":"","evidence":[],"navigation_state":{{}},'
           '"action":"{}","confidence":0.5,"subgoal_complete":{}}}').format(
        action, "true" if subgoal_complete else "false")


class _StubVLMClient:
    """Mimics VLMClient.act()'s signature for V7."""

    def __init__(self, actions):
        self.actions = actions
        self.calls = []

    def act(self, rgb, instruction, step, max_steps, history, collided,
           feedback=None, temperature=0.0, seed=None):
        i = len(self.calls)
        self.calls.append({"temperature": temperature, "seed": seed})
        action = self.actions[i % len(self.actions)]
        trace = {
            "active_instruction_span": "go to the kitchen",
            "evidence": [{"frame_id": step, "landmark": "door",
                         "visual_relation": "front", "description": "a door ahead"}],
            "navigation_state": {"progress": "in_progress", "obstacle_ahead": False,
                                 "uncertain": False},
            "action": action,
            "confidence": 0.6,
        }
        return VLMResult(action=action, action_valid=True, trace=trace,
                         raw_text="{}", parse_ok=True, parse_error=None,
                         latency_s=0.01, model="stub", confidence=0.6)


def _make_verify(landmark_visible_seq):
    state = {"i": 0}

    def verify(res):
        i = state["i"]
        state["i"] += 1
        lv = landmark_visible_seq[i % len(landmark_visible_seq)]
        evaluator = {"schema_valid": True, "landmark_visible": lv,
                    "spatial_relation_valid": None, "instruction_span_valid": True,
                    "action_consistent": True}
        return {"evaluator": evaluator, "error_label": None, "geom": {}}

    return verify


# --------------------------------------------------------------------------- #
# module-level: rollout.py must not redefine grounding scoring
# --------------------------------------------------------------------------- #
class LSRReuseTest(unittest.TestCase):
    def test_rollout_does_not_redefine_verify_step_or_lsr(self):
        self.assertFalse(hasattr(rollout, "verify_step") and
                         rollout.verify_step.__module__ == rollout.__name__)
        self.assertNotIn("LSR", dir(rollout))


# --------------------------------------------------------------------------- #
# Perceiver carry-forward (exercised as part of the V6 pipeline)
# --------------------------------------------------------------------------- #
class PerceiverCarryForwardTest(unittest.TestCase):
    def test_good_then_all_bad_carries_forward_last_good_list(self):
        good = ('{"landmarks": [{"raw_name": "door", "canonical_name": "door", '
               '"spatial_hint": "front", "confidence": 0.9}]}')
        bad = "this is not json at all"
        client = _StubOpenAIClient([good, bad, bad, bad])
        p = Perceiver(model="stub-perceiver", client=client, parse_retries=2)

        r1 = p.perceive(_DUMMY_RGB)
        self.assertFalse(r1.carried_forward)
        self.assertEqual(r1.landmarks[0]["canonical_name"], "door")

        r2 = p.perceive(_DUMMY_RGB)  # must not raise
        self.assertTrue(r2.carried_forward)
        self.assertFalse(r2.parse_ok)
        self.assertEqual(r2.landmarks, r1.landmarks)
        self.assertEqual(client.calls, 4)

    def test_no_prior_good_list_carries_forward_empty(self):
        client = _StubOpenAIClient(["still not json", "nope", "nope"])
        p = Perceiver(model="stub-perceiver", client=client, parse_retries=2)
        r = p.perceive(_DUMMY_RGB)
        self.assertTrue(r.carried_forward)
        self.assertEqual(r.landmarks, [])


# --------------------------------------------------------------------------- #
# sub-goal segmentation + tracker (rollout.py, shared by V6.1)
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
        self.assertEqual(t.index, 0)
        t.advance_if_complete(True)
        self.assertEqual(t.index, 1)
        self.assertEqual(t.current(), "Turn left.")

    def test_never_overflows_past_the_last_subgoal(self):
        t = SubgoalTracker("A. B.")
        for _ in range(3):
            t.advance_if_complete(True)
        self.assertEqual(t.index, 1)
        self.assertEqual(t.current(), "B.")

    def test_never_regresses(self):
        t = SubgoalTracker("A. B. C.")
        t.advance_if_complete(True)
        self.assertEqual(t.index, 1)
        t.advance_if_complete(False)
        self.assertEqual(t.index, 1)


# --------------------------------------------------------------------------- #
# V6 step dispatch
# --------------------------------------------------------------------------- #
class V6StepDispatchTest(unittest.TestCase):
    def test_runs_perceiver_then_reasoner_and_returns_a_result(self):
        cfg = V6Config(rotation_break_threshold=6)
        perceiver = _StubPerceiver([{"canonical_name": "door", "raw_name": "door",
                                    "spatial_hint": "front", "confidence": 0.8}])
        reasoner_client = _StubOpenAIClient(_VALID_REASONER_JSON)
        result, perceiver_block, loop_break = run_v6_step(
            perceiver=perceiver, reasoner_client=reasoner_client, cfg=cfg,
            instruction="go to the door", step=0, max_steps=60, history=[],
            collided=False, rgb=_DUMMY_RGB, semantic_obs=None, depth_obs=None,
            id2name=None, allow_list=None)
        self.assertIsNone(loop_break)
        self.assertEqual(perceiver.calls, 1)
        self.assertEqual(result.action, "turn_left")
        self.assertEqual(perceiver_block["landmarks"][0]["canonical_name"], "door")

    def test_reasoner_call_carries_no_image_content(self):
        cfg = V6Config(rotation_break_threshold=6)
        perceiver = _StubPerceiver([])
        reasoner_client = _StubOpenAIClient(_VALID_REASONER_JSON)
        run_v6_step(perceiver=perceiver, reasoner_client=reasoner_client, cfg=cfg,
                   instruction="x", step=0, max_steps=60, history=[], collided=False,
                   rgb=_DUMMY_RGB, semantic_obs=None, depth_obs=None, id2name=None,
                   allow_list=None)
        for m in reasoner_client.last_kwargs["messages"]:
            self.assertIsInstance(m["content"], str)
            self.assertNotIn("image_url", m["content"])


# --------------------------------------------------------------------------- #
# V6.1 step dispatch: sub-goal advancement across calls
# --------------------------------------------------------------------------- #
class V6_1StepDispatchTest(unittest.TestCase):
    def test_reasoner_signal_advances_tracker_for_the_next_step(self):
        cfg = V6Config(rotation_break_threshold=6)
        tracker = SubgoalTracker("Walk to the door. Turn left at the table.")
        perceiver = _StubPerceiver([{"canonical_name": "door", "raw_name": "door",
                                    "spatial_hint": "front", "confidence": 0.8}])
        reasoner_client = _StubOpenAIClient([
            _reasoner_json_v6_1("move_forward", True),
            _reasoner_json_v6_1("turn_left", False),
        ])
        self.assertEqual(tracker.current(), "Walk to the door.")
        run_v6_1_step(perceiver=perceiver, reasoner_client=reasoner_client, cfg=cfg,
                      tracker=tracker, instruction="Walk to the door. Turn left at the table.",
                      step=0, max_steps=60, history=[], collided=False, rgb=_DUMMY_RGB,
                      semantic_obs=None, depth_obs=None, id2name=None, allow_list=None)
        self.assertEqual(tracker.current(), "Turn left at the table.")

    def test_alternating_turn_loop_breaker_fires(self):
        cfg = V6Config(rotation_break_threshold=6)
        history = ["turn_right", "turn_left"] * 3
        result, _pb, loop_break = run_v6_1_step(
            perceiver=_ExplodingPerceiver(), reasoner_client=_ExplodingClient(),
            cfg=cfg, tracker=SubgoalTracker("Go to the door."), instruction="Go to the door.",
            step=6, max_steps=60, history=history, collided=False, rgb=None,
            semantic_obs=None, depth_obs=None, id2name=None, allow_list=None)
        self.assertEqual(result.action, "stop")
        self.assertTrue(loop_break["loop_break_fired"])


# --------------------------------------------------------------------------- #
# V7: grounded best-of-N reranking
# --------------------------------------------------------------------------- #
class CandidateLSRTest(unittest.TestCase):
    def test_true_false_none_mapping(self):
        self.assertEqual(candidate_lsr({"landmark_visible": True}), 1.0)
        self.assertEqual(candidate_lsr({"landmark_visible": False}), 0.0)
        self.assertEqual(candidate_lsr({"landmark_visible": None}), 0.0)


class ArgmaxSelectionTest(unittest.TestCase):
    def test_selects_the_only_true_candidate(self):
        actions = ["turn_left", "turn_right", "move_forward", "turn_left", "stop"]
        client = _StubVLMClient(actions)
        verify = _make_verify([False, False, True, False, False])
        cfg = V7Config(K=5, temperature=0.7, seed=100)

        res, v, meta = run_v7_step(
            client=client, verify=verify, rgb=None, instruction="go to the kitchen",
            step=0, max_steps=60, history=[], collided=False, episode_id="ep0", cfg=cfg)

        self.assertEqual(meta["selected_index"], 2)
        self.assertEqual(res.action, "move_forward")
        self.assertEqual(meta["candidate_lsr"], [0.0, 0.0, 1.0, 0.0, 0.0])
        self.assertEqual(meta["forward_passes"], 5)
        self.assertEqual(len(client.calls), 5)
        self.assertTrue(all(c["temperature"] == 0.7 for c in client.calls))
        self.assertEqual(len({c["seed"] for c in client.calls}), 5)

    def test_ties_break_first_max_deterministically(self):
        actions = ["turn_left", "move_forward", "stop"]
        client = _StubVLMClient(actions)
        verify = _make_verify([True, True, False])
        cfg = V7Config(K=3, temperature=0.7, seed=100)

        res, v, meta = run_v7_step(
            client=client, verify=verify, rgb=None, instruction="go to the kitchen",
            step=3, max_steps=60, history=[], collided=False, episode_id="ep0", cfg=cfg)

        self.assertEqual(meta["selected_index"], 0)
        self.assertEqual(res.action, "turn_left")

    def test_same_seed_reproduces_same_per_call_seeds(self):
        verify_a = _make_verify([True, False])
        verify_b = _make_verify([True, False])
        cfg = V7Config(K=2, temperature=0.7, seed=100)
        client_a = _StubVLMClient(["turn_left", "move_forward"])
        client_b = _StubVLMClient(["turn_left", "move_forward"])

        run_v7_step(client=client_a, verify=verify_a, rgb=None, instruction="x",
                   step=5, max_steps=60, history=[], collided=False,
                   episode_id="ep7", cfg=cfg)
        run_v7_step(client=client_b, verify=verify_b, rgb=None, instruction="x",
                   step=5, max_steps=60, history=[], collided=False,
                   episode_id="ep7", cfg=cfg)

        self.assertEqual([c["seed"] for c in client_a.calls],
                        [c["seed"] for c in client_b.calls])


class GroundingIsolationTest(unittest.TestCase):
    def test_only_selected_trace_reaches_grounding_metrics(self):
        K, n_steps, episode_id = 4, 3, "ep0"
        step_records = []
        for i in range(n_steps):
            seq = [False] * K
            seq[i % K] = True
            client = _StubVLMClient(["turn_left", "turn_right", "move_forward", "stop"])
            verify = _make_verify(seq)
            cfg = V7Config(K=K, temperature=0.7, seed=100)

            res, v, meta = run_v7_step(
                client=client, verify=verify, rgb=None, instruction="go to the kitchen",
                step=i, max_steps=60, history=[], collided=False,
                episode_id=episode_id, cfg=cfg)

            self.assertEqual(len(client.calls), K)
            rec = build_step_record(
                run_id="v7_stub_seed100", episode_id=episode_id, scene_id="scene0",
                step_id=i, instruction="go to the kitchen",
                available_frame_ids=[i], agent_pose={"position": [0, 0, 0], "heading_deg": 0.0},
                action=res.action, trace=res.trace, confidence=res.confidence,
                distance_to_goal=2.0, collisions=0, parse_ok=res.parse_ok,
                evaluator=v["evaluator"], error_label=v["error_label"], geom=v["geom"],
                gate=None, v4=meta)
            step_records.append(rec)

        self.assertEqual(len(step_records), n_steps)
        for rec in step_records:
            self.assertEqual(len(rec["v4"]["candidate_lsr"]), K)
            self.assertTrue(rec["evaluator"]["landmark_visible"])

        eps_index = defaultdict(list)
        for rec in step_records:
            eps_index[rec["episode_id"]].append(rec)
        ground = metrics.grounding_metrics(step_records, eps_index,
                                           tau_grnd=0.5, dtg_success={episode_id: 1.0})
        self.assertEqual(ground["decision_steps"], n_steps)
        self.assertEqual(ground["LSR"], 1.0)


class DegenerateK1Test(unittest.TestCase):
    def test_k1_makes_exactly_one_call_and_executes_it_verbatim(self):
        client = _StubVLMClient(["move_forward"])
        verify = _make_verify([False])
        cfg = V7Config(K=1, temperature=0.0, seed=100)

        res, v, meta = run_v7_step(
            client=client, verify=verify, rgb=None, instruction="go to the kitchen",
            step=0, max_steps=60, history=[], collided=False, episode_id="ep0", cfg=cfg)

        self.assertEqual(len(client.calls), 1)
        self.assertEqual(meta["selected_index"], 0)
        self.assertEqual(res.action, "move_forward")

    def test_k_must_be_at_least_one(self):
        client = _StubVLMClient(["stop"])
        verify = _make_verify([True])
        cfg = V7Config(K=0)
        with self.assertRaises(ValueError):
            run_v7_step(client=client, verify=verify, rgb=None, instruction="x",
                       step=0, max_steps=60, history=[], collided=False,
                       episode_id="ep0", cfg=cfg)


# --------------------------------------------------------------------------- #
# 2026-08-27 renumbering, then same-day V2/V3 slot reclaim by the plan's own
# conditions: V3_1/V4 stay deprecated aliases (-> V6_1/V7); V2/V3 are once
# again first-class ids, now meaning the PLAN's passive-verifier/conservative-
# gate conditions, not the old real ones (those live at V5/V6 now).
# --------------------------------------------------------------------------- #
class ConditionAliasBackwardCompatTest(unittest.TestCase):
    def test_v3_1_and_v4_still_alias_to_v6_1_and_v7(self):
        self.assertEqual(rollout.normalise_condition("V3_1"), "V6_1")
        self.assertEqual(rollout.normalise_condition("V4"), "V7")

    def test_v2_and_v3_are_no_longer_aliases_they_pass_through_as_themselves(self):
        # These now name the PLAN's own V2/V3 conditions -- normalise_condition
        # must NOT rewrite them to V5/V6 any more.
        self.assertEqual(rollout.normalise_condition("V2"), "V2")
        self.assertEqual(rollout.normalise_condition("V3"), "V3")

    def test_new_ids_and_untouched_ids_pass_through_unchanged(self):
        for cond in ("V0", "V1", "V2", "V3", "V5", "V6", "V6_1", "V7"):
            self.assertEqual(rollout.normalise_condition(cond), cond)

    def test_alias_map_only_still_has_v3_1_and_v4(self):
        self.assertEqual(rollout.CONDITION_ALIASES, {"V3_1": "V6_1", "V4": "V7"})
        self.assertNotIn("V2", rollout.CONDITION_ALIASES)
        self.assertNotIn("V3", rollout.CONDITION_ALIASES)

    def test_old_id_resolution_logs_a_deprecation_warning_not_a_silent_noop(self):
        with self.assertLogs("vln_grounding.rollout", level="WARNING") as cm:
            self.assertEqual(rollout.normalise_condition("V4"), "V7")
        self.assertTrue(any("deprecated" in m for m in cm.output))

    def test_v2_v3_resolution_does_not_log_a_deprecation_warning(self):
        # They're not deprecated -- they're the plan's real conditions now.
        # assertNoLogs was added in 3.10; this repo targets 3.9-compatible
        # code (see schemas.py), so check the record list directly instead.
        logger = logging.getLogger("vln_grounding.rollout")
        handler = logging.Handler()
        records = []
        handler.emit = records.append
        logger.addHandler(handler)
        try:
            rollout.normalise_condition("V2")
            rollout.normalise_condition("V3")
        finally:
            logger.removeHandler(handler)
        self.assertEqual(records, [])

    def test_run_episode_normalises_an_old_condition_id_before_dispatch(self):
        # Defensive second layer: even a caller that bypasses scripts/run_vln.py's
        # own normalization (e.g. calls run_episode() directly with an old id)
        # gets the alias resolved before dispatch, rather than falling through
        # every branch and silently landing in the V0/V1-style else-branch.
        cfg = V7Config(K=1, temperature=0.0, seed=100)
        client = _StubVLMClient(["stop"])
        client.model = "stub"

        class _StubEnv:
            episode_over = True  # loop body never runs -- only dispatch/labeling matters
            current_episode = SimpleNamespace(episode_id="ep0", scene_id="scene0")

            def get_metrics(self):
                return {"success": 1.0, "spl": 1.0, "distance_to_goal": 0.5}

        env = _StubEnv()
        writer = SimpleNamespace(write=lambda rec: None)
        step_writer = SimpleNamespace(write_step=lambda rec: None)

        with self.assertLogs("vln_grounding.rollout", level="WARNING"):
            metrics_out = rollout.run_episode(
                env, {"rgb": None}, client, {}, writer, step_writer, "run0",
                condition="V4",  # old id -- must still dispatch correctly
                split="val_unseen", max_steps=60, v7_cfg=cfg)
        self.assertEqual(metrics_out["success"], 1.0)


if __name__ == "__main__":
    unittest.main()
