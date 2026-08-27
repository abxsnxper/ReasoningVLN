"""
tests/test_v4_reranking.py -- V4 (grounded best-of-N reranking) unit tests.

No network, no habitat env: client and verifier are stubbed so these run
anywhere. Covers the three properties the plan calls out:

  (a) the selected action comes from the argmax-LSR candidate (first-max
      tie-break, deterministic);
  (b) discarded candidates never enter the grounding-metric aggregation --
      run_v4_step + build_step_record produce exactly ONE step record per
      navigation step (not K), so metrics.grounding_metrics() (imported
      unmodified) only ever sees the selected trace;
  (c) with K=1, V4 is behaviourally identical to a plain V1 step: exactly one
      forward pass, and its result is executed verbatim.

Run with:  python -m unittest tests/test_v4_reranking.py
       or: python -m unittest discover -s tests
"""

import os
import sys
import unittest
from collections import defaultdict

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _PROJECT_ROOT)

from conditions.v4 import V4Config, candidate_lsr, run_v4_step  # noqa: E402
from vlm_client import VLMResult  # noqa: E402
from trace_logger import build_step_record  # noqa: E402
import metrics  # noqa: E402


class _StubClient:
    """Mimics VLMClient.act()'s signature; returns one action per call, in
    order, cycling if more calls than actions are made. Records every call's
    (temperature, seed) so tests can assert how many forward passes fired."""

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
    """Stub verify_step: i-th call returns landmark_visible = seq[i % len]."""
    state = {"i": 0}

    def verify(res):
        i = state["i"]
        state["i"] += 1
        lv = landmark_visible_seq[i % len(landmark_visible_seq)]
        evaluator = {
            "schema_valid": True,
            "landmark_visible": lv,
            "spatial_relation_valid": None,
            "instruction_span_valid": True,
            "action_consistent": True,
        }
        return {"evaluator": evaluator, "error_label": None, "geom": {}}

    return verify


class CandidateLSRTest(unittest.TestCase):
    def test_true_false_none_mapping(self):
        self.assertEqual(candidate_lsr({"landmark_visible": True}), 1.0)
        self.assertEqual(candidate_lsr({"landmark_visible": False}), 0.0)
        self.assertEqual(candidate_lsr({"landmark_visible": None}), 0.0)


class ArgmaxSelectionTest(unittest.TestCase):
    """(a) selected action comes from the argmax-LSR candidate."""

    def test_selects_the_only_true_candidate(self):
        actions = ["turn_left", "turn_right", "move_forward", "turn_left", "stop"]
        client = _StubClient(actions)
        verify = _make_verify([False, False, True, False, False])
        cfg = V4Config(K=5, temperature=0.7, seed=100)

        res, v, meta = run_v4_step(
            client=client, verify=verify, rgb=None, instruction="go to the kitchen",
            step=0, max_steps=60, history=[], collided=False, episode_id="ep0", cfg=cfg)

        self.assertEqual(meta["selected_index"], 2)
        self.assertEqual(res.action, "move_forward")
        self.assertEqual(meta["candidate_lsr"], [0.0, 0.0, 1.0, 0.0, 0.0])
        self.assertAlmostEqual(meta["lsr_spread"], 1.0)
        self.assertEqual(meta["K"], 5)
        self.assertEqual(meta["forward_passes"], 5)
        self.assertEqual(len(client.calls), 5)
        # every call sampled at the configured temperature, with a distinct seed
        self.assertTrue(all(c["temperature"] == 0.7 for c in client.calls))
        self.assertEqual(len({c["seed"] for c in client.calls}), 5)

    def test_ties_break_first_max_deterministically(self):
        actions = ["turn_left", "move_forward", "stop"]
        client = _StubClient(actions)
        verify = _make_verify([True, True, False])  # two tied at 1.0
        cfg = V4Config(K=3, temperature=0.7, seed=100)

        res, v, meta = run_v4_step(
            client=client, verify=verify, rgb=None, instruction="go to the kitchen",
            step=3, max_steps=60, history=[], collided=False, episode_id="ep0", cfg=cfg)

        self.assertEqual(meta["selected_index"], 0)  # first of the tied max, not the second
        self.assertEqual(res.action, "turn_left")
        self.assertEqual(meta["lsr_spread"], 1.0)

    def test_same_seed_reproduces_same_per_call_seeds(self):
        client_a = _StubClient(["turn_left", "move_forward"])
        client_b = _StubClient(["turn_left", "move_forward"])
        verify_a = _make_verify([True, False])
        verify_b = _make_verify([True, False])
        cfg = V4Config(K=2, temperature=0.7, seed=100)

        run_v4_step(client=client_a, verify=verify_a, rgb=None, instruction="x",
                   step=5, max_steps=60, history=[], collided=False,
                   episode_id="ep7", cfg=cfg)
        run_v4_step(client=client_b, verify=verify_b, rgb=None, instruction="x",
                   step=5, max_steps=60, history=[], collided=False,
                   episode_id="ep7", cfg=cfg)

        self.assertEqual([c["seed"] for c in client_a.calls],
                        [c["seed"] for c in client_b.calls])


class GroundingIsolationTest(unittest.TestCase):
    """(b) discarded candidates must not appear in the grounding-metric
    aggregation -- only the selected trace becomes a step record."""

    def test_only_selected_trace_reaches_grounding_metrics(self):
        K = 4
        n_steps = 3
        episode_id = "ep0"
        # step i's candidates: exactly one True at index i % K, rest False.
        step_records = []
        for i in range(n_steps):
            seq = [False] * K
            seq[i % K] = True
            client = _StubClient(["turn_left", "turn_right", "move_forward", "stop"])
            verify = _make_verify(seq)
            cfg = V4Config(K=K, temperature=0.7, seed=100)

            res, v, meta = run_v4_step(
                client=client, verify=verify, rgb=None, instruction="go to the kitchen",
                step=i, max_steps=60, history=[], collided=False,
                episode_id=episode_id, cfg=cfg)

            self.assertEqual(len(client.calls), K)  # K forward passes made ...
            rec = build_step_record(
                run_id="v4_stub_seed100", episode_id=episode_id, scene_id="scene0",
                step_id=i, instruction="go to the kitchen",
                available_frame_ids=[i], agent_pose={"position": [0, 0, 0], "heading_deg": 0.0},
                action=res.action, trace=res.trace, confidence=res.confidence,
                distance_to_goal=2.0, collisions=0, parse_ok=res.parse_ok,
                evaluator=v["evaluator"], error_label=v["error_label"], geom=v["geom"],
                gate=None, v4=meta,
            )
            step_records.append(rec)

        # ... but exactly ONE record per step made it into the trace file.
        self.assertEqual(len(step_records), n_steps)
        for rec in step_records:
            self.assertIn("v4", rec)
            self.assertEqual(rec["v4"]["K"], K)
            self.assertEqual(len(rec["v4"]["candidate_lsr"]), K)
            # the record's own evaluator is the SELECTED candidate's, and it was
            # the one True candidate for that step -> landmark_visible True.
            self.assertTrue(rec["evaluator"]["landmark_visible"])

        eps_index = defaultdict(list)
        for rec in step_records:
            eps_index[rec["episode_id"]].append(rec)
        dtg_success = {episode_id: 1.0}

        ground = metrics.grounding_metrics(step_records, eps_index,
                                           tau_grnd=0.5, dtg_success=dtg_success)

        # decision_steps counts EXECUTED steps, not K x executed steps -- proof
        # the K-1 discarded candidates per step never entered aggregation.
        self.assertEqual(ground["decision_steps"], n_steps)
        self.assertEqual(ground["auto_verifiable_steps"], n_steps)
        # every selected trace was landmark-visible by construction -> LSR == 1.0
        self.assertEqual(ground["LSR"], 1.0)


class DegenerateK1Test(unittest.TestCase):
    """(c) K=1 is behaviourally identical to V1: one forward pass, executed
    verbatim -- no reranking has anything to choose between."""

    def test_k1_makes_exactly_one_call_and_executes_it_verbatim(self):
        client = _StubClient(["move_forward"])
        verify = _make_verify([False])  # even an unsupported claim -- K=1 has no choice
        cfg = V4Config(K=1, temperature=0.0, seed=100)

        res, v, meta = run_v4_step(
            client=client, verify=verify, rgb=None, instruction="go to the kitchen",
            step=0, max_steps=60, history=[], collided=False, episode_id="ep0", cfg=cfg)

        self.assertEqual(len(client.calls), 1)          # exactly one forward pass
        self.assertEqual(meta["selected_index"], 0)      # nothing to rerank against
        self.assertEqual(meta["candidate_lsr"], [0.0])
        self.assertEqual(meta["lsr_spread"], 0.0)
        self.assertEqual(res.action, "move_forward")      # executed verbatim, like V1

    def test_k_must_be_at_least_one(self):
        client = _StubClient(["stop"])
        verify = _make_verify([True])
        cfg = V4Config(K=0)
        with self.assertRaises(ValueError):
            run_v4_step(client=client, verify=verify, rgb=None, instruction="x",
                       step=0, max_steps=60, history=[], collided=False,
                       episode_id="ep0", cfg=cfg)


if __name__ == "__main__":
    unittest.main()
