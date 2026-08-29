"""
tests/test_plan_v2_v3.py -- the plan's own V2 (passive verifier, plan §6.2)
and V3 (conservative execution gate, plan §5.5/§6.2) conditions, implemented
into the ids the 2026-08-27 renumbering freed up (real V2/V3 now live at
V5/V6). Additive: nothing here exercises V0/V1/V5/V6/V6_1/V7's own paths.

Covers:
  (a) V2 never alters the executed action -- executed == model action, every
      step, across a real multi-step run_episode() drive (not just one call).
  (b) V3's gate fires ONLY in the four named trigger conditions (schema
      invalid, unavailable-frame citation, premature stop, near-obstacle
      move_forward) and NEVER on a merely verifier-uncertain step
      (landmark_visible/spatial_relation_valid being None or False alone).
  (c) V3's safe_rotate substitution cannot spin forever: the existing
      STOP-only, same-direction loop-breaker forces a clean stop once
      `rotation_break_threshold` consecutive substituted turns accumulate,
      proven with a real multi-step run_episode() drive, not just a unit
      check of the loop-breaker in isolation.
  (d) normalise_condition: "V2"/"V3" resolve to themselves now (the plan's
      own conditions), not the pre-renumbering aliases; "V3_1"/"V4" still
      alias to V6_1/V7. (The exhaustive version of this lives in
      tests/test_rollout.py's ConditionAliasBackwardCompatTest; this is the
      compact version the plan-V2/V3 task explicitly asked to live here too.)

No network, no habitat env -- env/client/writers are stubbed.

Run with:  python -m unittest tests/test_plan_v2_v3.py
       or: python -m unittest discover -s tests
"""

import os
import sys
import unittest
from types import SimpleNamespace

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(_PROJECT_ROOT, "src"))
sys.path.insert(0, _PROJECT_ROOT)

import numpy as np  # noqa: E402

from vln_grounding import gate  # noqa: E402
from vln_grounding import rollout  # noqa: E402
from vln_grounding.rollout import V3Config  # noqa: E402
from vln_grounding.schemas import VLMResult  # noqa: E402


# --------------------------------------------------------------------------- #
# shared fixtures
# --------------------------------------------------------------------------- #
def _res(action, confidence=0.7):
    trace = {
        "active_instruction_span": "go to the kitchen",
        "evidence": [{"frame_id": 0, "landmark": "door", "visual_relation": "front",
                     "description": "a door ahead"}],
        "navigation_state": {"progress": "in_progress", "obstacle_ahead": False,
                             "uncertain": False},
        "action": action,
        "confidence": confidence,
    }
    return VLMResult(action=action, action_valid=True, trace=trace, raw_text="{}",
                     parse_ok=True, parse_error=None, latency_s=0.01,
                     model="stub", confidence=confidence)


def _verdict(landmark_visible=None, spatial_relation_valid=None,
            schema_valid=True, error_label=None, central_clearance_m=None):
    return {
        "evaluator": {"schema_valid": schema_valid, "landmark_visible": landmark_visible,
                      "spatial_relation_valid": spatial_relation_valid,
                      "instruction_span_valid": True, "action_consistent": True},
        "error_label": error_label,
        "geom": {"central_clearance_m": central_clearance_m},
    }


class _StubEnv:
    """A single episode that never ends via episode_over -- run_episode()'s
    own `if executed == "stop": break` is what ends the loop in these tests,
    exactly like a real habitat.Env episode ending on a stop action."""

    def __init__(self, distance_to_goal=5.0, clearance=None):
        self.episode_over = False
        self.current_episode = SimpleNamespace(episode_id="ep0", scene_id="scene0",
                                                instruction_text="go to the kitchen")
        self._dtg = distance_to_goal
        self._clearance = clearance

    def get_metrics(self):
        return {"success": 0.0, "spl": 0.0, "distance_to_goal": self._dtg,
               "collisions": {"is_collision": False}}

    def step(self, action_key):
        depth = None
        if self._clearance is not None:
            depth = np.full((32, 32), self._clearance, dtype=np.float32)
        return {"rgb": None, "depth": depth}


class _StubClient:
    """Always returns the same action; `model` attribute required by
    run_v3_step_loop_break/rotation_loop_breaker (just a label)."""

    def __init__(self, action, confidence=0.7):
        self.model = "stub"
        self.action = action
        self.confidence = confidence
        self.calls = []

    def act(self, rgb, instruction, step, max_steps, history, collided,
           feedback=None, temperature=0.0, seed=None):
        self.calls.append({"feedback": feedback})
        return _res(self.action, self.confidence)


def _drive(env, client, condition, max_steps=10, **kwargs):
    records = []
    writer = SimpleNamespace(write=lambda rec: None)
    step_writer = SimpleNamespace(write_step=lambda rec: records.append(rec))
    action_names = {"move_forward": "move_forward", "turn_left": "turn_left",
                    "turn_right": "turn_right", "stop": "stop"}
    # The initial obs must carry the SAME depth env.step() will keep returning
    # -- otherwise step 0 sees no depth reading at all (central_clearance_m
    # stays None) while every later step does, which would silently skip the
    # safe_rotate trigger on step 0 alone and break the spin-loop tests below.
    initial_depth = None
    if getattr(env, "_clearance", None) is not None:
        initial_depth = np.full((32, 32), env._clearance, dtype=np.float32)
    obs = {"rgb": None, "depth": initial_depth}
    metrics = rollout.run_episode(
        env, obs, client, action_names, writer, step_writer, "run0",
        condition, "val_seen", max_steps, id2name=None, allow_list=None,
        **kwargs)
    return records, metrics


# --------------------------------------------------------------------------- #
# (a) V2: never alters the executed action
# --------------------------------------------------------------------------- #
class V2NeverAltersExecutedActionTest(unittest.TestCase):
    def test_executed_equals_model_action_every_step(self):
        # move_forward a few times then stop -- exercises more than one step
        # so the invariant is checked across the whole episode, not just one.
        client = _MultiActionClient(["move_forward", "move_forward", "stop"])
        env = _StubEnv(distance_to_goal=5.0)
        records, metrics = _drive(env, client, "V2", v2_verbose=False)

        self.assertEqual(len(records), 3)
        for rec in records:
            self.assertEqual(rec["action"], rec["trace"]["action"])  # executed == model
        self.assertEqual([r["action"] for r in records],
                         ["move_forward", "move_forward", "stop"])

    def test_no_gate_or_loop_break_block_ever_appears_in_the_trace(self):
        client = _MultiActionClient(["move_forward", "stop"])
        env = _StubEnv(distance_to_goal=5.0)
        records, _ = _drive(env, client, "V2")
        for rec in records:
            self.assertNotIn("gate", rec)
            self.assertNotIn("loop_break", rec)

    def test_evaluator_block_is_logged_in_full_every_step(self):
        client = _MultiActionClient(["stop"])
        env = _StubEnv(distance_to_goal=5.0)
        records, _ = _drive(env, client, "V2")
        ev = records[0]["evaluator"]
        for key in ("schema_valid", "landmark_visible", "spatial_relation_valid",
                   "instruction_span_valid", "action_consistent"):
            self.assertIn(key, ev)


class _MultiActionClient:
    """Cycles through a fixed action sequence; used where a single-action
    _StubClient isn't enough (V2's invariant needs several distinct steps)."""

    def __init__(self, actions, confidence=0.7):
        self.model = "stub"
        self.actions = actions
        self.confidence = confidence
        self.calls = []

    def act(self, rgb, instruction, step, max_steps, history, collided,
           feedback=None, temperature=0.0, seed=None):
        self.calls.append({"feedback": feedback})
        action = self.actions[min(len(self.calls) - 1, len(self.actions) - 1)]
        return _res(action, self.confidence)


# --------------------------------------------------------------------------- #
# (b) V3 gate: fires ONLY in the four named cases, never on verifier-uncertain
# --------------------------------------------------------------------------- #
class V3GateFiresOnlyOnNamedCasesTest(unittest.TestCase):
    """Unit-level: gate.v3_execution_gate directly, one case at a time."""

    def _act_with_feedback_returns(self, action):
        def _f(feedback):
            self._last_feedback = feedback
            return _res(action)
        return _f

    def test_schema_invalid_triggers_retry_once(self):
        res = _res("move_forward")
        v = _verdict(error_label="schema_error")
        retried = _res("move_forward")
        act_with_feedback = lambda fb: retried  # noqa: E731
        verify = lambda r: _verdict()  # noqa: E731
        final_res, final_v, executed, block = gate.v3_execution_gate(
            res, v, act_with_feedback, verify, distance_to_goal=5.0,
            stop_threshold=3.0, clearance_threshold=0.35)
        self.assertTrue(block["retried"])
        self.assertIs(final_res, retried)

    def test_unavailable_frame_triggers_retry_once(self):
        res = _res("move_forward")
        v = _verdict(error_label="invalid_frame_reference")
        retried = _res("turn_left")
        verify = lambda r: _verdict()  # noqa: E731
        final_res, final_v, executed, block = gate.v3_execution_gate(
            res, v, lambda fb: retried, verify, distance_to_goal=5.0,
            stop_threshold=3.0, clearance_threshold=0.35)
        self.assertTrue(block["retried"])
        self.assertEqual(executed, "turn_left")

    def test_premature_stop_triggers_block_and_continue(self):
        res = _res("stop")
        v = _verdict()  # no error_label -- schema/frame fine
        def _explode(fb):
            raise AssertionError("must not retry when schema/frame are fine")
        res2, v2, executed, block = gate.v3_execution_gate(
            res, v, _explode, lambda r: v, distance_to_goal=10.0,
            stop_threshold=3.0, clearance_threshold=0.35)
        self.assertTrue(block["fired"])
        self.assertEqual(block["case"], "block_and_continue")
        self.assertEqual(executed, "move_forward")
        self.assertEqual(block["model_action"], "stop")

    def test_stop_within_threshold_does_not_fire(self):
        res = _res("stop")
        v = _verdict()
        res2, v2, executed, block = gate.v3_execution_gate(
            res, v, lambda fb: None, lambda r: v, distance_to_goal=2.0,
            stop_threshold=3.0, clearance_threshold=0.35)
        self.assertFalse(block["fired"])
        self.assertEqual(executed, "stop")

    def test_near_obstacle_move_forward_triggers_safe_rotate(self):
        res = _res("move_forward")
        v = _verdict(central_clearance_m=0.1)  # < 0.35
        def _explode(fb):
            raise AssertionError("must not retry when schema/frame are fine")
        res2, v2, executed, block = gate.v3_execution_gate(
            res, v, _explode, lambda r: v, distance_to_goal=5.0,
            stop_threshold=3.0, clearance_threshold=0.35)
        self.assertTrue(block["fired"])
        self.assertEqual(block["case"], "safe_rotate")
        self.assertEqual(executed, "turn_right")
        self.assertEqual(block["model_action"], "move_forward")

    def test_move_forward_with_ample_clearance_does_not_fire(self):
        res = _res("move_forward")
        v = _verdict(central_clearance_m=2.0)
        res2, v2, executed, block = gate.v3_execution_gate(
            res, v, lambda fb: None, lambda r: v, distance_to_goal=5.0,
            stop_threshold=3.0, clearance_threshold=0.35)
        self.assertFalse(block["fired"])
        self.assertEqual(executed, "move_forward")

    def test_verifier_uncertain_alone_never_fires_anything(self):
        # landmark_visible=False / spatial_relation_valid=False (V5's own
        # trigger) must NOT move V3's gate -- it only reacts to the three
        # objective conditions above, never to grounding uncertainty.
        for lv, srv in [(False, None), (None, False), (False, False), (None, None)]:
            res = _res("move_forward")
            v = _verdict(landmark_visible=lv, spatial_relation_valid=srv,
                        central_clearance_m=2.0)  # ample clearance -- no case 3 either
            def _explode(fb):
                raise AssertionError("must not retry on verifier-uncertain")
            res2, v2, executed, block = gate.v3_execution_gate(
                res, v, _explode, lambda r: v, distance_to_goal=1.0,  # within stop_threshold too
                stop_threshold=3.0, clearance_threshold=0.35)
            self.assertFalse(block["fired"], "fired on landmark_visible=%r spatial_relation_valid=%r" % (lv, srv))

    def test_logs_reason_and_thresholds_for_offline_error_block_vs_false_block_analysis(self):
        # The plan requires logging enough to later tell an error-block from
        # a false-block -- verify the raw signal is actually present.
        res = _res("stop")
        v = _verdict()
        _, _, _, block = gate.v3_execution_gate(
            res, v, lambda fb: None, lambda r: v, distance_to_goal=10.0,
            stop_threshold=3.0, clearance_threshold=0.35)
        self.assertEqual(block["distance_to_goal"], 10.0)
        self.assertEqual(block["stop_threshold"], 3.0)
        self.assertIsNotNone(block["reason"])


# --------------------------------------------------------------------------- #
# (c) V3 loop-breaker safety net: safe_rotate cannot spin forever
# --------------------------------------------------------------------------- #
class V3LoopBreakerSafetyNetTest(unittest.TestCase):
    def test_run_v3_step_loop_break_fires_after_threshold_same_direction_turns(self):
        cfg = V3Config(rotation_break_threshold=3)
        self.assertIsNone(rollout.run_v3_step_loop_break(["turn_right", "turn_right"], cfg, "m"))
        fired = rollout.run_v3_step_loop_break(["turn_right"] * 3, cfg, "m")
        self.assertIsNotNone(fired)
        result, loop_break = fired
        self.assertEqual(result.action, "stop")
        self.assertTrue(loop_break["loop_break_fired"])
        self.assertEqual(loop_break["consecutive_turns"], 3)

    def test_repeated_safe_rotate_substitution_is_forced_to_stop_end_to_end(self):
        # The model ALWAYS wants move_forward into a permanent near-obstacle
        # (clearance never improves) -- every step's gate fires safe_rotate
        # (turn_right). Without the loop-breaker safety net this would spin
        # forever; with it, run_episode() must force a clean stop by step
        # `rotation_break_threshold`, never oscillate, never crash.
        cfg = V3Config(rotation_break_threshold=3, clearance_threshold=0.35)
        client = _StubClient("move_forward")
        env = _StubEnv(distance_to_goal=5.0, clearance=0.1)  # always too close
        records, metrics = _drive(env, client, "V3", max_steps=10, v3_cfg=cfg, v3_verbose=False)

        executed_actions = [r["action"] for r in records]
        # every step before the forced stop is the safe_rotate substitution
        self.assertTrue(all(a == "turn_right" for a in executed_actions[:-1]))
        self.assertEqual(executed_actions[-1], "stop")
        self.assertEqual(len(executed_actions), cfg.rotation_break_threshold + 1)

        # the forced-stop step (and only that one) carries a fired loop_break
        loop_break_flags = [bool((r.get("loop_break") or {}).get("loop_break_fired"))
                            for r in records]
        self.assertEqual(loop_break_flags, [False] * cfg.rotation_break_threshold + [True])

        # the model was never even called for the forced-stop step (proving
        # no action substitution happens once the breaker fires -- same
        # no-ask contract V6/V6.1's loop-breaker has)
        self.assertEqual(len(client.calls), cfg.rotation_break_threshold)

        # every non-forced step's gate genuinely fired safe_rotate (not some
        # other case, and not a no-op)
        for r in records[:-1]:
            self.assertEqual(r["gate"]["case"], "safe_rotate")
            self.assertEqual(r["gate"]["model_action"], "move_forward")
            self.assertEqual(r["gate"]["executed_action"], "turn_right")

    def test_forced_stop_step_is_excluded_from_gate_block_but_not_from_the_record(self):
        cfg = V3Config(rotation_break_threshold=2, clearance_threshold=0.35)
        client = _StubClient("move_forward")
        env = _StubEnv(distance_to_goal=5.0, clearance=0.1)
        records, _ = _drive(env, client, "V3", max_steps=10, v3_cfg=cfg)
        forced = records[-1]
        self.assertNotIn("gate", forced)          # no gate decision on a forced step
        self.assertTrue(forced["loop_break"]["loop_break_fired"])
        self.assertEqual(forced["action"], "stop")


# --------------------------------------------------------------------------- #
# (d) normalise_condition: V2/V3 are real ids now, not aliases
# --------------------------------------------------------------------------- #
class NormaliseConditionCompactTest(unittest.TestCase):
    def test_v2_and_v3_resolve_to_themselves(self):
        self.assertEqual(rollout.normalise_condition("V2"), "V2")
        self.assertEqual(rollout.normalise_condition("V3"), "V3")

    def test_v3_1_and_v4_still_alias(self):
        self.assertEqual(rollout.normalise_condition("V3_1"), "V6_1")
        self.assertEqual(rollout.normalise_condition("V4"), "V7")


if __name__ == "__main__":
    unittest.main()
