"""
tests/test_verifier.py -- vln_grounding.verifier coverage: verify_step (§5.3
passive grounding verifier) and compute_psr (PSR diagnostic, moved here from
the old perceiver.py since it's ground-truth verification, not a "call the
model" concern). Consolidates what used to be split across
test_v3_grounding_split.py's LSRReuseTest/PSRTest and test_v3_1.py's
LSRReuseTest, plus new coverage for the semantic-mask path and the §5.3
error-label priority order (neither had a direct test before).

No network, no habitat env -- semantic/depth observations are synthetic numpy
arrays built directly, the same shape build_id2name/mask_for_categories expect.

Run with:  python -m unittest tests/test_verifier.py
       or: python -m unittest discover -s tests
"""

import os
import sys
import unittest

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(_PROJECT_ROOT, "src"))
sys.path.insert(0, _PROJECT_ROOT)

import numpy as np  # noqa: E402

from vln_grounding.verifier import verify_step, compute_psr, GroundTruthPerceiver  # noqa: E402


def _door_scene(door_at="front", size=64):
    """A synthetic semantic frame with a big door-shaped blob positioned left/
    right/front-of-centre, plus a matching depth map (near=1.5m)."""
    sem = np.zeros((size, size), dtype=np.int32)
    x0 = {"left": 2, "right": size - 22, "front": size // 2 - 10}[door_at]
    sem[size // 4: 3 * size // 4, x0:x0 + 20] = 1  # instance id 1 == "door"
    depth = np.full((size, size), 8.0, dtype=np.float32)
    depth[sem == 1] = 1.5
    id2name = {0: "wall", 1: "door"}
    return sem, depth, id2name


def _trace(landmark="door", relation="front", action="move_forward", frame_id=0):
    return {
        "active_instruction_span": "go to the door",
        "evidence": [{"frame_id": frame_id, "landmark": landmark,
                     "visual_relation": relation, "description": "a door"}],
        "navigation_state": {"progress": "in_progress", "obstacle_ahead": False,
                             "uncertain": False},
        "action": action,
        "confidence": 0.8,
    }


class TraceInternalOnlyTest(unittest.TestCase):
    """No semantic sensor -> the two mask-dependent fields stay
    not_auto_verifiable (None), never crash."""

    def test_no_semantic_sensor_degrades_gracefully(self):
        result = verify_step(
            trace=_trace(), instruction="go to the door and stop",
            action="move_forward", available_frame_ids=[0],
            semantic_obs=None, depth_obs=None, id2name=None, allow_list=None,
            distance_to_goal=5.0, success_radius=3.0, parse_ok=True)
        ev = result["evaluator"]
        self.assertTrue(ev["schema_valid"])
        self.assertTrue(ev["instruction_span_valid"])
        self.assertIsNone(ev["landmark_visible"])
        self.assertIsNone(ev["spatial_relation_valid"])
        self.assertIsNone(result["error_label"])


class SemanticMaskTest(unittest.TestCase):
    """With a semantic sensor: landmark_visible / spatial_relation_valid are
    actually adjudicated from the mask, exercising the real §5.3/§5.4 path
    (not just trace-internal checks)."""

    def test_correctly_cited_landmark_and_relation(self):
        sem, depth, id2name = _door_scene("front")
        result = verify_step(
            trace=_trace(relation="front"), instruction="go to the door",
            action="move_forward", available_frame_ids=[0],
            semantic_obs=sem, depth_obs=depth, id2name=id2name, allow_list={"door"},
            distance_to_goal=5.0, success_radius=3.0, parse_ok=True)
        ev = result["evaluator"]
        self.assertTrue(ev["landmark_visible"])
        self.assertTrue(ev["spatial_relation_valid"])
        self.assertIsNone(result["error_label"])

    def test_unsupported_landmark_when_nothing_of_that_category_is_visible(self):
        sem = np.zeros((64, 64), dtype=np.int32)   # no door pixels at all
        depth = np.full((64, 64), 8.0, dtype=np.float32)
        result = verify_step(
            trace=_trace(), instruction="go to the door",
            action="move_forward", available_frame_ids=[0],
            semantic_obs=sem, depth_obs=depth, id2name={1: "door"}, allow_list={"door"},
            distance_to_goal=5.0, success_radius=3.0, parse_ok=True)
        ev = result["evaluator"]
        self.assertFalse(ev["landmark_visible"])
        self.assertIsNone(ev["spatial_relation_valid"])  # can't judge relation, unseen
        self.assertEqual(result["error_label"], "unsupported_landmark")

    def test_wrong_spatial_relation_when_landmark_visible_but_relation_wrong(self):
        sem, depth, id2name = _door_scene("left")   # door is actually on the LEFT
        result = verify_step(
            trace=_trace(relation="right"), instruction="go to the door",  # model claims RIGHT
            action="turn_right", available_frame_ids=[0],
            semantic_obs=sem, depth_obs=depth, id2name=id2name, allow_list={"door"},
            distance_to_goal=5.0, success_radius=3.0, parse_ok=True)
        ev = result["evaluator"]
        self.assertTrue(ev["landmark_visible"])
        self.assertFalse(ev["spatial_relation_valid"])
        self.assertEqual(result["error_label"], "wrong_spatial_relation")

    def test_landmark_off_allow_list_is_not_auto_verifiable(self):
        sem, depth, id2name = _door_scene("front")
        result = verify_step(
            trace=_trace(landmark="unicorn"), instruction="go to the door",
            action="move_forward", available_frame_ids=[0],
            semantic_obs=sem, depth_obs=depth, id2name=id2name, allow_list={"door"},
            distance_to_goal=5.0, success_radius=3.0, parse_ok=True)
        ev = result["evaluator"]
        self.assertIsNone(ev["landmark_visible"])
        self.assertIsNone(result["error_label"])


class ErrorLabelPriorityTest(unittest.TestCase):
    """§5.3: exactly one error label, assigned by priority order -- schema
    beats frame citation beats landmark beats relation beats span/action/
    obstacle/premature-stop."""

    def test_schema_error_wins_over_everything_else(self):
        result = verify_step(
            trace=_trace(), instruction="go to the door",
            action="move_forward", available_frame_ids=[0],
            semantic_obs=None, depth_obs=None, id2name=None, allow_list=None,
            distance_to_goal=5.0, success_radius=3.0, parse_ok=False)  # forces schema_error
        self.assertEqual(result["error_label"], "schema_error")

    def test_invalid_frame_reference_when_cited_frame_not_available(self):
        result = verify_step(
            trace=_trace(frame_id=99), instruction="go to the door",
            action="move_forward", available_frame_ids=[0, 1, 2],
            semantic_obs=None, depth_obs=None, id2name=None, allow_list=None,
            distance_to_goal=5.0, success_radius=3.0, parse_ok=True)
        self.assertEqual(result["error_label"], "invalid_frame_reference")

    def test_instruction_mismatch_when_span_not_in_instruction(self):
        trace = _trace()
        trace["active_instruction_span"] = "something never said"
        result = verify_step(
            trace=trace, instruction="go to the door",
            action="move_forward", available_frame_ids=[0],
            semantic_obs=None, depth_obs=None, id2name=None, allow_list=None,
            distance_to_goal=5.0, success_radius=3.0, parse_ok=True)
        self.assertEqual(result["error_label"], "instruction_mismatch")

    def test_premature_stop_when_far_from_goal(self):
        result = verify_step(
            trace=_trace(action="stop"), instruction="go to the door",
            action="stop", available_frame_ids=[0],
            semantic_obs=None, depth_obs=None, id2name=None, allow_list=None,
            distance_to_goal=10.0, success_radius=3.0, parse_ok=True)
        self.assertEqual(result["error_label"], "premature_stop")

    def test_no_error_when_stop_is_actually_at_the_goal(self):
        result = verify_step(
            trace=_trace(action="stop"), instruction="go to the door",
            action="stop", available_frame_ids=[0],
            semantic_obs=None, depth_obs=None, id2name=None, allow_list=None,
            distance_to_goal=1.0, success_radius=3.0, parse_ok=True)
        self.assertIsNone(result["error_label"])


class ComputePsrTest(unittest.TestCase):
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

    def test_mixed_present_and_absent_landmarks(self):
        sem, depth, id2name = _door_scene("front")
        id2name = {0: "wall", 1: "door"}  # "sofa" deliberately absent from the scene
        landmarks = [{"canonical_name": "door"}, {"canonical_name": "sofa"}]
        psr, detail = compute_psr(landmarks, sem, depth, id2name, allow_list={"door", "sofa"})
        self.assertEqual(psr, 0.5)  # 1 of 2 auto-verifiable landmarks actually present
        self.assertEqual(len(detail), 2)
        present = {d["canonical_name"]: d["present"] for d in detail}
        self.assertTrue(present["door"])
        self.assertFalse(present["sofa"])

    def test_all_present_is_1_0(self):
        sem, depth, id2name = _door_scene("front")
        psr, _ = compute_psr([{"canonical_name": "door"}], sem, depth, id2name,
                             allow_list={"door"})
        self.assertEqual(psr, 1.0)


class GroundTruthPerceiverTest(unittest.TestCase):
    """Synthetic 100x90 frame: a door filling the left third far away, a
    near sofa in the middle, a tiny (<0.5%) plant on the right, and an
    off-allow-list pool. Depth is in the rollout's metres/10 units."""

    def _scene(self):
        sem = np.zeros((100, 90), dtype=np.int32)
        depth = np.full((100, 90), 0.5, dtype=np.float32)   # 5 m
        sem[:, 0:30] = 1                                     # door, left third
        sem[40:70, 40:50] = 2; depth[40:70, 40:50] = 0.05    # sofa, centre, 0.5 m
        sem[0:2, 80:82] = 3                                  # plant, 4 px = 0.04%
        sem[80:100, 60:90] = 4                               # pool: not in allow_list
        id2name = {1: "door", 2: "sofa", 3: "plant", 4: "pool"}
        return sem, depth, id2name, {"door", "sofa", "plant"}

    def test_list_hints_threshold_and_psr(self):
        sem, depth, id2name, allow = self._scene()
        p = GroundTruthPerceiver().perceive(None, sem, depth, id2name, allow)
        names = [(lm["canonical_name"], lm["spatial_hint"]) for lm in p.landmarks]
        self.assertEqual(names, [("door", "left"), ("sofa", "near")])  # plant < 0.5%, pool off-vocab
        self.assertTrue(all(lm["confidence"] == 1.0 for lm in p.landmarks))
        self.assertTrue(p.parse_ok and not p.carried_forward)
        psr, _ = compute_psr(p.landmarks, sem, depth, id2name, allow)
        self.assertEqual(psr, 1.0)  # by construction

    def test_refuses_without_semantics(self):
        with self.assertRaises(RuntimeError):
            GroundTruthPerceiver().perceive(None)


if __name__ == "__main__":
    unittest.main()
