"""
tests/test_spatial_rules.py -- vln_grounding.spatial_rules coverage. This
module had ZERO direct test coverage before the restructure (it was only
exercised indirectly through verifier.verify_step with a live semantic
sensor); these pin the frozen §5.4 geometric rules as pure-function unit
tests, no habitat/network needed.

Run with:  python -m unittest tests/test_spatial_rules.py
       or: python -m unittest discover -s tests
"""

import os
import sys
import unittest

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(_PROJECT_ROOT, "src"))
sys.path.insert(0, _PROJECT_ROOT)

import numpy as np  # noqa: E402

from vln_grounding.spatial_rules import (  # noqa: E402
    Thresholds, THR, relation_from_centroid, is_near, relation_matches,
    central_clearance_m, corridor_clear)


class RelationFromCentroidTest(unittest.TestCase):
    def test_left_below_left_max(self):
        self.assertEqual(relation_from_centroid(0.1), "left")
        self.assertEqual(relation_from_centroid(0.39), "left")

    def test_right_above_right_min(self):
        self.assertEqual(relation_from_centroid(0.9), "right")
        self.assertEqual(relation_from_centroid(0.61), "right")

    def test_front_in_the_middle_band_inclusive(self):
        self.assertEqual(relation_from_centroid(0.40), "front")
        self.assertEqual(relation_from_centroid(0.50), "front")
        self.assertEqual(relation_from_centroid(0.60), "front")


class IsNearTest(unittest.TestCase):
    def test_within_near_max_is_true(self):
        self.assertTrue(is_near(1.5))
        self.assertTrue(is_near(3.0))  # inclusive boundary

    def test_beyond_near_max_is_false(self):
        self.assertFalse(is_near(3.01))
        self.assertFalse(is_near(10.0))

    def test_none_depth_is_not_adjudicable(self):
        self.assertIsNone(is_near(None))


class RelationMatchesTest(unittest.TestCase):
    def test_left_right_front_delegate_to_centroid_rule(self):
        self.assertTrue(relation_matches("left", 0.1, None))
        self.assertFalse(relation_matches("right", 0.1, None))
        self.assertTrue(relation_matches("front", 0.5, None))

    def test_centre_spelling_normalises_to_front(self):
        self.assertTrue(relation_matches("centre", 0.5, None))
        self.assertTrue(relation_matches("center", 0.5, None))

    def test_near_delegates_to_depth_rule(self):
        self.assertTrue(relation_matches("near", None, 1.0))
        self.assertFalse(relation_matches("near", None, 10.0))

    def test_none_claim_is_not_adjudicable(self):
        self.assertIsNone(relation_matches(None, 0.5, 1.0))

    def test_unrecognised_relation_is_not_adjudicable(self):
        self.assertIsNone(relation_matches("upside_down", 0.5, 1.0))

    def test_directional_claim_without_centroid_is_not_adjudicable(self):
        self.assertIsNone(relation_matches("left", None, 1.0))


class CentralClearanceTest(unittest.TestCase):
    def test_none_depth_returns_none(self):
        self.assertIsNone(central_clearance_m(None))

    def test_median_of_the_centre_bottom_corridor(self):
        depth = np.full((100, 100), 2.0, dtype=np.float32)
        depth[50:100, 30:70] = 5.0  # the corridor region (corridor_x/y defaults)
        self.assertAlmostEqual(central_clearance_m(depth), 5.0, places=3)

    def test_ignores_zero_invalid_depth_readings(self):
        depth = np.zeros((100, 100), dtype=np.float32)
        depth[50:100, 30:70] = 1.0
        # half the corridor is 0 (invalid) -- median over only the valid (>0) pixels
        self.assertAlmostEqual(central_clearance_m(depth), 1.0, places=3)

    def test_all_invalid_corridor_returns_none(self):
        depth = np.zeros((100, 100), dtype=np.float32)
        self.assertIsNone(central_clearance_m(depth))

    def test_accepts_hxwx1_depth(self):
        depth = np.full((100, 100, 1), 4.0, dtype=np.float32)
        self.assertAlmostEqual(central_clearance_m(depth), 4.0, places=3)


class CorridorClearTest(unittest.TestCase):
    def test_clear_when_at_or_above_threshold(self):
        # float64, and comfortably above the threshold -- an exact-boundary
        # float32 value isn't reliably representable, which is a test
        # precision artifact, not a spatial_rules.py behavior to pin.
        depth = np.full((100, 100), THR.clear_corridor_min_m + 0.05, dtype=np.float64)
        self.assertTrue(corridor_clear(depth))

    def test_not_clear_below_threshold(self):
        depth = np.full((100, 100), THR.clear_corridor_min_m - 0.1, dtype=np.float32)
        self.assertFalse(corridor_clear(depth))

    def test_none_when_no_valid_readings(self):
        self.assertIsNone(corridor_clear(np.zeros((10, 10), dtype=np.float32)))


class ThresholdsAreFrozenTest(unittest.TestCase):
    def test_thresholds_is_immutable(self):
        with self.assertRaises(Exception):
            THR.left_max = 0.9  # frozen dataclass -- must raise, not silently succeed

    def test_default_values_match_the_spec(self):
        d = Thresholds()
        self.assertEqual(d.left_max, 0.40)
        self.assertEqual(d.right_min, 0.60)
        self.assertEqual(d.near_max_m, 3.0)
        self.assertEqual(d.visible_pix_frac, 0.005)
        self.assertEqual(d.clear_corridor_min_m, 0.35)


if __name__ == "__main__":
    unittest.main()
