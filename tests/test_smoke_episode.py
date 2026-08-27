"""
tests/test_smoke_episode.py -- fast, no-network, no-habitat validation that
scripts/run_vln.py's CLI actually resolves for every condition (V0-V4, V3_1):
argument parsing, config construction (V3Config/V4Config from
configs/conditions/*.yaml, with override precedence), and run_id generation.
Codifies the `--help` / dry-run checks that were done manually all session.

A real episode run needs DASHSCOPE_API_KEY + habitat data files (see
scripts/check_assets.py) and is deliberately NOT exercised here.

Run with:  python -m unittest tests/test_smoke_episode.py
       or: python -m unittest discover -s tests
"""

import os
import subprocess
import sys
import unittest

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(_PROJECT_ROOT, "src"))
sys.path.insert(0, _PROJECT_ROOT)

from vln_grounding import rollout  # noqa: E402

_RUN_VLN = os.path.join(_PROJECT_ROOT, "scripts", "run_vln.py")
_V3_YAML = os.path.join(_PROJECT_ROOT, "configs", "conditions", "v3.yaml")
_V3_1_YAML = os.path.join(_PROJECT_ROOT, "configs", "conditions", "v3_1.yaml")
_V4_YAML = os.path.join(_PROJECT_ROOT, "configs", "conditions", "v4.yaml")


class HelpResolvesTest(unittest.TestCase):
    """No network/habitat call happens on --help -- argparse exits before any
    of that. One subprocess call is enough since every --condition choice is
    listed in the same help text."""

    def test_help_exits_zero_and_lists_every_condition(self):
        proc = subprocess.run([sys.executable, _RUN_VLN, "--help"],
                              capture_output=True, text=True, timeout=30)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        for cond in ("V0", "V1", "V2", "V3", "V3_1", "V4"):
            self.assertIn(cond, proc.stdout)
        for flag in ("--manifest", "--experiment", "--perceiver-model",
                     "--reasoner-model", "--v4-config", "--sem-key"):
            self.assertIn(flag, proc.stdout)


class RunIdGenerationTest(unittest.TestCase):
    def test_run_id_pattern_for_simple_conditions(self):
        for cond in ("V0", "V1", "V2", "V4"):
            rid = rollout.make_run_id(cond, "qwen3-vl-plus", 100)
            self.assertEqual(rid, "{}_qwen3vlplus_seed100".format(cond.lower()))

    def test_run_id_uses_the_reasoner_model_for_v3(self):
        cfg = rollout.load_v3_config(_V3_YAML)
        rid = (rollout.make_run_id("V3", cfg.reasoner_model, 100)
              + "_perc" + rollout._sanitise_model_name(cfg.perceiver_model))
        self.assertEqual(rid, "v3_qwen3vlplus_seed100_percqwen3vlflash")

    def test_different_perceiver_models_never_collide_on_run_id(self):
        cfg_a = rollout.load_v3_config(_V3_YAML, perceiver_model="qwen3-vl-flash")
        cfg_b = rollout.load_v3_config(_V3_YAML, perceiver_model="qwen3-vl-plus")
        rid_a = rollout._sanitise_model_name(cfg_a.perceiver_model)
        rid_b = rollout._sanitise_model_name(cfg_b.perceiver_model)
        self.assertNotEqual(rid_a, rid_b)


class V3ConfigConstructionTest(unittest.TestCase):
    def test_loads_defaults_from_yaml(self):
        cfg = rollout.load_v3_config(_V3_YAML)
        self.assertEqual(cfg.perceiver_model, "qwen3-vl-flash")
        self.assertEqual(cfg.reasoner_model, "qwen3-vl-plus")
        self.assertEqual(cfg.rotation_break_threshold, 6)
        self.assertEqual(cfg.handoff_mode, "text_list")

    def test_v3_1_yaml_has_the_same_fields_as_v3(self):
        cfg = rollout.load_v3_config(_V3_1_YAML)
        self.assertEqual(cfg.perceiver_model, "qwen3-vl-flash")
        self.assertEqual(cfg.reasoner_model, "qwen3-vl-plus")

    def test_explicit_overrides_win_over_yaml(self):
        cfg = rollout.load_v3_config(_V3_YAML, perceiver_model="qwen3-vl-plus",
                                     reasoner_model="qwen3-vl-flash")
        self.assertEqual(cfg.perceiver_model, "qwen3-vl-plus")
        self.assertEqual(cfg.reasoner_model, "qwen3-vl-flash")

    def test_none_overrides_do_not_clobber_yaml_defaults(self):
        cfg = rollout.load_v3_config(_V3_YAML, perceiver_model=None)
        self.assertEqual(cfg.perceiver_model, "qwen3-vl-flash")  # yaml default kept

    def test_missing_yaml_falls_back_to_dataclass_defaults(self):
        cfg = rollout.load_v3_config("/nonexistent/path.yaml")
        self.assertEqual(cfg.perceiver_model, "qwen3-vl-flash")  # dataclass default
        self.assertEqual(cfg.rotation_break_threshold, 6)


class V4ConfigConstructionTest(unittest.TestCase):
    def test_loads_defaults_from_yaml(self):
        cfg = rollout.load_v4_config(_V4_YAML)
        self.assertEqual(cfg.K, 5)
        self.assertEqual(cfg.temperature, 0.7)

    def test_explicit_k_and_temperature_override_yaml(self):
        cfg = rollout.load_v4_config(_V4_YAML, K=10, temperature=1.0)
        self.assertEqual(cfg.K, 10)
        self.assertEqual(cfg.temperature, 1.0)


class ConfigDumpTest(unittest.TestCase):
    """dump_v3_config/dump_v4_config write a self-describing config.json --
    the same file inspected manually all session to confirm what a run used."""

    def test_dump_v3_config_writes_condition_and_run_id(self):
        import json
        import tempfile
        cfg = rollout.load_v3_config(_V3_YAML)
        with tempfile.TemporaryDirectory() as tmp:
            path = rollout.dump_v3_config(tmp, "v3_test_run", cfg, condition="V3",
                                          extra={"split": "val_unseen"})
            with open(path) as f:
                payload = json.load(f)
            self.assertEqual(payload["run_id"], "v3_test_run")
            self.assertEqual(payload["condition"], "V3")
            self.assertEqual(payload["perceiver_model"], cfg.perceiver_model)
            self.assertEqual(payload["split"], "val_unseen")

    def test_dump_v3_config_reused_for_v3_1_with_a_different_condition_label(self):
        import json
        import tempfile
        cfg = rollout.load_v3_config(_V3_1_YAML)
        with tempfile.TemporaryDirectory() as tmp:
            path = rollout.dump_v3_config(tmp, "v3_1_test_run", cfg, condition="V3.1")
            with open(path) as f:
                payload = json.load(f)
            self.assertEqual(payload["condition"], "V3.1")

    def test_dump_v4_config_writes_k_and_temperature(self):
        import json
        import tempfile
        cfg = rollout.load_v4_config(_V4_YAML)
        with tempfile.TemporaryDirectory() as tmp:
            path = rollout.dump_v4_config(tmp, "v4_test_run", cfg)
            with open(path) as f:
                payload = json.load(f)
            self.assertEqual(payload["condition"], "V4")
            self.assertEqual(payload["K"], cfg.K)


if __name__ == "__main__":
    unittest.main()
