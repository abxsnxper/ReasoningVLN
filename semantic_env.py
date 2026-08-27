"""
semantic_env.py -- build a habitat.Env with depth + semantic sensors enabled.

Programmatic sensor injection (no extra hydra search-path setup). The semantic
and depth sensors are cloned from the existing RGB sensor so intrinsics match.
If injection fails on your habitat build, the printed error is the thing to fix;
run_vln falls back to RGB-only (verifier then degrades to trace-internal checks).
"""

import os

from omegaconf import OmegaConf


def _load_r2r_config() -> dict:
    """Loads configs/vln/r2r_grounding.yaml; falls back to the historical
    hardcoded values (identical to that file's defaults) if it's missing."""
    defaults = {
        "data_path_template": "data/datasets/vln/mp3d/r2r/v1/{split}/{split}.json.gz",
        "scenes_dir": "data/scene_datasets/",
        "base_config": "benchmark/nav/vln_r2r.yaml",
        "rgb_size": 512,
    }
    try:
        import yaml
        _root = os.path.dirname(os.path.abspath(__file__))
        path = os.path.join(_root, "configs", "vln", "r2r_grounding.yaml")
        with open(path, "r", encoding="utf-8") as f:
            raw = yaml.safe_load(f) or {}
        defaults.update({k: v for k, v in raw.items() if v is not None})
    except Exception:
        pass
    return defaults


def build_env_with_semantics(split: str, max_steps: int, rgb_size: int = 512):
    import habitat
    r2r_cfg = _load_r2r_config()
    cfg = habitat.get_config(r2r_cfg["base_config"])
    with habitat.config.read_write(cfg):
        cfg.habitat.dataset.data_path = r2r_cfg["data_path_template"]
        cfg.habitat.dataset.scenes_dir = r2r_cfg["scenes_dir"]
        cfg.habitat.dataset.split = split
        try:
            cfg.habitat.environment.max_episode_steps = max_steps
        except Exception:
            pass

        sensors = cfg.habitat.simulator.agents.main_agent.sim_sensors
        rgb = sensors.rgb_sensor
        pos = list(rgb.position) if "position" in rgb else [0.0, 1.25, 0.0]
        orient = list(rgb.orientation) if "orientation" in rgb else [0.0, 0.0, 0.0]
        hfov = int(rgb.hfov) if "hfov" in rgb else 90
        w = int(rgb.width) if "width" in rgb else rgb_size
        h = int(rgb.height) if "height" in rgb else rgb_size

        if "depth_sensor" not in sensors:
            sensors.depth_sensor = OmegaConf.create({
                "type": "HabitatSimDepthSensor",
                "width": w, "height": h, "hfov": hfov,
                "position": pos, "orientation": orient,
                "min_depth": 0.0, "max_depth": 10.0, "normalize_depth": False,
            })
        if "semantic_sensor" not in sensors:
            sensors.semantic_sensor = OmegaConf.create({
                "type": "HabitatSimSemanticSensor",
                "width": w, "height": h, "hfov": hfov,
                "position": pos, "orientation": orient,
            })
    return habitat.Env(config=cfg)