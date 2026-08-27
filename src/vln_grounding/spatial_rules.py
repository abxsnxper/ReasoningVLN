"""
spatial_rules.py -- frozen geometric rules (HTML §5.4).

Pure functions over image-space statistics; NO habitat dependency, so these are
unit-testable and, once tuned on the 20-episode pilot, must be FROZEN before the
final runs. Do not tune on the test set.

Frozen development defaults (§5.4):
  - left:            centroid_x_frac < 0.40
  - right:           centroid_x_frac > 0.60
  - front/centre:    0.40 <= centroid_x_frac <= 0.60
  - near:            median masked depth <= 3.0 m
  - visible:         semantic pixel fraction >= 0.005 (0.5%)
  - clear corridor:  median depth in centre-bottom corridor >= 0.35 m
"""

import os
from dataclasses import dataclass
from typing import Optional

import numpy as np


@dataclass(frozen=True)
class Thresholds:
    left_max: float = 0.40
    right_min: float = 0.60
    near_max_m: float = 3.0
    visible_pix_frac: float = 0.005
    clear_corridor_min_m: float = 0.35
    corridor_x: tuple = (0.30, 0.70)   # centre-bottom corridor, frac of width
    corridor_y: tuple = (0.50, 1.00)   # ... and height


def _load_thresholds() -> Thresholds:
    """Loads configs/verifier_v1.yaml if present; falls back to the hardcoded
    defaults above (which are IDENTICAL to that file's values) if it's
    missing or unreadable -- so an unusual working directory never breaks
    this module, it just silently uses the frozen Python defaults."""
    defaults = Thresholds()
    try:
        import yaml
        _root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        path = os.path.join(_root, "configs", "verifier_v1.yaml")
        with open(path, "r", encoding="utf-8") as f:
            raw = yaml.safe_load(f) or {}
        return Thresholds(
            left_max=raw.get("left_max", defaults.left_max),
            right_min=raw.get("right_min", defaults.right_min),
            near_max_m=raw.get("near_max_m", defaults.near_max_m),
            visible_pix_frac=raw.get("visible_pix_frac", defaults.visible_pix_frac),
            clear_corridor_min_m=raw.get("clear_corridor_min_m", defaults.clear_corridor_min_m),
            corridor_x=tuple(raw.get("corridor_x", defaults.corridor_x)),
            corridor_y=tuple(raw.get("corridor_y", defaults.corridor_y)),
        )
    except Exception:
        return defaults


THR = _load_thresholds()


def relation_from_centroid(cx_frac: float, thr: Thresholds = THR) -> str:
    if cx_frac < thr.left_max:
        return "left"
    if cx_frac > thr.right_min:
        return "right"
    return "front"


def is_near(median_depth_m: Optional[float], thr: Thresholds = THR) -> Optional[bool]:
    if median_depth_m is None:
        return None
    return bool(median_depth_m <= thr.near_max_m)


def relation_matches(claimed: str, cx_frac: Optional[float],
                     median_depth_m: Optional[float],
                     thr: Thresholds = THR) -> Optional[bool]:
    """Does the claimed visual_relation match the geometry? None when not adjudicable."""
    if claimed is None:
        return None
    c = claimed.strip().lower()
    if c in ("center", "centre"):
        c = "front"
    if c in ("left", "right", "front"):
        if cx_frac is None:
            return None
        return relation_from_centroid(cx_frac, thr) == c
    if c == "near":
        return is_near(median_depth_m, thr)
    return None


def central_clearance_m(depth: Optional[np.ndarray], thr: Thresholds = THR) -> Optional[float]:
    if depth is None:
        return None
    d = np.asarray(depth)
    if d.ndim == 3:
        d = d[..., 0]
    h, w = d.shape[:2]
    x0, x1 = int(thr.corridor_x[0] * w), int(thr.corridor_x[1] * w)
    y0, y1 = int(thr.corridor_y[0] * h), int(thr.corridor_y[1] * h)
    patch = d[y0:y1, x0:x1]
    valid = patch[patch > 0]
    if valid.size == 0:
        return None
    return float(np.median(valid))


def corridor_clear(depth: Optional[np.ndarray], thr: Thresholds = THR) -> Optional[bool]:
    c = central_clearance_m(depth, thr)
    return None if c is None else bool(c >= thr.clear_corridor_min_m)