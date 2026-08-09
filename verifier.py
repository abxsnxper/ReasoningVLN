"""
verifier.py -- passive grounding verifier (HTML §5.3).

Given a model trace + the hidden semantic/depth observation, fills the evaluator
block and assigns one error label from the §5.3 taxonomy. Passive: it never
changes the executed action (that is the V3 gate's job, not this).

Degrades gracefully: if semantic_obs is None (semantic sensor not enabled), the
two mask-dependent fields stay None (not_auto_verifiable) and only the trace-
internal checks are reported -- i.e. today's behaviour, no crash.
"""

from typing import Any, Dict, List, Optional, Set

import numpy as np

from spatial_rules import (THR, Thresholds, relation_matches, is_near,
                           relation_from_centroid, central_clearance_m)
from semantic_support import (candidate_categories, mask_for_categories,
                              mask_stats)
from trace_logger import evaluate_trace_internal  # schema/instruction/action checks

# §5.3 error-label priority (first failing check wins).
ERROR_LABELS = [
    "schema_error", "invalid_frame_reference", "unsupported_landmark",
    "wrong_spatial_relation", "instruction_mismatch",
    "action_trace_inconsistency", "obstacle_ignored", "premature_stop",
]


def _first_verifiable_evidence(trace: Dict[str, Any],
                               allow_list: Optional[Set[str]]) -> Optional[Dict[str, Any]]:
    ev = trace.get("evidence") if isinstance(trace, dict) else None
    if not isinstance(ev, list):
        return None
    for e in ev:
        if not isinstance(e, dict):
            continue
        cats = candidate_categories(e.get("landmark", ""), allow_list)
        if cats:  # landmark maps into the reviewed allow-list -> auto-verifiable
            return e
    return None


def verify_step(trace: Dict[str, Any], instruction: str, action: str,
                available_frame_ids: List[int],
                semantic_obs: Optional[np.ndarray] = None,
                depth_obs: Optional[np.ndarray] = None,
                id2name: Optional[Dict[int, str]] = None,
                allow_list: Optional[Set[str]] = None,
                distance_to_goal: Optional[float] = None,
                success_radius: float = 3.0,
                parse_ok: bool = True,
                thr: Thresholds = THR) -> Dict[str, Any]:
    """Returns {'evaluator': {...5 fields...}, 'error_label': str|None, 'geom': {...}}."""
    ev = evaluate_trace_internal(trace, instruction, action, parse_ok)  # 3 non-semantic
    geom: Dict[str, Any] = {}
    error: Optional[str] = None

    # --- frame citation (§5.3): cited frame_id must be available this step -----
    frame_ok = True
    if isinstance(trace.get("evidence"), list):
        for e in trace["evidence"]:
            if isinstance(e, dict) and e.get("frame_id") is not None:
                try:
                    if int(e["frame_id"]) not in set(available_frame_ids):
                        frame_ok = False
                except (TypeError, ValueError):
                    frame_ok = False

    # --- semantic checks (only if the sensor is on and lookup provided) --------
    landmark_visible: Optional[bool] = None
    spatial_ok: Optional[bool] = None
    if semantic_obs is not None and id2name is not None:
        item = _first_verifiable_evidence(trace, allow_list)
        if item is not None:
            cats = candidate_categories(item.get("landmark", ""), allow_list)
            mask = mask_for_categories(semantic_obs, id2name, cats)
            frac, cx, med = mask_stats(mask, depth_obs)
            geom.update({"pixel_frac": round(frac, 5),
                         "centroid_x_frac": None if cx is None else round(cx, 3),
                         "median_depth_m": None if med is None else round(med, 3)})
            landmark_visible = bool(frac >= thr.visible_pix_frac)
            if landmark_visible:
                spatial_ok = relation_matches(item.get("visual_relation"), cx, med, thr)
            else:
                spatial_ok = None  # can't judge a relation for an unseen landmark
    ev["landmark_visible"] = landmark_visible
    ev["spatial_relation_valid"] = spatial_ok

    # --- safety geometry (needs depth) -----------------------------------------
    clearance = central_clearance_m(depth_obs, thr)
    if clearance is not None:
        geom["central_clearance_m"] = round(clearance, 3)
    obstacle_ignored = bool(action == "move_forward" and clearance is not None
                            and clearance < thr.clear_corridor_min_m)
    premature_stop = bool(action == "stop" and distance_to_goal is not None
                          and distance_to_goal > success_radius)

    # --- assign ONE error label by §5.3 priority -------------------------------
    if not ev["schema_valid"]:
        error = "schema_error"
    elif not frame_ok:
        error = "invalid_frame_reference"
    elif landmark_visible is False:
        error = "unsupported_landmark"
    elif spatial_ok is False:
        error = "wrong_spatial_relation"
    elif ev["instruction_span_valid"] is False:
        error = "instruction_mismatch"
    elif ev["action_consistent"] is False:
        error = "action_trace_inconsistency"
    elif obstacle_ignored:
        error = "obstacle_ignored"
    elif premature_stop:
        error = "premature_stop"

    return {"evaluator": ev, "error_label": error, "geom": geom}