"""
verifier.py -- passive grounding verifier (HTML §5.3).

Given a model trace + the hidden semantic/depth observation, fills the evaluator
block and assigns one error label from the §5.3 taxonomy. Passive: it never
changes the executed action (that is gate.py's job, not this).

Degrades gracefully: if semantic_obs is None (semantic sensor not enabled), the
two mask-dependent fields stay None (not_auto_verifiable) and only the trace-
internal checks are reported -- i.e. today's behaviour, no crash.

Also carries compute_psr() (moved here from perceiver.py): PSR is ground-truth
verification of the perceiver's landmark list, the same concern as verify_step
verifying the reasoner's trace, not a "call the model" concern -- it belongs
with verify_step, not with the client code that calls the perception model.
"""

import json
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np

from vln_grounding.schemas import PerceiverResult
from vln_grounding.spatial_rules import (THR, Thresholds, relation_matches, is_near,
                                          relation_from_centroid, central_clearance_m)
from vln_grounding.semantic_support import (candidate_categories, mask_for_categories,
                                             mask_stats)
from vln_grounding.trace_logger import evaluate_trace_internal  # schema/instruction/action checks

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


def compute_psr(landmarks: List[Dict[str, Any]],
                semantic_obs: Optional[np.ndarray],
                depth_obs: Optional[np.ndarray],
                id2name: Optional[Dict[int, str]],
                allow_list: Optional[Set[str]],
                thr: Thresholds = THR) -> Tuple[Optional[float], List[Dict[str, Any]]]:
    """PSR (Perceiver Support Rate): fraction of the perceiver's emitted
    landmarks that are actually present in the frame per the hidden semantic
    mask. Reuses this module's own masking -- the SAME ground-truth check
    verify_step uses for LSR -- just applied to every perceiver landmark
    rather than only the reasoner's first verifiable citation.

    Landmarks that don't map into the allow-list are skipped (not auto-
    verifiable), same convention as LSR. Returns (psr, per_landmark_detail);
    psr is None if there's no semantic sensor or nothing was auto-verifiable.
    """
    if semantic_obs is None or id2name is None:
        return None, []
    checked = []
    for lm in landmarks:
        cats = candidate_categories(lm.get("canonical_name", ""), allow_list)
        if not cats:
            continue
        mask = mask_for_categories(semantic_obs, id2name, cats)
        frac, _cx, _med = mask_stats(mask, depth_obs)
        present = bool(frac >= thr.visible_pix_frac)
        checked.append({
            "canonical_name": lm.get("canonical_name"),
            "present": present,
            "pixel_frac": round(frac, 5),
        })
    if not checked:
        return None, checked
    psr = sum(1 for c in checked if c["present"]) / len(checked)
    return psr, checked


# --------------------------------------------------------------------------- #
# Ground-truth perceiver (exp/gt-perception-episodes)
# --------------------------------------------------------------------------- #
# spatial_hint rules for GroundTruthPerceiver, all in one place:
#   mask centroid x < 1/3 of image width  -> "left"
#   mask centroid x > 2/3 of image width  -> "right"
#   otherwise                             -> "front"
#   median depth over the mask < 1.0 m    -> "near" (overrides the above)
# depth_scale_m: obs["depth"] reaching the rollout is metres / 10 (habitat's
# normalised depth, max_depth 10 m -- same convention as
# scripts/measure_perception_miss.py MAX_DEPTH_M), so median depth is
# multiplied by this before comparing against near_max_m.
GT_HINT = {"left_max_x": 1 / 3, "right_min_x": 2 / 3, "near_max_m": 1.0, "depth_scale_m": 10.0}


class GroundTruthPerceiver:
    """Drop-in for vlm_client.Perceiver on V6: the landmark list is built from
    habitat's semantic mask, not a VLM. One entry per allow-list category whose
    mask passes the SAME visibility threshold compute_psr uses
    (THR.visible_pix_frac), so PSR is 1.0 by construction. This is perfect
    perception WITHIN the allow-list vocabulary -- anything outside it (a pool,
    a rug, a bar) is invisible to the reasoner, exactly as for the VLM perceiver.

    run_v6_step passes the semantic/depth obs because `needs_semantics` is set;
    the rgb argument is accepted for interface parity and ignored."""
    needs_semantics = True

    def __init__(self, model: str = "ground_truth"):
        self.model = model

    def perceive(self, rgb: Any, semantic_obs: Optional[np.ndarray] = None,
                 depth_obs: Optional[np.ndarray] = None,
                 id2name: Optional[Dict[int, str]] = None,
                 allow_list: Optional[Set[str]] = None) -> PerceiverResult:
        if semantic_obs is None or id2name is None or not allow_list:
            raise RuntimeError("GroundTruthPerceiver needs the semantic sensor, id2name and "
                               "allow_list.json -- don't run it with --no-verify.")
        found = []
        for cat in sorted(allow_list):
            # exact category mask: a subset of compute_psr's synonym-expanded mask,
            # so every listed landmark also counts as present under PSR
            frac, cx, med = mask_stats(mask_for_categories(semantic_obs, id2name, {cat}), depth_obs)
            if frac < THR.visible_pix_frac:
                continue
            hint = ("left" if cx < GT_HINT["left_max_x"]
                    else "right" if cx > GT_HINT["right_min_x"] else "front")
            if med is not None and med * GT_HINT["depth_scale_m"] < GT_HINT["near_max_m"]:
                hint = "near"
            found.append((frac, {"raw_name": cat, "canonical_name": cat,
                                 "spatial_hint": hint, "confidence": 1.0}))
        landmarks = [lm for _, lm in sorted(found, key=lambda x: -x[0])]  # most prominent first
        # n_semantic_ids <= 1: the whole view is one semantic id -- either the camera is pressed
        # against a surface, or the MP3D semantic mesh doesn't label this geometry (unannotated;
        # analysis/blank_frame_audit.py). Either way an empty list here does NOT mean "nothing in
        # the room".
        n_ids = int(np.unique(np.asarray(semantic_obs)).size)
        return PerceiverResult(landmarks=landmarks,
                               raw_text=json.dumps({"landmarks": landmarks, "n_semantic_ids": n_ids}),
                               parse_ok=True, carried_forward=False, latency_s=0.0,
                               model=self.model)
