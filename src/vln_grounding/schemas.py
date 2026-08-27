"""
schemas.py -- canonical shapes for model outputs and trace records, shared
across every condition (V0-V7, V6.1).

Previously these were implicit dict literals duplicated across vlm_client.py,
conditions/v3.py, and conditions/v3_1.py; this module is the one place that
defines them, so all three stay in sync by construction rather than by
convention.

Python 3.9 compatible.
"""

from typing import Any, Dict, List, Optional

# 1.1: step-level confidence added. Bump this if the trace dict shape changes.
SCHEMA_VERSION = "grounding-1.1"

ACTION_VOCAB = {"move_forward", "turn_left", "turn_right", "stop"}


class VLMResult:
    """One model decision: an action plus its full grounded trace. V0 traces
    carry only `action`; V1+ (and V6/V6.1's reasoner) carry the full §5.1
    trace (active_instruction_span, evidence, navigation_state, action,
    confidence). V6.1 additionally requests `subgoal_complete`, but that's
    orchestration state, not part of the scored trace, so it's returned
    alongside a VLMResult rather than inside one -- see rollout.py."""

    def __init__(self, action: str, action_valid: bool, trace: Dict[str, Any],
                 raw_text: str, parse_ok: bool, parse_error: Optional[str],
                 latency_s: float, model: str,
                 confidence: Optional[float] = None):
        self.action = action
        self.action_valid = action_valid
        self.trace = trace
        self.raw_text = raw_text
        self.parse_ok = parse_ok
        self.parse_error = parse_error
        self.latency_s = latency_s
        self.model = model
        self.confidence = confidence  # §5.1 self-reported certainty, [0,1] or None


class PerceiverResult:
    """V6/V6.1 Stage 1 output: a structured landmark list for one frame.
    `landmarks` items are {raw_name, canonical_name, spatial_hint, confidence}."""

    def __init__(self, landmarks: List[Dict[str, Any]], raw_text: str,
                 parse_ok: bool, carried_forward: bool, latency_s: float,
                 model: str):
        self.landmarks = landmarks
        self.raw_text = raw_text
        self.parse_ok = parse_ok
        self.carried_forward = carried_forward
        self.latency_s = latency_s
        self.model = model
