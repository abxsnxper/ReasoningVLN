"""
Trace logging for the VLN grounding pipeline.

Two outputs:
  1. Episode JSONL (EpisodeRecorder + TraceWriter) -- one line per episode with
     every step's grounded trace + episode task metrics. Kept for metrics.py.
     Each step now also carries the model's `confidence`.
  2. Per-step §5.2 log contract (StepTraceWriter + build_step_record) -- a single
     pretty-printed JSON *array* (NOT JSONL), written fresh every run (no resume,
     no append). This is the confidence-bearing, HTML-schema trace file.

Evaluator fields needing semantic masks (landmark_visible, spatial_relation_valid)
are left null / not_auto_verifiable until the passive verifier (§5.3/§5.4) exists.
The three checks that need no semantics are computed here now.
"""

import json
import os
import re
import threading
import time
from typing import Any, Dict, List, Optional

from vln_grounding.schemas import ACTION_VOCAB, SCHEMA_VERSION

# §5.3 action-consistency rule table: visual_relation the model cited vs action.
_RELATION_ACTION = {
    "left":   {"turn_left"},
    "right":  {"turn_right"},
    "front":  {"move_forward", "stop"},
    "center": {"move_forward", "stop"},
    "centre": {"move_forward", "stop"},
    "near":   {"move_forward", "stop"},
}


# --------------------------------------------------------------------------- #
# Episode-level recorder (JSONL) -- kept for metrics.py compatibility
# --------------------------------------------------------------------------- #
class EpisodeRecorder:
    def __init__(self, episode_id: str, scene_id: str, instruction: str,
                 condition: str, model: str, split: str,
                 geodesic_distance: Optional[float]):
        self.rec = {
            "schema_version": SCHEMA_VERSION,
            "run_condition": condition,
            "model": model,
            "split": split,
            "episode_id": episode_id,
            "scene_id": scene_id,
            "instruction": instruction,
            "geodesic_distance": geodesic_distance,
            "started_at": time.time(),
            "steps": [],
            "metrics": {},
        }

    def add_step(self, step: int, action: str, action_valid: bool,
                 parse_ok: bool, parse_error: Optional[str],
                 trace: Dict[str, Any], raw_text: str, latency_s: float,
                 collided: bool, dtg: Optional[float],
                 confidence: Optional[float] = None) -> None:
        self.rec["steps"].append({
            "step": step,
            "action": action,
            "action_valid": action_valid,
            "parse_ok": parse_ok,
            "parse_error": parse_error,
            "trace": trace,
            "confidence": confidence,
            "raw_model_text": raw_text,
            "latency_s": latency_s,
            "collision": collided,
            "distance_to_goal": dtg,
        })

    def finalise(self, metrics: Dict[str, Any]) -> Dict[str, Any]:
        self.rec["metrics"] = metrics
        self.rec["duration_s"] = round(time.time() - self.rec["started_at"], 2)
        self.rec["n_steps"] = len(self.rec["steps"])
        return self.rec


class TraceWriter:
    def __init__(self, path: str, fresh: bool = False):
        self.path = path
        self._lock = threading.Lock()
        d = os.path.dirname(os.path.abspath(path))
        os.makedirs(d, exist_ok=True)
        if fresh and os.path.exists(path):  # no-resume: start clean
            os.remove(path)

    def write(self, record: Dict[str, Any]) -> None:
        line = json.dumps(record, ensure_ascii=False)
        with self._lock:
            with open(self.path, "a", encoding="utf-8") as f:
                f.write(line + "\n")
                f.flush()
                os.fsync(f.fileno())

    def read_all(self) -> List[Dict[str, Any]]:
        if not os.path.exists(self.path):
            return []
        out = []
        with open(self.path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    out.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
        return out


# --------------------------------------------------------------------------- #
# Per-step §5.2 trace (pretty JSON array, fresh each run) + trace-internal eval
# --------------------------------------------------------------------------- #
def _norm(s: Optional[str]) -> str:
    return re.sub(r"\s+", " ", (s or "").strip().lower())


def evaluate_trace_internal(trace: Dict[str, Any], instruction: str,
                            action: str, parse_ok: bool) -> Dict[str, Optional[bool]]:
    """The §5.3 checks that need no semantic mask."""
    span = _norm(trace.get("active_instruction_span")) if isinstance(trace, dict) else ""
    instr = _norm(instruction)

    schema_valid = bool(parse_ok and action in ACTION_VOCAB)
    instruction_span_valid = bool(span) and span in instr

    action_consistent: Optional[bool] = None
    ev = trace.get("evidence") if isinstance(trace, dict) else None
    if isinstance(ev, list) and ev:
        rels = [_norm(e.get("visual_relation")) for e in ev if isinstance(e, dict)]
        rels = [r for r in rels if r]
        if rels:
            action_consistent = any(action in _RELATION_ACTION.get(r, set())
                                    for r in rels)
    if action == "stop" and action_consistent is None:
        action_consistent = True  # stop needs no relation

    return {
        "schema_valid": schema_valid,
        "landmark_visible": None,        # not_auto_verifiable: needs semantic mask (§5.3)
        "spatial_relation_valid": None,  # not_auto_verifiable: needs mask centroid+depth (§5.4)
        "instruction_span_valid": instruction_span_valid,
        "action_consistent": action_consistent,
    }


def build_step_record(run_id: str, episode_id: Any, scene_id: Any, step_id: int,
                      instruction: str, available_frame_ids: List[int],
                      agent_pose: Dict[str, Any], action: str,
                      trace: Optional[Dict[str, Any]], confidence: Optional[float],
                      distance_to_goal: Optional[float], collisions: Optional[int],
                      parse_ok: bool = True,
                      evaluator: Optional[Dict[str, Any]] = None,
                      error_label: Optional[str] = None,
                      geom: Optional[Dict[str, Any]] = None,
                      gate: Optional[Dict[str, Any]] = None,
                      v4: Optional[Dict[str, Any]] = None,
                      perceiver: Optional[Dict[str, Any]] = None,
                      loop_break: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """One §5.2 record. `action` is the EXECUTED action. The model's own trace is
    preserved as-is (its trace.action may differ from the executed action when the
    V5 gate applies a safe fallback; see the `gate` block)."""
    trace = dict(trace) if isinstance(trace, dict) else {}
    trace.setdefault("active_instruction_span", None)
    trace.setdefault("evidence", [])
    trace.setdefault("navigation_state", {})
    trace.setdefault("action", action)      # keep the model's action if present
    trace["confidence"] = confidence

    if evaluator is None:
        evaluator = evaluate_trace_internal(trace, instruction,
                                            trace.get("action", action), parse_ok)

    record = {
        "run_id": run_id,
        "episode_id": str(episode_id),
        "scene_id": str(scene_id),
        "step_id": int(step_id),
        "instruction": instruction,
        "available_frame_ids": list(available_frame_ids),
        "agent_pose": agent_pose,
        "action": action,                    # EXECUTED action
        "trace": trace,
        "evaluator": evaluator,
        "error_label": error_label,
        "habitat_metrics": {
            "distance_to_goal": distance_to_goal,
            "collisions": collisions,
        },
    }
    if geom:
        record["geom"] = geom
    if gate:
        record["gate"] = gate                # V5: fired, retries, fallback, actions
    if v4:
        # NOTE: dict key "v4" is unchanged by the 2026-08-27 V4->V7 renumbering
        # (docs/RENUMBER_MAP.md) -- it's a trace JSON schema key, not a condition
        # id, and Step 2 of that migration explicitly does not touch trace
        # content/schema, only run_id/run_condition labels.
        record["v4"] = v4                    # V7: K, per-candidate LSR, selected index, spread
    if perceiver:
        record["perceiver"] = perceiver      # V6: landmarks, raw text, carried_forward, PSR
    if loop_break:
        record["loop_break"] = loop_break    # V6: rotation loop-breaker (STOP-only, no substitution)
    return record


class StepTraceWriter:
    """§5.2 per-step records, written as JSONL (one record per line), appended
    and fsynced immediately -- same durability pattern as TraceWriter above.

    No resume -- `path` is truncated on init. write_step() writes+fsyncs each
    line the moment it's called, so flush() is a no-op kept only so existing
    call sites (run_vln.py: after each episode, and in its `finally` block)
    don't need to change.
    """

    def __init__(self, path: str):
        self.path = path
        self._lock = threading.Lock()
        d = os.path.dirname(os.path.abspath(path))
        os.makedirs(d, exist_ok=True)
        if os.path.exists(path):  # explicit no-resume
            os.remove(path)

    def write_step(self, record: Dict[str, Any]) -> None:
        line = json.dumps(record, ensure_ascii=False)
        with self._lock:
            with open(self.path, "a", encoding="utf-8") as f:
                f.write(line + "\n")
                f.flush()
                os.fsync(f.fileno())

    def flush(self) -> None:
        pass  # each write_step() call is already fsynced immediately

    def read_all(self) -> List[Dict[str, Any]]:
        if not os.path.exists(self.path):
            return []
        out = []
        with open(self.path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    out.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
        return out