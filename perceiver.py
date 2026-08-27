"""
perceiver.py -- V3 Stage 1: a small VLM looks at ONE frame and extracts a
structured landmark list. This is the only stage of V3 that ever sees the raw
image; the frozen reasoner (conditions/v3.py) never does -- see that module's
assert_no_image_content() for the enforced control.

Reuses vlm_client.py's DashScope client construction, base64 image encoding,
and JSON-parsing helpers UNCHANGED (vlm_client.py itself is not modified for
V3) -- this module only layers a different prompt/response contract on top.

Python 3.9 compatible.
"""

import time
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np

from vlm_client import DEFAULT_MODEL, _client, _extract_json, frame_to_b64
from semantic_support import candidate_categories, mask_for_categories, mask_stats
from spatial_rules import THR, Thresholds

PERCEIVER_SYSTEM = (
    "You are a visual perception module for an indoor navigation agent. You "
    "see one egocentric camera frame. Extract ONLY landmarks that are "
    "actually visible in THIS frame -- never invent objects, and never infer "
    "objects from what an instruction might imply. Respond with JSON only -- "
    "no prose, no markdown fences."
)

# Kept in sync with habitat-lab/allow_list.json's vocabulary so the perceiver
# is nudged toward names the downstream LSR/PSR verifier can actually score --
# a free-vocabulary canonical_name the verifier can't map scores 0 regardless
# of whether the object is really there.
ALLOW_LIST_HINT = (
    "bathtub, bed, cabinet, chair, counter, curtain, door, fireplace, mirror, "
    "picture, plant, seating, shelving, sink, sofa, stairs, stool, table, "
    "toilet, tv_monitor, window"
)

PERCEIVER_TEMPLATE = """Look at this single frame from an indoor navigation agent.

List every landmark you can actually see. For each one, return an object with:
  "raw_name": whatever word you'd naturally use for it
  "canonical_name": map raw_name to ONE of these categories if it fits: {allow_list}.
                    Use raw_name verbatim ONLY if none of those categories fit.
  "spatial_hint": "left" | "right" | "front" | "near"
  "confidence": 0.0-1.0, how sure you are this object is really in the frame

Return ONLY this JSON object and nothing else:
{{"landmarks": [{{"raw_name": "...", "canonical_name": "...", "spatial_hint": "...", "confidence": 0.0}}]}}

If nothing is clearly identifiable, return {{"landmarks": []}}.
"""


def _call_perceiver(client: Any, model: str, b64: str, max_tokens: int,
                    timeout: float, enable_thinking: bool) -> Tuple[str, float]:
    t0 = time.time()
    kwargs = dict(
        model=model,
        temperature=0,
        max_tokens=max_tokens,
        timeout=timeout,
        messages=[
            {"role": "system", "content": PERCEIVER_SYSTEM},
            {"role": "user", "content": [
                {"type": "image_url",
                 "image_url": {"url": "data:image/jpeg;base64," + b64}},
                {"type": "text", "text": PERCEIVER_TEMPLATE.format(allow_list=ALLOW_LIST_HINT)},
            ]},
        ],
        extra_body={"enable_thinking": enable_thinking},
    )
    resp = client.chat.completions.create(**kwargs)
    return resp.choices[0].message.content, time.time() - t0


def _normalise_landmark(item: Any) -> Optional[Dict[str, Any]]:
    if not isinstance(item, dict):
        return None
    raw = item.get("raw_name")
    canon = item.get("canonical_name") or raw
    if not raw and not canon:
        return None
    hint = item.get("spatial_hint")
    conf = item.get("confidence")
    try:
        conf = max(0.0, min(1.0, float(conf))) if conf is not None else None
    except (TypeError, ValueError):
        conf = None
    return {
        "raw_name": str(raw or "").strip(),
        "canonical_name": str(canon or "").strip().lower(),
        "spatial_hint": (str(hint).strip().lower() if hint else None),
        "confidence": conf,
    }


class PerceiverResult:
    def __init__(self, landmarks: List[Dict[str, Any]], raw_text: str,
                 parse_ok: bool, carried_forward: bool, latency_s: float,
                 model: str):
        self.landmarks = landmarks
        self.raw_text = raw_text
        self.parse_ok = parse_ok
        self.carried_forward = carried_forward
        self.latency_s = latency_s
        self.model = model


class Perceiver:
    """V3 Stage 1. Extracts a structured landmark list per frame. Never emits
    an action or reasons about navigation -- that's the frozen reasoner's job
    (conditions/v3.py), and it never sees this module's image input.

    `client` is injectable (defaults to a real DashScope client via
    vlm_client._client()) so tests can supply a stub without needing
    DASHSCOPE_API_KEY set or a network call.
    """

    def __init__(self, model: str = DEFAULT_MODEL, max_tokens: int = 500,
                 enable_thinking: bool = True, timeout: float = 180.0,
                 parse_retries: int = 2, client: Any = None):
        self.model = model
        self.max_tokens = max_tokens
        self.enable_thinking = enable_thinking
        self.timeout = timeout
        self.parse_retries = parse_retries
        self.client = client if client is not None else _client()
        self._last_good_landmarks: List[Dict[str, Any]] = []

    def perceive(self, rgb: np.ndarray) -> PerceiverResult:
        b64 = frame_to_b64(rgb)
        raw = ""
        latency = 0.0
        landmarks: Optional[List[Dict[str, Any]]] = None

        # Retry up to `parse_retries` times on a bad/unparseable response,
        # THEN carry forward the last good list -- a single bad parse must
        # never kill the episode.
        for _attempt in range(self.parse_retries + 1):
            try:
                raw, dt = _call_perceiver(self.client, self.model, b64,
                                          self.max_tokens, self.timeout,
                                          self.enable_thinking)
                latency += dt
            except Exception as exc:  # network / API error -- treat like a bad parse
                raw = "api_error: " + str(exc)[:80]
                continue
            obj = _extract_json(raw)
            if obj is not None and isinstance(obj.get("landmarks"), list):
                landmarks = [x for x in (_normalise_landmark(i) for i in obj["landmarks"]) if x]
                break
            # else: fall through and retry

        if landmarks is None:
            carried_forward = True
            landmarks = list(self._last_good_landmarks)
        else:
            carried_forward = False
            self._last_good_landmarks = list(landmarks)

        return PerceiverResult(
            landmarks=landmarks, raw_text=raw, parse_ok=not carried_forward,
            carried_forward=carried_forward, latency_s=round(latency, 3),
            model=self.model)


def compute_psr(landmarks: List[Dict[str, Any]],
                semantic_obs: Optional[np.ndarray],
                depth_obs: Optional[np.ndarray],
                id2name: Optional[Dict[int, str]],
                allow_list: Optional[Set[str]],
                thr: Thresholds = THR) -> Tuple[Optional[float], List[Dict[str, Any]]]:
    """PSR (Perceiver Support Rate): fraction of the perceiver's emitted
    landmarks that are actually present in the frame per the hidden semantic
    mask. Reuses semantic_support.py's masking -- the SAME ground-truth check
    verifier.verify_step uses for LSR -- just applied to every perceiver
    landmark rather than only the reasoner's first verifiable citation.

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
