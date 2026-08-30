"""
vlm_client.py -- every "call a DashScope model" concern in one place: the
reasoner-facing VLMClient (V0/V1/V5/V7's single decision-making call, and
V6/V6.1's frozen reasoner is called separately via call_reasoner-style
functions built on prompt_builder.py) and the Perceiver (V6/V6.1 Stage 1).
Both talk to the same DashScope OpenAI-compatible endpoint via the same
_client() construction; Perceiver moved in here from the old perceiver.py
since it's the same kind of concern, just a different prompt contract.

  - strict JSON parsing into the grounded-trace schema
  - V0 (action-only) and V1 (grounded trace) prompt conditions
  - one schema-only retry, then a logged fallback (never crashes the rollout)

V1 follows HTML §5.1 in full: evidence carries frame_id, navigation_state
carries `uncertain`, and the model self-reports `confidence` in [0,1].

The wenxiao gateway this used to talk to is decommissioned; DashScope is now
the only backend. Auth is DASHSCOPE_API_KEY -- this module hard-fails at
client construction if it is unset.

Python 3.9 compatible.
"""

import base64
import io
import json
import logging
import os
import re
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from openai import OpenAI
from dotenv import load_dotenv
from PIL import Image

from vln_grounding.schemas import VLMResult, PerceiverResult
from vln_grounding import prompt_builder as pb

# __file__ is src/vln_grounding/vlm_client.py -- three levels up is the
# project root, where habitat-lab/.env lives (chdir target used elsewhere).
_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
load_dotenv(os.path.join(_PROJECT_ROOT, "habitat-lab", ".env"))

log = logging.getLogger(__name__)

DEFAULT_MODEL = os.getenv("VLM_MODEL", "qwen3-vl-plus")

# DashScope OpenAI-compatible endpoint. We run from Perth -> Singapore/international
# region by default. Override via DASHSCOPE_BASE_URL if you need another region:
#   Singapore  : https://dashscope-intl.aliyuncs.com/compatible-mode/v1  (default)
#   US-Virginia: https://dashscope-us.aliyuncs.com/compatible-mode/v1
#   Beijing    : https://dashscope.aliyuncs.com/compatible-mode/v1
DASHSCOPE_BASE_URL = os.getenv("DASHSCOPE_BASE_URL",
                               "https://dashscope-intl.aliyuncs.com/compatible-mode/v1")

ACTIONS = ["move_forward", "turn_left", "turn_right", "stop"]

# Models known NOT to resolve on DashScope. If a caller requests one of these,
# fail loudly and by name -- never silently reroute to a Qwen model, or two
# conditions run "the same model" become incomparable without anyone noticing.
_NON_DASHSCOPE_MODELS = {"kimi-k2.6", "kimi-k2", "kimi"}


def _check_model(model: str) -> None:
    m = (model or "").strip().lower()
    if m in _NON_DASHSCOPE_MODELS or m.startswith("kimi"):
        raise RuntimeError(
            "Model '{}' is not available on DashScope (this gateway migration "
            "dropped Kimi support). Refusing to silently reroute it to a Qwen "
            "model -- pick a DashScope-resolvable model explicitly.".format(model))
    if not m.startswith("qwen"):
        log.warning("VLMClient: model '%s' is not a Qwen model string -- it may "
                    "not resolve on the DashScope endpoint.", model)


def _client() -> OpenAI:
    key = os.environ.get("DASHSCOPE_API_KEY", "").strip()
    if not key:
        raise RuntimeError(
            "DASHSCOPE_API_KEY not set. Export it before running, e.g.:\n"
            "  export DASHSCOPE_API_KEY=sk-...\n"
            "(or add it to habitat-lab/.env)")
    return OpenAI(api_key=key, base_url=DASHSCOPE_BASE_URL, max_retries=0)


def frame_to_b64(rgb: np.ndarray, size: int = 512, quality: int = 85) -> str:
    """Habitat RGB (HxWx3 or 4, uint8) -> JPEG base64 at size x size."""
    if rgb.ndim == 3 and rgb.shape[2] == 4:
        rgb = rgb[:, :, :3]
    img = Image.fromarray(rgb.astype(np.uint8)).resize((size, size))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=quality)
    return base64.b64encode(buf.getvalue()).decode()


# ---------------------------------------------------------------------------
# Parsing (shared by VLMClient and Perceiver)
# ---------------------------------------------------------------------------

def _strip_fences(text: str) -> str:
    text = text.strip()
    text = re.sub(r"^```(?:json)?", "", text).strip()
    text = re.sub(r"```$", "", text).strip()
    return text


def _extract_json(text: str) -> Optional[Dict[str, Any]]:
    """Always returns a dict or None -- every caller does obj.get(...) /
    obj["action"] assuming a dict, so a model response that happens to be
    valid JSON but NOT an object (e.g. a bare `[...]` array instead of the
    requested `{"landmarks": [...]}`) must be treated the same as
    unparseable, not returned as-is and crash the caller."""
    cleaned = _strip_fences(text)
    try:
        obj = json.loads(cleaned)
        return obj if isinstance(obj, dict) else None
    except json.JSONDecodeError:
        pass
    s, e = cleaned.find("{"), cleaned.rfind("}")
    if s != -1 and e > s:
        try:
            obj = json.loads(cleaned[s:e + 1])
            return obj if isinstance(obj, dict) else None
        except json.JSONDecodeError:
            return None
    return None


def _parse_confidence(raw: Any) -> Optional[float]:
    """Confidence -> float in [0,1], or None if missing/garbage."""
    if raw is None:
        return None
    try:
        return max(0.0, min(1.0, float(raw)))
    except (TypeError, ValueError):
        return None


def normalise_action(raw: Any) -> Tuple[str, bool]:
    """Map model output onto the legal action set. Returns (action, was_valid)."""
    if not isinstance(raw, str):
        return "turn_right", False
    s = raw.strip().lower().replace("-", "_").replace(" ", "_")
    if s in ACTIONS:
        return s, True
    aliases = {
        "forward": "move_forward", "move": "move_forward",
        "ahead": "move_forward", "go_forward": "move_forward",
        "left": "turn_left", "right": "turn_right",
        "halt": "stop", "end": "stop", "finish": "stop", "done": "stop",
    }
    if s in aliases:
        return aliases[s], True
    for a in ACTIONS:
        if a in s:
            return a, False
    return "turn_right", False


# ---------------------------------------------------------------------------
# VLMClient -- the single decision-making call (V0/V1/V5's base decision,
# V7's candidate sampling)
# ---------------------------------------------------------------------------
class VLMClient:
    def __init__(self, model: str = DEFAULT_MODEL, condition: str = "V1",
                 max_tokens: int = 500,
                 enable_thinking: bool = True, timeout: float = 180.0):
        _check_model(model)
        self.model = model
        self.condition = condition  # "V0" or "V1"
        self.max_tokens = max_tokens
        self.enable_thinking = enable_thinking  # DashScope reasoning models (e.g. qwen3.8-max)
        self.timeout = timeout
        self.client = _client()

    def _prompt(self, instruction: str, step: int, max_steps: int,
                history: List[str], collided: bool,
                feedback: Optional[str] = None) -> str:
        return pb.build_v0_v1_prompt(self.condition, instruction, step, max_steps,
                                     history, collided, feedback)

    def _call(self, prompt: str, b64: str, temperature: float = 0.0,
              seed: Optional[int] = None) -> Tuple[str, float]:
        t0 = time.time()
        # With thinking ON, reasoning tokens can consume the budget before the JSON
        # answer is produced -> truncated/unparseable trace. Give it generous room.
        max_toks = max(self.max_tokens, 4000) if self.enable_thinking else self.max_tokens
        kwargs = dict(
            model=self.model,
            temperature=temperature,
            max_tokens=max_toks,
            timeout=self.timeout,   # fail slow calls instead of hanging forever
            messages=[
                {"role": "system", "content": pb.SYSTEM},
                {"role": "user", "content": [
                    {"type": "image_url",
                     "image_url": {"url": "data:image/jpeg;base64," + b64}},
                    {"type": "text", "text": prompt},
                ]},
            ],
            # DashScope reasoning models (e.g. qwen3.8-max) default to xhigh
            # thinking. Pass the toggle through so the run evaluates the mode you chose.
            extra_body={"enable_thinking": self.enable_thinking},
        )
        if seed is not None:
            kwargs["seed"] = seed  # best-effort determinism; see act()'s docstring
        resp = self.client.chat.completions.create(**kwargs)
        return resp.choices[0].message.content, time.time() - t0

    def act(self, rgb: np.ndarray, instruction: str, step: int,
            max_steps: int, history: List[str],
            collided: bool = False, feedback: Optional[str] = None,
            temperature: float = 0.0, seed: Optional[int] = None) -> VLMResult:
        """`temperature`/`seed` default to the original deterministic (T=0, no
        seed) behaviour -- V0/V1/V5 callers that don't pass them are unaffected.
        V7 passes temperature>0 and a per-call seed to sample K diverse
        candidates; `seed` is forwarded to the API as a best-effort determinism
        hint (honoured if the backend supports it) -- V7's own selection is
        deterministic regardless (argmax-LSR, first-max tie-break)."""
        b64 = frame_to_b64(rgb)
        prompt = self._prompt(instruction, step, max_steps, history, collided, feedback)

        latency = 0.0
        raw = ""
        obj = None
        err = None
        # one schema-only retry
        for attempt in range(2):
            try:
                raw, dt = self._call(prompt, b64, temperature=temperature, seed=seed)
                latency += dt
            except Exception as exc:  # network / gateway error
                err = "api_error: " + str(exc)[:80]
                raw = ""
                break
            obj = _extract_json(raw)
            if obj is not None and "action" in obj:
                err = None
                break
            err = "json_unparseable_or_no_action"
            # loop retries once

        if obj is None:
            obj = {}
        action, valid = normalise_action(obj.get("action"))
        parse_ok = err is None
        confidence = _parse_confidence(obj.get("confidence")) \
            if self.condition != "V0" else None

        # Build the trace record (V0 has only action).
        if self.condition == "V0":
            trace = {"action": action}
        else:
            trace = {
                "active_instruction_span": obj.get("active_instruction_span", ""),
                "evidence": obj.get("evidence", []),
                "navigation_state": obj.get("navigation_state", {}),
                "action": action,
                "confidence": confidence,  # §5.1: confidence on the trace
            }

        return VLMResult(
            action=action, action_valid=valid, trace=trace,
            raw_text=raw, parse_ok=parse_ok, parse_error=err,
            latency_s=round(latency, 3), model=self.model,
            confidence=confidence,
        )


# ---------------------------------------------------------------------------
# Perceiver -- V6/V6.1 Stage 1. Moved from perceiver.py: the same "call a
# DashScope model" concern as VLMClient above, just a different prompt
# contract (a landmark list, not an action).
# ---------------------------------------------------------------------------
def _call_perceiver(client: Any, model: str, b64: str, max_tokens: int,
                    timeout: float, enable_thinking: bool,
                    exclude_categories: Optional[List[str]] = None) -> Tuple[str, float]:
    t0 = time.time()
    kwargs = dict(
        model=model,
        temperature=0,
        max_tokens=max_tokens,
        timeout=timeout,
        messages=[
            {"role": "system", "content": pb.PERCEIVER_SYSTEM},
            {"role": "user", "content": [
                {"type": "image_url",
                 "image_url": {"url": "data:image/jpeg;base64," + b64}},
                {"type": "text", "text": pb.build_perceiver_prompt(exclude_categories)},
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


class Perceiver:
    """V6/V6.1 Stage 1. Extracts a structured landmark list per frame. Never
    emits an action or reasons about navigation -- that's the frozen
    reasoner's job (rollout.py), and it never sees this class's image input.

    `client` is injectable (defaults to a real DashScope client via
    _client()) so tests can supply a stub without needing DASHSCOPE_API_KEY
    set or a network call.
    """

    def __init__(self, model: str = DEFAULT_MODEL, max_tokens: int = 500,
                 enable_thinking: bool = True, timeout: float = 180.0,
                 parse_retries: int = 2, client: Any = None,
                 exclude_categories: Optional[List[str]] = None):
        self.model = model
        self.max_tokens = max_tokens
        self.enable_thinking = enable_thinking
        self.timeout = timeout
        self.parse_retries = parse_retries
        self.client = client if client is not None else _client()
        self.exclude_categories = exclude_categories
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
                                          self.enable_thinking,
                                          exclude_categories=self.exclude_categories)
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
