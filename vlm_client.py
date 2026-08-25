"""
VLM client for the wenxiao gateway.

Wraps the OpenAI-compatible endpoint the plan specifies, with:
  - the required curl/8.4.0 User-Agent (Cloudflare 403s without it)
  - strict JSON parsing into the grounded-trace schema
  - V0 (action-only) and V1 (grounded trace) prompt conditions
  - one schema-only retry, then a logged fallback (never crashes the rollout)

V1 now follows HTML §5.1 in full: evidence carries frame_id, navigation_state
carries `uncertain`, and the model self-reports `confidence` in [0,1].

Python 3.9 compatible.
"""

import base64
import io
import json
import os
import re
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from openai import OpenAI
from dotenv import load_dotenv
from PIL import Image

load_dotenv(os.path.join(os.path.dirname(os.path.abspath(__file__)), "habitat-lab", ".env"))

GATEWAY_BASE_URL = os.getenv("GATEWAY_BASE_URL", "https://qwen.wenxiao.link/v1")
DEFAULT_MODEL = os.getenv("VLM_MODEL", "qwen3-vl-plus")

# QwenCloud / DashScope OpenAI-compatible endpoint. Override region via QWEN_BASE_URL:
#   Singapore : https://dashscope-intl.aliyuncs.com/compatible-mode/v1  (default)
#   US-Virginia: https://dashscope-us.aliyuncs.com/compatible-mode/v1
#   Beijing    : https://dashscope.aliyuncs.com/compatible-mode/v1
QWEN_BASE_URL = os.getenv("QWEN_BASE_URL",
                          "https://dashscope-intl.aliyuncs.com/compatible-mode/v1")

ACTIONS = ["move_forward", "turn_left", "turn_right", "stop"]


def _client(provider: str = "wenxiao") -> OpenAI:
    if provider == "qwencloud":
        key = os.environ.get("QWEN_KEY", "").strip()
        if not key:
            raise RuntimeError("QWEN_KEY not set in environment (.env)")
        # DashScope needs no curl User-Agent; standard OpenAI-compatible auth.
        return OpenAI(api_key=key, base_url=QWEN_BASE_URL, max_retries=0)
    # default: wenxiao gateway
    key = os.environ["GATEWAY_KEYS"].split(",")[0].strip()
    return OpenAI(api_key=key, base_url=GATEWAY_BASE_URL, max_retries=0,
                  default_headers={"User-Agent": "curl/8.4.0"})


def frame_to_b64(rgb: np.ndarray, size: int = 512, quality: int = 85) -> str:
    """Habitat RGB (HxWx3 or 4, uint8) -> JPEG base64 at size x size."""
    if rgb.ndim == 3 and rgb.shape[2] == 4:
        rgb = rgb[:, :, :3]
    img = Image.fromarray(rgb.astype(np.uint8)).resize((size, size))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=quality)
    return base64.b64encode(buf.getvalue()).decode()


# ---------------------------------------------------------------------------
# Prompts
# ---------------------------------------------------------------------------

SYSTEM = (
    "You are an indoor navigation agent in a photorealistic 3D house. You see "
    "one egocentric camera frame at a time and choose one discrete action. "
    "Describe only what is actually visible in the frame; never assume an "
    "object is present because the instruction mentions it. Respond with JSON "
    "only -- no prose, no markdown fences."
)

V1_TEMPLATE = """Instruction: "{instruction}"

Current step: {step}/{max_steps}
The current frame id is {step}.
Recent actions: {history}
{collision_note}
Available actions: move_forward (0.25m), turn_left (15 deg), turn_right (15 deg), stop

Return ONLY this JSON object:
{{
  "active_instruction_span": "the part of the instruction you are executing now",
  "evidence": [
    {{"frame_id": {step}, "landmark": "a single common category noun (see rule below), or a short phrase only if none fits", "visual_relation": "left|right|front|near", "description": "brief: what and where in the frame"}}
  ],
  "navigation_state": {{"progress": "in_progress|near_goal|arrived", "obstacle_ahead": true|false, "uncertain": true|false}},
  "action": "one of: move_forward, turn_left, turn_right, stop",
  "confidence": <a single number from 0.0 to 1.0 = how sure you are in this action>
}}

Rules:
- For each evidence "landmark", use ONE common category noun from this list when one applies:
  door, window, table, chair, sofa, bed, sink, toilet, stairs, counter, cabinet,
  shelf, mirror, plant, tv, curtain, bathtub, fireplace, column.
  Use a short free-form phrase ONLY if nothing in the list fits what you see.
- Cite only landmarks actually visible in THIS frame; use frame_id {step}.
- If the target landmark is not visible, turning to search beats moving blindly.
- Do not move_forward if a wall/obstacle fills the lower-centre of the frame.
- stop only when the instruction's destination is reached.
- confidence must reflect real certainty: low when the landmark is unclear or you are guessing.
"""

V0_TEMPLATE = """Instruction: "{instruction}"

Current step: {step}/{max_steps}
Recent actions: {history}
{collision_note}
Available actions: move_forward (0.25m), turn_left (15 deg), turn_right (15 deg), stop

Return ONLY this JSON object and nothing else:
{{"action": "one of: move_forward, turn_left, turn_right, stop"}}
"""


# ---------------------------------------------------------------------------
# Parsing
# ---------------------------------------------------------------------------

def _strip_fences(text: str) -> str:
    text = text.strip()
    text = re.sub(r"^```(?:json)?", "", text).strip()
    text = re.sub(r"```$", "", text).strip()
    return text


def _extract_json(text: str) -> Optional[Dict[str, Any]]:
    cleaned = _strip_fences(text)
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        pass
    s, e = cleaned.find("{"), cleaned.rfind("}")
    if s != -1 and e > s:
        try:
            return json.loads(cleaned[s:e + 1])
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


class VLMResult:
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


class VLMClient:
    def __init__(self, model: str = DEFAULT_MODEL, condition: str = "V1",
                 max_tokens: int = 500, provider: str = "wenxiao",
                 enable_thinking: bool = True, timeout: float = 180.0):
        self.model = model
        self.condition = condition  # "V0" or "V1"
        self.max_tokens = max_tokens
        self.provider = provider
        self.enable_thinking = enable_thinking  # qwencloud reasoning models
        self.timeout = timeout
        self.client = _client(provider)

    def _prompt(self, instruction: str, step: int, max_steps: int,
                history: List[str], collided: bool,
                feedback: Optional[str] = None) -> str:
        tmpl = V0_TEMPLATE if self.condition == "V0" else V1_TEMPLATE
        recent = history[-5:] if history else []
        note = ("NOTE: last move caused a collision; do not repeat it.\n"
                if collided else "")
        p = tmpl.format(
            instruction=instruction, step=step, max_steps=max_steps,
            history=str(recent) if recent else "none yet",
            collision_note=note,
        )
        if feedback:
            # Reconsideration note (V2 gate). Tells the model its claim was
            # unsupported; deliberately does NOT reveal ground truth or the answer.
            p += "\n\nRECONSIDER: " + feedback + "\n"
        return p

    def _call(self, prompt: str, b64: str) -> Tuple[str, float]:
        t0 = time.time()
        # With thinking ON, reasoning tokens can consume the budget before the JSON
        # answer is produced -> truncated/unparseable trace. Give it generous room.
        think_on = (self.provider == "qwencloud" and self.enable_thinking)
        max_toks = max(self.max_tokens, 4000) if think_on else self.max_tokens
        kwargs = dict(
            model=self.model,
            temperature=0,
            max_tokens=max_toks,
            timeout=self.timeout,   # fail slow calls instead of hanging forever
            messages=[
                {"role": "system", "content": SYSTEM},
                {"role": "user", "content": [
                    {"type": "image_url",
                     "image_url": {"url": "data:image/jpeg;base64," + b64}},
                    {"type": "text", "text": prompt},
                ]},
            ],
        )
        # QwenCloud/DashScope reasoning models (e.g. qwen3.8-max) default to xhigh
        # thinking. Pass the toggle through so the run evaluates the mode you chose.
        if self.provider == "qwencloud":
            kwargs["extra_body"] = {"enable_thinking": self.enable_thinking}
        resp = self.client.chat.completions.create(**kwargs)
        return resp.choices[0].message.content, time.time() - t0

    def act(self, rgb: np.ndarray, instruction: str, step: int,
            max_steps: int, history: List[str],
            collided: bool = False, feedback: Optional[str] = None) -> VLMResult:
        b64 = frame_to_b64(rgb)
        prompt = self._prompt(instruction, step, max_steps, history, collided, feedback)

        latency = 0.0
        raw = ""
        obj = None
        err = None
        # one schema-only retry
        for attempt in range(2):
            try:
                raw, dt = self._call(prompt, b64)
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