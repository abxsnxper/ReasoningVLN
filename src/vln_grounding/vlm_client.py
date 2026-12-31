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

DashScope is the default backend (auth via DASHSCOPE_API_KEY). A second,
new gateway (address in WENXIAO_BASE_URL) -- unrelated to the old decommissioned
wenxiao gateway despite the similar hostname -- is available as an explicit
opt-in via `gateway="wenxiao"` on VLMClient/Perceiver; auth is QWEN_API_KEY.
Either gateway hard-fails at client construction if its key is unset; nothing
silently falls back to the other.

Python 3.9 compatible.
"""

import base64
import io
import json
import logging
import os
import re
import threading
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from openai import OpenAI
from dotenv import load_dotenv
from PIL import Image

from vln_grounding.schemas import VLMResult, PerceiverResult
from vln_grounding import prompt_builder as pb

# __file__ is src/vln_grounding/vlm_client.py -- three levels up is the
# project root. The key lives in the repo-root .env; also load habitat-lab/.env
# (a chdir target used elsewhere) for anyone who keeps it there instead -- both
# are checked so either location works, and load_dotenv's default
# override=False means whichever loads FIRST (repo-root) wins if both are set.
_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
load_dotenv(os.path.join(_PROJECT_ROOT, ".env"))
load_dotenv(os.path.join(_PROJECT_ROOT, "habitat-lab", ".env"))

log = logging.getLogger(__name__)

DEFAULT_MODEL = os.getenv("VLM_MODEL", "qwen3-vl-plus")

# DashScope OpenAI-compatible endpoint. Singapore/international region
# by default. Override via DASHSCOPE_BASE_URL if you need another region:
#   Singapore  : https://dashscope-intl.aliyuncs.com/compatible-mode/v1  (default)
#   US-Virginia: https://dashscope-us.aliyuncs.com/compatible-mode/v1
#   Beijing    : https://dashscope.aliyuncs.com/compatible-mode/v1
DASHSCOPE_BASE_URL = os.getenv("DASHSCOPE_BASE_URL",
                               "https://dashscope-intl.aliyuncs.com/compatible-mode/v1")

# wenxiao gateway (address from WENXIAO_BASE_URL, no default) -- an OpenAI-compatible endpoint
# fronted by a WAF that requires a recognisable User-Agent or it rejects the
# request; the header below is REQUIRED, not cosmetic. Opt-in only via
# gateway="wenxiao". Model: qwen-vl-4b-r2r-ft, up to 262144-token context,
# max 16 images + 2 videos/request, images MUST be base64 data: URLs (the
# server won't fetch http(s) links) -- frame_to_b64 below already does this.
WENXIAO_BASE_URL = os.getenv("WENXIAO_BASE_URL", "").strip()
WENXIAO_USER_AGENT = os.getenv("WENXIAO_USER_AGENT", "qwenvl-client/1.0")

ACTIONS = ["move_forward", "turn_left", "turn_right", "stop"]

_GATEWAYS = {"dashscope", "wenxiao"}

# Models known NOT to resolve on DashScope. If a caller requests one of these
# ON THE DASHSCOPE GATEWAY, fail loudly and by name -- never silently reroute
# to a Qwen model, or two conditions run "the same model" become incomparable
# without anyone noticing. Doesn't apply to the wenxiao gateway, which has its
# own model set.
_NON_DASHSCOPE_MODELS = {"kimi-k2.6", "kimi-k2", "kimi"}


def _check_model(model: str, gateway: str = "dashscope") -> None:
    m = (model or "").strip().lower()
    if gateway != "dashscope":
        return
    if m in _NON_DASHSCOPE_MODELS or m.startswith("kimi"):
        raise RuntimeError(
            "Model '{}' is not available on DashScope (this gateway migration "
            "dropped Kimi support). Refusing to silently reroute it to a Qwen "
            "model -- pick a DashScope-resolvable model explicitly.".format(model))
    if not m.startswith("qwen"):
        log.warning("VLMClient: model '%s' is not a Qwen model string -- it may "
                    "not resolve on the DashScope endpoint.", model)


def _dashscope_client() -> OpenAI:
    key = os.environ.get("DASHSCOPE_API_KEY", "").strip()
    if not key:
        raise RuntimeError(
            "DASHSCOPE_API_KEY not set. Export it before running, e.g.:\n"
            "  export DASHSCOPE_API_KEY=sk-...\n"
            "(or add it to .env in the repo root)")
    return OpenAI(api_key=key, base_url=DASHSCOPE_BASE_URL, max_retries=0)


def _wenxiao_client() -> OpenAI:
    key = os.environ.get("QWEN_API_KEY", "").strip()
    if not key:
        raise RuntimeError(
            "QWEN_API_KEY not set. Export it before running, e.g.:\n"
            "  export QWEN_API_KEY=sk-...\n"
            "(or add it to .env)")
    # An empty base_url would make the OpenAI client send this key to its own default host.
    if not WENXIAO_BASE_URL:
        raise RuntimeError("WENXIAO_BASE_URL not set. Add the gateway address to .env.")
    return OpenAI(api_key=key, base_url=WENXIAO_BASE_URL, max_retries=0,
                  default_headers={"User-Agent": WENXIAO_USER_AGENT})


def _client(gateway: str = "dashscope") -> OpenAI:
    if gateway not in _GATEWAYS:
        raise ValueError("Unknown gateway '{}' -- expected one of {}".format(
            gateway, sorted(_GATEWAYS)))
    return _dashscope_client() if gateway == "dashscope" else _wenxiao_client()


# ---------------------------------------------------------------------------
# Request timeout + retry-with-backoff, shared by every perceiver/reasoner
# call site (VLMClient._call, _call_perceiver, rollout.py's call_reasoner_v6
# / call_decision_doubt_v6). Before this, a `timeout=` kwarg was passed
# straight into `.create()` and trusted to bound the call on its own; in
# practice a call could still stall well past that (observed: a decision-
# doubt smoke stalled at step 8 with the process idle, not crashed, for far
# longer than its configured timeout) with nothing to bound or retry it. This
# enforces the timeout itself (a daemon worker thread + join(timeout), so a
# genuinely wedged call can never block the caller past `timeout`, regardless
# of whether the SDK/transport's own timeout handling fires) and retries on
# top of that, so one dead call degrades instead of freezing the run.
# ---------------------------------------------------------------------------
DEFAULT_DASHSCOPE_TIMEOUT_S = 60.0
DEFAULT_DASHSCOPE_MAX_RETRIES = 2


class DashScopeCallError(RuntimeError):
    """Raised once a DashScope chat-completion call has exhausted every
    timeout/error retry. Callers must catch this and degrade gracefully
    (VLMClient.act's schema-retry loop and Perceiver.perceive's carry-forward
    fallback already catch bare Exception, so this needs no special-casing
    there; rollout.py's call_reasoner_v6/call_decision_doubt_v6 call sites
    catch it explicitly and fall through to the same empty-response fallback
    a bad parse already produces -- see run_v6_step/decision_doubt_resolve)."""


def _call_with_hard_timeout(fn, timeout: float):
    """Runs `fn()` in a daemon thread and waits at most `timeout` seconds.
    Raises TimeoutError if it doesn't finish in time -- enforced by OUR OWN
    wall clock, not by trusting whatever timeout handling `fn` itself may or
    may not actually honour. `daemon=True` means a call that never returns
    leaks its thread but never blocks process exit; Python has no safe way to
    forcibly kill a blocking network call from the outside, so a wedged
    thread is an accepted (rare) cost of guaranteeing the CALLER is never
    stuck past `timeout`."""
    box: Dict[str, Any] = {}

    def _target():
        try:
            box["value"] = fn()
        except BaseException as exc:  # re-raised in the calling thread below
            box["error"] = exc

    t = threading.Thread(target=_target, daemon=True)
    t.start()
    t.join(timeout)
    if t.is_alive():
        raise TimeoutError("DashScope call exceeded hard timeout of {}s".format(timeout))
    if "error" in box:
        raise box["error"]
    return box["value"]


def _create_chat_completion(client: Any, *, timeout: float = DEFAULT_DASHSCOPE_TIMEOUT_S,
                            max_retries: int = DEFAULT_DASHSCOPE_MAX_RETRIES,
                            backoff_base_s: float = 1.0, **kwargs: Any) -> Any:
    """Every perceiver/reasoner chat-completion call in this pipeline routes
    through this one function. Up to `max_retries` retries (so max_retries+1
    total attempts) with exponential backoff (1s, 2s, 4s, ... * backoff_base_s)
    on ANY exception from the attempt -- a timeout, a connection error, or
    anything else the SDK raises; the existing schema-level retry loops
    (VLMClient.act, Perceiver.perceive, run_v6_step) already treat "the call
    raised" the same as "the call returned garbage", so this doesn't need to
    discriminate error types to stay consistent with that convention. Raises
    DashScopeCallError once every attempt is exhausted -- never silently
    hangs and never lets an exception from the LAST attempt escape untyped."""
    last_exc: Optional[BaseException] = None
    for attempt in range(max_retries + 1):
        try:
            return _call_with_hard_timeout(
                lambda: client.chat.completions.create(timeout=timeout, **kwargs), timeout)
        except Exception as exc:
            last_exc = exc
            if attempt < max_retries:
                time.sleep(backoff_base_s * (2 ** attempt))
    # Callers (VLMClient.act, Perceiver.perceive, rollout.py's V6 call sites)
    # truncate str(exc) to as little as 80 chars for the trace record -- put
    # the actual error FIRST so it survives that truncation; the gateway/
    # attempt-count context is secondary and can be the part that gets cut.
    raise DashScopeCallError(
        "{} [gateway={}, {} attempt(s), timeout={}s each]".format(
            last_exc, getattr(client, "base_url", "?"), max_retries + 1, timeout)) from last_exc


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
                 enable_thinking: bool = True, timeout: float = DEFAULT_DASHSCOPE_TIMEOUT_S,
                 call_max_retries: int = DEFAULT_DASHSCOPE_MAX_RETRIES,
                 gateway: str = "dashscope"):
        _check_model(model, gateway)
        self.model = model
        self.condition = condition  # "V0" or "V1"
        self.max_tokens = max_tokens
        self.enable_thinking = enable_thinking  # DashScope reasoning models (e.g. qwen3.8-max)
        self.timeout = timeout
        # Network-layer retry count for a timed-out/failed call (see
        # _create_chat_completion) -- distinct from the SCHEMA-level retry
        # loop in act() below, which retries on a bad/unparseable RESPONSE.
        self.call_max_retries = call_max_retries
        self.gateway = gateway
        self.client = _client(gateway)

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
        resp = _create_chat_completion(self.client, timeout=self.timeout,
                                       max_retries=self.call_max_retries, **kwargs)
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
                    exclude_categories: Optional[List[str]] = None,
                    call_max_retries: int = DEFAULT_DASHSCOPE_MAX_RETRIES) -> Tuple[str, float]:
    t0 = time.time()
    kwargs = dict(
        model=model,
        temperature=0,
        max_tokens=max_tokens,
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
    resp = _create_chat_completion(client, timeout=timeout, max_retries=call_max_retries, **kwargs)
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
                 enable_thinking: bool = True, timeout: float = DEFAULT_DASHSCOPE_TIMEOUT_S,
                 parse_retries: int = 2, client: Any = None,
                 exclude_categories: Optional[List[str]] = None,
                 call_max_retries: int = DEFAULT_DASHSCOPE_MAX_RETRIES,
                 gateway: str = "dashscope"):
        self.model = model
        self.max_tokens = max_tokens
        self.enable_thinking = enable_thinking
        self.timeout = timeout
        self.parse_retries = parse_retries  # SCHEMA-level: retries on a bad/unparseable RESPONSE
        # Network-layer retry count for a timed-out/failed call itself (see
        # vlm_client._create_chat_completion) -- distinct from parse_retries above.
        self.call_max_retries = call_max_retries
        self.gateway = gateway
        self.client = client if client is not None else _client(gateway)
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
                                          exclude_categories=self.exclude_categories,
                                          call_max_retries=self.call_max_retries)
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
