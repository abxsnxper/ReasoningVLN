"""
conditions/v4.py -- V4: grounded best-of-N with LSR-verifier reranking.

V4 is ADDITIVE. It does not alter V0/V1/V2/V3 dispatch or decide() behaviour
in run_vln.py -- it is a new branch that reuses two things unmodified:
  - V1's grounded-trace prompt/generation (VLMClient with condition != "V0"
    already builds the full grounded trace; V4 just samples it K times).
  - the existing passive LSR verifier (verifier.verify_step) -- see
    candidate_lsr() below, which reads its `landmark_visible` field rather
    than reimplementing any grounding/masking logic.

Per navigation step:
  1. Sample K grounded traces from the reasoner at cfg.temperature, each with
     a deterministic per-call seed derived from (run seed, episode_id, step,
     k) -- see _seed_for(). A rerun with the same --seed reproduces the same
     K calls (to the extent the backend honours the OpenAI `seed` param);
     V4's own selection is deterministic regardless of that.
  2. Score each candidate with candidate_lsr(verify_step(...)["evaluator"]).
  3. Execute the argmax-LSR candidate. Ties broken by first occurrence
     (lowest index) -- deterministic, no randomness in the tie-break itself.

Discarded candidates are never persisted as their own step record -- only the
selected candidate becomes a §5.2 trace record (run_vln.py writes exactly one
record per navigation step, same as V0/V1/V2). Because metrics.py's grounding
aggregation reads step records one-for-one from traces.json, the K-1 discarded
candidates structurally cannot pollute ILA/LSR/GSR -- there is nothing there
for them to appear as. The per-step `v4` block below preserves their LSR
scores for compute-vs-grounding analysis without feeding them into any
grounding metric.
"""

import os
from dataclasses import asdict, dataclass
from typing import Any, Callable, Dict, List, Optional, Tuple


@dataclass
class V4Config:
    K: int = 5
    temperature: float = 0.7
    seed: int = 100
    model: str = "qwen3-vl-plus"
    max_tokens: int = 500
    enable_thinking: bool = True
    timeout: float = 180.0
    # Dumped for self-description only -- V4 does not retune or reimplement
    # grounding scoring; these are the same frozen values the rest of the
    # pipeline (verifier.py / spatial_rules.py / metrics.py) already uses.
    success_radius: float = 3.0
    tau_grnd: float = 0.5

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def load_v4_config(path: Optional[str] = None, **overrides: Any) -> V4Config:
    """Loads configs/conditions/v4.yaml (if given) then applies CLI overrides
    (any kwarg that is not None and names a V4Config field)."""
    cfg = V4Config()
    if path and os.path.exists(path):
        import yaml
        with open(path, "r", encoding="utf-8") as f:
            raw = yaml.safe_load(f) or {}
        for k, v in raw.items():
            if hasattr(cfg, k):
                setattr(cfg, k, v)
    for k, v in overrides.items():
        if v is not None and hasattr(cfg, k):
            setattr(cfg, k, v)
    return cfg


def dump_config(run_dir: str, run_id: str, cfg: V4Config,
                extra: Optional[Dict[str, Any]] = None) -> str:
    """Writes the fully-resolved V4 config (+ any extra run params) to
    <run_dir>/config.json so the run is self-describing. Returns the path."""
    import json
    os.makedirs(run_dir, exist_ok=True)
    path = os.path.join(run_dir, "config.json")
    payload = {"run_id": run_id, "condition": "V4", **cfg.to_dict(), **(extra or {})}
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    return path


def candidate_lsr(evaluator: Dict[str, Any]) -> float:
    """Scalar LSR score for ONE candidate trace, reusing verify_step's
    `landmark_visible` field -- the same field metrics.grounding_metrics()
    averages over steps into the run-level LSR. True -> 1.0, False -> 0.0.
    None (not auto-verifiable: no semantic sensor, or the cited landmark
    isn't on the allow-list) also scores 0.0 -- an unverifiable claim earns
    no more credit than a falsified one when ranking K alternatives."""
    return 1.0 if evaluator.get("landmark_visible") is True else 0.0


def _seed_for(run_seed: int, episode_id: str, step: int, k: int) -> int:
    """Deterministic per-(episode, step, candidate) seed, derived from the
    run's --seed so the whole K-sample sequence is reproducible."""
    return hash((int(run_seed), str(episode_id), int(step), int(k))) & 0x7FFFFFFF


def run_v4_step(client: Any, verify: Callable[[Any], Dict[str, Any]],
                rgb: Any, instruction: str, step: int, max_steps: int,
                history: List[str], collided: bool, episode_id: str,
                cfg: V4Config) -> Tuple[Any, Dict[str, Any], Dict[str, Any]]:
    """Samples cfg.K grounded candidates for the CURRENT frame, verifies each
    with `verify` (the caller's verify_step closure -- same semantic/depth
    observation for all K, since none of them has been executed yet), and
    selects the argmax-LSR one (first-max tie-break).

    Returns (selected_result, selected_verify_result, v4_meta). `v4_meta` is
    the block to attach to the step record: K, temperature, every candidate's
    LSR, the selected index, the LSR spread (max-min), and the forward-pass
    count (== K) for a compute-vs-grounding curve.
    """
    if cfg.K < 1:
        raise ValueError("V4Config.K must be >= 1, got {}".format(cfg.K))

    candidates = []
    for k in range(cfg.K):
        seed_k = _seed_for(cfg.seed, episode_id, step, k)
        res = client.act(rgb, instruction, step, max_steps, history, collided,
                         temperature=cfg.temperature, seed=seed_k)
        v = verify(res)
        lsr = candidate_lsr(v["evaluator"])
        candidates.append((res, v, lsr, seed_k))

    lsr_values = [c[2] for c in candidates]
    best = max(lsr_values)
    selected_index = lsr_values.index(best)  # first-max: deterministic tie-break
    sel_res, sel_v, _sel_lsr, _sel_seed = candidates[selected_index]

    v4_meta = {
        "K": cfg.K,
        "temperature": cfg.temperature,
        "candidate_lsr": lsr_values,
        "selected_index": selected_index,
        "lsr_spread": round(max(lsr_values) - min(lsr_values), 6),
        "forward_passes": cfg.K,
        "seeds": [c[3] for c in candidates],
    }
    return sel_res, sel_v, v4_meta
