"""
Closed-loop rollout over R2R-CE episodes on habitat.Env.

Thin CLI wrapper around vln_grounding.rollout -- all episode-loop logic lives
there; this file only parses args, builds the env/client/configs, and drives
the per-episode loop.

Writes TWO fresh outputs every run (NO RESUME -- always starts at episode 0):
  1. <out>            per-step §5.2 grounded traces with `confidence`, as
                      JSONL (one record per line, HTML §5.1/§5.2).
  2. <out>_episodes.jsonl   one line per episode (task metrics + steps), kept
                      for scripts/aggregate.py.

  python scripts/run_vln.py --condition V1 --split val_unseen --episodes 40

--out defaults to <project_root>/outputs/<run_id>/<split>/traces.jsonl where
run_id = <cond>_<model>_seed<seed> (e.g. v1_qwen3vlplus_seed100).
"""

import argparse
import os
import sys
import time
from typing import Dict, Optional

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(_PROJECT_ROOT, "src"))
sys.path.insert(0, _PROJECT_ROOT)  # semantic_env.py stays at project root

# habitat-lab/ holds the R2R dataset, allow_list.json and .env -- the relative
# paths below (and in semantic_env.py) are resolved against it. outputs/ lives
# at the project root (one level up from habitat-lab/), so it survives the chdir.
_LAUNCH_DIR = os.getcwd()  # relative --out resolves here, not habitat-lab/
os.chdir(os.path.join(_PROJECT_ROOT, "habitat-lab"))

from vln_grounding.vlm_client import VLMClient, Perceiver, _client as _build_client
from vln_grounding.verifier import GroundTruthPerceiver
from vln_grounding.trace_logger import TraceWriter, StepTraceWriter
from vln_grounding.semantic_support import build_id2name
from vln_grounding import rollout


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--condition",
                    choices=["V0", "V1", "V2", "V3", "V5", "V6", "V6_1", "V7",
                             "V3_1", "V4"],  # V3_1/V4 deprecated aliases, see below
                    default="V1",
                    help="V0 action-only, V1 grounded trace, "
                         "V2 plan passive verifier (log-only, never alters the "
                         "executed action), V3 plan conservative execution gate "
                         "(retry_once/block_and_continue/safe_rotate only), "
                         "V5 active reconsideration gate, "
                         "V6 grounding-split (perceiver+frozen reasoner), "
                         "V6_1 V6 + sub-goal memory + alternating-turn loop-breaker, "
                         "V7 grounded best-of-N reranking. V3_1/V4 (the pre-"
                         "2026-08-27 ids for what are now V6_1/V7) still work "
                         "but are deprecated.")
    ap.add_argument("--split", default="val_unseen",
                    choices=["val_seen", "val_unseen"])
    ap.add_argument("--episodes", type=int, default=40)
    ap.add_argument("--max-steps", type=int, default=60)
    ap.add_argument("--model", default="qwen3-vl-plus")
    ap.add_argument("--gateway", default="dashscope", choices=["dashscope", "wenxiao"],
                    help="which backend VLMClient talks to (V0/V1/V2/V3/V5/V7), and the "
                         "default for both perceiver/reasoner on V6/V6_1 unless "
                         "--perceiver-gateway/--reasoner-gateway override it. wenxiao "
                         "needs QWEN_API_KEY set and a wenxiao-resolvable model "
                         "(qwen3-vl-4b/8b/30b) -- see vln_grounding/vlm_client.py")
    ap.add_argument("--perceiver-gateway", default=None, choices=["dashscope", "wenxiao"],
                    help="V6/V6_1: override --gateway for the perceiver only "
                         "(e.g. perceiver on wenxiao, reasoner on dashscope)")
    ap.add_argument("--reasoner-gateway", default=None, choices=["dashscope", "wenxiao"],
                    help="V6/V6_1: override --gateway for the reasoner only")
    ap.add_argument("--seed", type=int, default=100)
    ap.add_argument("--out", default=None,
                    help="per-step JSONL path; default outputs/<run_id>/<split>/traces.jsonl")
    ap.add_argument("--no-verify", action="store_true",
                    help="disable the semantic verifier (trace-internal checks only)")
    ap.add_argument("--sem-key", default="index", choices=["index", "id_suffix"],
                    help="semantic id keying; confirm with scripts/check_assets.py")
    ap.add_argument("--no-thinking", action="store_true",
                    help="disable xhigh reasoning on DashScope reasoning models (faster/cheaper)")
    ap.add_argument("--max-retries", type=int, default=1,
                    help="V5 gate: reconsideration attempts on ungrounded steps")
    ap.add_argument("--v2-config", default=os.path.join(
                        _PROJECT_ROOT, "configs", "conditions", "v2.yaml"),
                    help="V2: path to the YAML defaults (self-description only, no gate)")
    ap.add_argument("--v3-config", default=os.path.join(
                        _PROJECT_ROOT, "configs", "conditions", "v3.yaml"),
                    help="V3: path to the YAML defaults (stop_threshold, "
                         "clearance_threshold, rotation_break_threshold, ...)")
    ap.add_argument("--v7-config", default=os.path.join(
                        _PROJECT_ROOT, "configs", "conditions", "v7.yaml"),
                    help="V7: path to the YAML defaults (K, temperature, seed, ...)")
    ap.add_argument("--k", type=int, default=None,
                    help="V7: override K (candidates per step) from the config")
    ap.add_argument("--temperature", type=float, default=None,
                    help="V7: override sampling temperature from the config")
    ap.add_argument("--smoke", action="store_true",
                    help="force split=val_seen, episodes=2, and print per-step "
                         "diagnostics; defaults condition to V7 unless --condition "
                         "V2/V3/V6/V6_1 is given (V7: K/selected-index/candidate-LSRs/"
                         "spread; V6/V6_1: perceiver landmarks/PSR/action/"
                         "landmark_visible; V2: evaluator block + executed==model_action "
                         "confirmation; V3: gate decision, and for any substitution the "
                         "reason + before/after action)")
    ap.add_argument("--episode-offset", type=int, default=0,
                    help="skip this many episodes into the split before starting "
                         "(e.g. to pick a different --smoke episode); ignored if "
                         "--manifest is given")
    ap.add_argument("--manifest", default=None,
                    help="path to a manifests/*.json episode list -- iterate exactly "
                         "those (episode_id, split) pairs instead of --episodes/--episode-offset")
    ap.add_argument("--v6-config", default=os.path.join(
                        _PROJECT_ROOT, "configs", "conditions", "v6.yaml"),
                    help="V6: path to the YAML defaults (models, handoff_mode, thresholds, ...)")
    ap.add_argument("--v6-1-config", default=os.path.join(
                        _PROJECT_ROOT, "configs", "conditions", "v6_1.yaml"),
                    help="V6_1: path to the YAML defaults (same fields as V6)")
    ap.add_argument("--perceiver-model", default=None,
                    help="V6/V6_1: override perceiver_model from the config")
    ap.add_argument("--reasoner-model", default=None,
                    help="V6/V6_1: override reasoner_model from the config")
    ap.add_argument("--perceiver-exclude", default=None,
                    help="V6/V6_1: comma-separated category names to drop from the "
                         "PERCEIVER's prompt vocabulary only (e.g. "
                         "'mirror,bathtub,fireplace,toilet,curtain,tv_monitor,plant,"
                         "bed,sink'). Never touches the verifier's ground-truth "
                         "allow_list (configs/verifier_v1.yaml) -- default is no "
                         "exclusions, identical behavior to every prior V6/V6_1 run.")
    ap.add_argument("--experiment", default=None,
                    help="path to an experiment_frozen.yaml-style file: sets "
                         "condition/model/seed/split/episodes/max_steps and "
                         "per-condition overrides at once. Explicit CLI flags "
                         "(this list, --perceiver-model, --k, ...) still win.")
    ap.add_argument("--decision-doubt", action="store_true",
                    help="V6 only: additive 'decision doubt' verification. After "
                         "the frozen reasoner picks an action, re-prompt it to "
                         "reconsider BEFORE the action is executed (text-only "
                         "re-prompt, never an extra env.step). See --doubt-mode. "
                         "Off by default -- V0-V6 behavior is unchanged unless "
                         "this flag is passed.")
    ap.add_argument("--doubt-mode", default=None, choices=["A", "B"],
                    help="V6 --decision-doubt: 'A' self-reflection (re-prompts "
                         "EVERY step using only the model's own prior decision; "
                         "expected to mostly re-confirm since this model's "
                         "confidence is anti-calibrated), 'B' externally-"
                         "triggered (re-prompts only on a stuck-turn or "
                         "instruction-inconsistency signal, never the model's "
                         "own confidence). Default from V6Config: 'A'.")
    ap.add_argument("--stuck-turn-threshold", type=int, default=None,
                    help="V6 --decision-doubt --doubt-mode=B: consecutive turns "
                         "(any direction) before the stuck-turn signal fires. "
                         "Default from V6Config: 4.")
    ap.add_argument("--rotation-break-threshold", type=int, default=None,
                    help="V6 only: same-direction turns in a row before the loop-breaker forces a stop "
                         "(config default 6; 13 allows a full 180-degree turn). The alternating-turn "
                         "breaker then fires only on runs of turns containing BOTH directions "
                         "(oscillation_mixed_only). Both logged in config.json; adds '_rb<N>' to run_id.")
    ap.add_argument("--region-line", action="store_true",
                    help="V6 only: add 'Current room/region: <MP3D region category>' (ground-truth "
                         "room at the agent position) to the reasoner prompt. Off by default "
                         "(byte-identical V6 prompt). Adds '_rg' to run_id.")
    ap.add_argument("--route-cue", action="store_true",
                    help="V6 only, ORACLE diagnostic: add 'Route direction (from the map): "
                         "<ahead|left|right|behind>' (next shortest-path waypoint >= 0.5 m along the "
                         "path vs the agent heading) to the reasoner prompt. Off by default "
                         "(byte-identical V6 prompt). Adds '_rc' to run_id.")
    ap.add_argument("--route-cue-rule", action="store_true",
                    help="V6 only, implies --route-cue: also append a rule to the reasoner's Rules list "
                         "telling it to act on the route direction (prompt_builder.ROUTE_CUE_RULE). "
                         "Adds '_rc2' to run_id instead of '_rc'.")
    ap.add_argument("--progress-memory", action="store_true",
                    help="V6 only: add the agent's own action + landmark history "
                         "(prompt_builder.format_progress_memory) to the reasoner prompt. "
                         "Off by default (byte-identical V6 prompt). Adds '_pm' to run_id.")
    ap.add_argument("--collision-feedback", action="store_true",
                    help="set the reasoner's 'last move caused a collision' note from "
                         "actual displacement (move_forward that moved < 5 cm). Off by "
                         "default: habitat's VLN task has no collisions measurement, so "
                         "every prior run had this note permanently off. Adds '_cf' to run_id.")
    args = ap.parse_args()

    # --manifest/--experiment are typically passed as paths relative to the
    # project root (e.g. "manifests/final_80.json"), but by this point we've
    # already chdir'd into habitat-lab/ (see the top of this file) -- a
    # relative path would silently resolve against the WRONG directory and
    # raise FileNotFoundError. Anchor both to _PROJECT_ROOT if not absolute;
    # an already-absolute path (or one already anchored elsewhere) passes
    # through unchanged.
    if args.manifest and not os.path.isabs(args.manifest):
        args.manifest = os.path.join(_PROJECT_ROOT, args.manifest)
    if args.experiment and not os.path.isabs(args.experiment):
        args.experiment = os.path.join(_PROJECT_ROOT, args.experiment)
    if args.out and not os.path.isabs(args.out):
        args.out = os.path.join(_LAUNCH_DIR, args.out)

    experiment_overrides: Dict[str, object] = {}
    if args.experiment:
        import yaml as _yaml
        with open(args.experiment, "r", encoding="utf-8") as _f:
            _exp = _yaml.safe_load(_f) or {}
        for _k in ("condition", "model", "seed", "split", "episodes", "max_steps"):
            if _k in _exp and getattr(args, _k.replace("-", "_")) == ap.get_default(_k):
                setattr(args, _k.replace("-", "_"), _exp[_k])
        experiment_overrides = _exp.get(args.condition.lower(), {}) or {}
        print("Experiment config -> {} (condition={})".format(args.experiment, args.condition))

    # Only V3_1/V4 are still deprecated aliases (-> V6_1/V7) -- V2/V3 are now
    # first-class plan conditions, not aliases, so they pass through
    # unchanged. Everything below this point only ever sees resolved ids.
    args.condition = rollout.normalise_condition(args.condition)

    if args.smoke:
        if args.condition not in ("V2", "V3", "V6", "V6_1", "V7"):
            print("--smoke forces condition=V7 (was {})".format(args.condition))
            args.condition = "V7"
        args.split = "val_seen"
        args.episodes = 2

    # V6/V6_1 only -- lets perceiver and reasoner sit on different gateways
    # (e.g. perceiver=wenxiao/qwen3-vl-4b, reasoner=dashscope/qwen3-vl-plus).
    # Falls back to --gateway when the role-specific flag isn't given.
    perceiver_gateway = args.perceiver_gateway or args.gateway
    reasoner_gateway = args.reasoner_gateway or args.gateway

    verify = not args.no_verify

    # V6/V6.1's run_id uses the REASONER model (the model that decides), so
    # its config has to be resolved before run_id -- unlike V7, which reuses
    # --model directly. The perceiver model is ALSO encoded (a "_perc<name>"
    # suffix) -- otherwise two runs that only differ by --perceiver-model
    # would collide on the same run_id and silently overwrite each other.
    def _apply_experiment_overrides(cfg):
        """Applies --experiment's per-condition section on top of an already-
        loaded V6Config/V7Config -- explicit CLI flags (perceiver_model etc.,
        already baked into `cfg` by this point) still win over this, since
        they were applied first."""
        for k, v in experiment_overrides.items():
            if hasattr(cfg, k) and (args.perceiver_model is None or k != "perceiver_model") \
                    and (args.reasoner_model is None or k != "reasoner_model"):
                setattr(cfg, k, v)
        return cfg

    perceiver_exclude = ([c.strip() for c in args.perceiver_exclude.split(",") if c.strip()]
                         if args.perceiver_exclude else None)
    # Encoded into run_id below (same reasoning as the "_perc<model>" suffix
    # a few lines down) -- otherwise a trimmed-vocab run would collide on the
    # exact same run_id/output dir as the untrimmed V6 baseline and silently
    # clobber it, making before/after comparison impossible.
    excl_tag = ("_ex" + "-".join(sorted(c.lower().replace(" ", "") for c in perceiver_exclude))
               if perceiver_exclude else "")

    # --decision-doubt (V6 only, additive) -- encoded into run_id ("_ddA"/"_ddB"
    # tag, same reasoning as excl_tag) so a --decision-doubt run never collides
    # with the plain V6 baseline's output dir.
    dd_tag = "_dd{}".format(args.doubt_mode or "A") if args.decision_doubt else ""
    # --progress-memory (V6 only) -- own run_id tag, same reasoning as dd_tag
    pm_tag = "_pm" if args.progress_memory else ""
    rg_tag = "_rg" if args.region_line else ""  # --region-line, same reasoning
    if args.route_cue_rule:
        args.route_cue = True
    rc_tag = "_rc2" if args.route_cue_rule else "_rc" if args.route_cue else ""  # --route-cue[-rule]
    rb_tag = "_rb{}".format(args.rotation_break_threshold) if args.rotation_break_threshold is not None else ""

    v6_cfg = None
    v6_1_cfg = None
    if args.condition == "V6":
        v6_cfg = rollout.load_v6_config(
            args.v6_config, perceiver_model=args.perceiver_model,
            reasoner_model=args.reasoner_model, seed=args.seed,
            enable_thinking=not args.no_thinking,
            perceiver_exclude_categories=perceiver_exclude,
            decision_doubt=args.decision_doubt,
            doubt_mode=args.doubt_mode,
            stuck_turn_threshold=args.stuck_turn_threshold,
            progress_memory=args.progress_memory,
            region_line=args.region_line,
            route_cue=args.route_cue,
            route_cue_rule=args.route_cue_rule,
            rotation_break_threshold=args.rotation_break_threshold,
            # with the flag, the oscillation guard catches only mixed left/right dithering
            oscillation_mixed_only=True if args.rotation_break_threshold is not None else None)
        v6_cfg = _apply_experiment_overrides(v6_cfg)
        run_id = (rollout.make_run_id(args.condition, v6_cfg.reasoner_model, args.seed)
                  + "_perc" + rollout._sanitise_model_name(v6_cfg.perceiver_model)
                  + excl_tag + dd_tag + pm_tag + rg_tag + rb_tag + rc_tag)
    elif args.condition == "V6_1":
        v6_1_cfg = rollout.load_v6_config(
            args.v6_1_config, perceiver_model=args.perceiver_model,
            reasoner_model=args.reasoner_model, seed=args.seed,
            enable_thinking=not args.no_thinking,
            perceiver_exclude_categories=perceiver_exclude)
        v6_1_cfg = _apply_experiment_overrides(v6_1_cfg)
        run_id = (rollout.make_run_id(args.condition, v6_1_cfg.reasoner_model, args.seed)
                  + "_perc" + rollout._sanitise_model_name(v6_1_cfg.perceiver_model) + excl_tag)
    else:
        run_id = rollout.make_run_id(args.condition, args.model, args.seed)
    if args.collision_feedback:
        run_id += "_cf"  # never collides with a no-feedback baseline's output dir

    out = args.out or os.path.join(_PROJECT_ROOT, "outputs", run_id, args.split, "traces.jsonl")
    episodes_out = os.path.splitext(out)[0] + "_episodes.jsonl"

    # NO RESUME: both outputs start fresh.
    step_writer = StepTraceWriter(out)                 # overwrites on init
    writer = TraceWriter(episodes_out, fresh=True)     # truncates on init
    client = VLMClient(model=args.model, condition=args.condition,
                       enable_thinking=not args.no_thinking, gateway=args.gateway)

    v7_cfg = None
    if args.condition == "V7":
        v7_cfg = rollout.load_v7_config(
            args.v7_config, K=args.k, temperature=args.temperature,
            seed=args.seed, model=args.model,
            enable_thinking=not args.no_thinking)
        for k, v in experiment_overrides.items():
            if hasattr(v7_cfg, k) and (k != "K" or args.k is None) \
                    and (k != "temperature" or args.temperature is None):
                setattr(v7_cfg, k, v)
        run_dir = os.path.join(_PROJECT_ROOT, "outputs", run_id)
        cfg_path = rollout.dump_v7_config(run_dir, run_id, v7_cfg, extra={
            "split": args.split, "episodes": args.episodes,
            "max_steps": args.max_steps, "no_verify": args.no_verify,
            "collision_feedback": args.collision_feedback,
        })
        print("V7 config -> {}".format(cfg_path))
        print("V7: K={} temperature={} seed={}".format(
            v7_cfg.K, v7_cfg.temperature, v7_cfg.seed))

    if args.condition == "V2":
        v2_cfg = rollout.load_v2_config(args.v2_config)
        run_dir = os.path.join(_PROJECT_ROOT, "outputs", run_id)
        cfg_path = rollout.dump_v2_config(run_dir, run_id, v2_cfg, extra={
            "split": args.split, "episodes": args.episodes,
            "max_steps": args.max_steps, "no_verify": args.no_verify,
            "collision_feedback": args.collision_feedback,
        })
        print("V2 config -> {}".format(cfg_path))
        print("V2: passive verifier -- log-only, no gate")

    v3_cfg = None
    if args.condition == "V3":
        v3_cfg = rollout.load_v3_config(args.v3_config)
        for k, v in experiment_overrides.items():
            if hasattr(v3_cfg, k):
                setattr(v3_cfg, k, v)
        run_dir = os.path.join(_PROJECT_ROOT, "outputs", run_id)
        cfg_path = rollout.dump_v3_config(run_dir, run_id, v3_cfg, extra={
            "split": args.split, "episodes": args.episodes,
            "max_steps": args.max_steps, "no_verify": args.no_verify,
            "collision_feedback": args.collision_feedback,
        })
        print("V3 config -> {}".format(cfg_path))
        print("V3: stop_threshold={} clearance_threshold={} rotation_break_threshold={}"
             .format(v3_cfg.stop_threshold, v3_cfg.clearance_threshold,
                    v3_cfg.rotation_break_threshold))

    perceiver = None
    reasoner_client = None
    if args.condition == "V6":
        gt_perception = v6_cfg.perceiver_model == "ground_truth"
        if gt_perception:
            if not verify:
                ap.error("--perceiver-model ground_truth needs the semantic sensor; drop --no-verify")
            perceiver = GroundTruthPerceiver()
        else:
            perceiver = Perceiver(model=v6_cfg.perceiver_model, max_tokens=v6_cfg.max_tokens,
                                  enable_thinking=v6_cfg.enable_thinking,
                                  timeout=v6_cfg.timeout,
                                  parse_retries=v6_cfg.perceiver_parse_retries,
                                  exclude_categories=v6_cfg.perceiver_exclude_categories,
                                  call_max_retries=v6_cfg.call_max_retries,
                                  gateway=perceiver_gateway)
        reasoner_client = _build_client(reasoner_gateway)
        run_dir = os.path.join(_PROJECT_ROOT, "outputs", run_id)
        cfg_path = rollout.dump_v6_config(run_dir, run_id, v6_cfg, condition="V6", extra={
            "split": args.split, "episodes": args.episodes,
            "max_steps": args.max_steps, "no_verify": args.no_verify,
            "collision_feedback": args.collision_feedback,
            "manifest": args.manifest,
            **({"variant": "gt_oracle"} if gt_perception else {}),
        })
        print("V6 config -> {}".format(cfg_path))
        print("V6: perceiver={} ({}) reasoner={} ({}) handoff_mode={} "
             "rotation_break_threshold={}".format(
            v6_cfg.perceiver_model, perceiver_gateway, v6_cfg.reasoner_model, reasoner_gateway,
            v6_cfg.handoff_mode, v6_cfg.rotation_break_threshold))
        if v6_cfg.decision_doubt:
            print("V6 decision-doubt: ENABLED  mode={}  stuck_turn_threshold={}  "
                 "(text-only re-prompt at the decision seam -- NO env.step)".format(
                v6_cfg.doubt_mode, v6_cfg.stuck_turn_threshold))
        else:
            print("V6 decision-doubt: disabled (pass --decision-doubt to enable)")
    elif args.condition == "V6_1":
        perceiver = Perceiver(model=v6_1_cfg.perceiver_model, max_tokens=v6_1_cfg.max_tokens,
                              enable_thinking=v6_1_cfg.enable_thinking,
                              timeout=v6_1_cfg.timeout,
                              parse_retries=v6_1_cfg.perceiver_parse_retries,
                              exclude_categories=v6_1_cfg.perceiver_exclude_categories,
                              call_max_retries=v6_1_cfg.call_max_retries,
                              gateway=perceiver_gateway)
        reasoner_client = _build_client(reasoner_gateway)
        run_dir = os.path.join(_PROJECT_ROOT, "outputs", run_id)
        cfg_path = rollout.dump_v6_config(run_dir, run_id, v6_1_cfg, condition="V6.1", extra={
            "split": args.split, "episodes": args.episodes,
            "max_steps": args.max_steps, "no_verify": args.no_verify,
            "collision_feedback": args.collision_feedback,
        })
        print("V6.1 config -> {}".format(cfg_path))
        print("V6.1: perceiver={} ({}) reasoner={} ({}) handoff_mode={} "
             "rotation_break_threshold={} (alternating-turn-aware)".format(
            v6_1_cfg.perceiver_model, perceiver_gateway, v6_1_cfg.reasoner_model, reasoner_gateway,
            v6_1_cfg.handoff_mode, v6_1_cfg.rotation_break_threshold))

    allow_list = rollout.load_allow_list() if verify else None
    if verify and allow_list is None:
        print("NOTE: no allow_list.json found -- verifying any known noun. "
              "Run scripts/check_assets.py and freeze an allow-list before final runs.")

    print("Building env (split={}, verify={}) ...".format(args.split, verify))
    env = rollout.build_env(args.split, args.max_steps, verify=verify)
    action_names = rollout.resolve_action_names(env)
    print("Resolved actions:", action_names)
    print("run_id={}".format(run_id))
    print("traces  -> {}".format(out))
    print("episodes-> {}".format(episodes_out))

    manifest_episodes = None
    if args.manifest:
        import json as _json
        manifest_episodes = [e for e in _json.load(open(args.manifest)) if e.get("split") == args.split]
        total = len(manifest_episodes)
        print("Manifest {} -> {} episode(s) for split={}".format(args.manifest, total, args.split))
        offset = 0
    else:
        offset = max(0, args.episode_offset)
        total = min(args.episodes, max(0, len(env.episodes) - offset))
        if offset:
            print("Skipping the first {} episode(s) of {} ...".format(offset, len(env.episodes)))

    if args.condition == "V6":
        model_desc = "{} (perceiver) / {} (reasoner)".format(
            v6_cfg.perceiver_model, v6_cfg.reasoner_model)
    elif args.condition == "V6_1":
        model_desc = "{} (perceiver) / {} (reasoner)".format(
            v6_1_cfg.perceiver_model, v6_1_cfg.reasoner_model)
    else:
        model_desc = args.model
    print("Running {} episodes (fresh, no resume), condition {}, model {}".format(
        total, args.condition, model_desc))

    sem_cache: Dict[str, Optional[Dict[int, str]]] = {}

    def _get_id2name(obs):
        id2name = None
        if verify and "semantic" in obs:
            sid = str(getattr(env.current_episode, "scene_id", "?"))
            if sid not in sem_cache:
                try:
                    sem_cache[sid] = build_id2name(env.sim.semantic_scene, key=args.sem_key)
                except Exception as exc:
                    print("WARN: semantic lookup failed ({}); "
                          "trace-internal only.".format(str(exc)[:80]))
                    sem_cache[sid] = None
            id2name = sem_cache[sid]
        return id2name

    episode_metrics = []  # accumulated for the run-level summary below

    def _run_one(i, obs):
        id2name = _get_id2name(obs)
        t0 = time.time()
        m = rollout.run_episode(env, obs, client, action_names, writer, step_writer,
                                run_id, args.condition, args.split, args.max_steps,
                                id2name=id2name, allow_list=allow_list,
                                max_retries=args.max_retries,
                                v7_cfg=v7_cfg, v7_verbose=args.smoke,
                                v6_cfg=v6_cfg, perceiver=perceiver,
                                reasoner_client=reasoner_client, v6_verbose=args.smoke,
                                v6_1_cfg=v6_1_cfg, v6_1_verbose=args.smoke,
                                v3_cfg=v3_cfg, v3_verbose=args.smoke,
                                v2_verbose=args.smoke,
                                collision_feedback=args.collision_feedback)
        step_writer.flush()  # crash-safe: valid JSON after each episode
        episode_metrics.append(m)
        dt = round(time.time() - t0, 1)
        print("[{}/{}] success={} spl={} steps={} conf={} lat={}s ({}s wall)".format(
            i + 1, total, m["success"],
            "-" if m["spl"] is None else round(m["spl"], 3),
            m["steps"],
            "-" if m["mean_confidence"] is None else m["mean_confidence"],
            m["mean_step_latency_s"], dt))

    try:
        if manifest_episodes is not None:
            targets = {str(e["episode_id"]) for e in manifest_episodes}
            found = 0
            for _ in range(len(env.episodes)):
                if found >= total:
                    break
                obs = env.reset()
                if str(env.current_episode.episode_id) in targets:
                    _run_one(found, obs)
                    found += 1
            if found < total:
                print("WARN: only found {}/{} manifest episodes in the live iterator"
                     .format(found, total))
        else:
            for _ in range(offset):
                env.reset()  # advance past skipped episodes (sequential iterator)
            for i in range(total):
                obs = env.reset()
                _run_one(i, obs)
    finally:
        env.close()
        step_writer.flush()

    print("\nWrote traces  -> " + out)
    print("Wrote episodes-> " + episodes_out)

    if args.condition == "V6" and episode_metrics:
        _print_v6_run_summary(episode_metrics, v6_cfg)


def _print_v6_run_summary(episode_metrics, v6_cfg) -> None:
    """Run-level summary for a V6 run: standard VLN metrics (SR/SPL/NE) first,
    then FAITHFULNESS, then COST -- only the latter two sections print when
    --decision-doubt was on for this run."""
    import numpy as np

    def _mean(key):
        vals = [float(m[key]) for m in episode_metrics if m.get(key) is not None]
        return round(float(np.mean(vals)), 4) if vals else None

    sr = _mean("success")
    spl = _mean("spl")
    ne = _mean("navigation_error")
    print("\n=== V6 run summary ({} episode(s)) ===".format(len(episode_metrics)))
    print("NAVIGATION: SR={}  SPL={}  NE={}".format(sr, spl, ne))

    if not v6_cfg.decision_doubt:
        print("decision-doubt: disabled")
        return

    n_triggered = sum(m.get("decision_doubt_steps_triggered", 0) for m in episode_metrics)
    n_confirmed = sum(m.get("decision_doubt_confirmed", 0) for m in episode_metrics)
    n_revised = sum(m.get("decision_doubt_revised", 0) for m in episode_metrics)
    n_extra_calls = sum(m.get("decision_doubt_extra_reasoner_calls", 0) for m in episode_metrics)
    n_env_step_calls = sum(m.get("decision_doubt_env_step_calls", 0) for m in episode_metrics)
    signal_counts: Dict[str, int] = {}
    for m in episode_metrics:
        for sig, n in (m.get("decision_doubt_signal_counts") or {}).items():
            signal_counts[sig] = signal_counts.get(sig, 0) + n
    confirm_rate = round(n_confirmed / n_triggered, 4) if n_triggered else None
    revise_rate = round(n_revised / n_triggered, 4) if n_triggered else None
    faith_before = _mean("decision_doubt_faithfulness_before_rate")
    faith_after = _mean("decision_doubt_faithfulness_after_rate")

    print("\nFAITHFULNESS (grounded-landmark rate before vs. after doubt, "
         "triggered+auto-verifiable steps only):")
    print("  mean grounded rate BEFORE doubt = {}".format(faith_before))
    print("  mean grounded rate AFTER  doubt = {}".format(faith_after))
    if faith_before is not None and faith_after is not None:
        print("  delta (after - before) = {}  ({})".format(
            round(faith_after - faith_before, 4),
            "more grounded" if faith_after > faith_before else
            "no change" if faith_after == faith_before else "LESS grounded -- investigate"))

    print("\ndoubt_mode={}: triggered={} confirmed={} revised={} "
         "confirm_rate={} revise_rate={}".format(
        v6_cfg.doubt_mode, n_triggered, n_confirmed, n_revised, confirm_rate, revise_rate))
    if v6_cfg.doubt_mode == "A":
        print("  (mode A doubts EVERY step -- confirm_rate is the key number: "
             "if it's near 1.0, self-reflection is empirically NOT correcting "
             "this model's decisions, consistent with anti-calibrated confidence.)")
    else:
        print("  signal breakdown: {}".format(signal_counts))

    print("\nCOST:")
    print("  extra reasoner calls (verification) = {}".format(n_extra_calls))
    print("  env.step calls spent on verification = {}  (BY DESIGN: always 0 -- "
         "a text-only re-prompt, never env.step)".format(n_env_step_calls))


if __name__ == "__main__":
    main()
