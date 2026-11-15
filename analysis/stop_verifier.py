"""
stop_verifier.py -- zero-shot STOP check, evaluated OFFLINE on existing
ground-truth-perception trajectories (branch exp/stop-verifier). No training.
READ-ONLY on outputs/: frames are re-rendered from each step's logged pose with
the perception-miss replay code (scripts/measure_perception_miss.py
_teleport_and_observe); the agent is never moved by env.step().

Runs (qwen3-vl-plus reasoner, ground-truth perceiver + collision feedback,
val_unseen_multiscene, 44 episodes):
  ms150  150-step budget (primary)
  ms60   60-step budget (secondary)

Fidelity checks on every re-rendered step:
  - pose: re-read agent position/heading after teleport == logged pose (asserted)
  - render: GroundTruthPerceiver on the re-rendered frame == the landmark list the
    reasoner was logged as seeing (mismatches counted and reported)

API results are cached in analysis/stop_verifier_cache/*.jsonl (append-only,
resumable; a rerun only calls what is missing).

  python analysis/stop_verifier.py --smoke                       # 2 episodes, qwen3-vl-flash
  python analysis/stop_verifier.py --extract                     # part 1: destinations (44 LLM calls)
  python analysis/stop_verifier.py --goal-in-list                # part 1: arrival-episode table
  python analysis/stop_verifier.py --verify --model qwen3-vl-flash [--run ms60]
"""
import argparse
import csv
import json
import math
import os
import random
import sys
import threading
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(_ROOT, "src"))
sys.path.insert(0, os.path.join(_ROOT, "scripts"))
import measure_perception_miss as pm  # noqa: E402  (chdirs into habitat-lab, like run_vln.py)

import numpy as np  # noqa: E402
from vln_grounding import metrics as M, rollout  # noqa: E402
from vln_grounding.semantic_support import REGION_LIFT, build_id2name, region_at  # noqa: E402
from vln_grounding.verifier import GroundTruthPerceiver  # noqa: E402
from vln_grounding.vlm_client import (_client, _create_chat_completion, _extract_json,  # noqa: E402
                                      frame_to_b64, DashScopeCallError)

RUN_BASE = os.path.join(_ROOT, "outputs", "v6_qwen3vlplus_seed100_percgroundtruth_cf")
RUNS = {"ms150": os.path.join(RUN_BASE, "val_unseen_multiscene_ms150"),
        "ms60": os.path.join(RUN_BASE, "val_unseen_multiscene")}
MODELS = {"qwen3-vl-flash": "dashscope", "qwen3-vl-plus": "dashscope", "qwen-vl-4b-base": "wenxiao"}
EXTRACT_MODEL = "qwen3-vl-plus"  # text-only call
CACHE = os.path.join(_ROOT, "analysis", "stop_verifier_cache")
GOAL_CSV = os.path.join(_ROOT, "analysis", "goal_in_list.csv")
R = M.SUCCESS_RADIUS
SKIP_DTG = 15.0        # steps farther than this are skipped...
SKIP_SAMPLE = 0.20     # ...except a fixed random 20% (same sample for every model)
TIMEOUT, RETRIES, WORKERS = 60.0, 2, 8
ALLOW = sorted(json.load(open(os.path.join(_ROOT, "habitat-lab", "allow_list.json"))))

VERIFIER_PROMPT = (
    "An agent is following this navigation instruction: {instruction}.\n"
    "This is its current camera view. Has it reached the FINAL destination described in the "
    "instruction, so it should stop here? Answer JSON only: "
    '{{"arrived": true|false, "confidence": 0.0-1.0, "reason": "<one sentence>"}}')

EXTRACT_PROMPT = (
    "Navigation instruction: \"{instruction}\"\n\n"
    "1. Copy, verbatim from the instruction, the phrase naming the FINAL place or object the agent "
    "must stop at (the destination, not an intermediate landmark).\n"
    "2. Map that destination object to ONE category from this list if it clearly is one of them, "
    "otherwise answer out-of-vocabulary: {vocab}\n\n"
    'Answer JSON only: {{"destination_phrase": "...", "category": "<category or out-of-vocabulary>"}}')


# --------------------------------------------------------------------------- #
# data
# --------------------------------------------------------------------------- #
def load_run(run):
    d = RUNS[run]
    eps = {str(e["episode_id"]): e for e in M.load_jsonl(os.path.join(d, "traces_episodes.jsonl"))}
    steps = {}
    for s in M.load_steps(os.path.join(d, "traces.jsonl")):
        steps[(str(s["episode_id"]), s["step_id"])] = s
    return eps, steps


def arrival_episodes(eps):
    return [i for i, e in eps.items() if min(s["distance_to_goal"] for s in e["steps"]) <= R]


def is_sampled(run, eid, step):
    """Called if DTG <= SKIP_DTG, or in the fixed 20% sample beyond it."""
    return random.Random("{}:{}:{}".format(run, eid, step)).random() < SKIP_SAMPLE


def read_cache(name):
    path = os.path.join(CACHE, name)
    out = {}
    if os.path.exists(path):
        for line in open(path, encoding="utf-8"):
            if line.strip():
                r = json.loads(line)
                if str(r.get("raw", "")).startswith("api_error"):
                    continue  # failed call: retried on the next run (a later success overrides)
                out[r["key"]] = r
    return out


class Appender:
    def __init__(self, name):
        os.makedirs(CACHE, exist_ok=True)
        self.fh = open(os.path.join(CACHE, name), "a", encoding="utf-8")
        self.lock = threading.Lock()

    def write(self, rec):
        with self.lock:
            self.fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            self.fh.flush()


# --------------------------------------------------------------------------- #
# part 1: destination extraction + goal-in-list
# --------------------------------------------------------------------------- #
def extract(eids=None):
    eps, _ = load_run("ms150")
    eids = eids or list(eps)
    done = read_cache("destinations.jsonl")
    todo = [i for i in eids if i not in done]
    if todo:
        client, out = _client("dashscope"), Appender("destinations.jsonl")
        for i in todo:
            instr = eps[i]["instruction"].strip()
            raw = ""
            try:
                resp = _create_chat_completion(
                    client, timeout=TIMEOUT, max_retries=RETRIES, model=EXTRACT_MODEL, temperature=0,
                    max_tokens=150, extra_body={"enable_thinking": False},
                    messages=[{"role": "user", "content": EXTRACT_PROMPT.format(
                        instruction=instr, vocab=", ".join(ALLOW))}])
                raw = resp.choices[0].message.content or ""
            except DashScopeCallError as exc:
                raw = "api_error: " + str(exc)[:120]
            obj = _extract_json(raw) or {}
            cat = str(obj.get("category", "")).strip().lower()
            rec = {"key": i, "instruction": instr, "destination_phrase": obj.get("destination_phrase", ""),
                   "category": cat if cat in ALLOW else "out-of-vocabulary",
                   "category_raw": cat, "raw": raw, "model": EXTRACT_MODEL}
            out.write(rec)
            done[i] = rec
    return {i: done[i] for i in eids}


def goal_in_list(eids=None, run="ms150", write=True):
    eps, steps = load_run(run)
    dest = read_cache("destinations.jsonl")
    rows = []
    for i in arrival_episodes(eps):
        if eids and i not in eids:
            continue
        d = dest.get(i, {})
        cat = d.get("category", "?")
        near = [s for s in eps[i]["steps"] if s["distance_to_goal"] <= R]
        in_list = [s for s in near if cat in {lm["canonical_name"] for lm in
                   (steps[(i, s["step"])].get("perceiver") or {}).get("landmarks", [])}]
        rows.append({"episode_id": i, "instruction": eps[i]["instruction"].strip(),
                     "destination_phrase": d.get("destination_phrase", "?"), "category": cat,
                     "in_vocab": int(cat in ALLOW), "first_reach_step": near[0]["step"],
                     "steps_within_3m": len(near), "steps_goal_in_list": len(in_list),
                     "frac_goal_in_list": round(len(in_list) / len(near), 3),
                     "reasoner_stopped_within_3m": int(any(s["action"] == "stop" for s in near))})
    if write and rows:
        with open(GOAL_CSV, "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    return rows


# --------------------------------------------------------------------------- #
# part 2: re-render + verifier
# --------------------------------------------------------------------------- #
def heading_of(rotation):
    """habitat_sim quaternion (rotation about +y) -> heading in degrees."""
    return math.degrees(2 * math.atan2(rotation.y, rotation.w))


def render_episode(env, env_eps, eid, run_steps, id2name_cache, allow, stats):
    """Teleport to every logged pose of one episode; returns {step: (rgb, dtg)}."""
    rollout.load_episode(env, env_eps[eid])
    scene = str(env.current_episode.scene_id)
    if scene not in id2name_cache:
        id2name_cache[scene] = build_id2name(env.sim.semantic_scene, key="index")
    gt = GroundTruthPerceiver()
    frames = {}
    for s in run_steps:
        pose = s["agent_pose"]
        sem, depth, rgb = pm._teleport_and_observe(env, pose["position"], pose["heading_deg"], return_rgb=True)
        st = env.sim.get_agent(0).get_state()
        dpos = float(np.max(np.abs(np.array(st.position) - np.array(pose["position"]))))
        dhead = abs((heading_of(st.rotation) - pose["heading_deg"] + 180) % 360 - 180)
        assert dpos < 2e-3 and dhead < 0.5, "pose mismatch ep {} step {}: dpos={} dhead={}".format(
            eid, s["step_id"], dpos, dhead)
        stats["max_dpos"] = max(stats.get("max_dpos", 0), dpos)
        stats["max_dhead"] = max(stats.get("max_dhead", 0), dhead)
        logged = [(lm["canonical_name"], lm["spatial_hint"]) for lm in (s.get("perceiver") or {}).get("landmarks", [])]
        if "landmarks" in (s.get("perceiver") or {}):
            again = [(lm["canonical_name"], lm["spatial_hint"])
                     for lm in gt.perceive(None, sem, depth, id2name_cache[scene], allow).landmarks]
            stats["checked"] = stats.get("checked", 0) + 1
            if again != logged:
                stats.setdefault("mismatch", []).append((eid, s["step_id"], logged, again))
        frames[s["step_id"]] = (rgb, s["habitat_metrics"]["distance_to_goal"])
    return frames


def call_verifier(client, model, instruction, rgb):
    raw = ""
    try:
        resp = _create_chat_completion(
            client, timeout=TIMEOUT, max_retries=RETRIES, model=model, temperature=0, max_tokens=200,
            extra_body={"enable_thinking": False},
            messages=[{"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + frame_to_b64(rgb)}},
                {"type": "text", "text": VERIFIER_PROMPT.format(instruction=instruction.strip().rstrip("."))}]}])
        raw = resp.choices[0].message.content or ""
    except DashScopeCallError as exc:
        raw = "api_error: " + str(exc)[:120]
    obj = _extract_json(raw) or {}
    arrived = obj.get("arrived")
    try:
        conf = float(obj.get("confidence"))
    except (TypeError, ValueError):
        conf = None
    return {"arrived": arrived if isinstance(arrived, bool) else None, "confidence": conf,
            "reason": obj.get("reason"), "raw": raw, "parse_ok": isinstance(arrived, bool)}


def verify(models, run="ms150", eids=None, keep_frames=None):
    """Re-renders each episode once and calls every model on every step that is
    not already cached. keep_frames: optional {(eid, step)} to return rgb for."""
    eps, steps = load_run(run)
    eids = eids or list(eps)
    caches = {m: read_cache("verifier__{}__{}.jsonl".format(m.replace("/", "_"), run)) for m in models}
    writers = {m: Appender("verifier__{}__{}.jsonl".format(m.replace("/", "_"), run)) for m in models}
    clients = {m: _client(MODELS[m]) for m in models}
    env = rollout.build_env("val_unseen", 150, verify=True)
    env_eps = {str(e.episode_id): e for e in env.episodes}
    allow, id2name_cache, stats, kept = rollout.load_allow_list(), {}, {}, {}
    try:
        for n, eid in enumerate(eids, 1):
            run_steps = sorted((s for (e, _), s in steps.items() if e == eid), key=lambda s: s["step_id"])
            frames = render_episode(env, env_eps, eid, run_steps, id2name_cache, allow, stats)
            for k in keep_frames or ():
                if k[0] == eid:
                    kept[k] = frames[k[1]][0]
            tasks = []
            for step, (rgb, dtg) in frames.items():
                if dtg > SKIP_DTG and not is_sampled(run, eid, step):
                    continue
                for m in models:
                    key = "{}:{}".format(eid, step)
                    if key not in caches[m]:
                        tasks.append((m, step, rgb, dtg, key))
            with ThreadPoolExecutor(WORKERS) as ex:
                futs = {ex.submit(call_verifier, clients[m], m, eps[eid]["instruction"], rgb): (m, step, dtg, key)
                        for m, step, rgb, dtg, key in tasks}
                for f in as_completed(futs):
                    m, step, dtg, key = futs[f]
                    rec = {"key": key, "episode_id": eid, "step": step, "dtg": dtg, "model": m, **f.result()}
                    writers[m].write(rec)
                    caches[m][key] = rec
            print("  [{}/{}] episode {}: {} frames re-rendered, {} verifier calls".format(
                n, len(eids), eid, len(frames), len(tasks)))
    finally:
        env.close()
    return caches, stats, kept


# --------------------------------------------------------------------------- #
# part 3: offline evaluation (no API calls)
# --------------------------------------------------------------------------- #
# Fixed IN ADVANCE (spec): any other rule/threshold reported is exploratory.
RULES = {
    "R1": "arrived",
    "R2": "arrived on 2 consecutive steps",
    "R3": "arrived and confidence >= 0.7",
}
STEPS_CSV = os.path.join(_ROOT, "analysis", "stop_verifier_steps.csv")
SUMMARY = os.path.join(_ROOT, "analysis", "stop_verifier_summary.txt")
N_BOOT = 5000


def p_arrived(r):
    """Confidence is in the model's own answer -> score for 'arrived'."""
    if r is None or r["arrived"] is None or r["confidence"] is None:
        return None
    c = min(max(r["confidence"], 0.0), 1.0)
    return c if r["arrived"] else 1.0 - c


def fires(rule, r, prev):
    yes = r is not None and r["arrived"] is True
    if rule == "R1":
        return yes
    if rule == "R2":
        return yes and prev is not None and prev["arrived"] is True
    return yes and (r["confidence"] or 0) >= 0.7  # R3


def auroc(pos, neg):
    if not pos or not neg:
        return float("nan")
    from scipy.stats import mannwhitneyu
    return mannwhitneyu(pos, neg).statistic / (len(pos) * len(neg))


def boot(x):
    x = np.asarray(x, dtype=float)
    idx = np.random.default_rng(0).integers(0, len(x), (N_BOOT, len(x)))
    return tuple(np.percentile(x[idx].mean(axis=1), [2.5, 97.5]))


def evaluate(run="ms150"):
    eps, steps = load_run(run)
    dest = read_cache("destinations.jsonl")
    models = [m for m in MODELS if os.path.exists(os.path.join(CACHE, "verifier__{}__{}.jsonl".format(m, run)))]
    cache = {m: read_cache("verifier__{}__{}.jsonl".format(m, run)) for m in models}
    lines = []
    say = lambda s="": (print(s), lines.append(s))  # noqa: E731
    arrivals = set(arrival_episodes(eps))
    in_vocab = {i for i in eps if dest.get(i, {}).get("category") in ALLOW}
    say("ZERO-SHOT STOP VERIFIER -- offline evaluation on {} ({} episodes, qwen3-vl-plus reasoner, "
        "ground-truth perception + collision feedback, val_unseen_multiscene)".format(run, len(eps)))
    say("Label: positive = DTG <= {} m at that step. Rules R1-R3 were FIXED IN ADVANCE; nothing else "
        "here is tuned. Models: {}".format(R, ", ".join(models)))
    say("This simulates a stop TRIGGER only (stop at the first step a rule fires; exact, since the "
        "step's logged DTG is where the agent would have stopped). It cannot evaluate a stop VETO "
        "(blocking the reasoner's wrong stops): the trajectory after a blocked stop was never "
        "recorded, so that needs an online run.")
    say("Destinations: {} of {} out of the 21-category vocabulary (LLM-extracted, {}); {} episodes "
        "reached <= {} m ({} of them out-of-vocabulary).".format(
            len(eps) - len(in_vocab), len(eps), EXTRACT_MODEL, len(arrivals), R, len(arrivals - in_vocab)))

    rows = []
    for m in models:
        c = cache[m]
        # ---- step level ----
        called = [r for r in c.values() if r["episode_id"] in eps]
        beyond = [r for r in called if r["dtg"] > SKIP_DTG]
        tp = sum(1 for r in called if r["arrived"] is True and r["dtg"] <= R)
        fp = sum(1 for r in called if r["arrived"] is True and r["dtg"] > R)
        fn = sum(1 for r in called if r["arrived"] is not True and r["dtg"] <= R)
        prec = tp / (tp + fp) if tp + fp else float("nan")
        rec = tp / (tp + fn) if tp + fn else float("nan")
        f1 = 2 * prec * rec / (prec + rec) if tp else 0.0
        sc = [(p_arrived(r), r["dtg"] <= R) for r in called if p_arrived(r) is not None]
        say("\n=== {} ===".format(m))
        say("step level: {} steps called ({} positive); parse failures {}".format(
            len(called), sum(r["dtg"] <= R for r in called), sum(not r["parse_ok"] for r in called)))
        say("  precision {:.3f}  recall {:.3f}  F1 {:.3f}  (TP {} FP {} FN {})  AUROC of P(arrived) {:.3f}".format(
            prec, rec, f1, tp, fp, fn, auroc([s for s, y in sc if y], [s for s, y in sc if not y])))
        say("  DTG > {} m, random {:.0%} sample: {} steps, arrived=true on {}".format(
            SKIP_DTG, SKIP_SAMPLE, len(beyond), sum(r["arrived"] is True for r in beyond)))

        # ---- simulated stopping (only episodes this model has fully processed) ----
        def complete(i):
            return all("{}:{}".format(i, s["step"]) in c for s in eps[i]["steps"]
                       if s["distance_to_goal"] <= SKIP_DTG or is_sampled(run, i, s["step"]))
        done_eps = {i: e for i, e in eps.items() if complete(i)}
        arr_m = arrivals & set(done_eps)
        say("  simulated stopping over {} fully processed episodes ({} arrivals; 95% CI by resampling "
            "episodes):".format(len(done_eps), len(arr_m)))
        say("    {:<24} {:>18} {:>16} {:>12} {:>11} {:>22}".format(
            "rule", "SR [95% CI]", "arrivals->succ", "false stops", "never fires", "SR with reasoner stop"))
        for rule in RULES:
            succ, comb, false_stop, never = [], [], 0, 0
            per_vocab = {True: [], False: []}
            for i, e in done_eps.items():
                prev, t_fire, d_fire = None, None, None
                for s in e["steps"]:
                    r = c.get("{}:{}".format(i, s["step"]))  # None = skipped (DTG > 15, unsampled)
                    if fires(rule, r, prev):
                        t_fire, d_fire = s["step"], s["distance_to_goal"]
                        break
                    prev = r
                ok = d_fire is not None and d_fire <= R
                succ.append(float(ok))
                per_vocab[i in in_vocab].append(float(ok))
                false_stop += d_fire is not None and d_fire > R
                never += d_fire is None
                # combined: whichever comes first, verifier trigger or the reasoner's own stop
                own = e["steps"][-1] if e["steps"][-1]["action"] == "stop" else None
                cands = [(t_fire, d_fire)] if t_fire is not None else []
                if own:
                    cands.append((own["step"], e["metrics"]["distance_to_goal"]))
                first = min(cands) if cands else None
                comb.append(float(first is not None and first[1] <= R))
            conv = sum(sv for i, sv in zip(done_eps, succ) if i in arrivals)
            say("    {:<24} {:.3f} [{:.3f},{:.3f}] {:>9}/{:<6} {:>12} {:>11} {:>10.3f} [{:.3f},{:.3f}]".format(
                "{} {}".format(rule, RULES[rule])[:24], np.mean(succ), *boot(succ), int(conv), len(arr_m),
                false_stop, never, np.mean(comb), *boot(comb)))
            say("      by destination: in-vocab SR {:.3f} (n={})  out-of-vocab SR {:.3f} (n={})".format(
                np.mean(per_vocab[True]) if per_vocab[True] else float("nan"), len(per_vocab[True]),
                np.mean(per_vocab[False]) if per_vocab[False] else float("nan"), len(per_vocab[False])))
        say("  reference: actual SR of this run {:.3f}; perfect-stop ceiling {:.3f} ({}/{})".format(
            np.mean([M.r2r_success(e) for e in eps.values()]), len(arrivals) / len(eps), len(arrivals), len(eps)))

        for r in called:
            s = steps.get((r["episode_id"], r["step"]), {})
            lms = {lm["canonical_name"] for lm in (s.get("perceiver") or {}).get("landmarks", [])}
            cat = dest.get(r["episode_id"], {}).get("category", "?")
            rows.append({"model": m, "episode_id": r["episode_id"], "step": r["step"], "dtg": round(r["dtg"], 3),
                         "positive": int(r["dtg"] <= R), "beyond_15m_sample": int(r["dtg"] > SKIP_DTG),
                         "arrived": r["arrived"], "confidence": r["confidence"], "p_arrived": p_arrived(r),
                         "parse_ok": r["parse_ok"], "reason": r["reason"], "reasoner_action": s.get("action"),
                         "destination_category": cat, "goal_in_list": int(cat in lms)})

    say("\nPlain language: see the paragraph written after reviewing these numbers.")
    rows.sort(key=lambda r: (r["model"], r["episode_id"], r["step"]))
    if rows:
        with open(STEPS_CSV, "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    open(SUMMARY, "w").write("\n".join(lines) + "\n")
    print("\nWrote {}\nWrote {}".format(STEPS_CSV, SUMMARY))


# --------------------------------------------------------------------------- #
# panorama: is the destination visible in ANY direction near the goal? (no API)
# --------------------------------------------------------------------------- #
PANO_OFFSETS = (0, 90, 180, 270)  # relative to the logged heading; hfov 90 -> full circle
PANO_CSV = os.path.join(_ROOT, "analysis", "goal_visibility_panorama.csv")
PANO_TXT = os.path.join(_ROOT, "analysis", "goal_visibility_panorama.txt")


def panorama(run="ms150"):
    from vln_grounding.semantic_support import mask_for_categories, mask_stats
    from vln_grounding.spatial_rules import THR
    eps, steps = load_run(run)
    dest = read_cache("destinations.jsonl")
    arr = arrival_episodes(eps)
    env = rollout.build_env("val_unseen", 150, verify=True)
    env_eps = {str(e.episode_id): e for e in env.episodes}
    rows, id2name_cache = [], {}
    try:
        for eid in arr:
            cat = dest[eid]["category"]
            rollout.load_episode(env, env_eps[eid])
            scene = str(env.current_episode.scene_id)
            id2name = id2name_cache.setdefault(scene, build_id2name(env.sim.semantic_scene, key="index"))
            for s in eps[eid]["steps"]:
                if s["distance_to_goal"] > R:
                    continue
                pose = steps[(eid, s["step"])]["agent_pose"]
                logged = {lm["canonical_name"] for lm in
                          (steps[(eid, s["step"])].get("perceiver") or {}).get("landmarks", [])}
                row = {"episode_id": eid, "step": s["step"], "dtg": round(s["distance_to_goal"], 3),
                       "destination_phrase": dest[eid]["destination_phrase"], "category": cat,
                       "in_vocab": int(cat in ALLOW), "in_logged_list": int(cat in logged)}
                for off in PANO_OFFSETS:
                    sem, depth = pm._teleport_and_observe(env, pose["position"], pose["heading_deg"] + off)
                    if off == 0:  # same pose check as the verifier replay
                        st = env.sim.get_agent(0).get_state()
                        assert float(np.max(np.abs(np.array(st.position) - np.array(pose["position"])))) < 2e-3
                    frac = (mask_stats(mask_for_categories(sem, id2name, {cat}), depth)[0]
                            if cat in ALLOW else float("nan"))
                    row["pixfrac_{}".format(off)] = round(frac, 5)
                    row["visible_{}".format(off)] = int(cat in ALLOW and frac >= THR.visible_pix_frac)
                row["visible_any"] = int(any(row["visible_{}".format(o)] for o in PANO_OFFSETS))
                rows.append(row)
            print("  episode {}: {} near-goal steps".format(eid, sum(r["episode_id"] == eid for r in rows)))
    finally:
        env.close()

    with open(PANO_CSV, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    iv = [r for r in rows if r["in_vocab"]]
    oov_eps = sorted({r["episode_id"] for r in rows if not r["in_vocab"]})
    lines = []
    say = lambda s="": (print(s), lines.append(s))  # noqa: E731
    say("DESTINATION VISIBILITY NEAR THE GOAL -- {} run, {} arrival episodes, {} steps within {} m".format(
        run, len(arr), len(rows), R))
    say("Re-rendered semantic view at each logged position, headings +0/+90/+180/+270 deg; destination "
        "category visible = its exact-category mask >= {:.1%} of the frame (the ground-truth perceiver's "
        "rule). Measurement only, no model calls.".format(THR.visible_pix_frac))
    say("Check: forward view (+0) reproduces the logged landmark list on {}/{} steps.".format(
        sum(r["visible_0"] == r["in_logged_list"] for r in rows), len(rows)))
    say("\nStep level (all near-goal steps, out-of-vocabulary counted as not visible):")
    say("  forward view {}/{}   any of 4 headings {}/{}".format(
        sum(r["visible_0"] for r in rows), len(rows), sum(r["visible_any"] for r in rows), len(rows)))
    say("Step level, in-vocabulary destinations only ({} steps in {} episodes):".format(
        len(iv), len({r["episode_id"] for r in iv})))
    for o in PANO_OFFSETS:
        say("  heading +{:<3} {}/{}".format(o, sum(r["visible_{}".format(o)] for r in iv), len(iv)))
    say("  any heading  {}/{}".format(sum(r["visible_any"] for r in iv), len(iv)))
    say("\nEpisode level (visible at ANY near-goal step):")
    for eid in arr:
        er = [r for r in rows if r["episode_id"] == eid]
        if not er[0]["in_vocab"]:
            continue
        say("  ep {:<5} {:<18} forward: {}   any direction: {}   (near-goal steps {})".format(
            eid, er[0]["category"], "yes" if any(r["visible_0"] for r in er) else "no",
            "yes" if any(r["visible_any"] for r in er) else "no", len(er)))
    say("  excluded (destination out of vocabulary, not measurable this way): {} of {} arrival episodes: {}".format(
        len(oov_eps), len(arr), ", ".join(oov_eps)))
    open(PANO_TXT, "w").write("\n".join(lines) + "\n")
    print("\nWrote {}\nWrote {}".format(PANO_CSV, PANO_TXT))


# --------------------------------------------------------------------------- #
# region check: would a room label have signalled arrival? (no API, no rendering)
# --------------------------------------------------------------------------- #
# Manual destination -> MP3D region-category map. Only phrases that NAME a room are
# mapped, with obvious synonyms only; objects, "outside X" and unnamed rooms are not.
REGION_MAP = {
    "555": ("spa/sauna", "'massage room' -> spa/sauna"),
    "147": ("hallway", "'short hallway' -> hallway"),
    "931": ("hallway", "'the hall' -> hallway"),
    "1675": (None, "'just outside the laundry room and bathroom': goal is OUTSIDE named rooms"),
    "1627": (None, "'Wait here.' after 'Enter the room': room never named"),
}
REGION_CSV = os.path.join(_ROOT, "analysis", "region_check.csv")
REGION_TXT = os.path.join(_ROOT, "analysis", "region_check_summary.txt")


def regions(run="ms150"):
    eps, steps = load_run(run)
    gl = {r["episode_id"]: r for r in csv.DictReader(open(GOAL_CSV, encoding="utf-8"))}
    env = rollout.build_env("val_unseen", 150, verify=True)
    env_eps = {str(e.episode_id): e for e in env.episodes}
    rows, per_ep, shown = [], [], 0
    try:
        for eid in gl:
            rollout.load_episode(env, env_eps[eid])
            regs = env.sim.semantic_scene.regions
            mapped, note = REGION_MAP.get(eid, (None, "object / not a room"))
            goal = env.current_episode.goals[0].position
            import habitat_sim
            path = habitat_sim.ShortestPath()
            path.requested_start = np.array(steps[(eid, 0)]["agent_pose"]["position"])
            path.requested_end = np.array(goal)
            env.sim.pathfinder.find_path(path)
            assert abs(path.geodesic_distance - eps[eid]["steps"][0]["distance_to_goal"]) < 0.05, \
                "goal mismatch ep {}: geodesic {} vs logged {}".format(
                    eid, path.geodesic_distance, eps[eid]["steps"][0]["distance_to_goal"])
            g_cat, g_id, _, _ = region_at(regs, goal)
            for s in eps[eid]["steps"]:
                pos = steps[(eid, s["step"])]["agent_pose"]["position"]
                cat, rid, lo, hi = region_at(regs, pos)
                if shown < 6 and s["distance_to_goal"] <= R:
                    print("  validate ep {} step {}: pos {} -> {} ({}) bounds {} .. {}".format(
                        eid, s["step"], np.round(pos, 2), cat, rid,
                        None if lo is None else np.round(lo, 2), None if hi is None else np.round(hi, 2)))
                    shown += 1
                rows.append({"episode_id": eid, "step": s["step"], "dtg": round(s["distance_to_goal"], 3),
                             "near_goal": int(s["distance_to_goal"] <= R),
                             "x": round(pos[0], 3), "y": round(pos[1], 3), "z": round(pos[2], 3),
                             "region_category": cat, "region_id": rid, "goal_region": g_cat,
                             "mapped_category": mapped or "not a room",
                             "match": int(mapped is not None and cat == mapped)})
            er = [r for r in rows if r["episode_id"] == eid]
            near = [r for r in er if r["near_goal"]]
            m_all = [r for r in er if r["match"]]
            per_ep.append({"episode_id": eid, "phrase": gl[eid]["destination_phrase"], "in_vocab": gl[eid]["in_vocab"],
                           "mapped": mapped or "not a room", "note": note, "goal_region": g_cat,
                           "near": len(near), "near_match": sum(r["match"] for r in near), "all": len(er),
                           "all_match": len(m_all), "match_far": sum(r["dtg"] > R for r in m_all),
                           "near_regions": Counter(r["region_category"] for r in near).most_common(3)})
    finally:
        env.close()
    with open(REGION_CSV, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    lines = []
    say = lambda s="": (print(s), lines.append(s))  # noqa: E731
    say("REGION CHECK -- would a room/region label have signalled arrival? ({} run, 12 arrival episodes)".format(run))
    say("Region = smallest MP3D semantic-scene region whose AABB contains the agent position lifted {} m above "
        "the floor ('none' if none). Read-only; positions from the logged agent poses.".format(REGION_LIFT))
    say("\nMAPPING (manual; only phrases naming a room are mapped):")
    for p in per_ep:
        say("  ep {:<5} {:<46} -> {:<12} ({})".format(p["episode_id"], repr(p["phrase"])[:46], p["mapped"], p["note"]))
    say("\nPER EPISODE (near = steps with DTG <= {} m):".format(R))
    say("  {:<5} {:<5} {:<12} {:<22} {:>14} {:>14} {:>12}   regions at near-goal steps".format(
        "ep", "vocab", "mapped", "goal region", "near match", "all-step match", "match >3 m"))
    for p in per_ep:
        say("  {:<5} {:<5} {:<12} {:<22} {:>9}/{:<4} {:>9}/{:<4} {:>12}   {}".format(
            p["episode_id"], "in" if p["in_vocab"] == "1" else "OOV", p["mapped"], p["goal_region"],
            p["near_match"], p["near"], p["all_match"], p["all"], p["match_far"],
            ", ".join("{} {}".format(k, v) for k, v in p["near_regions"])))
    oov = [p for p in per_ep if p["in_vocab"] != "1"]
    rooms = [p for p in oov if p["mapped"] != "not a room"]
    say("\nSUMMARY, {} out-of-vocabulary arrivals: {} name a mappable room, {} do not ({} objects, {} room-like but "
        "not mappable).".format(len(oov), len(rooms), len(oov) - len(rooms),
                                sum(1 for p in oov if p["episode_id"] not in REGION_MAP),
                                sum(1 for p in oov if p["episode_id"] in REGION_MAP and p["mapped"] == "not a room")))
    for p in rooms:
        spec = (p["all_match"] - p["match_far"]) / p["all_match"] if p["all_match"] else float("nan")
        say("  ep {}: region label matches on {}/{} near-goal steps; of all {} matching steps, {} within 3 m "
            "({:.0%} specific) and {} farther away; goal itself in '{}'".format(
                p["episode_id"], p["near_match"], p["near"], p["all_match"], p["all_match"] - p["match_far"],
                spec, p["match_far"], p["goal_region"]))
    say("  In-vocabulary arrivals (2): both destinations are objects (plants, pool table) -> not mappable to a "
        "room; goal regions: {}.".format(", ".join("ep {} '{}'".format(p["episode_id"], p["goal_region"])
                                                    for p in per_ep if p["in_vocab"] == "1")))
    say("\nPLAIN LANGUAGE: written after reviewing the numbers above.")
    open(REGION_TXT, "w").write("\n".join(lines) + "\n")
    print("\nWrote {}\nWrote {}".format(REGION_CSV, REGION_TXT))


# --------------------------------------------------------------------------- #
# smoke
# --------------------------------------------------------------------------- #
def smoke():
    from PIL import Image
    eps, steps = load_run("ms150")
    eids = arrival_episodes(eps)[:2]
    print("SMOKE: episodes {} (first two ms150 arrival episodes), model qwen3-vl-flash\n".format(eids))
    dest = extract(eids)
    for i in eids:
        d = dest[i]
        print("episode {}: \"{}\"\n  destination phrase: {!r}  -> category: {}   (raw: {})".format(
            i, d["instruction"], d["destination_phrase"], d["category"], d["raw"].replace("\n", " ")))
    print("\nGoal-in-list (arrival episodes, steps within 3 m):")
    for r in goal_in_list(eids, write=False):
        print("  ep {episode_id}: category {category}; first reached 3 m at step {first_reach_step}; "
              "{steps_goal_in_list}/{steps_within_3m} near-goal steps had it in the list; "
              "reasoner stopped within 3 m: {reasoner_stopped_within_3m}".format(**r))

    # examples: per episode the closest step, the first 3 m step, and a far step
    keep = set()
    for i in eids:
        st = eps[i]["steps"]
        near = [s["step"] for s in st if s["distance_to_goal"] <= R]
        far = [s["step"] for s in st if s["distance_to_goal"] > 6]
        keep |= {(i, min(st, key=lambda s: s["distance_to_goal"])["step"]), (i, near[0])}
        if far:
            keep.add((i, far[len(far) // 2]))
    caches, stats, kept = verify(["qwen3-vl-flash"], "ms150", eids, keep_frames=keep)
    c = caches["qwen3-vl-flash"]

    print("\nRe-render fidelity: pose asserted on every step (max position diff {:.2e} m, max heading diff "
          "{:.2e} deg); landmark list re-derived from the re-rendered frame matches the logged list on "
          "{}/{} steps".format(stats.get("max_dpos", 0), stats.get("max_dhead", 0),
                               stats.get("checked", 0) - len(stats.get("mismatch", [])), stats.get("checked", 0)))
    for mm in stats.get("mismatch", [])[:5]:
        print("   mismatch ep {} step {}: logged {} vs re-rendered {}".format(*mm))

    out_dir = os.path.join(CACHE, "smoke_frames")
    os.makedirs(out_dir, exist_ok=True)
    print("\nExample verifier responses (frames saved to {}):".format(out_dir))
    for (i, stp) in sorted(keep, key=lambda k: (k[0], k[1]))[:6]:
        r = c.get("{}:{}".format(i, stp))
        path = os.path.join(out_dir, "ep{}_step{}.png".format(i, stp))
        Image.fromarray(kept[(i, stp)][..., :3]).save(path)
        print("  ep {} step {}  DTG {:.2f} m  -> {}".format(i, stp, r["dtg"] if r else float("nan"),
                                                          (r or {}).get("raw", "(skipped)").replace("\n", " ")))
    rows = [r for r in c.values() if r["episode_id"] in eids]
    print("\nqwen3-vl-flash on these 2 episodes: {} calls, parse failures {}, arrived=true on {} "
          "(of which DTG <= 3 m: {})".format(len(rows), sum(not r["parse_ok"] for r in rows),
                                             sum(r["arrived"] is True for r in rows),
                                             sum(r["arrived"] is True and r["dtg"] <= R for r in rows)))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--extract", action="store_true")
    ap.add_argument("--goal-in-list", action="store_true")
    ap.add_argument("--verify", action="store_true")
    ap.add_argument("--evaluate", action="store_true")
    ap.add_argument("--panorama", action="store_true")
    ap.add_argument("--regions", action="store_true")
    ap.add_argument("--model", choices=list(MODELS), action="append")
    ap.add_argument("--run", choices=list(RUNS), default="ms150")
    a = ap.parse_args()
    if a.smoke:
        smoke()
    if a.extract:
        extract()
    if a.goal_in_list:
        for r in goal_in_list():
            print(r)
    if a.verify:
        verify(a.model or ["qwen3-vl-flash"], a.run)
    if a.evaluate:
        evaluate(a.run)
    if a.panorama:
        panorama(a.run)
    if a.regions:
        regions(a.run)
