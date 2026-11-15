"""
openloop_eval.py -- OPEN-LOOP action accuracy of reasoner_ft vs the zero-shot base 4B on the eval
buildings. States = every step of the base 4B's 44-episode multiscene runs (_pm_rg_rb13, incl. the
_part2a/_part2b parts). For each step the exact V6 reasoner prompt is rebuilt from the trace (stored
landmarks, progress-memory note, region, executed-action history; ground truth, 150-step budget), and
labelled with the expert action from that pose (ShortestPathFollower, goal radius 0.5 m -- same
settings as data/reasoner_sft). Both models answer every state (temperature 0, max_tokens 600).
Open-loop: the models answer on states they did not produce (the base model's trajectories).

  off-route = agent > OFF_ROUTE_M from the reference-path polyline (3-D point-to-segment distance)
  near goal = DTG <= 3 m (stored at that step);  multi-floor = |goal y - start y| > 1.5 m
  CIs: building-clustered bootstrap (resample the 11 buildings). McNemar exact on paired correctness
  (treats states as independent -- the clustered CI on the difference is the more honest number).

  python analysis/openloop_eval.py --build      (habitat: prompts + expert labels, no API)
  python analysis/openloop_eval.py --query      (2 workers, both models, cached)
  python analysis/openloop_eval.py              (report)
"""
import argparse
import csv
import glob
import gzip
import hashlib
import json
import math
import os
import sys
import threading
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from scipy import stats

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(_ROOT, "src"))
RUN = "v6_qwenvl4bbase_seed100_percgroundtruth_pm_rg_rb13"
SPLIT, MAX_STEPS, OFF_ROUTE_M, R, B, WORKERS = "val_unseen_multiscene", 150, 1.0, 3.0, 2000, 3
MODELS = {"reasoner_ft": "reasoner_ft", "base_4b": "qwen-vl-4b-base"}
# DAgger iteration 1: checkpoint-200 (best val loss) and checkpoint-1842 (last); compared against reasoner_ft
DAGGER = {"dagger": "reasoner_dagger", "dagger_last": "reasoner_dagger_last"}
ALL_MODELS = {**MODELS, **DAGGER}
ACTIONS = ["stop", "move_forward", "turn_left", "turn_right"]
STATES = os.path.join(_ROOT, "analysis", "openloop_states.jsonl.gz")
CACHE_DIR = os.path.join(_ROOT, "analysis", "reasoner_ft_cache")  # shared with reasoner_ft_eval.py (same key)
OUT_CSV = os.path.join(_ROOT, "analysis", "openloop_eval.csv")
OUT_TXT = os.path.join(_ROOT, "analysis", "openloop_eval_summary.txt")


def seg_dist(p, path):
    p, best = np.asarray(p, float), float("inf")
    for a, b in zip(path[:-1], path[1:]):
        a, b = np.asarray(a, float), np.asarray(b, float)
        d = b - a
        t = 0.0 if not d.any() else float(np.clip(np.dot(p - a, d) / np.dot(d, d), 0, 1))
        best = min(best, float(np.linalg.norm(p - (a + t * d))))
    return best


def build():
    import habitat_sim
    from habitat_sim.utils.common import quat_from_angle_axis
    sys.path.insert(0, os.path.join(_ROOT, "scripts"))
    import build_reasoner_sft_dataset as SFT  # chdirs into habitat-lab
    from vln_grounding import prompt_builder as pb, rollout

    dirs = [os.path.join(_ROOT, "outputs", RUN, SPLIT)] + sorted(glob.glob(os.path.join(_ROOT, "outputs", RUN, SPLIT + "_part*")))
    steps = defaultdict(dict)
    for d in dirs:
        # only episodes this folder FINISHED: an interrupted episode's partial steps stay in the main
        # folder's traces.jsonl, and that episode was rerun from scratch in a _part folder
        fin = {str(json.loads(l)["episode_id"]) for l in open(os.path.join(d, "traces_episodes.jsonl"))}
        for l in open(os.path.join(d, "traces.jsonl")):
            s = json.loads(l)
            if str(s["episode_id"]) not in fin:
                continue
            assert s["step_id"] not in steps[s["episode_id"]], ("duplicate step", s["episode_id"], s["step_id"])
            steps[s["episode_id"]][s["step_id"]] = s
    env = rollout.build_env("val_unseen", MAX_STEPS + 10, verify=True)
    eps = {str(e.episode_id): e for e in env.episodes}
    out, n_mem_mismatch, n_preempted, dtg_err = [], 0, 0, []
    for eid in sorted(steps, key=lambda e: eps[e].scene_id):
        ep, st = eps[eid], steps[eid]
        assert sorted(st) == list(range(len(st))), ("gap in steps", eid)
        rollout.load_episode(env, ep)
        follower, goal = SFT.follower_for(env), ep.goals[0].position
        multi = int(abs(goal[1] - ep.start_position[1]) > 1.5)
        history, trail = [], []
        for t in range(len(st)):
            s = st[t]
            p = s["perceiver"]
            if "memory_note" not in p:  # loop-breaker stopped the episode before perception/reasoner ran: no prompt existed
                n_preempted += 1
                continue
            if pb.format_progress_memory(trail, history) != p["memory_note"]:
                n_mem_mismatch += 1
            prompt = pb.build_reasoner_prompt_v6(s["instruction"], t, MAX_STEPS, history, False, p["landmarks"],
                                                 p["carried_forward"], "text_list", memory_note=p.get("memory_note", ""),
                                                 region_note=pb.format_region_note(p.get("region") or "none"))
            pos, head = s["agent_pose"]["position"], s["agent_pose"]["heading_deg"]
            state = habitat_sim.AgentState()
            state.position = np.array(pos, dtype=np.float32)
            state.rotation = quat_from_angle_axis(math.radians(head), np.array([0.0, 1.0, 0.0]))
            env.sim.get_agent(0).set_state(state, reset_sensors=True)
            a = SFT.next_action(follower, goal)
            dtg = s["habitat_metrics"]["distance_to_goal"]
            dtg_err.append(abs(env.sim.geodesic_distance(pos, [goal]) - dtg))
            out.append({"episode_id": eid, "scene": SFT.scene_name(ep), "step": t, "dtg": dtg, "multi_floor": multi,
                        "off_route_m": round(seg_dist(pos, ep.reference_path), 3),
                        "expert": SFT.ACTIONS[int(a)] if a is not None else None, "base_run_action": s["action"],
                        "messages": [{"role": "system", "content": pb.REASONER_SYSTEM_V6}, {"role": "user", "content": prompt}]})
            trail.append((t, p["landmarks"]))
            history.append(s["action"])
    env.close()
    with gzip.open(STATES, "wt", encoding="utf-8") as fh:
        for x in out:
            fh.write(json.dumps(x, ensure_ascii=False) + "\n")
    e = np.array(dtg_err)
    print("skipped {} loop-breaker-preempted final steps (no prompt existed)".format(n_preempted))
    print("states {} | episodes {} | memory-note rebuild mismatches {} | expert unplannable {} | "
          "|geodesic(teleported pose) - stored DTG|: median {:.3f} m, max {:.3f} m, >0.25 m: {}".format(
              len(out), len(steps), n_mem_mismatch, sum(x["expert"] is None for x in out), np.median(e), e.max(), int((e > 0.25).sum())))


def load_states():
    return [json.loads(l) for l in gzip.open(STATES, "rt", encoding="utf-8")]


def key(msgs):
    return hashlib.sha256(json.dumps(msgs[:2]).encode()).hexdigest() + "-600"


def load_cache(model):
    path, cache = os.path.join(CACHE_DIR, model + ".jsonl"), {}
    if os.path.exists(path):
        for l in open(path):
            r = json.loads(l)
            if not r["raw"].startswith("api_error"):
                cache[r["h"]] = r["raw"]
    return cache


def query():
    from vln_grounding.vlm_client import _client, _create_chat_completion
    xs = load_states()
    os.makedirs(CACHE_DIR, exist_ok=True)
    caches = {m: load_cache(m) for m in ALL_MODELS.values()}
    todo = [(m, x["messages"]) for x in xs for m in ALL_MODELS.values() if key(x["messages"]) not in caches[m]]
    print("to query: {} ({} cached)".format(len(todo), len(ALL_MODELS) * len(xs) - len(todo)), flush=True)
    client, lock, done = _client("wenxiao"), threading.Lock(), [0]

    def one(job):
        m, msgs = job
        try:
            resp = _create_chat_completion(client, timeout=90.0, max_retries=3, model=m, temperature=0,
                                           max_tokens=600, messages=msgs)
            raw = resp.choices[0].message.content or ""
        except Exception as exc:  # noqa: BLE001
            raw = "api_error: " + str(exc)[:150]
        with lock:
            if not raw.startswith("api_error"):
                with open(os.path.join(CACHE_DIR, m + ".jsonl"), "a") as fh:
                    fh.write(json.dumps({"h": key(msgs), "raw": raw}) + "\n")
            done[0] += 1
            if done[0] % 200 == 0:
                print("  {}/{}".format(done[0], len(todo)), flush=True)

    with ThreadPoolExecutor(WORKERS) as ex:
        list(ex.map(one, todo))


# --------------------------------------------------------------------------- #
def prf(rows, m, a):
    tp = sum(r["expert"] == a and r[m] == a for r in rows)
    ng, npred = sum(r["expert"] == a for r in rows), sum(r[m] == a for r in rows)
    return (tp / ng if ng else np.nan), (tp / npred if npred else np.nan)


def metric_fns():
    f = {"accuracy": lambda rows, m: np.mean([r[m] == r["expert"] for r in rows]) if rows else np.nan}
    for a in ACTIONS:
        f["recall_" + a] = lambda rows, m, a=a: prf(rows, m, a)[0]
        f["precision_" + a] = lambda rows, m, a=a: prf(rows, m, a)[1]
    return f


def cluster_boot(rows, fn, seed=0, m1="reasoner_ft", m2="base_4b"):
    """CIs for m1 ("ft" key), m2 ("base" key) and m1 - m2 ("diff")."""
    by = defaultdict(list)
    for r in rows:
        by[r["scene"]].append(r)
    sc = sorted(by)
    rng = np.random.default_rng(seed)
    vals = {"ft": [], "base": [], "diff": []}
    for _ in range(B):
        rs = [r for s in rng.choice(sc, len(sc)) for r in by[s]]
        f, b = fn(rs, m1), fn(rs, m2)
        vals["ft"].append(f)
        vals["base"].append(b)
        vals["diff"].append(f - b)
    return {k: tuple(np.nanpercentile(v, [2.5, 97.5])) for k, v in vals.items()}


def mcnemar(rows, m1="reasoner_ft", m2="base_4b"):
    f = [r[m1] == r["expert"] for r in rows]
    b = [r[m2] == r["expert"] for r in rows]
    fo = sum(x and not y for x, y in zip(f, b))
    bo = sum(y and not x for x, y in zip(f, b))
    return fo, bo, (stats.binomtest(bo, fo + bo, 0.5).pvalue if fo + bo else 1.0)


PLAIN = """
This is an OPEN-LOOP test: both models answer on states taken from the base 4B's own trajectories, and are
scored against the expert action from each pose. It says nothing directly about how either model navigates.
The state distribution is extreme. The base model moves forward on ~87% of its steps without first lining up
with the route, so in its trajectories the agent almost always faces away from the shortest path (median
121-141 deg off, checked on 400 sampled states). The expert therefore says turn on 99% of states
(turn_left 2,578, turn_right 2,028, forward 49) and STOP never, because no state came within 0.5 m of the
goal (closest 2.33 m). Accuracy here mostly means "turn, and in the right direction, when facing away".
On that, reasoner_ft is clearly better: 30.8% vs 7.9% accuracy, +22.9 points [+11.2, +34.0] with a
building-clustered CI. The gain holds off-route (+18.0 [+5.2, +29.6]), after the first 13 steps
(+23.7 [+11.1, +35.5]) and in single-floor episodes (+20.8 [+8.2, +36.3]). In multi-floor episodes the
point estimate is similar (+27.9) but the CI crosses zero ([-2.2, +54.5]; 10 episodes, 5 buildings).
It comes from turning more: turn_left recall 37% vs 9%, turn_right recall 22% vs 5%, at similar turn
precision. The base model says move_forward to 87% of the states where the expert wants a turn; reasoner_ft
does so 43% of the time. Still, reasoner_ft is wrong on ~69% of these states. It often turns the wrong way
(757 of 4,606 turn states) and it says STOP on 466 states that have no STOP label: 10.3% of states beyond
3 m vs 6.3% within 3 m. Its STOP output is therefore not concentrated near the goal. The base model almost
never says stop (13 states).
(b) is uninformative: within 3 m there are 285 states from 4 episodes in 3 buildings, no STOP labels, and
the accuracy CI spans 0-93%. STOP recall cannot be measured on this state set. The McNemar p-values treat
states as independent and overstate certainty; the clustered CIs are the numbers to quote.
For context: on the original SFT val set (expert-route states, mostly move_forward) reasoner_ft scored 63.5%
vs 35.0% for the base; on these off-distribution states both models score far lower.
"""


def dagger_section(rows, subsets, fns, say, out):
    say("\n" + "=" * 110)
    say("DAgger CHECKPOINTS (iteration 1) vs reasoner_ft -- same states, labels, CIs. dagger = checkpoint-200 (best val")
    say("loss), dagger_last = checkpoint-1842. Diff = DAgger - reasoner_ft; McNemar = DAgger-only / ft-only right.")
    say("Invalid outputs: dagger {}, dagger_last {}".format(sum(r["dagger"] == "INVALID" for r in rows),
                                                         sum(r["dagger_last"] == "INVALID" for r in rows)))
    fmt = lambda v, c: "{:.3f} [{:.3f},{:.3f}]".format(v, *c) if not np.isnan(v) else "n/a"  # noqa: E731
    for name, sel, mets in subsets:
        rs = [r for r in rows if sel(r)]
        say("\n{}  -- n={}".format(name, len(rs)))
        say("  {:<24} {:>8} {:>22} {:>30} {:>22} {:>22} {:>30} {:>22}".format(
            "metric", "ft", "dagger", "diff vs ft", "McNemar", "dagger_last", "diff vs ft", "McNemar"))
        for mname in mets:
            fn = fns[mname]
            cells = ["{:>8}".format("{:.3f}".format(fn(rs, "reasoner_ft")) if not np.isnan(fn(rs, "reasoner_ft")) else "n/a")]
            row = {"subset": "DAGGER " + name, "metric": mname, "n_states": len(rs), "reasoner_ft": fn(rs, "reasoner_ft")}
            for m in DAGGER:
                v, f = fn(rs, m), fn(rs, "reasoner_ft")
                ci = cluster_boot(rs, fn, m1=m, m2="reasoner_ft")
                sub = rs if mname == "accuracy" else [r for r in rs if r["expert"] == mname[7:]] if mname.startswith("recall_") else None
                mc = mcnemar(sub, m, "reasoner_ft") if sub is not None else None
                cells += ["{:>22}".format(fmt(v, ci["ft"])),
                          "{:>30}".format("{:+.3f} [{:+.3f},{:+.3f}]".format(v - f, *ci["diff"]) if not np.isnan(v - f) else "n/a"),
                          "{:>22}".format("{}/{} p={:.3g}".format(*mc) if mc else "--")]
                row.update({m: v, m + "_lo": ci["ft"][0], m + "_hi": ci["ft"][1], m + "_diff_vs_ft": v - f,
                            m + "_diff_lo": ci["diff"][0], m + "_diff_hi": ci["diff"][1], m + "_mcnemar_p": mc[2] if mc else ""})
            say("  {:<24} ".format(mname) + " ".join(cells))
            out.append(row)
    say("\n  STOP output rate (says stop):")
    for name, sel in (("within 3 m", lambda r: r["dtg"] <= R), ("beyond 3 m", lambda r: r["dtg"] > R)):
        rs = [r for r in rows if sel(r)]
        say("    {:<11} n={:4d}  ".format(name, len(rs)) + "  ".join(
            "{} {:.3f} ({})".format(m, np.mean([r[m] == "stop" for r in rs]), sum(r[m] == "stop" for r in rs))
            for m in ("reasoner_ft",) + tuple(DAGGER)))


def report():
    from vln_grounding.vlm_client import _extract_json, normalise_action
    xs = load_states()
    caches = {k: load_cache(m) for k, m in ALL_MODELS.items()}
    have_dagger = all(len(caches[k]) for k in DAGGER)
    used = ALL_MODELS if have_dagger else MODELS
    rows, missing, invalid = [], 0, {k: 0 for k in used}
    for x in xs:
        if x["expert"] is None:
            continue
        r = {k: v for k, v in x.items() if k != "messages"}
        h = key(x["messages"])
        if any(h not in caches[k] for k in used):
            missing += 1
            continue
        for k in used:
            obj = _extract_json(caches[k][h]) or {}
            act, valid = normalise_action(obj.get("action"))
            r[k] = act if valid and obj.get("action") else "INVALID"
            invalid[k] += r[k] == "INVALID"
        rows.append(r)
    L, out = [], []
    say = lambda s="": (print(s), L.append(s))  # noqa: E731
    say("OPEN-LOOP ACTION ACCURACY -- reasoner_ft vs base 4B on the eval buildings (val_unseen multiscene, 11 buildings).")
    say("OPEN-LOOP: both models answer on states from the BASE model's own trajectories (states neither produced as a")
    say("closed-loop policy except base); the label is the expert action from that pose. This measures per-state action")
    say("agreement with the expert, not navigation. Exact V6 prompts rebuilt from the traces (ground-truth perception,")
    say("region line, progress memory, 'Current step: t/150'); temperature 0, max_tokens 600; invalid output = wrong.")
    say("States {} from {} episodes / {} buildings | unanswered (missing cache) {} | invalid: ft {}, base {}".format(
        len(rows), len({r["episode_id"] for r in rows}), len({r["scene"] for r in rows}), missing, invalid["reasoner_ft"], invalid["base_4b"]))
    say("Prompt-rebuild check: base 4B's open-loop answer = the action executed in its own run on {:.1%} of states "
        "(differences: loop-breaker overrides, max_tokens 600 vs 500, gateway nondeterminism). 5 final steps where the "
        "loop-breaker stopped the episode before the reasoner ran are excluded (no prompt existed).".format(
            np.mean([r["base_4b"] == r["base_run_action"] for r in rows])))
    say("95% CIs: building-clustered bootstrap (B={}). McNemar exact on paired correctness ignores clustering.".format(B))
    fns = metric_fns()
    subsets = [("all states", lambda r: True, list(fns)),
               ("(a) off-route (> {:.0f} m from reference path)".format(OFF_ROUTE_M), lambda r: r["off_route_m"] > OFF_ROUTE_M, list(fns)),
               ("(b) within 3 m of goal", lambda r: r["dtg"] <= R, ["accuracy", "recall_stop", "precision_stop"]),
               ("(c) excluding the first 13 steps", lambda r: r["step"] >= 13, list(fns)),
               ("(d) multi-floor episodes", lambda r: r["multi_floor"] == 1, list(fns)),
               ("(d) single-floor episodes", lambda r: r["multi_floor"] == 0, list(fns))]
    for name, sel, mets in subsets:
        rs = [r for r in rows if sel(r)]
        say("\n{}  -- n={} states, {} episodes, {} buildings | expert labels {}".format(
            name, len(rs), len({r["episode_id"] for r in rs}), len({r["scene"] for r in rs}),
            {a: sum(r["expert"] == a for r in rs) for a in ACTIONS}))
        if not rs:
            continue
        say("  {:<24} {:>22} {:>22} {:>30}   {}".format("metric", "reasoner_ft", "base 4B", "diff (ft - base)", "McNemar (ft-only/base-only)"))
        for mname in mets:
            fn = fns[mname]
            f, b = fn(rs, "reasoner_ft"), fn(rs, "base_4b")
            ci = cluster_boot(rs, fn)
            if mname == "accuracy":
                mc = mcnemar(rs)
            elif mname.startswith("recall_"):
                mc = mcnemar([r for r in rs if r["expert"] == mname[7:]])
            else:
                mc = None
            mcs = "{}/{}  p={:.3g}".format(*mc) if mc else "-- (not paired)"
            fmt = lambda v, c: "{:.3f} [{:.3f},{:.3f}]".format(v, *c) if not np.isnan(v) else "n/a"  # noqa: E731
            say("  {:<24} {:>22} {:>22} {:>30}   {}".format(mname, fmt(f, ci["ft"]), fmt(b, ci["base"]),
                                                         "{:+.3f} [{:+.3f},{:+.3f}]".format(f - b, *ci["diff"]) if not np.isnan(f - b) else "n/a", mcs))
            out.append({"subset": name, "metric": mname, "n_states": len(rs), "reasoner_ft": f, "ft_lo": ci["ft"][0], "ft_hi": ci["ft"][1],
                        "base_4b": b, "base_lo": ci["base"][0], "base_hi": ci["base"][1], "diff": f - b,
                        "diff_lo": ci["diff"][0], "diff_hi": ci["diff"][1],
                        "mcnemar_ft_only": mc[0] if mc else "", "mcnemar_base_only": mc[1] if mc else "", "mcnemar_p": mc[2] if mc else ""})
    say("\nSTOP OUTPUT RATE (no expert STOP labels exist: the expert stops only within 0.5 m, which no base-run pose reached;")
    say("under R2R-CE a stop anywhere within 3 m counts as success, so this is the closest available STOP measure)")
    for name, sel in (("within 3 m", lambda r: r["dtg"] <= R), ("beyond 3 m", lambda r: r["dtg"] > R)):
        rs = [r for r in rows if sel(r)]
        fr = lambda rr, m: np.mean([r[m] == "stop" for r in rr]) if rr else np.nan  # noqa: E731
        ci = cluster_boot(rs, fr)
        say("  {:<11} n={:4d}  says stop: ft {:.3f} [{:.3f},{:.3f}]  base {:.3f} [{:.3f},{:.3f}]  ({} / {} states)".format(
            name, len(rs), fr(rs, "reasoner_ft"), *ci["ft"], fr(rs, "base_4b"), *ci["base"],
            sum(r["reasoner_ft"] == "stop" for r in rs), sum(r["base_4b"] == "stop" for r in rs)))
        out.append({"subset": "stop output rate " + name, "metric": "p(says stop)", "n_states": len(rs), "reasoner_ft": fr(rs, "reasoner_ft"),
                    "ft_lo": ci["ft"][0], "ft_hi": ci["ft"][1], "base_4b": fr(rs, "base_4b"), "base_lo": ci["base"][0],
                    "base_hi": ci["base"][1], "diff": fr(rs, "reasoner_ft") - fr(rs, "base_4b"), "diff_lo": ci["diff"][0],
                    "diff_hi": ci["diff"][1], "mcnemar_ft_only": "", "mcnemar_base_only": "", "mcnemar_p": ""})
    if have_dagger:
        dagger_section(rows, subsets, fns, say, out)
    say("\nCONFUSION (rows = expert, cols = model; all states)")
    for k in used:
        say("  " + k)
        cols = ACTIONS + ["INVALID"]
        say("    {:<14}".format("expert\\model") + "".join("{:>14}".format(c) for c in cols))
        for a in ACTIONS:
            say("    {:<14}".format(a) + "".join("{:>14d}".format(sum(r["expert"] == a and r[k] == c for r in rows)) for c in cols))
    say("\nPLAIN LANGUAGE")
    for line in PLAIN.strip("\n").split("\n"):
        say(line)
    with open(OUT_CSV, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(dict.fromkeys(k for o in out for k in o)))
        w.writeheader()
        w.writerows(out)
    open(OUT_TXT, "w").write("\n".join(L) + "\n")
    print("\nWrote {}\nWrote {}".format(OUT_CSV, OUT_TXT))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--build", action="store_true")
    ap.add_argument("--query", action="store_true")
    a = ap.parse_args()
    build() if a.build else query() if a.query else report()
