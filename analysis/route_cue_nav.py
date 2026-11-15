"""
route_cue_nav.py -- ORACLE DIAGNOSTIC: the zero-shot base 4B with an oracle route cue ("Route direction (from
the map): ahead|left|right|behind", next shortest-path waypoint >= 0.5 m along the path vs the heading) plus a
rule telling it to act on the cue (--route-cue-rule, run tag _rc2), vs the same model without the cue. Same 44
multiscene episodes and otherwise identical settings (ground truth, region line, progress memory, 150 steps,
rotation-break 13). Paired by episode. READ-ONLY (no API, no simulator).
  cue followed: ahead->move_forward, left->turn_left, right->turn_right, behind->either turn
  "landmark ahead": the perceived list has >= 1 landmark with spatial hint "front"
  blocked forward: a move_forward after which the agent moved < 5 cm (next step's logged pose)
Agreement of the cue with the expert: analysis/route_cue_check_*.txt (route_cue_check.py, needs habitat).

  python analysis/route_cue_nav.py                                   (base 4B: _rc2 vs existing run)
  python analysis/route_cue_nav.py --model qwen3vlplus --label "qwen3-vl-plus"
      (any reasoner: v6_<model>_seed100_percgroundtruth_pm_rg_rb13{_rc2,}; outputs get a _<model> suffix)
"""
import argparse
import csv
import glob
import json
import os
import sys
from collections import Counter, defaultdict

import numpy as np
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import reasoner_ft_nav as N  # noqa: E402

ROOT = N._ROOT
RUNS = {"base_cue": "v6_qwenvl4bbase_seed100_percgroundtruth_pm_rg_rb13_rc2",
        "base": "v6_qwenvl4bbase_seed100_percgroundtruth_pm_rg_rb13"}
MODEL_LABEL = "base 4B"
SMOKES = [("base 4B, cue only (_rc)", "v6_qwenvl4bbase_seed100_percgroundtruth_pm_rg_rb13_rc"),
          ("base 4B, cue + rule (_rc2)", "v6_qwenvl4bbase_seed100_percgroundtruth_pm_rg_rb13_rc2"),
          ("qwen3-vl-plus, cue + rule (_rc2)", "v6_qwen3vlplus_seed100_percgroundtruth_pm_rg_rb13_rc2")]
CHECKS = [("full run (base 4B, _rc2)", "route_cue_check_full_rc2.txt")] + [
    (lab, "route_cue_check_smoke_{}.txt".format(r.split("_seed")[0].replace("v6_", "") + r.split("_rb13")[1])) for lab, r in SMOKES]
OK = {"ahead": ("move_forward",), "left": ("turn_left",), "right": ("turn_right",), "behind": ("turn_left", "turn_right")}
OUT_CSV = os.path.join(ROOT, "analysis", "route_cue_nav.csv")
OUT_TXT = os.path.join(ROOT, "analysis", "route_cue_nav_summary.txt")


PLAIN = {"qwen3vlplus": """
ORACLE DIAGNOSTIC (upper bound): the route cue is map information that a deployed agent would not have.
The cue itself is correct. Left/right/behind match the expert's next action 97-99% of the time. "ahead"
matches only 13%, because the expert corrects any heading error over 7.5 deg while "ahead" covers +/-30 deg.
With the cue and the rule, qwen3-vl-plus gets closer to goals: OSR 11/44 vs 4/44 (McNemar p=0.039), final
distance 7.63 vs 9.28 m (diff -1.65 m [-3.08, -0.47]), fraction closed +0.10 vs -0.09
(+0.19 [+0.05, +0.36]), median 34 vs 150 steps to reach 3 m. SR rises from 0/44 to 3/44, which is not
significant (p=0.25). Every success comes from an episode where the model followed the cue on most steps.
It mostly does not, though. It follows the cue on 22% of steps: 89% when the cue says ahead (where it
moves forward anyway), but only 18% for left, 14% for right and 9% for behind. When told to turn, it moves
forward 80-86% of the time, whether or not a landmark is listed in front. Only 8/44 episodes follow the cue
on at least half of their steps. Those 8 account for all 3 successes, 4 of the 11 OSR visits and a mean
fraction closed of +0.52 (vs +0.01). That is correlational: episodes where following is easy may be easier.
A second failure is independent of the cue: 69-72% of all forward moves are blocked (< 5 cm) in both runs.
The agent pushes into walls for long stretches, because the prompt has no collision note in these settings.
Interpretation: heading information is a real bottleneck. Even an oracle cue that is mostly ignored
improves goal approach, and the episodes where it is followed account for every success. But the
zero-shot reasoners have a strong bias toward move_forward that overrides an explicit instruction to turn:
qwen3-vl-plus follows turn cues 9-18% of the time, the base 4B 7% in the smoke test. So the cue's upper
bound is limited by cue compliance, not by cue accuracy. A model that reliably acted on heading (or an
action-level controller) would be needed to measure the true ceiling.
"""}


def run_dirs(run, smoke=False):
    base = os.path.join(ROOT, "outputs", run, N.SPLIT)
    return [base + "_smoke"] if smoke else [base] + sorted(glob.glob(base + "_part*"))


def load_steps(dirs):
    """Per-episode step lists (finished episodes only), sorted by step."""
    eps = defaultdict(list)
    for d in dirs:
        fin = {str(json.loads(l)["episode_id"]) for l in open(os.path.join(d, "traces_episodes.jsonl"))}
        for s in map(json.loads, open(os.path.join(d, "traces.jsonl"))):
            if str(s["episode_id"]) in fin:
                eps[str(s["episode_id"])].append(s)
    return {k: sorted(v, key=lambda s: s["step_id"]) for k, v in eps.items()}


def blocked(steps_by_ep):
    """(blocked forward moves, forward moves with a next pose)."""
    b = n = 0
    for st in steps_by_ep.values():
        for s, nxt in zip(st[:-1], st[1:]):
            if s["action"] == "move_forward":
                n += 1
                b += float(np.linalg.norm(np.array(nxt["agent_pose"]["position"]) - np.array(s["agent_pose"]["position"]))) < 0.05
    return b, n


def cue_rows(steps_by_ep):
    rows = []
    for eid, st in steps_by_ep.items():
        for s in st:
            p = s.get("perceiver") or {}
            cue = p.get("route")
            if not cue:  # loop-breaker step: no perception, no cue, no reasoner call
                continue
            rows.append({"episode_id": eid, "scene": s["scene_id"].split("/")[-1].split(".")[0], "cue": cue,
                         "action": s["action"], "follows": s["action"] in OK.get(cue, ()),
                         "lm_ahead": any(l.get("spatial_hint") == "front" for l in p.get("landmarks", []))})
    return rows


def pct(a, b):
    return "{}/{} ({:.0%})".format(a, b, a / b) if b else "0/0"


def main():
    global RUNS, MODEL_LABEL, OUT_CSV, OUT_TXT
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=None, help="run-id model token, e.g. qwen3vlplus (default: the base 4B)")
    ap.add_argument("--label", default=None)
    a = ap.parse_args()
    model_key = a.model or "base"
    if a.model:
        RUNS = {"base_cue": "v6_{}_seed100_percgroundtruth_pm_rg_rb13_rc2".format(a.model),
                "base": "v6_{}_seed100_percgroundtruth_pm_rg_rb13".format(a.model)}
        MODEL_LABEL = a.label or a.model
        CHECKS[0] = ("full run ({}, _rc2)".format(MODEL_LABEL), "route_cue_check_full_rc2_{}.txt".format(a.model))
        OUT_CSV = OUT_CSV.replace(".csv", "_{}.csv".format(a.model))
        OUT_TXT = OUT_TXT.replace("_summary.txt", "_summary_{}.txt".format(a.model))
    L = []
    say = lambda s="": (print(s), L.append(s))  # noqa: E731
    res = {k: N.per_episode(v) for k, v in RUNS.items()}
    ids = sorted(set(res["base_cue"]) & set(res["base"]))
    A, B = [res["base_cue"][i] for i in ids], [res["base"][i] for i in ids]
    say("ORACLE DIAGNOSTIC -- {} WITH an oracle route cue + rule (_rc2) vs WITHOUT, {} paired".format(MODEL_LABEL, len(ids)))
    say("multiscene episodes ({} buildings); otherwise identical settings: ground-truth perception, region line, progress".format(
        len({x["scene"] for x in A})))
    say("memory, 150 steps, rotation-break 13 (oscillation guard mixed-only). The cue is ORACLE information (from the map):")
    say("this is an upper-bound diagnostic, not a deployable condition.")
    say("Parse failures: with cue {}, without {}".format(sum(x["parse_fail"] for x in A), sum(x["parse_fail"] for x in B)))
    say("\n1. NAVIGATION (paired)")
    say("  {:<26} {:>14} {:>14}   {}".format("", "with cue", "without", "paired test"))
    for lab, k in (("SR", "SR"), ("OSR", "OSR"), ("stop within 3 m", "stop_within_3m"), ("own stop", "own_stop")):
        a, b = [x[k] for x in A], [x[k] for x in B]
        c_only, b_only, p = N.mcnemar(a, b)
        say("  {:<26} {:>14} {:>14}   McNemar cue-only {} / no-cue-only {}  p={:.3g}".format(
            lab, pct(sum(a), len(a)), pct(sum(b), len(b)), c_only, b_only, p))
    for lab, k in (("final distance (m)", "NE"), ("fraction closed", "frac_closed"), ("steps used", "steps")):
        a, b = np.array([x[k] for x in A], float), np.array([x[k] for x in B], float)
        dd = a - b
        w = stats.wilcoxon(a, b).pvalue if np.any(dd != 0) else 1.0
        say("  {:<26} {:>14.3f} {:>14.3f}   diff {:+.3f} [{:+.3f}, {:+.3f}]  Wilcoxon p={:.3g}".format(
            lab, a.mean(), b.mean(), dd.mean(), *N.boot_diff(dd), w))
    both = [(x, y) for x, y in zip(A, B) if x["reached"] or y["reached"]]
    say("  {:<26} {:>14} {:>14}   among {} episodes either reached: median {} vs {} (censored at {})".format(
        "steps to reach 3 m", "{}/{}".format(sum(x["reached"] for x in A), len(A)), "{}/{}".format(sum(x["reached"] for x in B), len(B)),
        len(both), int(np.median([x["t_reach"] for x, _ in both])) if both else "-",
        int(np.median([y["t_reach"] for _, y in both])) if both else "-", N.CAP))
    for lab, reason in (("spin stop (same-direction)", "rotation"), ("dither stop (mixed L/R)", "oscillation")):
        a, b = [int(x["forced_reason"] == reason) for x in A], [int(x["forced_reason"] == reason) for x in B]
        c_only, b_only, p = N.mcnemar(a, b)
        say("  {:<26} {:>14} {:>14}   McNemar cue-only {} / no-cue-only {}  p={:.3g}".format(
            lab, pct(sum(a), len(a)), pct(sum(b), len(b)), c_only, b_only, p))
    say("  {:<26} {:>14} {:>14}".format("ran to 150 steps", pct(sum(x["steps"] >= N.CAP for x in A), len(A)),
                                         pct(sum(x["steps"] >= N.CAP for x in B), len(B))))
    say("  multi-floor vs single-floor:")
    for mf, lab in ((1, "multi-floor"), (0, "single-floor")):
        sel = [i for i, x in enumerate(A) if x["multi_floor"] == mf]
        say("    {:<13} n={:2d}  SR {:.3f} vs {:.3f}  OSR {:.3f} vs {:.3f}  final distance {:.2f} vs {:.2f}".format(
            lab, len(sel), np.mean([A[i]["SR"] for i in sel]), np.mean([B[i]["SR"] for i in sel]),
            np.mean([A[i]["OSR"] for i in sel]), np.mean([B[i]["OSR"] for i in sel]),
            np.mean([A[i]["NE"] for i in sel]), np.mean([B[i]["NE"] for i in sel])))

    steps_cue, steps_base = load_steps(run_dirs(RUNS["base_cue"])), load_steps(run_dirs(RUNS["base"]))
    rows = [r for r in cue_rows(steps_cue) if r["episode_id"] in set(ids)]
    say("\n2. DOES THE MODEL FOLLOW THE CUE? (full run, {} reasoner steps)".format(len(rows)))
    say("  overall: {}".format(pct(sum(r["follows"] for r in rows), len(rows))))
    for c in OK:
        rc = [r for r in rows if r["cue"] == c]
        say("  cue {:<7} n={:5d}  followed {}   model actions {}".format(c, len(rc), pct(sum(r["follows"] for r in rc), len(rc)),
                                                                     dict(Counter(r["action"] for r in rc))))
    by_b = defaultdict(list)
    for r in rows:
        by_b[r["scene"]].append(r["follows"])
    say("  per building: " + "  ".join("{} {:.0%} (n={})".format(k, np.mean(v), len(v)) for k, v in sorted(by_b.items())))
    by_e = defaultdict(list)
    for r in rows:
        by_e[r["episode_id"]].append(r["follows"])
    rates = sorted(np.mean(v) for v in by_e.values())
    say("  per episode: median {:.0%}, IQR {:.0%}-{:.0%}, max {:.0%}; episodes following >= 50% of steps: {}/{}".format(
        np.median(rates), np.percentile(rates, 25), np.percentile(rates, 75), max(rates), sum(x >= 0.5 for x in rates), len(rates)))
    say("  (per-episode rates: analysis/route_cue_nav.csv)")
    turn_cue = [r for r in rows if r["cue"] in ("left", "right", "behind")]
    say("\n3. CONFLICT: cue says left/right/behind")
    for lab, sel in (("a landmark is listed 'front'", True), ("no landmark listed 'front'", False)):
        rs = [r for r in turn_cue if r["lm_ahead"] == sel]
        say("  {:<30} n={:5d}  model moves forward {}  follows cue {}  other {}".format(
            lab, len(rs), pct(sum(r["action"] == "move_forward" for r in rs), len(rs)), pct(sum(r["follows"] for r in rs), len(rs)),
            pct(sum(r["action"] != "move_forward" and not r["follows"] for r in rs), len(rs))))
    say("\n4. BLOCKED FORWARD MOVES (< 5 cm; no collision note in either run)")
    for lab, sb in (("with cue", steps_cue), ("without cue", steps_base)):
        b, n = blocked({k: v for k, v in sb.items() if k in set(ids)})
        say("  {:<12} {} of forward moves blocked".format(lab, pct(b, n)))

    say("\n5. SMOKE TESTS (episodes 1289, 179): cue-following rate")
    for lab, run in SMOKES:
        st = load_steps(run_dirs(run, smoke=True))
        rs = cue_rows(st)
        say("  {:<34} {}   ".format(lab, pct(sum(r["follows"] for r in rs), len(rs))) + "  ".join(
            "ep {} {}".format(e, pct(sum(r["follows"] for r in rs if r["episode_id"] == e), sum(r["episode_id"] == e for r in rs)))
            for e in sorted({r["episode_id"] for r in rs})))
    say("\n6. CUE vs EXPERT NEXT ACTION (route_cue_check.py; the cue's own correctness)")
    for lab, f in CHECKS:
        path = os.path.join(ROOT, "analysis", f)
        if not os.path.exists(path):
            say("  {}: (not computed: {})".format(lab, f))
            continue
        txt = open(path).read().split("\n")
        say("  " + lab)
        for line in txt[1:]:
            if line.startswith("  ep ") or not line.strip():
                break
            say("  " + line)
    fr = np.array([np.mean(by_e[x["episode_id"]]) if by_e.get(x["episode_id"]) else np.nan for x in A])
    hi = fr >= 0.5
    say("\n7. CUE FOLLOWING vs OUTCOME (with-cue run; correlational -- easy episodes may be easier to follow)")
    for lab, sel in (("episodes following >= 50% of steps", hi), ("episodes following < 50%", ~hi)):
        say("  {:<36} n={:2d}  SR {}  OSR {}  mean fraction closed {:+.2f}".format(
            lab, int(sel.sum()), sum(A[i]["SR"] for i in np.where(sel)[0]), sum(A[i]["OSR"] for i in np.where(sel)[0]),
            np.mean([A[i]["frac_closed"] for i in np.where(sel)[0]]) if sel.any() else float("nan")))
    rho, p = stats.spearmanr(fr, [x["frac_closed"] for x in A])
    say("  Spearman(follow rate, fraction closed) rho={:.2f} p={:.3g}".format(rho, p))
    say("\nPLAIN LANGUAGE")
    for line in PLAIN.get(model_key, "written after reviewing the numbers above.").strip("\n").split("\n"):
        say(line)
    with open(OUT_CSV, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["episode_id", "scene", "multi_floor", "SR_cue", "SR_nocue", "OSR_cue", "OSR_nocue", "NE_cue", "NE_nocue",
                    "frac_closed_cue", "frac_closed_nocue", "forced_cue", "forced_nocue", "steps_cue", "steps_nocue", "cue_follow_rate", "cue_steps"])
        for x, y in zip(A, B):
            v = by_e.get(x["episode_id"], [])
            w.writerow([x["episode_id"], x["scene"], x["multi_floor"], x["SR"], y["SR"], x["OSR"], y["OSR"], round(x["NE"], 3), round(y["NE"], 3),
                        round(x["frac_closed"], 3), round(y["frac_closed"], 3), x["forced_reason"], y["forced_reason"], x["steps"], y["steps"],
                        round(float(np.mean(v)), 3) if v else "", len(v)])
    open(OUT_TXT, "w").write("\n".join(L) + "\n")
    print("\nWrote {}\nWrote {}".format(OUT_CSV, OUT_TXT))


if __name__ == "__main__":
    main()
