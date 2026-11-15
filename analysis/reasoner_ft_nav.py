"""
reasoner_ft_nav.py -- navigation: fine-tuned 4B reasoner (reasoner_ft, LoRA checkpoint-800) vs the
zero-shot base 4B (qwen-vl-4b-base), both as the V6 reasoner on the same 44 multiscene episodes:
ground-truth perception, --region-line, --progress-memory, 150 steps, --rotation-break-threshold 13
(same-direction stop at 13; oscillation guard only on mixed left/right runs of 6). Paired by episode.
READ-ONLY.

  SR  = last action stop AND final DTG <= 3 m;  OSR = min DTG <= 3 m at any step
  steps to 3 m = first step with DTG <= 3 m (censored at the step cap if never)
  multi-floor = |goal height - start height| > 1.5 m (dataset positions)

  python analysis/reasoner_ft_nav.py
"""
import csv
import gzip
import json
import os
import sys

import numpy as np
from scipy import stats

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(_ROOT, "src"))
from vln_grounding import metrics as M  # noqa: E402

RUNS = {"reasoner_ft": "v6_reasonerft_seed100_percgroundtruth_pm_rg_rb13",
        "base_4b": "v6_qwenvl4bbase_seed100_percgroundtruth_pm_rg_rb13"}
SPLIT, CAP, R, B = "val_unseen_multiscene", 150, M.SUCCESS_RADIUS, 5000
OUT_CSV = os.path.join(_ROOT, "analysis", "reasoner_ft_nav.csv")
OUT_TXT = os.path.join(_ROOT, "analysis", "reasoner_ft_nav_summary.txt")


def per_episode(run):
    # the main split folder plus any resumed parts (<split>_part2a, _part2b, ...): run_vln.py has no
    # resume, so episodes left after an interruption were run into separate folders from a manifest
    # of just the missing episodes (no episode appears twice -- asserted below)
    import glob
    dirs = [os.path.join(_ROOT, "outputs", run, SPLIT)] + sorted(glob.glob(os.path.join(_ROOT, "outputs", run, SPLIT + "_part*")))
    eps, tr = [], {}
    for d in dirs:
        eps += M.load_jsonl(os.path.join(d, "traces_episodes.jsonl"))
        tr.update({(str(s["episode_id"]), s["step_id"]): s for s in M.load_steps(os.path.join(d, "traces.jsonl"))})
    assert len({str(e["episode_id"]) for e in eps}) == len(eps), "an episode appears in more than one part"
    ds = {str(e["episode_id"]): e for e in json.load(gzip.open(os.path.join(
        _ROOT, "habitat-lab", "data", "datasets", "vln", "mp3d", "r2r", "v1", "val_unseen", "val_unseen.json.gz")))["episodes"]}
    out = {}
    for e in eps:
        eid = str(e["episode_id"])
        st = e["steps"]
        dtg = [s["distance_to_goal"] for s in st] + [e["metrics"]["distance_to_goal"]]
        reach = next((t for t, x in enumerate(dtg) if x <= R), None)
        last = tr[(eid, st[-1]["step"])]
        lb = last.get("loop_break") or {}
        forced = bool(lb.get("loop_break_fired"))
        geo = e["geodesic_distance"]
        g = ds[eid]
        out[eid] = {"episode_id": eid, "scene": e["scene_id"].split("/")[-1].split(".")[0],
                    "multi_floor": int(abs(g["goals"][0]["position"][1] - g["start_position"][1]) > 1.5),
                    "SR": int(M.r2r_success(e)), "OSR": int(reach is not None), "NE": dtg[-1],
                    "frac_closed": (geo - dtg[-1]) / geo, "t_reach": reach if reach is not None else CAP,
                    "reached": int(reach is not None), "steps": len(st),
                    "ended_with_stop": int(st[-1]["action"] == "stop"), "forced_stop": int(forced),
                    "forced_reason": lb.get("reason") if forced else "",
                    "own_stop": int(st[-1]["action"] == "stop" and not forced),
                    "stop_within_3m": int(st[-1]["action"] == "stop" and dtg[-1] <= R),
                    "own_stop_within_3m": int(st[-1]["action"] == "stop" and not forced and dtg[-1] <= R),
                    "parse_fail": sum(not s["parse_ok"] for s in st)}
    return out


def boot_diff(d, seed=0):
    d = np.asarray(d, float)
    idx = np.random.default_rng(seed).integers(0, len(d), (B, len(d)))
    return tuple(np.percentile(d[idx].mean(axis=1), [2.5, 97.5]))


def mcnemar(a, b):
    b01 = sum(1 for x, y in zip(a, b) if not x and y)  # base only
    b10 = sum(1 for x, y in zip(a, b) if x and not y)  # ft only
    return b10, b01, (stats.binomtest(b01, b01 + b10, 0.5).pvalue if b01 + b10 else 1.0)


def main():
    res = {k: per_episode(v) for k, v in RUNS.items()}
    ids = sorted(set(res["reasoner_ft"]) & set(res["base_4b"]))
    ft, bs = [res["reasoner_ft"][i] for i in ids], [res["base_4b"][i] for i in ids]
    L = []
    say = lambda s="": (print(s), L.append(s))  # noqa: E731
    say("FINE-TUNED vs BASE 4B REASONER -- navigation, {} paired multiscene episodes ({} buildings), ground-truth "
        "perception, region line, progress memory, {} steps, rotation-break 13 (oscillation guard mixed-only).".format(
            len(ids), len({x["scene"] for x in ft}), CAP))
    say("Correlational comparison of two models on the same episodes; parse failures: ft {}, base {}.".format(
        sum(x["parse_fail"] for x in ft), sum(x["parse_fail"] for x in bs)))
    say("\n  {:<22} {:>10} {:>10}   {}".format("", "reasoner_ft", "base 4B", "paired test"))
    for k in ("SR", "OSR"):
        a, b = [x[k] for x in ft], [x[k] for x in bs]
        f_only, b_only, p = mcnemar(a, b)
        say("  {:<22} {:>10.3f} {:>10.3f}   McNemar exact: ft-only {} / base-only {}  p={:.3g}".format(
            k, np.mean(a), np.mean(b), f_only, b_only, p))
    for k, lab in (("NE", "final distance (m)"), ("frac_closed", "fraction closed"), ("steps", "steps used")):
        a, b = np.array([x[k] for x in ft]), np.array([x[k] for x in bs])
        dd = a - b
        w = stats.wilcoxon(a, b).pvalue if np.any(dd != 0) else 1.0
        say("  {:<22} {:>10.3f} {:>10.3f}   diff (ft - base) {:+.3f} [{:+.3f}, {:+.3f}]  Wilcoxon p={:.3g}".format(
            lab, a.mean(), b.mean(), dd.mean(), *boot_diff(dd), w))
    both = [(x, y) for x, y in zip(ft, bs) if x["reached"] or y["reached"]]
    say("  {:<22} {:>10} {:>10}   among {} episodes either reached: median {} vs {} (censored at {})".format(
        "steps to reach 3 m", "{}/{}".format(sum(x["reached"] for x in ft), len(ft)),
        "{}/{}".format(sum(x["reached"] for x in bs), len(bs)), len(both),
        int(np.median([x["t_reach"] for x, _ in both])) if both else "-",
        int(np.median([y["t_reach"] for _, y in both])) if both else "-", CAP))
    say("\nSTOPS")
    for name, xs in (("reasoner_ft", ft), ("base 4B", bs)):
        fr = [x["forced_reason"] for x in xs if x["forced_stop"]]
        say("  {:<12} ended with stop {}/{} | own (reasoner) stops {} of which within 3 m {} | forced by loop-breaker {} "
            "(rotation {}, oscillation {}) | forced stops at step 13 {} | all stops within 3 m {}".format(
                name, sum(x["ended_with_stop"] for x in xs), len(xs), sum(x["own_stop"] for x in xs),
                sum(x["own_stop_within_3m"] for x in xs), len(fr), fr.count("rotation"), fr.count("oscillation"),
                sum(1 for x in xs if x["forced_stop"] and x["steps"] == 14), sum(x["stop_within_3m"] for x in xs)))
    say("\nMULTI-FLOOR vs SINGLE-FLOOR")
    for mf, lab in ((1, "multi-floor"), (0, "single-floor")):
        sel = [i for i, x in enumerate(ft) if x["multi_floor"] == mf]
        if not sel:
            continue
        say("  {:<13} n={:2d}  SR ft {:.3f} / base {:.3f}  OSR ft {:.3f} / base {:.3f}  final distance ft {:.2f} / base {:.2f}  "
            "forced stops ft {} / base {}".format(
                lab, len(sel), np.mean([ft[i]["SR"] for i in sel]), np.mean([bs[i]["SR"] for i in sel]),
                np.mean([ft[i]["OSR"] for i in sel]), np.mean([bs[i]["OSR"] for i in sel]),
                np.mean([ft[i]["NE"] for i in sel]), np.mean([bs[i]["NE"] for i in sel]),
                sum(ft[i]["forced_stop"] for i in sel), sum(bs[i]["forced_stop"] for i in sel)))
    say("\nPLAIN LANGUAGE: written after reviewing the numbers above.")
    with open(OUT_CSV, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["model"] + list(ft[0]))
        w.writeheader()
        for name, xs in (("reasoner_ft", ft), ("base_4b", bs)):
            for x in xs:
                w.writerow(dict(model=name, **x))
    open(OUT_TXT, "w").write("\n".join(L) + "\n")
    print("\nWrote {}\nWrote {}".format(OUT_CSV, OUT_TXT))


if __name__ == "__main__":
    main()
