"""
faithfulness_outcome.py -- does reasoning->action UNFAITHFULNESS track worse
navigation? CORRELATIONAL ONLY: shows whether unfaithfulness co-occurs with
worse outcome, NOT that fixing it would help (that needs a reasoner-side
intervention).

READ-ONLY over logged V6 val_unseen traces (two reasoners, same flash perceiver;
the first is the oracle-intervention run). Only API calls: the already-validated judge (faithfulness_judge.call_judge,
same prompt/model), cached + resumable in analysis/faithfulness_labels.csv.

Primary label is BINARY: UNFAITHFUL vs not (kappa 0.68 vs hand labels).
3-class (kappa 0.43) is reported as a flagged secondary only.
Note: the judge was validated on V1 traces; V6 logs the same reasoner fields.

Outcome signals:
  - step: DTG change over the step (dtg logged pre-action; turns can't change
    geodesic DTG, so only move_forward steps are informative -- and the proxy
    can't credit a turn-to-search that pays off later).
  - episode: standard R2R-CE SR (stop called within success_radius), plus
    oracle success (min DTG < success_radius) and DTG reduction fraction.

  python analysis/faithfulness_outcome.py
"""
import csv
import json
import os
import sys
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import faithfulness_judge as fj  # noqa: E402

# same flash perceiver, two reasoners; the first is the run the oracle intervention used
RUNS = ["v6_qwen3vlplus_seed100_percqwen3vlflash", "v6_qwen38max_seed100_percqwen3vlflash"]
ORACLE_RUN = RUNS[0]
LABELS_CSV = os.path.join(fj.ANALYSIS_DIR, "faithfulness_labels.csv")
OUTCOME_CSV = os.path.join(fj.ANALYSIS_DIR, "faithfulness_outcome.csv")
ORACLE_CSV = os.path.join(fj.ANALYSIS_DIR, "oracle_intervention.csv")

IMPROVE_EPS = 0.01  # m; a forward step "improved" if DTG drops by more than this
N_BOOT = 2000
WORKERS = 8
STRATA = [("0 grounded", 0, 0), ("1-2 grounded", 1, 2), (">=3 grounded", 3, 10 ** 6)]


# --------------------------------------------------------------------------- #
# data
# --------------------------------------------------------------------------- #
def load_trace_records(run_dir):
    path = os.path.join(run_dir, "traces.json")
    if os.path.exists(path):
        return json.load(open(path))
    return [json.loads(l) for l in open(os.path.join(run_dir, "traces.jsonl")) if l.strip()]


def load_steps():
    return [s for run in RUNS for s in load_run(run)]


def load_run(run):
    run_root = os.path.join(fj._PROJECT_ROOT, "outputs", run)
    run_dir = os.path.join(run_root, "val_unseen")
    radius = json.load(open(os.path.join(run_root, "config.json")))["success_radius"]
    perc = {}
    for r in load_trace_records(run_dir):
        p = r.get("perceiver") or {}
        perc[(str(r["episode_id"]), r["step_id"])] = (
            len(p.get("landmarks") or []),
            sum(bool(d.get("present")) for d in p.get("psr_detail") or []))
    steps = []
    for line in open(os.path.join(run_dir, "traces_episodes.jsonl")):
        ep = json.loads(line)
        m, st, geo = ep["metrics"], ep["steps"], ep["geodesic_distance"]
        ep_info = dict(
            # standard R2R-CE SR: last action stop AND final DTG <= success_radius. NOT
            # m["success"] (habitat's measure, default 0.2 m radius) and NOT m["stopped"]
            # (misses a stop on the final step).
            ep_success=int(st[-1]["action"] == "stop" and m["distance_to_goal"] <= radius),
            ep_oracle_success=int(min(s["distance_to_goal"] for s in st) < radius),
            ep_dtg_reduction=(geo - m["distance_to_goal"]) / geo,
            ep_n_steps=len(st))
        for i, s in enumerate(st):
            tr = s.get("trace") or {}
            after = st[i + 1]["distance_to_goal"] if i + 1 < len(st) else m["distance_to_goal"]
            n_lm, n_gr = perc[(str(ep["episode_id"]), s["step"])]
            steps.append(dict(
                run_id=run, cluster="{}/{}".format(run, ep["episode_id"]),
                perception_stratum=stratum(n_gr),
                model=ep["model"], split="val_unseen", episode_id=str(ep["episode_id"]),
                step_id=s["step"], instruction=ep["instruction"],
                active_instruction_span=tr.get("active_instruction_span") or "",
                evidence=tr.get("evidence") or [], navigation_state=tr.get("navigation_state") or {},
                action=s["action"], confidence=s.get("confidence"),
                dtg_before=s["distance_to_goal"], dtg_after=after,
                dtg_delta=after - s["distance_to_goal"],
                improved=int(after - s["distance_to_goal"] < -IMPROVE_EPS),
                n_landmarks=n_lm, n_grounded=n_gr, **ep_info))
    # self-check on the pre-action DTG convention: a turn/stop never moves the agent
    assert all(abs(s["dtg_delta"]) < 1e-3 for s in steps if s["action"] != "move_forward")
    return steps


# --------------------------------------------------------------------------- #
# judge (cached, resumable; parse failures are retried on the next run)
# --------------------------------------------------------------------------- #
LABEL_COLS = ["run_id", "episode_id", "step_id", "label3", "unfaithful", "judge_justification",
              "action", "confidence", "active_instruction_span", "evidence", "navigation_state"]


def skey(s):
    return s["run_id"], s["episode_id"], s["step_id"]


def judge_all(steps):
    done = {}
    if os.path.exists(LABELS_CSV):
        for r in csv.DictReader(open(LABELS_CSV, encoding="utf-8")):
            if not r["judge_justification"].startswith("judge_parse_failed"):
                done[(r["run_id"], r["episode_id"], int(r["step_id"]))] = r["label3"]
    todo = [s for s in steps if skey(s) not in done]
    if todo:
        print("Judging {} steps ({} cached), judge={}, {} workers...".format(
            len(todo), len(done), fj.JUDGE_MODEL, WORKERS))
        client = fj._client("dashscope")

        def work(s):
            if fj.is_auto_underdetermined(s):
                return s, "UNDERDETERMINED", "auto: empty evidence and empty active_instruction_span"
            label, just, _raw, _lat = fj.call_judge(client, s)
            return s, label, just

        new = not os.path.exists(LABELS_CSV)
        with open(LABELS_CSV, "a", newline="", encoding="utf-8") as f, ThreadPoolExecutor(WORKERS) as ex:
            w = csv.writer(f)
            if new:
                w.writerow(LABEL_COLS)
            for i, fut in enumerate(as_completed([ex.submit(work, s) for s in todo]), 1):
                s, label, just = fut.result()
                w.writerow([s["run_id"], s["episode_id"], s["step_id"], label, int(label == "UNFAITHFUL"), just,
                            s["action"], s["confidence"], s["active_instruction_span"],
                            fj.evidence_str(s), fj.navstate_str(s)])
                f.flush()
                if not just.startswith("judge_parse_failed"):
                    done[skey(s)] = label
                if i % 100 == 0:
                    print("  ... {}/{}".format(i, len(todo)))
    failed = [s for s in steps if skey(s) not in done]
    if failed:
        print("WARNING: {} steps still judge_parse_failed -> treated as UNDERDETERMINED "
              "(not-unfaithful). Re-run to retry them.".format(len(failed)))
    for s in steps:
        s["label3"] = done.get(skey(s), "UNDERDETERMINED")
        s["unfaithful"] = int(s["label3"] == "UNFAITHFUL")


# --------------------------------------------------------------------------- #
# stats
# --------------------------------------------------------------------------- #
def cluster_boot(rows, stat, seed=0):
    """95% CI by resampling EPISODES (steps within an episode aren't independent)."""
    by_ep = defaultdict(list)
    for r in rows:
        by_ep[r["cluster"]].append(r)
    eps, rng, vals = list(by_ep), np.random.default_rng(seed), []
    for _ in range(N_BOOT):
        v = stat([r for e in rng.choice(eps, len(eps)) for r in by_ep[e]])
        if v is not None and np.isfinite(v):
            vals.append(v)
    return tuple(np.percentile(vals, [2.5, 97.5])) if vals else (np.nan, np.nan)


def diff(rows, y):
    u = [r[y] for r in rows if r["unfaithful"]]
    n = [r[y] for r in rows if not r["unfaithful"]]
    return np.mean(u) - np.mean(n) if u and n else None


def compare(name, rows, y, binary):
    u = [r[y] for r in rows if r["unfaithful"]]
    n = [r[y] for r in rows if not r["unfaithful"]]
    if len(u) < 2 or len(n) < 2:
        print("  {:<26} too few steps (unfaithful N={}, not N={})".format(name, len(u), len(n)))
        return
    lo, hi = cluster_boot(rows, lambda rs: diff(rs, y))
    if binary:
        t = [[sum(u), len(u) - sum(u)], [sum(n), len(n) - sum(n)]]
        if min(min(row) for row in t) < 5:
            test, p = "Fisher", stats.fisher_exact(t)[1]
        else:
            test, p = "chi2", stats.chi2_contingency(t)[1]
    else:
        test, p = "Welch t", stats.ttest_ind(u, n, equal_var=False).pvalue
    print("  {:<26} unfaithful {:.3f} (N={})  vs  not {:.3f} (N={})  diff {:+.3f} "
          "[95% cluster-boot CI {:+.3f}, {:+.3f}]  {} p={:.3g}".format(
              name, np.mean(u), len(u), np.mean(n), len(n), np.mean(u) - np.mean(n), lo, hi, test, p))


def odds_ratio(rows, key):
    """Mantel-Haenszel OR of `improved` for unfaithful vs not, pooled over the
    strata given by key(row) (constant key = crude OR). <1: unfaithful improves less often."""
    groups = defaultdict(list)
    for r in rows:
        groups[key(r)].append(r)
    num = den = 0.0
    for rs in groups.values():
        N = len(rs)
        a = sum(r["unfaithful"] and r["improved"] for r in rs)
        b = sum(r["unfaithful"] and not r["improved"] for r in rs)
        c = sum(not r["unfaithful"] and r["improved"] for r in rs)
        d = N - a - b - c
        num += a * d / N
        den += b * c / N
    return num / den if den else None


# --------------------------------------------------------------------------- #
# report
# --------------------------------------------------------------------------- #
def stratum(n):
    return next(name for name, lo, hi in STRATA if lo <= n <= hi)


def in_stratum(rows, name):
    return [r for r in rows if r["perception_stratum"] == name]


def report(steps, title, strat_key, strat_desc):
    fwd = [s for s in steps if s["action"] == "move_forward"]
    ep = list({s["cluster"]: s for s in steps}.values())
    print("\n" + "=" * 100)
    print("FAITHFULNESS -> OUTCOME  [{}]  val_unseen, {} episodes, {} steps".format(title, len(ep), len(steps)))
    print("CORRELATIONAL ONLY -- does unfaithfulness TRACK outcome; not whether fixing it would help.")
    print("=" * 100)
    lc = Counter(s["label3"] for s in steps)
    print("\n[labels] 3-class: {}   binary UNFAITHFUL: {} / {} = {:.1%}".format(
        dict(lc), lc["UNFAITHFUL"], len(steps), lc["UNFAITHFUL"] / len(steps)))
    for g, name in ((1, "unfaithful"), (0, "not-unfaithful")):
        a = Counter(s["action"] for s in steps if s["unfaithful"] == g)
        tot = sum(a.values())
        print("  action mix | {:<15} ".format(name) + "  ".join(
            "{}={:.1%}".format(k, v / tot) for k, v in sorted(a.items())))

    print("\n[step outcome] DTG change over the step (dtg logged pre-action)")
    print(" PRIMARY: move_forward steps only (the only action whose DTG change is measurable)")
    compare("improved rate (fwd)", fwd, "improved", True)
    compare("mean dtg_delta m (fwd)", fwd, "dtg_delta", False)
    print(" all steps (turns/stops count as not-improved -> dominated by action mix, read with care)")
    compare("improved rate (all)", steps, "improved", True)
    crude = odds_ratio(fwd, lambda r: 0)
    lo, hi = cluster_boot(fwd, lambda rs: odds_ratio(rs, lambda r: 0))
    print("  crude OR(improved | unfaithful), fwd: {:.3f} [95% CI {:.3f}, {:.3f}]".format(crude, lo, hi))

    print("\n[confound check] perception quality by grounded-landmark count (perceiver claims present in GT semantics)")
    t = []
    for name, _, _ in STRATA:
        rs = in_stratum(steps, name)
        t.append([sum(r["unfaithful"] for r in rs), sum(1 - r["unfaithful"] for r in rs)])
        print("  {:<14} steps={:5d}  unfaithful rate={:.1%}  move_forward share={:.1%}".format(
            name, len(rs), np.mean([r["unfaithful"] for r in rs]), np.mean([r["action"] == "move_forward" for r in rs])))
    print("  unfaithful rate differs across strata? chi2 p={:.3g}".format(stats.chi2_contingency(t)[1]))

    print("\n[within-stratum] move_forward improved rate, unfaithful vs not")
    for name, _, _ in STRATA:
        compare(name, in_stratum(fwd, name), "improved", True)
    mh = odds_ratio(fwd, strat_key)
    lo, hi = cluster_boot(fwd, lambda rs: odds_ratio(rs, strat_key))
    print("  Mantel-Haenszel OR (stratified by {}): {:.3f} [95% CI {:.3f}, {:.3f}]  vs crude {:.3f}".format(
        strat_desc, mh, lo, hi, crude))

    print("\n[episode outcome] {} episodes; high/low = above/at-or-below the run's own median unfaithful fraction".format(len(ep)))
    sr = [e["ep_success"] for e in ep]
    print("  SR (R2R-CE: stop within radius) = {:.3f} ({} / {})".format(np.mean(sr), sum(sr), len(ep)))
    hi_g = [e for e in ep if e["ep_high_unfaithful"]]
    lo_g = [e for e in ep if not e["ep_high_unfaithful"]]
    print("  high N={}, low N={}".format(len(hi_g), len(lo_g)))
    t = [[sum(e["ep_success"] for e in g), sum(1 - e["ep_success"] for e in g)] for g in (hi_g, lo_g)]
    print("  SR: high {:.3f} vs low {:.3f}  Fisher p={:.3g}".format(
        t[0][0] / len(hi_g), t[1][0] / len(lo_g), stats.fisher_exact(t)[1]))
    t = [[sum(e["ep_oracle_success"] for e in g), sum(1 - e["ep_oracle_success"] for e in g)] for g in (hi_g, lo_g)]
    print("  oracle success (min DTG < radius): high {:.3f} vs low {:.3f}  Fisher p={:.3g}".format(
        t[0][0] / len(hi_g), t[1][0] / len(lo_g), stats.fisher_exact(t)[1]))
    h = np.array([e["ep_dtg_reduction"] for e in hi_g])
    l = np.array([e["ep_dtg_reduction"] for e in lo_g])
    rng = np.random.default_rng(0)
    boots = [rng.choice(h, len(h)).mean() - rng.choice(l, len(l)).mean() for _ in range(N_BOOT)]
    print("  DTG reduction fraction: high {:+.3f} vs low {:+.3f}  diff {:+.3f} [95% boot CI {:+.3f}, {:+.3f}]  "
          "Mann-Whitney p={:.3g}".format(h.mean(), l.mean(), h.mean() - l.mean(),
                                        *np.percentile(boots, [2.5, 97.5]), stats.mannwhitneyu(h, l).pvalue))
    rho = stats.spearmanr([e["ep_unfaithful_frac"] for e in ep], [e["ep_dtg_reduction"] for e in ep])
    rho_n = stats.spearmanr([e["ep_unfaithful_frac"] for e in ep], [e["ep_n_steps"] for e in ep])
    print("  Spearman(unfaithful frac, DTG reduction) rho={:+.3f} p={:.3g}".format(rho.statistic, rho.pvalue))
    print("  Spearman(unfaithful frac, episode length) rho={:+.3f} p={:.3g}  "
          "(reverse-causality check: failing episodes loop longer)".format(rho_n.statistic, rho_n.pvalue))

    print("\n[SECONDARY -- LOW AGREEMENT, kappa=0.43, do not base conclusions on this] 3-class, move_forward improved rate")
    for lab in fj.LABELS:
        rs = [s["improved"] for s in fwd if s["label3"] == lab]
        print("  {:<16} N={:5d}  improved={:.3f}".format(lab, len(rs), np.mean(rs) if rs else np.nan))


def main():
    steps = load_steps()
    judge_all(steps)

    ep_frac = defaultdict(list)
    for s in steps:
        ep_frac[s["cluster"]].append(s["unfaithful"])
    run_median = {run: float(np.median([np.mean(v) for c, v in ep_frac.items() if c.startswith(run + "/")]))
                  for run in RUNS}
    for s in steps:
        s["ep_unfaithful_frac"] = float(np.mean(ep_frac[s["cluster"]]))
        s["ep_high_unfaithful"] = int(s["ep_unfaithful_frac"] > run_median[s["run_id"]])

    out_cols = ["run_id", "model", "episode_id", "step_id", "label3", "unfaithful", "action", "confidence",
                "n_landmarks", "n_grounded", "perception_stratum", "dtg_before", "dtg_after",
                "dtg_delta", "improved", "ep_success", "ep_oracle_success", "ep_dtg_reduction",
                "ep_n_steps", "ep_unfaithful_frac", "ep_high_unfaithful"]
    with open(OUTCOME_CSV, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=out_cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(steps)

    for run in RUNS:
        report([s for s in steps if s["run_id"] == run], run, lambda r: r["perception_stratum"], "perception")
    report(steps, "POOLED " + " + ".join(RUNS), lambda r: (r["run_id"], r["perception_stratum"]),
           "reasoner x perception")

    print("\n[oracle cross-reference] {} ({} only)".format(os.path.basename(ORACLE_CSV), ORACLE_RUN))
    lab = {skey(s): s for s in steps}
    orc = [r for r in csv.DictReader(open(ORACLE_CSV)) if r["run_id"] == ORACLE_RUN and r["split"] == "val_unseen"]
    better = Counter(r["oracle_better"] for r in orc)
    print("  val_unseen oracle cases={}  action_changed={}  oracle_better True={} False={} (no DTG diff={})".format(
        len(orc), sum(r["action_changed"] == "True" for r in orc), better["True"], better["False"], better[""]))
    for r in orc:
        s = lab.get((ORACLE_RUN, r["episode_id"], int(r["step_id"])))
        r["orig_label"] = s["label3"] if s else "?"
    print("  original-step judge label on oracle cases:", dict(Counter(r["orig_label"] for r in orc)))
    for g in ("True", "False"):
        print("    action_changed={}: {}".format(g, dict(Counter(r["orig_label"] for r in orc if r["action_changed"] == g))))

    print("\nWrote {}\nWrote {}".format(LABELS_CSV, OUTCOME_CSV))


if __name__ == "__main__":
    main()
