"""
numeric_summary.py -- one recomputed number per thesis claim (branch exp/numeric-summary).
READ-ONLY: recomputes from outputs/ and analysis/ result files; no API calls, no replay.
SR = STOP with final DTG <= 3.0 m; OSR = min DTG <= 3.0 m. 95% CIs resample EPISODES
(percentile bootstrap) unless the source only has aggregated counts (then marked n/a).
val_unseen = 1 building (x8F5xyUWy9e); val_unseen_multiscene = 11 buildings.

  python analysis/numeric_summary.py     -> analysis/numeric_summary.csv, analysis/numeric_summary.md
"""
import csv
import json
import os
import sys
from collections import Counter, defaultdict

import numpy as np
from scipy import stats

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(_ROOT, "src"))
sys.path.insert(0, os.path.join(_ROOT, "analysis"))
from vln_grounding import metrics as M  # noqa: E402

A = lambda *p: os.path.join(_ROOT, "analysis", *p)  # noqa: E731
O = lambda *p: os.path.join(_ROOT, "outputs", *p)  # noqa: E731
R, B = M.SUCCESS_RADIUS, 1000
SPLIT_NOTE = {"val_unseen": "val_unseen (1 building)", "val_unseen_multiscene": "multiscene (11 buildings)",
              "val_unseen_multiscene_ms150": "multiscene (11 buildings), 150-step budget",
              "val_seen": "val_seen", "val_seen+val_unseen": "val_seen + val_unseen"}
ROWS = []
MD = []

# earlier-reported values (from this project's previous write-ups) -> flagged if recomputation differs
EARLIER = {
    ("C4", "kappa_binary"): 0.68, ("C4", "kappa_3class"): 0.43, ("C4", "unfaithful_rate"): 0.151,
    ("C4", "fwd_closer_unfaithful"): 0.452, ("C4", "fwd_closer_not"): 0.482,
    ("C3", "action_changed_rate:val_unseen"): 11 / 25,
    ("C5", "oov_destinations_all"): 20 / 44, ("C5", "oov_destinations_arrivals"): 10 / 12,
    ("C5", "goal_visible_forward"): 5 / 523, ("C5", "goal_visible_any_heading"): 37 / 523,
    ("C6", "verifier_precision:qwen3-vl-flash"): 0.250, ("C6", "verifier_recall:qwen3-vl-flash"): 0.017,
    ("C6", "verifier_auroc:qwen3-vl-flash"): 0.382, ("C6", "verifier_auroc:qwen3-vl-plus"): 0.366,
    ("C6", "verifier_auroc:qwen-vl-4b-base"): 0.433,
    ("C7", "spearman_fwd:val_unseen"): -0.413, ("C7", "spearman_fwd:val_unseen_multiscene"): -0.081,
    ("C8", "power_0.05_to_0.10"): 0.05, ("C8", "power_0.05_to_0.15"): 0.19, ("C8", "power_0.05_to_0.25"): 0.65,
}


def add(claim, metric, split, value, lo=None, hi=None, n="", runs="", source="", key=None):
    flag = ""
    if key is not None and (claim, key) in EARLIER and value is not None:
        prev = EARLIER[(claim, key)]
        if abs(value - prev) > 0.006:
            flag = "DIFFERS from earlier {:.3f}".format(prev)
    ROWS.append({"claim": claim, "metric": metric, "split": SPLIT_NOTE.get(split, split),
                 "value": None if value is None else round(float(value), 4),
                 "ci_low": None if lo is None else round(float(lo), 4),
                 "ci_high": None if hi is None else round(float(hi), 4),
                 "n": n, "run_ids": runs, "source": source, "flag": flag})
    return flag


def boot_mean(x, seed=0):
    x = np.asarray(x, float)
    if len(x) == 0:
        return (np.nan, np.nan)
    idx = np.random.default_rng(seed).integers(0, len(x), (B, len(x)))
    return tuple(np.percentile(x[idx].mean(axis=1), [2.5, 97.5]))


def cluster_boot(groups, stat, seed=0, n_boot=B):
    """groups: {cluster_key: [items]}; stat(list_of_items) -> float."""
    keys = list(groups)
    rng, vals = np.random.default_rng(seed), []
    for _ in range(n_boot):
        v = stat([it for i in rng.integers(0, len(keys), len(keys)) for it in groups[keys[i]]])
        if v is not None and np.isfinite(v):
            vals.append(v)
    return tuple(np.percentile(vals, [2.5, 97.5])) if vals else (np.nan, np.nan)


def cp_upper(k, n):
    return float(stats.beta.ppf(0.975, k + 1, n - k)) if k < n else 1.0


def fmt(v, lo=None, hi=None, pct=False, nd=3):
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "n/a"
    f = (lambda x: "{:.1f}%".format(100 * x)) if pct else (lambda x: ("{:." + str(nd) + "f}").format(x))
    s = f(v)
    if lo is not None and hi is not None and not (np.isnan(lo) or np.isnan(hi)):
        s += " [{}, {}]".format(f(lo), f(hi))
    return s


def table(header, rows):
    MD.append("| " + " | ".join(header) + " |")
    MD.append("|" + "---|" * len(header))
    for r in rows:
        MD.append("| " + " | ".join(str(c) for c in r) + " |")
    MD.append("")


def ep_file(run, split):
    return O(run, split, "traces_episodes.jsonl")


# --------------------------------------------------------------------------- #
# Claim 1 -- grounding metrics of the reasoning trace
# --------------------------------------------------------------------------- #
def unsup_first(steps):
    """Share of decision steps (loop-breaker steps excluded) whose first auto-verifiable cited landmark is not
    visible in the semantic mask (verify_step's landmark_visible is False)."""
    D = M._exclude_forced_stops(steps)
    return sum(s["evaluator"].get("landmark_visible") is False for s in D) / len(D) if D else None


def claim1():
    MD.append("## Claim 1. Reasoning sounds grounded but mostly isn't\n")
    MD.append("ILA = cited instruction span is in the instruction; LSR = cited landmark visible in the "
              "semantic mask (auto-verifiable steps); PSR = share of the perceiver's landmarks present; "
              "UAR = share of decision steps with >=1 unsupported critical claim; Unsup1 = share of decision steps whose first "
              "auto-verifiable cited landmark is NOT visible (< 0.5% pixels; steps with no verifiable citation count as "
              "supported). Loop-breaker steps excluded. "
              "CIs: {} episode resamples. Ground-truth-perceiver runs have PSR = 1 by construction.\n".format(B // 2))
    rt = [r for r in csv.DictReader(open(os.path.join(_ROOT, "results_table.csv")))
          if r["condition"] == "V6" and r["status"] == "complete"]
    out = []
    for r in sorted(rt, key=lambda r: (r["split"], r["reasoner"], r["perceiver"], r["run_id"])):
        path = ep_file(r["run_id"], r["split"])
        eps = M.load_jsonl(path)
        steps = M.load_steps(M.traces_for(path))
        by = defaultdict(list)
        for s in steps:
            by[str(s["episode_id"])].append(s)
        succ = {str(e["episode_id"]): M.r2r_success(e) for e in eps}
        g = M.grounding_metrics(steps, by, M.TAU_GRND, succ)

        def stat_of(key):
            def f(items):
                idx = defaultdict(list)
                st = []
                for j, (eid, sl) in enumerate(items):
                    idx["{}#{}".format(eid, j)] = sl
                    st += sl
                v = M.grounding_metrics(st, idx, M.TAU_GRND, {}).get(key)
                return v
            return f
        groups = {eid: [(eid, sl)] for eid, sl in by.items()}
        row = [r["run_id"], SPLIT_NOTE[r["split"]], len(eps)]
        g["Unsup1"] = unsup_first(steps)
        for key in ("ILA", "LSR", "PSR", "UAR", "Unsup1"):
            f = (lambda items: unsup_first([x for _, sl in items for x in sl])) if key == "Unsup1" else stat_of(key)
            lo, hi = cluster_boot(groups, f, n_boot=B // 2)
            add("C1", key, r["split"], g.get(key), lo, hi, "{} eps / {} steps".format(len(eps), len(steps)),
                r["run_id"], "outputs/<run>/<split>/traces* via metrics.grounding_metrics" if key != "Unsup1"
                else "outputs/<run>/<split>/traces* (evaluator.landmark_visible)")
            row.append(fmt(g.get(key), lo, hi))
        out.append(row)
    table(["run", "split", "N eps", "ILA", "LSR", "PSR", "UAR", "Unsup1"], out)


# --------------------------------------------------------------------------- #
# Claim 2 -- perception errors
# --------------------------------------------------------------------------- #
def claim2():
    MD.append("## Claim 2. Perception errors are frequent and persistent\n")
    MD.append("Only available for 3 qwen3-vl-plus V6 runs on val_seen + val_unseen (replay of logged poses); "
              "**no multiscene numbers exist**. Aggregated instance counts only, so no episode-bootstrap CIs.\n")
    out = []
    for r in csv.DictReader(open(A("perception_miss_v6.csv"))):
        miss, hall = float(r["miss_rate"]), 1 - float(r["precision"])
        n = "{} visible instances, {} steps".format(r["visible_landmarks_total"], r["steps_replayed"])
        add("C2", "miss_rate", r["split"], miss, n=n, runs=r["run_id"], source="analysis/perception_miss_v6.csv")
        add("C2", "hallucination_rate (1-precision)", r["split"], hall, n=n, runs=r["run_id"],
            source="analysis/perception_miss_v6.csv")
        out.append([r["run_id"], r["split"], r["steps_replayed"], fmt(miss, pct=True), fmt(hall, pct=True)])
    table(["run", "split", "steps", "miss rate", "hallucination rate"], out)
    src_runs = "v6_qwen3vlplus_seed100, _percqwen3vlflash, _percqwen3vlplus"
    miss = sorted(csv.DictReader(open(A("perception_miss_by_category.csv"))), key=lambda r: -float(r["miss_rate"]))
    hall = sorted(csv.DictReader(open(A("perceiver_hallucination_by_category.csv"))),
                  key=lambda r: -float(r["hallucination_rate"]))
    for r in miss[:6]:
        add("C2", "miss_rate:" + r["raw_category"], "val_seen+val_unseen", float(r["miss_rate"]),
            n="{} visible".format(r["visible_n"]), runs=src_runs, source="analysis/perception_miss_by_category.csv")
    for r in hall[:6]:
        add("C2", "hallucination_rate:" + r["claimed_category"], "val_seen+val_unseen", float(r["hallucination_rate"]),
            n="{} claimed".format(r["claimed_n"]), runs=src_runs,
            source="analysis/perceiver_hallucination_by_category.csv")
    MD.append("Top categories (pooled over the 3 runs, both splits):\n")
    table(["most-missed (visible n)", "miss rate", "most-hallucinated (claimed n)", "hallucination rate"],
          [["{} ({})".format(m["raw_category"], m["visible_n"]), fmt(float(m["miss_rate"]), pct=True),
            "{} ({})".format(h["claimed_category"], h["claimed_n"]), fmt(float(h["hallucination_rate"]), pct=True)]
           for m, h in zip(miss[:6], hall[:6])])

    # probes
    kin = list(csv.DictReader(open(A("hallucination_view_dependence.csv"))))
    kc = Counter(r["classification"] for r in kin)
    crop = list(csv.DictReader(open(A("crop_recheck.csv"))))
    ch = [r for r in crop if r["ground_truth"] == "hallucinated"]
    cr = [r for r in crop if r["ground_truth"] == "real"]
    dep = list(csv.DictReader(open(A("depth_grounding_check.csv"))))
    xm = defaultdict(list)
    for r in csv.DictReader(open(A("crossmodel_category_check.csv"))):
        xm[r["threshold"]].append(r)
    som = list(csv.DictReader(open(A("set_of_marks.csv"))))
    somh = [r for r in som if r["freeform_claim"] == "yes" and r["ground_truth"] == "absent"]
    stable = [r for r in kin if r["classification"] == "VIEW-STABLE"]
    dep_ok = {r["case_id"] for r in dep if r["classification"] != "DEPTH-CONTRADICTED"}
    prb = []
    n = len(kin)
    for k in ("VIEW-DEPENDENT", "VIEW-STABLE", "RESOLVED-REAL"):
        add("C2", "probe_kinetic:" + k, "val_seen+val_unseen", kc[k] / n, n="{} hallucination cases".format(n),
            runs="v6_qwen3vlplus_seed100_percqwen3vlflash", source="analysis/hallucination_view_dependence.csv")
    prb.append(["1 kinetic (re-observe from 4 headings)", n, "view-dependent {:.1%}, view-stable {:.1%}, "
                "resolved-real {:.1%}".format(kc["VIEW-DEPENDENT"] / n, kc["VIEW-STABLE"] / n, kc["RESOLVED-REAL"] / n)])
    red = sum(r["crop_recheck_answer"] == "no" for r in ch) / len(ch)
    keep = sum(r["crop_recheck_answer"] == "yes" for r in cr) / len(cr)
    add("C2", "probe_crop:hallucination_reduction", "val_unseen", red, n="{} hallucinated".format(len(ch)),
        source="analysis/crop_recheck.csv")
    add("C2", "probe_crop:recall_preservation", "val_unseen", keep, n="{} real".format(len(cr)),
        source="analysis/crop_recheck.csv")
    prb.append(["2 cropping (re-ask on a crop)", len(crop), "removes {:.1%} of hallucinations but keeps only "
                "{:.1%} of real detections".format(red, keep)])
    dc = sum(r["classification"] == "DEPTH-CONTRADICTED" for r in dep) / len(dep)
    add("C2", "probe_depth:contradicted", "val_seen+val_unseen", dc, n="{} view-stable cases".format(len(dep)),
        source="analysis/depth_grounding_check.csv")
    prb.append(["3 depth consistency (on the view-stable residual)", len(dep), "depth contradicts {:.1%}".format(dc)])
    surv = {}
    for t in sorted(xm, key=float):
        rs = xm[t]
        conf = sum(r["classification"] == "CROSS-CONFIRMED" for r in rs) / len(rs)
        add("C2", "probe_owlv2_agreement@thr" + t, "val_seen+val_unseen", conf, n="{} view-stable cases".format(len(rs)),
            source="analysis/crossmodel_category_check.csv")
        surv[t] = sum(1 for r in rs if r["classification"] == "CROSS-CONFIRMED" and r["case_id"] in dep_ok)
    prb.append(["4 cross-model (OWLv2 agrees with the wrong claim)", len(xm["0.2"]),
                ", ".join("thr {}: {:.1%}".format(t, sum(r["classification"] == "CROSS-CONFIRMED" for r in xm[t]) /
                                                  len(xm[t])) for t in sorted(xm, key=float))])
    som_ok = sum(r["som_claim"] == "no" for r in somh) / len(somh) if somh else float("nan")
    add("C2", "probe_set_of_marks:freeform_hallucinations_rejected", "val_seen+val_unseen", som_ok,
        n="{} freeform hallucinations".format(len(somh)), source="analysis/set_of_marks.csv")
    prb.append(["5 set-of-marks (answer by picking a marked region)", len(somh),
                "rejects {:.1%} of the free-form hallucinations".format(som_ok)])
    for t, k in surv.items():
        add("C2", "survive_all_probes@owl_thr" + t, "val_seen+val_unseen", k / n,
            n="{} of {} kinetic cases".format(k, n), source="kinetic + depth + crossmodel CSVs")
    prb.append(["survives kinetic + depth + OWLv2", n, ", ".join("thr {}: {}/{} = {:.1%}".format(t, k, n, k / n)
                                                               for t, k in surv.items())])
    MD.append("Probes on the flash run's hallucinations (samples, not the full run):\n")
    table(["probe", "n", "result"], prb)


# --------------------------------------------------------------------------- #
# Claim 3 -- oracle intervention
# --------------------------------------------------------------------------- #
def claim3():
    MD.append("## Claim 3. Correcting perception changes decisions but doesn't reliably help\n")
    rows = list(csv.DictReader(open(A("oracle_intervention.csv"))))
    run = sorted({r["run_id"] for r in rows})
    out = []
    for split in ("val_seen", "val_unseen", "all"):
        rs = [r for r in rows if split == "all" or r["split"] == split]
        groups = defaultdict(list)
        for r in rs:
            groups[(r["split"], r["episode_id"])].append(r)
        ch = [r["action_changed"] == "True" for r in rs]
        lo, hi = cluster_boot(groups, lambda it: np.mean([x["action_changed"] == "True" for x in it]))
        ob = Counter(r["oracle_better"] for r in rs)
        sp = "val_seen+val_unseen" if split == "all" else split
        add("C3", "action_changed_rate", sp, np.mean(ch), lo, hi, "{} steps, {} eps".format(len(rs), len(groups)),
            ",".join(run), "analysis/oracle_intervention.csv", key="action_changed_rate:" + split)
        for k, lab in (("True", "better"), ("False", "worse"), ("", "tied/no DTG difference")):
            add("C3", "oracle_" + lab.split("/")[0], sp, ob[k], n="{} steps".format(len(rs)), runs=",".join(run),
                source="analysis/oracle_intervention.csv")
        byt = {}
        for t in ("hallucination", "miss", "both"):
            tr = [r for r in rs if r["error_type"] == t]
            if tr:
                byt[t] = (sum(r["action_changed"] == "True" for r in tr), len(tr))
                add("C3", "action_changed_rate:" + t, sp, byt[t][0] / byt[t][1], n="{} steps".format(len(tr)),
                    runs=",".join(run), source="analysis/oracle_intervention.csv")
        out.append([SPLIT_NOTE.get(sp, sp), len(rs), fmt(np.mean(ch), lo, hi, pct=True), ob["True"], ob["False"], ob[""],
                    ", ".join("{} {}/{}".format(t, a, b) for t, (a, b) in byt.items())])
    table(["split", "n steps", "action changed", "better", "worse", "tied", "changed, by correction type"], out)


# --------------------------------------------------------------------------- #
# Claim 4 -- reasoning->action faithfulness
# --------------------------------------------------------------------------- #
def kappa(pairs, labels):
    n = len(pairs)
    po = sum(a == b for a, b in pairs) / n
    pe = sum(sum(a == l for a, _ in pairs) * sum(b == l for _, b in pairs) for l in labels) / n ** 2
    return (po - pe) / (1 - pe)


def claim4():
    MD.append("## Claim 4. Reasoning->action faithfulness\n")
    h = {(r["model"], r["split"], r["episode_id"], r["step_id"]): r["my_label"].strip().upper()
         for r in csv.DictReader(open(A("faithfulness_handlabel.csv")))}
    j = {(r["model"], r["split"], r["episode_id"], r["step_id"]): r["judge_label"].strip().upper()
         for r in csv.DictReader(open(A("faithfulness_handlabel_judge.csv")))}
    pairs = [(h[k], j[k]) for k in h if k in j and h[k]]
    k3 = kappa(pairs, ("FAITHFUL", "UNFAITHFUL", "UNDERDETERMINED"))
    k2 = kappa([(a == "UNFAITHFUL", b == "UNFAITHFUL") for a, b in pairs], (True, False))
    src = "analysis/faithfulness_handlabel*.csv (V1 traces, 3 reasoners)"
    add("C4", "judge_kappa_binary (UNFAITHFUL vs rest)", "val_seen+val_unseen", k2, n="{} hand-labelled steps".format(len(pairs)),
        source=src, key="kappa_binary")
    add("C4", "judge_kappa_3class", "val_seen+val_unseen", k3, n="{} hand-labelled steps".format(len(pairs)),
        source=src, key="kappa_3class")
    # alternative judge (Jev, thejevai.com) on the same 30 steps; definitions only, no extra guidance
    jv = list(csv.DictReader(open(A("jev_judge_validation.csv"))))
    jsrc, jn = "analysis/jev_judge_validation.csv (analysis/jev_judge.py)", "{} hand-labelled steps".format(len(jv))
    jk3 = kappa([(r["my_label"], r["jev_choice"]) for r in jv], ("FAITHFUL", "UNFAITHFUL", "UNDERDETERMINED"))
    jk2 = kappa([(r["my_label"] == "UNFAITHFUL", r["jev_choice"] == "UNFAITHFUL") for r in jv], (True, False))
    jkn = kappa([(r["my_label"] == "UNFAITHFUL", float(r["jev_noul"]) >= 0.5) for r in jv], (True, False))
    add("C4", "jev_kappa_binary (UNFAITHFUL vs rest, from choice)", "val_seen+val_unseen", jk2, n=jn, source=jsrc)
    add("C4", "jev_kappa_3class", "val_seen+val_unseen", jk3, n=jn, source=jsrc)
    add("C4", "jev_kappa_binary (unfaithful score >= 0.5)", "val_seen+val_unseen", jkn, n=jn, source=jsrc)

    run = "v6_qwen3vlplus_seed100_percqwen3vlflash"
    lab = {}
    for r in csv.DictReader(open(A("faithfulness_labels.csv"))):
        if r["run_id"] == run and not r["judge_justification"].startswith("judge_parse_failed"):
            lab[(r["episode_id"], int(r["step_id"]))] = int(r["unfaithful"])
    eps = M.load_jsonl(ep_file(run, "val_unseen"))
    fwd, allsteps = [], []
    for e in eps:
        st = e["steps"]
        d = [s["distance_to_goal"] for s in st] + [e["metrics"]["distance_to_goal"]]
        for t, s in enumerate(st):
            u = lab.get((str(e["episode_id"]), s["step"]))
            allsteps.append((str(e["episode_id"]), u))
            if s["action"] == "move_forward" and u is not None:
                fwd.append((str(e["episode_id"]), u, int(d[t + 1] - d[t] < -0.01)))
    un = [x for x in allsteps if x[1] is not None]
    groups = defaultdict(list)
    for x in un:
        groups[x[0]].append(x)
    rate = np.mean([x[1] for x in un])
    lo, hi = cluster_boot(groups, lambda it: np.mean([x[1] for x in it]))
    add("C4", "unfaithful_step_rate", "val_unseen", rate, lo, hi, "{} steps, {} eps".format(len(un), len(groups)), run,
        "analysis/faithfulness_labels.csv", key="unfaithful_rate")
    a = [x[2] for x in fwd if x[1] == 1]
    b = [x[2] for x in fwd if x[1] == 0]
    fg = defaultdict(list)
    for x in fwd:
        fg[x[0]].append(x)
    dl, dh = cluster_boot(fg, lambda it: (np.mean([x[2] for x in it if x[1]]) - np.mean([x[2] for x in it if not x[1]]))
                          if any(x[1] for x in it) and any(not x[1] for x in it) else None)
    p = stats.chi2_contingency([[sum(a), len(a) - sum(a)], [sum(b), len(b) - sum(b)]])[1]
    add("C4", "fwd_moved_closer:unfaithful", "val_unseen", np.mean(a), n="{} fwd steps".format(len(a)), runs=run,
        source="traces + faithfulness_labels.csv", key="fwd_closer_unfaithful")
    add("C4", "fwd_moved_closer:not_unfaithful", "val_unseen", np.mean(b), n="{} fwd steps".format(len(b)), runs=run,
        source="traces + faithfulness_labels.csv", key="fwd_closer_not")
    add("C4", "fwd_moved_closer:diff (chi2 p={:.3g})".format(p), "val_unseen", np.mean(a) - np.mean(b), dl, dh,
        "{} fwd steps".format(len(fwd)), run, "traces + faithfulness_labels.csv")

    import grounding_progress as G
    geps, _ = G.load_all("val_unseen")
    fe = [e for e in geps if e["run"] == "flash"]
    g = G.split_groups(fe, "unfaithful_frac", None)
    hi_, lo_ = [e for e in g if e["hi"]], [e for e in g if not e["hi"]]
    wt = []
    for k in ("turn_run_steps", "oscillations"):
        d, l2, h2 = G.diff_ci([e[k] for e in hi_], [e[k] for e in lo_])
        pv = stats.mannwhitneyu([e[k] for e in hi_], [e[k] for e in lo_]).pvalue
        add("C4", "wasted_turning:{} (high-low unfaithful, MWU p={:.3g})".format(k, pv), "val_unseen", d, l2, h2,
            "{} vs {} eps".format(len(hi_), len(lo_)), run, "analysis/grounding_progress.py")
        wt.append((k, d, l2, h2, pv))
    MD.append("Kappa uses the 30 hand-labelled V1 steps; step rates use the qwen3-vl-plus + flash val_unseen run "
              "(the only run with valid labels -- the qwen3.8-max labels in faithfulness_labels.csv belong to the "
              "run that was lost and re-run, so they are excluded).\n")
    table(["metric", "value", "N"], [
        ["judge kappa, binary / 3-class", "{:.3f} / {:.3f}".format(k2, k3), "{} steps".format(len(pairs))],
        ["Jev judge kappa, binary / 3-class / binary from unfaithful score >= 0.5",
         "{:.3f} / {:.3f} / {:.3f}".format(jk2, jk3, jkn), "{} steps".format(len(jv))],
        ["UNFAITHFUL steps", fmt(rate, lo, hi, pct=True), "{} steps, 40 eps".format(len(un))],
        ["forward step moved closer: unfaithful vs not", "{:.1%} (n={}) vs {:.1%} (n={}); diff {} ; chi2 p={:.2g}".format(
            np.mean(a), len(a), np.mean(b), len(b), fmt(np.mean(a) - np.mean(b), dl, dh), p), "{} fwd steps".format(len(fwd))],
    ] + [["wasted turning, {} (high vs low unfaithful eps)".format(k), "{} ; MWU p={:.2g}".format(fmt(d, l2, h2), pv),
          "20 vs 20 eps"] for k, d, l2, h2, pv in wt])


# --------------------------------------------------------------------------- #
# Claim 5 -- reach but don't stop
# --------------------------------------------------------------------------- #
def ep_stats(eps):
    sr = [M.r2r_success(e) for e in eps]
    osr = [float(min([s["distance_to_goal"] for s in e["steps"]] + [e["metrics"]["distance_to_goal"]]) <= R) for e in eps]
    return sr, osr


def claim5():
    MD.append("## Claim 5. Agents reach the goal area but don't stop\n")
    rt = [r for r in csv.DictReader(open(os.path.join(_ROOT, "results_table.csv"))) if r["status"] == "complete"]
    out = []
    for r in sorted(rt, key=lambda r: (r["split"], r["condition"], r["reasoner"], r["perceiver"], r["run_id"])):
        eps = M.load_jsonl(ep_file(r["run_id"], r["split"]))
        sr, osr = ep_stats(eps)
        gap = np.array(osr) - np.array(sr)
        n = "{} eps".format(len(eps))
        add("C5", "SR", r["split"], np.mean(sr), *boot_mean(sr), n=n, runs=r["run_id"], source="traces_episodes.jsonl")
        add("C5", "OSR", r["split"], np.mean(osr), *boot_mean(osr), n=n, runs=r["run_id"], source="traces_episodes.jsonl")
        add("C5", "OSR-SR gap", r["split"], gap.mean(), *boot_mean(gap), n=n, runs=r["run_id"],
            source="traces_episodes.jsonl")
        sp_label = SPLIT_NOTE[r["split"]].split(" (")[0] + (", 150 steps" if r["split"].endswith("ms150") else "")
        out.append([r["run_id"].replace("_seed100", ""), sp_label, r["variant"], len(eps),
                    fmt(np.mean(sr), *boot_mean(sr)), fmt(np.mean(osr), *boot_mean(osr)), fmt(gap.mean(), *boot_mean(gap))])
    table(["run", "split", "variant", "N", "SR [95% CI]", "OSR [95% CI]", "OSR-SR gap"], out)

    MD.append("Ground-truth-perception runs (qwen3-vl-plus unless noted), with stops and a 95% upper bound on SR "
              "(Clopper-Pearson):\n")
    gt = [("v6_qwen3vlplus_seed100_percgroundtruth", "val_unseen", 60), ("v6_qwen3vlplus_seed100_percgroundtruth",
          "val_unseen_multiscene", 60), ("v6_qwen3vlplus_seed100_percgroundtruth_cf", "val_unseen_multiscene", 60),
          ("v6_qwen3vlplus_seed100_percgroundtruth_cf", "val_unseen_multiscene_ms150", 150),
          ("v6_qwen3vlplus_seed100_percgroundtruth_pm", "val_unseen_multiscene", 60),
          ("v6_qwen3vlplus_seed100_percgroundtruth_pm_cf", "val_unseen_multiscene", 60),
          ("v6_qwen38max_seed100_percgroundtruth", "val_unseen_multiscene", 60)]
    out = []
    for run, split, cap in gt:
        eps = M.load_jsonl(ep_file(run, split))
        sr, osr = ep_stats(eps)
        stops = [e for e in eps if e["steps"][-1]["action"] == "stop"]
        near = [e for e in stops if e["metrics"]["distance_to_goal"] <= R]
        k = int(sum(sr))
        ub = cp_upper(k, len(eps))
        for m, v in (("SR", np.mean(sr)), ("OSR", np.mean(osr)), ("episodes_ending_in_stop", len(stops)),
                     ("stops_within_3m", len(near)), ("SR_95pct_upper_bound", ub)):
            add("C5", "GT:" + m + ":{}steps".format(cap), split, v, n="{} eps".format(len(eps)), runs=run,
                source="traces_episodes.jsonl")
        out.append([run.replace("_seed100", ""), SPLIT_NOTE[split].split(",")[0].split(" (")[0], cap, len(eps),
                    "{}/{}".format(k, len(eps)), "{:.3f}".format(ub), fmt(np.mean(osr), *boot_mean(osr)),
                    "{} ({} within 3 m)".format(len(stops), len(near))])
    table(["run", "split", "step cap", "N", "SR", "SR 95% upper", "OSR [95% CI]", "episodes ending in stop"], out)

    dest = [json.loads(l) for l in open(A("stop_verifier_cache", "destinations.jsonl"))]
    gl = list(csv.DictReader(open(A("goal_in_list.csv"))))
    oov_all = sum(d["category"] == "out-of-vocabulary" for d in dest)
    oov_arr = sum(int(r["in_vocab"]) == 0 for r in gl)
    add("C5", "destination_out_of_vocabulary:all", "val_unseen_multiscene", oov_all / len(dest),
        n="{}/{} eps".format(oov_all, len(dest)), source="analysis/stop_verifier_cache/destinations.jsonl (LLM-extracted)",
        key="oov_destinations_all")
    add("C5", "destination_out_of_vocabulary:arrivals", "val_unseen_multiscene_ms150", oov_arr / len(gl),
        n="{}/{} arrival eps".format(oov_arr, len(gl)), runs="v6_qwen3vlplus_seed100_percgroundtruth_cf",
        source="analysis/goal_in_list.csv", key="oov_destinations_arrivals")
    pv = list(csv.DictReader(open(A("goal_visibility_panorama.csv"))))
    iv = [r for r in pv if r["in_vocab"] == "1"]
    fwd, anyh = sum(int(r["visible_0"]) for r in pv), sum(int(r["visible_any"]) for r in pv)
    add("C5", "goal_visible_forward", "val_unseen_multiscene_ms150", fwd / len(pv), n="{}/{} near-goal steps".format(fwd, len(pv)),
        runs="v6_qwen3vlplus_seed100_percgroundtruth_cf", source="analysis/goal_visibility_panorama.csv",
        key="goal_visible_forward")
    add("C5", "goal_visible_any_of_4_headings", "val_unseen_multiscene_ms150", anyh / len(pv),
        n="{}/{} near-goal steps".format(anyh, len(pv)), runs="v6_qwen3vlplus_seed100_percgroundtruth_cf",
        source="analysis/goal_visibility_panorama.csv", key="goal_visible_any_heading")
    table(["destination / visibility (multiscene, ms150 run)", "value"], [
        ["destination out of the 21-category vocabulary, all episodes", "{}/{} ({:.0%})".format(oov_all, len(dest), oov_all / len(dest))],
        ["... among the 12 arrival episodes", "{}/{}".format(oov_arr, len(gl))],
        ["near-goal steps with destination visible: forward view", "{}/{} (in-vocab only: {}/{})".format(
            fwd, len(pv), sum(int(r["visible_0"]) for r in iv), len(iv))],
        ["... in any of 4 headings", "{}/{} (in-vocab only: {}/{})".format(anyh, len(pv), sum(int(r["visible_any"]) for r in iv), len(iv))],
    ])


# --------------------------------------------------------------------------- #
# Claim 6 -- verification
# --------------------------------------------------------------------------- #
def claim6():
    MD.append("## Claim 6. Verification doesn't catch the failures\n")
    kin = list(csv.DictReader(open(A("hallucination_view_dependence.csv"))))
    kc = Counter(r["classification"] for r in kin)
    add("C6", "think_twice:hallucinations_removed (view-dependent)", "val_seen+val_unseen", kc["VIEW-DEPENDENT"] / len(kin),
        n="{} cases".format(len(kin)), runs="v6_qwen3vlplus_seed100_percqwen3vlflash",
        source="analysis/hallucination_view_dependence.csv")
    add("C6", "think_twice:hallucinations_confirmed (view-stable)", "val_seen+val_unseen", kc["VIEW-STABLE"] / len(kin),
        n="{} cases".format(len(kin)), runs="v6_qwen3vlplus_seed100_percqwen3vlflash",
        source="analysis/hallucination_view_dependence.csv")
    MD.append("- **Think-twice** (re-observe from 4 headings; flash run hallucinations, n={}): removed {}/{} "
              "({:.1%}, view-dependent), confirmed {}/{} ({:.1%}, view-stable), {} were real objects outside the "
              "original view.".format(len(kin), kc["VIEW-DEPENDENT"], len(kin), kc["VIEW-DEPENDENT"] / len(kin),
                                      kc["VIEW-STABLE"], len(kin), kc["VIEW-STABLE"] / len(kin), kc["RESOLVED-REAL"]))
    # decision doubt (rerun 2026-10, val_unseen, paired with the V6 flash baseline) -- recomputed with decision_doubt.py
    import decision_doubt as DD
    beps, _ = DD.load(DD.BASE)
    base = {k: DD.outcome(e) for k, e in beps.items()}
    dsrc = "analysis/decision_doubt.py"
    dd_rows = []
    for mode, run in DD.RUNS.items():
        deps, dsteps = DD.load(run)
        ids = sorted(set(deps) & set(base))
        st = DD.step_stats(deps, dsteps)
        oc = {k: DD.outcome(e) for k, e in deps.items()}
        rates = (("triggered_rate", st["triggered"], st["steps"]), ("action_changed_rate", st["changed"], st["steps"]),
                 ("changed_reduced_dtg", st["changed_reduced_dtg"], st["changed"]),
                 ("changed_increased_dtg", st["changed_increased_dtg"], st["changed"]),
                 ("hallucinated_cited_dropped", st["hallucinated_dropped"], st["hallucinated_cited"]))
        for k, a, b in rates:
            add("C6", "decision_doubt_{}:{}".format(mode, k), DD.SPLIT, a / b, n="{}/{}".format(a, b), runs=run, source=dsrc)
        cells = ["{} ({})".format(mode, "every step" if mode == "A" else "triggered"),
                 "{:.1%}".format(st["triggered"] / st["steps"]), "{:.1%}".format(st["changed"] / st["steps"]),
                 "{:.1%} / {:.1%}".format(st["changed_reduced_dtg"] / st["changed"], st["changed_increased_dtg"] / st["changed"]),
                 "{:.1%}".format(st["hallucinated_dropped"] / st["hallucinated_cited"])]
        for k in ("SR", "OSR", "NE"):
            a, b = np.array([oc[i][k] for i in ids]), np.array([base[i][k] for i in ids])
            lo, hi = DD.boot(a - b)
            add("C6", "decision_doubt_{}:{}_diff_vs_baseline".format(mode, k), DD.SPLIT, (a - b).mean(), lo, hi,
                n="{} paired eps".format(len(ids)), runs="{}; {}".format(run, DD.BASE), source=dsrc)
            cells.append("{:.3f} vs {:.3f}; {:+.3f} [{:+.3f}, {:+.3f}]".format(a.mean(), b.mean(), (a - b).mean(), lo, hi))
        dd_rows.append(cells)
    MD.append("- **Decision-doubt** (rerun; val_unseen, 40 episodes paired with the V6 flash baseline, same settings; "
              "CIs: paired episode bootstrap, {} resamples, seed {}). Mode A re-prompts the reasoner every step; mode B "
              "only on a stuck-turn or instruction-inconsistency signal. Changed-action DTG effect = the executed "
              "revised action's own effect; hallucinated = cited perceiver landmark absent from the GT mask.\n".format(DD.NB, DD.SEED))
    table(["mode", "triggered", "action changed", "changed: closer / farther", "hallucinated citations dropped",
           "SR (doubt vs base; diff)", "OSR (doubt vs base; diff)", "NE m (doubt vs base; diff)"], dd_rows)

    import stop_verifier as SV
    eps, _ = SV.load_run("ms150")
    arrivals = set(SV.arrival_episodes(eps))
    out = []
    for m in SV.MODELS:
        c = SV.read_cache("verifier__{}__ms150.jsonl".format(m))
        called = list(c.values())
        tp = sum(r["arrived"] is True and r["dtg"] <= R for r in called)
        fp = sum(r["arrived"] is True and r["dtg"] > R for r in called)
        fn = sum(r["arrived"] is not True and r["dtg"] <= R for r in called)
        prec, rec = tp / (tp + fp), tp / (tp + fn)
        sc = [(SV.p_arrived(r), r["dtg"] <= R) for r in called if SV.p_arrived(r) is not None]
        au = SV.auroc([s for s, y in sc if y], [s for s, y in sc if not y])
        succ, false_stop, conv = [], 0, 0
        for i, e in eps.items():
            prev, d_fire = None, None
            for s in e["steps"]:
                r = c.get("{}:{}".format(i, s["step"]))
                if SV.fires("R1", r, prev):
                    d_fire = s["distance_to_goal"]
                    break
                prev = r
            ok = d_fire is not None and d_fire <= R
            succ.append(float(ok))
            false_stop += d_fire is not None and d_fire > R
            conv += ok and i in arrivals
        n = "{} steps / {} eps".format(len(called), len(eps))
        run = "v6_qwen3vlplus_seed100_percgroundtruth_cf"
        src = "analysis/stop_verifier_cache/verifier__{}__ms150.jsonl".format(m)
        add("C6", "verifier_precision", "val_unseen_multiscene_ms150", prec, n=n, runs=run, source=src, key="verifier_precision:" + m)
        add("C6", "verifier_recall", "val_unseen_multiscene_ms150", rec, n=n, runs=run, source=src, key="verifier_recall:" + m)
        add("C6", "verifier_auroc", "val_unseen_multiscene_ms150", au, n=n, runs=run, source=src, key="verifier_auroc:" + m)
        add("C6", "verifier_R1_simulated_SR:" + m, "val_unseen_multiscene_ms150", np.mean(succ), *boot_mean(succ),
            n="{} eps".format(len(eps)), runs=run, source=src)
        add("C6", "verifier_R1_arrivals_converted:" + m, "val_unseen_multiscene_ms150", conv, n="of {} arrivals".format(len(arrivals)),
            runs=run, source=src)
        add("C6", "verifier_R1_false_stops:" + m, "val_unseen_multiscene_ms150", false_stop, n="{} eps".format(len(eps)),
            runs=run, source=src)
        out.append([m, "{:.3f}".format(prec), "{:.3f}".format(rec), "{:.3f}".format(au),
                    fmt(np.mean(succ), *boot_mean(succ)), "{}/{}".format(conv, len(arrivals)), false_stop])
    MD.append("Zero-shot stop verifier, rule R1 (stop at the first 'arrived'), qwen3-vl-plus + ground truth + "
              "collision feedback, 150 steps, multiscene (perfect-stop ceiling {}/{}):\n".format(len(arrivals), len(eps)))
    table(["model", "precision", "recall", "AUROC", "simulated SR", "arrivals converted", "false stops"], out)


# --------------------------------------------------------------------------- #
# Claim 7 -- grounding vs progress
# --------------------------------------------------------------------------- #
def claim7():
    import grounding_progress as G
    MD.append("## Claim 7. Grounding vs progress is building-dependent\n")
    out = []
    per_building = []
    for split in ("val_unseen", "val_unseen_multiscene"):
        eps, rows = G.load_all(split)
        runs = ",".join(G.RUNS_BY_SPLIT[split].values())
        fwd = [dict(r, dd=r["d"][r["t"] + 1] - r["d"][r["t"]]) for r in rows if r["a"] == "move_forward"]
        rho = G.spearman(fwd, "g", "dd")
        rl, rh = G.cluster_boot(fwd, lambda s: G.spearman(s, "g", "dd"))
        sl = G.demeaned_slope(fwd, "g", "dd")
        sll, slh = G.cluster_boot(fwd, lambda s: G.demeaned_slope(s, "g", "dd"))
        n = "{} fwd steps / {} eps".format(len(fwd), len(eps))
        add("C7", "spearman_fwd (grounded count vs DTG change)", split, rho, rl, rh, n, runs, "analysis/grounding_progress.py",
            key="spearman_fwd:" + split)
        add("C7", "within_episode_slope (m per landmark)", split, sl, sll, slh, n, runs, "analysis/grounding_progress.py")
        g = G.split_groups(eps, "grounded_frac", None)
        hi, lo = [e for e in g if e["hi"]], [e for e in g if not e["hi"]]
        cells = [SPLIT_NOTE[split], len(eps), fmt(rho, rl, rh), fmt(sl, sll, slh, nd=4)]
        for k in ("NE", "frac_closed", "OSR"):
            d, l2, h2 = G.diff_ci([e[k] for e in hi], [e[k] for e in lo])
            add("C7", "high_minus_low_grounding:" + k, split, d, l2, h2, "{} vs {} eps".format(len(hi), len(lo)), runs,
                "analysis/grounding_progress.py")
            cells.append(fmt(d, l2, h2))
        beta, se, ok = G.cox([e["t_reach"] for e in g], [e["event"] for e in g],
                             [[e["hi"], e["start_dtg"]] for e in g], [e["run"] for e in g])
        hr = (np.exp(beta[0]), np.exp(beta[0] - 1.96 * se[0]), np.exp(beta[0] + 1.96 * se[0]))
        add("C7", "cox_HR_reach_3m (high vs low grounding)", split, *hr, n="{} eps, {} events".format(len(g), sum(e["event"] for e in g)),
            runs=runs, source="analysis/grounding_progress.py")
        cells.append("{:.2f} [{:.2f}, {:.2f}]".format(*hr))
        out.append(cells)
        if split == "val_unseen_multiscene":
            scene = {e["run"] + "/" + e["episode_id"]: e["scene"] for e in eps}
            for sc in sorted(set(scene.values())):
                s = [r for r in fwd if scene[r["ep"]] == sc]
                bys = defaultdict(list)
                for r in s:
                    bys[r["ep"]].append(r)
                rs = G.spearman(s, "g", "dd")
                zs = []
                keys = list(bys)
                rng = np.random.default_rng(0)
                for _ in range(B):
                    v = G.spearman([x for k in rng.choice(keys, len(keys)) for x in bys[k]], "g", "dd")
                    if v is not None:
                        zs.append(np.arctanh(np.clip(v, -0.999, 0.999)))
                per_building.append((sc, rs, len(s), len(keys), np.std(zs, ddof=1)))
                add("C7", "spearman_fwd:building " + sc, split, rs, n="{} fwd steps / {} eps".format(len(s), len(keys)),
                    runs=runs, source="analysis/grounding_progress.py")
    table(["split", "N eps", "Spearman (fwd)", "within-episode slope", "NE high-low", "frac closed high-low",
           "OSR high-low", "Cox HR reach 3 m"], out)
    # DerSimonian-Laird random effects on Fisher z, SE from episode bootstrap per building
    z = np.array([np.arctanh(r) for _, r, _, _, _ in per_building])
    v = np.array([s ** 2 for *_, s in per_building])
    w = 1 / v
    zf = (w * z).sum() / w.sum()
    q = (w * (z - zf) ** 2).sum()
    tau2 = max(0.0, (q - (len(z) - 1)) / (w.sum() - (w ** 2).sum() / w.sum()))
    wr = 1 / (v + tau2)
    zr = (wr * z).sum() / wr.sum()
    se = np.sqrt(1 / wr.sum())
    i2 = max(0.0, (q - (len(z) - 1)) / q) if q > 0 else 0.0
    re = (np.tanh(zr), np.tanh(zr - 1.96 * se), np.tanh(zr + 1.96 * se))
    add("C7", "random_effects_pooled_spearman (DerSimonian-Laird, Fisher z; I2={:.0%}, tau={:.2f})".format(i2, np.sqrt(tau2)),
        "val_unseen_multiscene", *re, n="{} buildings".format(len(z)), runs=",".join(G.RUNS_BY_SPLIT["val_unseen_multiscene"].values()),
        source="analysis/numeric_summary.py")
    MD.append("Per building (multiscene, forward steps, 4 perceiver runs pooled):\n")
    table(["building", "Spearman", "fwd steps", "eps"],
          [[sc, "{:+.3f}".format(r), n, k] for sc, r, n, k, _ in sorted(per_building, key=lambda x: x[1])])
    MD.append("Random-effects pooled Spearman across the 11 buildings: **{:+.3f} [{:+.3f}, {:+.3f}]**, "
              "heterogeneity I^2 = {:.0%}, tau = {:.2f} (Fisher z; per-building SE from {} episode resamples).\n".format(
                  *re, i2, np.sqrt(tau2), B))


# --------------------------------------------------------------------------- #
# Claim 8 -- power
# --------------------------------------------------------------------------- #
def claim8():
    MD.append("## Claim 8. Power\n")
    MD.append("Recomputed here (the earlier simulation was run in the chat and never saved): two independent "
              "arms of N=40, baseline SR 0.05, Fisher exact test, two-sided alpha 0.05, 2000 simulations, seed 0.\n")
    rng = np.random.default_rng(0)
    out = []
    for p2 in (0.10, 0.15, 0.25):
        hits = 0
        for _ in range(2000):
            a, b = rng.binomial(40, 0.05), rng.binomial(40, p2)
            hits += stats.fisher_exact([[a, 40 - a], [b, 40 - b]])[1] < 0.05
        pw = hits / 2000
        add("C8", "power_SR_0.05_to_{:.2f}".format(p2), "any", pw, n="N=40 per arm, 2000 sims",
            source="analysis/numeric_summary.py (simulation)", key="power_0.05_to_{:.2f}".format(p2))
        out.append(["0.05 -> {:.2f}".format(p2), "{:.2f}".format(pw)])
    table(["true SR change", "probability of detecting it (p<0.05)"], out)


# --------------------------------------------------------------------------- #
# Claim 9 -- oracle route cue (heading information)
# --------------------------------------------------------------------------- #
def claim9():
    import re
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import route_cue_nav as RC
    import reasoner_ft_nav as NAV
    MD.append("## Claim 9. Heading information helps, but zero-shot reasoners mostly ignore it\n")
    MD.append("ORACLE DIAGNOSTIC (upper bound, not deployable): each step the prompt gets 'Route direction (from the "
              "map): ahead|left|right|behind' (next shortest-path waypoint >= 0.5 m along the path vs the heading, "
              "ahead within 30 deg, behind beyond 150 deg) plus a rule to act on it (run tag _rc2). qwen3-vl-plus, "
              "44 paired multiscene episodes, otherwise identical settings (ground truth, region line, progress "
              "memory, 150 steps, rotation-break 13). The base 4B was smoke-tested only (2 episodes; its 44-episode "
              "run failed with HTTP 502 on every call and is quarantined in outputs/_invalid/).\n")
    runs = {"cue": "v6_qwen3vlplus_seed100_percgroundtruth_pm_rg_rb13_rc2", "nocue": "v6_qwen3vlplus_seed100_percgroundtruth_pm_rg_rb13"}
    res = {k: NAV.per_episode(v) for k, v in runs.items()}
    ids = sorted(set(res["cue"]) & set(res["nocue"]))
    A_, B_ = [res["cue"][i] for i in ids], [res["nocue"][i] for i in ids]
    rid = "; ".join(runs.values())
    src = "analysis/route_cue_nav.py, analysis/numeric_summary.py"
    out = []
    for k in ("SR", "OSR"):
        a, b = [x[k] for x in A_], [x[k] for x in B_]
        co, bo, pv = NAV.mcnemar(a, b)
        add("C9", k + "_with_cue", "val_unseen_multiscene", np.mean(a), n=len(a), runs=runs["cue"], source=src)
        add("C9", k + "_without_cue", "val_unseen_multiscene", np.mean(b), n=len(b), runs=runs["nocue"], source=src)
        add("C9", k + "_mcnemar_p", "val_unseen_multiscene", pv, n="cue-only {} / no-cue-only {}".format(co, bo), runs=rid, source=src)
        out.append([k, "{}/{}".format(sum(a), len(a)), "{}/{}".format(sum(b), len(b)),
                    "McNemar exact: cue-only {}, no-cue-only {}, p={:.3g}".format(co, bo, pv)])
    for k, lab in (("NE", "final distance (m)"), ("frac_closed", "fraction of distance closed")):
        a, b = np.array([x[k] for x in A_], float), np.array([x[k] for x in B_], float)
        dd = a - b
        lo, hi = NAV.boot_diff(dd)
        w = stats.wilcoxon(a, b).pvalue
        add("C9", k + "_diff_cue_minus_nocue", "val_unseen_multiscene", dd.mean(), lo, hi, n=len(dd), runs=rid, source=src)
        add("C9", k + "_wilcoxon_p", "val_unseen_multiscene", w, n=len(dd), runs=rid, source=src)
        out.append([lab, "{:.3f}".format(a.mean()), "{:.3f}".format(b.mean()),
                    "diff {:+.3f} [{:+.3f}, {:+.3f}], Wilcoxon p={:.3g}".format(dd.mean(), lo, hi, w)])
    table(["metric", "with cue + rule", "without", "paired test"], out)
    rows = [r for r in RC.cue_rows(RC.load_steps(RC.run_dirs(runs["cue"]))) if r["episode_id"] in set(ids)]
    fol = np.mean([r["follows"] for r in rows])
    add("C9", "cue_follow_rate_all_steps", "val_unseen_multiscene", fol, n=len(rows), runs=runs["cue"], source=src)
    turn = [r for r in rows if r["cue"] in ("left", "right", "behind")]
    t_fol, t_fwd = np.mean([r["follows"] for r in turn]), np.mean([r["action"] == "move_forward" for r in turn])
    add("C9", "turn_cue_follow_rate", "val_unseen_multiscene", t_fol, n=len(turn), runs=runs["cue"], source=src)
    add("C9", "turn_cue_model_moves_forward", "val_unseen_multiscene", t_fwd, n=len(turn), runs=runs["cue"], source=src)
    by_e = {}
    for r in rows:
        by_e.setdefault(r["episode_id"], []).append(r["follows"])
    hi_eps = {e for e, v in by_e.items() if np.mean(v) >= 0.5}
    sr_hi = sum(x["SR"] for x in A_ if x["episode_id"] in hi_eps)
    chk = open(A("route_cue_check_full_rc2_qwen3vlplus.txt")).read()
    agree = float(re.search(r"overall agreement \d+/\d+ = ([\d.]+)%", chk).group(1)) / 100
    add("C9", "cue_expert_agreement", "val_unseen_multiscene", agree, runs=runs["cue"], source="analysis/route_cue_check.py")
    smoke = []
    for lab, run in RC.SMOKES:
        rs = RC.cue_rows(RC.load_steps(RC.run_dirs(run, smoke=True)))
        v = np.mean([r["follows"] for r in rs])
        add("C9", "smoke_cue_follow_rate:" + lab, "val_unseen_multiscene (2 eps)", v, n=len(rs), runs=run, source=src)
        smoke.append([lab, "{}/{} ({:.0%})".format(sum(r["follows"] for r in rs), len(rs), v)])
    bl, nf = RC.blocked({k: v for k, v in RC.load_steps(RC.run_dirs(runs["cue"])).items() if k in set(ids)})
    MD.append("Cue correctness: matches the expert's next action on {:.1%} of steps (left/right/behind 97-99%; 'ahead' "
              "13%, because the expert corrects any error over 7.5 deg). Cue following (qwen3-vl-plus, with rule): "
              "{:.0%} of {} steps; on turn cues (left/right/behind) it follows {:.0%} and moves forward {:.0%}. "
              "{}/44 episodes follow the cue on >= 50% of steps, and they hold {} of the {} successes "
              "(correlational). Forward moves blocked (< 5 cm): {:.0%}.\n".format(
                  agree, fol, len(rows), t_fol, t_fwd, len(hi_eps), sr_hi, sum(x["SR"] for x in A_), bl / nf))
    MD.append("Smoke tests (episodes 1289, 179), cue-following rate:\n")
    table(["run", "steps following the cue"], smoke)


# Written after reviewing the recomputed numbers; one plain sentence per claim.
SENTENCES = {
    1: "**Supported.** The reasoner almost always quotes the instruction correctly (ILA 0.94-1.00), but only "
       "16-36% of the landmarks it cites are actually visible (LSR) and 59-85% of its decisions rest on at least one "
       "unsupported claim (UAR), on both splits; with ground-truth perception LSR rises to ~1.0 and UAR falls to "
       "5-9%, so the ungrounded claims come from perception, not from the reasoner inventing landmarks.",
    2: "**Supported, but only for val_seen/val_unseen (no multiscene data).** The perceiver misses 59-70% of visible "
       "landmarks and 66-84% of its claims are wrong; about a quarter of sampled hallucinations (20-28%) survive "
       "re-observation, a depth check and a second model (OWLv2), so they are persistent, not noise.",
    3: "**Supported.** Replacing perception with ground truth changes the action on half the corrected steps "
       "(50% [37%, 64%], 50 steps), but outcomes split evenly: 10 better, 9 worse, 31 no DTG difference.",
    4: "**Supported as stated, with a narrow scope.** The judge is reliable only in binary form (kappa 0.68 vs 0.43 "
       "for 3 classes); 15% of steps are unfaithful; unfaithful forward steps are not less likely to move the agent "
       "closer (45% vs 48%, p=0.88); unfaithfulness shows up as wasted turning instead. One run, 40 episodes. "
       "An alternative judge (Jev) agrees with the hand labels less (binary kappa 0.29, or 0.48 from its "
       "unfaithful score; 3-class 0.16), so the existing judge is kept.",
    5: "**Partly supported.** When the agent reaches the goal area it almost never stops there (qwen3-vl-plus with "
       "ground truth, plain or + collision feedback, val_unseen and multiscene 60/150 steps: 44 stops, 0 within 3 m), "
       "but most episodes never reach it at all "
       "(OSR 5-27%), so 'reach but don't stop' describes the minority that get close, not the typical failure.",
    6: "**Supported.** Re-observation removes 45% of sampled hallucinations but confirms 30%; the zero-shot stop "
       "verifier has recall 1-5% and AUROC below 0.5 and converts at most 1 of 12 arrivals. Decision-doubt does not "
       "help: mode A (every step) keeps 97% of hallucinated citations and lowers OSR (-0.15 [-0.28, -0.03]); mode B "
       "(triggered) changes no navigation metric.",
    7: "**Supported.** The grounding-progress link is strong in the val_unseen building (Spearman -0.41) but the "
       "random-effects pooled estimate across 11 buildings is -0.08 [-0.25, +0.10] with I^2 = 91%, ranging from "
       "-0.42 to +0.51 by building.",
    9: "**Supported as an oracle diagnostic.** Giving qwen3-vl-plus an oracle route direction plus a rule to follow "
       "it raises OSR from 4/44 to 11/44 (McNemar p=0.039) and closes more distance (+0.19 [+0.05, +0.36]), with SR "
       "0/44 -> 3/44 (p=0.25); but it follows turn cues only ~13% of the time, so the gain is capped by cue "
       "compliance, not cue accuracy (~88% agreement with the expert; the base 4B followed it 0-7% in smoke tests).",
    8: "**Supported.** At N=40 per arm a doubling of SR (0.05 -> 0.10) is detected 5% of the time, a tripling 18%, "
       "and a jump to 0.25 only 65%, so SR differences between conditions cannot be resolved at this N.",
}
EXTRA_FLAGS = [
    "C1 includes the legacy run v6_qwen3vlplus_seed100 (val_unseen), which has incomplete step logs (its LSR CI "
    "[0.00, 0.27] reflects that) and is excluded from C7; treat its row with caution.",
    "C2 per-category and per-run perception rates exist only for val_seen/val_unseen (3 runs, pooled categories); "
    "no multiscene perception-error numbers exist, and CIs are n/a (aggregated counts, clustering ignored).",
    "C6 think-twice: 45.0% of the 40 sampled cases are view-dependent. Earlier notes said '~60% of hallucinations "
    "are viewpoint-catchable' -- that is 18/30 after excluding the 10 cases that were real objects just outside "
    "the view. Same data, different denominator; state which one is used.",
    "C6 decision-doubt: one run per mode and an older baseline run; two mode A runs differed (NE 7.73 vs 7.98, "
    "22.0% vs 20.7% revised; only the second is kept), so the OSR drop is suggestive. Mode B fired on 52% of steps, "
    "98% via the instruction-inconsistency signal.",
    "C5 is only partly supported by the numbers (see the Claim 5 sentence).",
    "C4 Jev comparison: 30 steps (kappa CIs roughly +/-0.2, n/a here), and Jev got only the label definitions, "
    "while the existing judge also had general guidance ('do not rationalize'); Jev almost never answers "
    "UNDERDETERMINED (1/30).",
    "C9 is an ORACLE diagnostic (map information a deployed agent would not have), one model (qwen3-vl-plus) at "
    "N=44; the base 4B has smoke tests only (2 episodes). The cue-following/success link is correlational.",
    "C8 power: 0.18 vs 0.19 earlier for 0.05 -> 0.15 is Monte Carlo noise (SE ~0.009 at 2000 simulations); the "
    "earlier simulation was never saved, so this recomputation is now the reference.",
]


def main():
    MD.append("# Numeric summary\n")
    MD.append("Recomputed from result files on branch exp/numeric-summary (read-only). SR = STOP with final DTG <= "
              "3.0 m; OSR = min DTG <= 3.0 m. 95% CIs by episode bootstrap ({} resamples) unless marked n/a. "
              "val_unseen = 1 building; multiscene = 11 buildings. Every number, with N, run ids and source, is in "
              "analysis/numeric_summary.csv.\n".format(B))
    for i, f in enumerate((claim1, claim2, claim3, claim4, claim5, claim6, claim7, claim8, claim9), 1):
        print("...", f.__name__)
        start = len(MD)
        f()
        MD.insert(start + 1, SENTENCES[i] + "\n")  # right under the claim heading
    with open(A("numeric_summary.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(ROWS[0]))
        w.writeheader()
        w.writerows(ROWS)
    flags = [r for r in ROWS if r["flag"]]
    MD.append("## Flags\n")
    MD.append("Values that differ from earlier reported numbers:\n")
    for r in flags:
        MD.append("- {} {} ({}): now {} -- {}".format(r["claim"], r["metric"], r["split"], r["value"], r["flag"]))
    if not flags:
        MD.append("- none (all checked values match within 0.006)")
    MD.append("\nOther flags (scope, provenance, claims the numbers only partly support):\n")
    MD.extend("- " + f for f in EXTRA_FLAGS)
    open(A("numeric_summary.md"), "w").write("\n".join(MD) + "\n")
    print("Wrote analysis/numeric_summary.csv ({} rows) and analysis/numeric_summary.md; flags: {}".format(len(ROWS), len(flags)))


if __name__ == "__main__":
    main()
