"""
grounding_progress.py -- does GROUNDING relate to PROGRESS toward the goal, in
distance and in steps? READ-ONLY over existing V6 val_unseen traces; no API calls.
CORRELATIONAL, not causal.

Runs: complete V6 val_unseen runs with the qwen3-vl-plus reasoner, perceivers
flash / 4b / 8b / plus / 30b-a3b (40 episodes each). Excluded: smoke runs (N<30)
and the legacy flash run v6_qwen3vlplus_seed100 (incomplete step logs).
NOTE: all 40 standard val_unseen episodes are ONE scene (x8F5xyUWy9e).

Grounding per step = number of perceiver landmarks the semantic mask confirms
(psr_detail.present: compute_psr, 0.5% threshold, 21-category allow_list);
grounded = at least one. DTG is logged pre-action, so DTG change over step t is
DTG[t+1] - DTG[t] (the final DTG after the last step).

  python analysis/grounding_progress.py --selfcheck   # log-rank + Cox on synthetic data
  python analysis/grounding_progress.py
"""
import argparse
import csv
import os
import sys

import numpy as np
from scipy import stats

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(_ROOT, "src"))
from vln_grounding import metrics as M  # noqa: E402

# complete qwen3-vl-plus V6 runs per split (multiscene: qwen3vl4b has no episode file -> excluded;
# ground-truth runs excluded: their grounding is perfect by construction)
RUNS_BY_SPLIT = {
    "val_unseen": {"flash": "qwen3vlflash", "4b": "qwen3vl4b", "8b": "qwen3vl8b",
                   "plus": "qwen3vlplus", "30b": "qwen3vl30ba3b"},
    "val_unseen_multiscene": {"flash": "qwen3vlflash", "4b-base": "qwenvl4bbase",
                              "4b-ft": "qwenvl4bft", "4b-r2r-ft": "qwenvl4br2rft"},
}
FAITH_RUN = "flash"  # the only qwen3-vl-plus V6 run with judge labels
LABELS_CSV = os.path.join(_ROOT, "analysis", "faithfulness_labels.csv")
def out_paths(split):
    sfx = "" if split == "val_unseen" else "_" + split
    return (os.path.join(_ROOT, "analysis", "grounding_progress{}.csv".format(sfx)),
            os.path.join(_ROOT, "analysis", "grounding_progress_summary{}.txt".format(sfx)))
R, CAP, N_BOOT = M.SUCCESS_RADIUS, 60, 2000
TURNS = ("turn_left", "turn_right")


# --------------------------------------------------------------------------- #
# data
# --------------------------------------------------------------------------- #
def load_labels():
    lab = {}
    for r in csv.DictReader(open(LABELS_CSV, encoding="utf-8")):
        if r["run_id"].endswith("percqwen3vlflash") and r["run_id"].startswith("v6_qwen3vlplus") \
                and not r["judge_justification"].startswith("judge_parse_failed"):
            lab[(r["episode_id"], int(r["step_id"]))] = int(r["unfaithful"])  # later valid row wins
    return lab


def load_all(split="val_unseen"):
    labels = load_labels() if split == "val_unseen" else {}  # judge labels exist for val_unseen flash only
    episodes, steprows = [], []
    for run, perc in RUNS_BY_SPLIT[split].items():
        d = os.path.join(_ROOT, "outputs", "v6_qwen3vlplus_seed100_perc{}".format(perc), split)
        eps = M.load_jsonl(os.path.join(d, "traces_episodes.jsonl"))
        tr = {(str(s["episode_id"]), s["step_id"]): s
              for s in M.load_steps(M.traces_for(os.path.join(d, "traces_episodes.jsonl")))}
        assert len(eps) >= 30, run
        for e in eps:
            eid = str(e["episode_id"])
            st = e["steps"]
            dtg = [s["distance_to_goal"] for s in st] + [e["metrics"]["distance_to_goal"]]
            g = [sum(bool(x.get("present")) for x in ((tr[(eid, s["step"])].get("perceiver") or {})
                     .get("psr_detail") or [])) for s in st]
            acts = [s["action"] for s in st]
            for t, s in enumerate(st):
                steprows.append({"run": run, "ep": run + "/" + eid, "t": t, "g": g[t], "a": acts[t],
                                 "d": dtg, "unf": labels.get((eid, s["step"])) if run == FAITH_RUN else None})
            reach = next((t for t, x in enumerate(dtg) if x <= R), None)
            turn_run = 0
            i = 0
            while i < len(acts):  # steps inside runs of >= 4 consecutive turns (either direction)
                j = i
                while j < len(acts) and acts[j] in TURNS:
                    j += 1
                if j - i >= 4:
                    turn_run += j - i
                i = max(j, i + 1)
            osc = sum(1 for a, b in zip(acts, acts[1:]) if {a, b} == set(TURNS))
            unf = [labels[(eid, s["step"])] for s in st if (eid, s["step"]) in labels] if run == FAITH_RUN else []
            geo = e["geodesic_distance"]
            episodes.append({
                "run": run, "episode_id": eid, "scene": e["scene_id"].split("/")[-1].split(".")[0],
                "n_steps": len(st), "start_dtg": round(geo, 3),
                "grounded_frac": round(float(np.mean([x > 0 for x in g])), 4),
                "mean_grounded": round(float(np.mean(g)), 3),
                "unfaithful_frac": round(float(np.mean(unf)), 4) if unf else None,
                "NE": round(dtg[-1], 3), "frac_closed": round((geo - dtg[-1]) / geo, 4),
                "OSR": int(reach is not None), "SR": int(M.r2r_success(e)),
                "SPL": M.r2r_success(e) * geo / max(M.path_length(e), geo),
                "t_reach": reach if reach is not None else CAP, "event": int(reach is not None),
                "turn_run_steps": turn_run, "oscillations": osc})
    return episodes, steprows


# --------------------------------------------------------------------------- #
# stats helpers (cluster = episode)
# --------------------------------------------------------------------------- #
def cluster_boot(rows, stat, key="ep", seed=0):
    by = {}
    for r in rows:
        by.setdefault(r[key], []).append(r)
    ks = list(by)
    rng, vals = np.random.default_rng(seed), []
    for _ in range(N_BOOT):
        v = stat([r for k in rng.choice(ks, len(ks)) for r in by[k]])
        if v is not None and np.isfinite(v):
            vals.append(v)
    return tuple(np.percentile(vals, [2.5, 97.5])) if vals else (np.nan, np.nan)


def spearman(rows, x, y):
    xs, ys = [r[x] for r in rows], [r[y] for r in rows]
    return stats.spearmanr(xs, ys).statistic if len(set(xs)) > 1 and len(set(ys)) > 1 else None


def demeaned_slope(rows, x, y):
    """Within-episode (fixed-effects) slope of y on x."""
    by = {}
    for r in rows:
        by.setdefault(r["ep"], []).append(r)
    num = den = 0.0
    for rs in by.values():
        xs = np.array([r[x] for r in rs], float)
        ys = np.array([r[y] for r in rs], float)
        xd, yd = xs - xs.mean(), ys - ys.mean()
        num += float(xd @ yd)
        den += float(xd @ xd)
    return num / den if den else None


def ols_coef(X, y):
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    return beta


def logrank(t, e, grp):
    """Two-group log-rank test. Returns (chi2, p)."""
    t, e, grp = map(np.asarray, (t, e, grp))
    o_minus_e = var = 0.0
    for tt in np.unique(t[e == 1]):
        at = t >= tt
        n, n1 = at.sum(), (at & (grp == 1)).sum()
        d = ((t == tt) & (e == 1)).sum()
        d1 = ((t == tt) & (e == 1) & (grp == 1)).sum()
        o_minus_e += d1 - d * n1 / n
        if n > 1:
            var += d * (n1 / n) * (1 - n1 / n) * (n - d) / (n - 1)
    chi2 = o_minus_e ** 2 / var if var else 0.0
    return chi2, stats.chi2.sf(chi2, 1)


def cox(t, e, X, strata, iters=50):
    """Stratified Cox PH, Breslow ties, Newton-Raphson. Returns (beta, se, converged)."""
    t, e, X, strata = np.asarray(t, float), np.asarray(e, int), np.asarray(X, float), np.asarray(strata)
    p = X.shape[1]
    beta = np.zeros(p)
    for _ in range(iters):
        grad, hess = np.zeros(p), np.zeros((p, p))
        for s in np.unique(strata):
            m = strata == s
            ts, es, Xs = t[m], e[m], X[m]
            w = np.exp(Xs @ beta)
            for tt in np.unique(ts[es == 1]):
                risk = ts >= tt
                ev = (ts == tt) & (es == 1)
                d = ev.sum()
                s0 = w[risk].sum()
                s1 = (w[risk, None] * Xs[risk]).sum(0)
                s2 = (w[risk, None, None] * Xs[risk, :, None] * Xs[risk, None, :]).sum(0)
                grad += Xs[ev].sum(0) - d * s1 / s0
                hess -= d * (s2 / s0 - np.outer(s1, s1) / s0 ** 2)
        try:
            step = np.linalg.solve(hess, grad)
        except np.linalg.LinAlgError:
            return beta, np.full(p, np.nan), False
        beta = beta - step
        if np.max(np.abs(step)) < 1e-8:
            se = np.sqrt(np.diag(np.linalg.inv(-hess)))
            return beta, se, bool(np.all(np.abs(beta) < 20))
    return beta, np.full(p, np.nan), False


def selfcheck():
    rng = np.random.default_rng(1)
    n = 4000
    x = rng.normal(size=n)
    g = rng.integers(0, 2, n)
    true = np.array([0.7, -0.4])
    tt = rng.exponential(1 / np.exp(0.7 * g - 0.4 * x))
    cens = rng.exponential(2.0, n)
    t, e = np.minimum(tt, cens), (tt <= cens).astype(int)
    beta, se, ok = cox(t, e, np.c_[g, x], np.zeros(n))
    assert ok and np.all(np.abs(beta - true) < 4 * se), (beta, se)
    chi2, p = logrank(t, e, g)
    assert p < 1e-6, p
    _, p0 = logrank(t, e, rng.integers(0, 2, n))  # random groups: no effect
    assert p0 > 0.001, p0
    print("selfcheck ok: Cox beta {} (true {}), se {}; log-rank p {:.2g} (real) / {:.2g} (random)".format(
        np.round(beta, 3), true, np.round(se, 3), p, p0))


# --------------------------------------------------------------------------- #
# analyses
# --------------------------------------------------------------------------- #
def step_level(steprows, say, runs):
    fwd = [dict(r, dd=r["d"][r["t"] + 1] - r["d"][r["t"]]) for r in steprows if r["a"] == "move_forward"]
    for tag, sub in [("pooled", fwd)] + [(k, [r for r in fwd if r["run"] == k]) for k in runs]:
        rho = spearman(sub, "g", "dd")
        slope = demeaned_slope(sub, "g", "dd")
        say("  {:<7} forward steps N={:5d} ({} eps)  A1 Spearman(grounded count, DTG change) {:+.3f} "
            "[{:+.3f}, {:+.3f}]   A3 within-episode slope {:+.4f} m per landmark [{:+.4f}, {:+.4f}]".format(
                tag, len(sub), len({r["ep"] for r in sub}), rho, *cluster_boot(sub, lambda s: spearman(s, "g", "dd")),
                slope, *cluster_boot(sub, lambda s: demeaned_slope(s, "g", "dd"))))
        if tag == "pooled":
            say("  (negative = more grounded landmarks go with DTG DECREASING, i.e. progress)")
    say("  A2 look-ahead, ALL actions (grounding at t vs DTG[t+k] - DTG[t]), pooled:")
    for k in (3, 5):
        rows = [dict(r, dk=r["d"][r["t"] + k] - r["d"][r["t"]]) for r in steprows if r["t"] + k < len(r["d"])]
        say("    k={}  N={:5d}  Spearman {:+.3f} [{:+.3f}, {:+.3f}]   within-episode slope {:+.4f} [{:+.4f}, {:+.4f}]".format(
            k, len(rows), spearman(rows, "g", "dk"), *cluster_boot(rows, lambda s: spearman(s, "g", "dk")),
            demeaned_slope(rows, "g", "dk"), *cluster_boot(rows, lambda s: demeaned_slope(s, "g", "dk"))))


def split_groups(eps, score, frac):
    """High/low within each run: median split (frac=None) or top/bottom tercile."""
    out = []
    for run in sorted({e["run"] for e in eps}):
        rs = [e for e in eps if e["run"] == run and e[score] is not None]
        v = np.array([e[score] for e in rs])
        if frac is None:
            med = np.median(v)
            out += [dict(e, hi=int(e[score] > med)) for e in rs]
        else:
            lo, hi = np.quantile(v, [frac, 1 - frac])
            out += [dict(e, hi=int(e[score] >= hi)) for e in rs if e[score] >= hi or e[score] <= lo]
    return out


def diff_ci(a, b, seed=0):
    a, b = np.asarray(a, float), np.asarray(b, float)
    rng = np.random.default_rng(seed)
    d = [rng.choice(a, len(a)).mean() - rng.choice(b, len(b)).mean() for _ in range(N_BOOT)]
    return a.mean() - b.mean(), *np.percentile(d, [2.5, 97.5])


def episode_level(eps, score, label, say, secondary=True):
    """B + C for one episode score; 'hi' = above the within-run median."""
    for split_name, frac in [("MEDIAN split (primary)", None)] + ([("top vs bottom TERCILE (secondary)", 1 / 3)]
                                                                 if secondary else []):
        g = split_groups(eps, score, frac)
        hi, lo = [e for e in g if e["hi"]], [e for e in g if not e["hi"]]
        say("  {} -- high {} N={} vs low N={} (split within each run)".format(split_name, label, len(hi), len(lo)))
        for k in ("NE", "frac_closed", "OSR", "SR", "SPL", "n_steps", "turn_run_steps", "oscillations"):
            a, b = [e[k] for e in hi], [e[k] for e in lo]
            d, l_, h_ = diff_ci(a, b)
            p = (stats.fisher_exact([[sum(a), len(a) - sum(a)], [sum(b), len(b) - sum(b)]])[1] if k in ("OSR", "SR")
                 else stats.mannwhitneyu(a, b).pvalue if len(set(a + b)) > 1 else 1.0)
            say("    {:<15} high {:8.3f}  low {:8.3f}  diff {:+.3f} [{:+.3f}, {:+.3f}]  p={:.3g}".format(
                k, np.mean(a), np.mean(b), d, l_, h_, p))
        if frac is None:
            t = [e["t_reach"] for e in g]
            ev = [e["event"] for e in g]
            chi2, p = logrank(t, ev, [e["hi"] for e in g])
            runs = sorted({e["run"] for e in g})
            beta, se, ok = cox(t, ev, [[e["hi"], e["start_dtg"]] for e in g], [e["run"] for e in g])
            say("    C1 steps to first reach {} m (censored at {}): events high {} / low {}; log-rank chi2 {:.2f} "
                "p={:.3g}".format(R, CAP, sum(e["event"] for e in hi), sum(e["event"] for e in lo), chi2, p))
            say("       Cox (stratified by run, + start DTG): HR(high vs low) {:.2f} [{:.2f}, {:.2f}]{}; "
                "HR per m start DTG {:.2f}".format(np.exp(beta[0]), np.exp(beta[0] - 1.96 * se[0]),
                                                   np.exp(beta[0] + 1.96 * se[0]), "" if ok else " (NOT CONVERGED)",
                                                   np.exp(beta[1])))
    # regression with start DTG (+ run dummies), continuous score
    rs = [e for e in eps if e[score] is not None]
    runs = sorted({e["run"] for e in rs})

    def coef(sub, y):
        X = np.array([[1.0, e[score], e["start_dtg"]] + [float(e["run"] == r) for r in runs[1:]] for e in sub])
        return ols_coef(X, np.array([e[y] for e in sub], float))[1]
    for y in ("NE", "frac_closed", "OSR"):
        say("    B regression {:<11} ~ {} + start DTG{}: coef {:+.3f} [{:+.3f}, {:+.3f}] per unit of {}".format(
            y, score, " + run" if len(runs) > 1 else "", coef(rs, y),
            *cluster_boot([dict(e, ep=e["run"] + e["episode_id"]) for e in rs], lambda s: coef(s, y)), score))
    rho = stats.spearmanr([e[score] for e in rs], [e["n_steps"] for e in rs]).statistic
    say("    Spearman({}, episode length) {:+.3f} [{:+.3f}, {:+.3f}]".format(
        score, rho, *cluster_boot([dict(e, ep=e["run"] + e["episode_id"]) for e in rs],
                                  lambda s: stats.spearmanr([e[score] for e in s], [e["n_steps"] for e in s]).statistic)))


def main(split="val_unseen"):
    eps, steprows = load_all(split)
    lines = []
    say = lambda s="": (print(s), lines.append(s))  # noqa: E731
    runs = list(RUNS_BY_SPLIT[split])
    say("GROUNDING vs PROGRESS -- V6, qwen3-vl-plus reasoner, {}, perceivers {}".format(split, ", ".join(runs)))
    scenes = sorted({e["scene"] for e in eps})
    say("CORRELATIONAL, NOT CAUSAL. N = {} episodes, {} steps, {} scene(s). Excluded: smoke runs, legacy flash "
        "run v6_qwen3vlplus_seed100, incomplete runs, ground-truth-perception runs.".format(
            len(eps), len(steprows), len(scenes)))
    say("Grounding = landmarks confirmed by the semantic mask (0.5%, 21 categories). 95% CIs by resampling "
        "episodes. Median/tercile splits were fixed in advance and are made within each run.")
    for k in runs:
        er = [e for e in eps if e["run"] == k]
        say("  {:<6} episodes {}  steps {}  grounded-step fraction {:.3f}  SR {:.3f}  OSR {:.3f}".format(
            k, len(er), sum(e["n_steps"] for e in er), np.mean([e["grounded_frac"] for e in er]),
            np.mean([e["SR"] for e in er]), np.mean([e["OSR"] for e in er])))

    say("\n=== A. Distance, step level (A1 + A3 per run = E. robustness) ===")
    step_level(steprows, say, runs)

    say("\n=== B + C. Episode level: grounded-step fraction ===")
    episode_level(eps, "grounded_frac", "grounding", say)
    for k in runs:  # per-run primary split, brief
        say("  per run {}:".format(k))
        er = [e for e in eps if e["run"] == k]
        g = split_groups(er, "grounded_frac", None)
        hi, lo = [e for e in g if e["hi"]], [e for e in g if not e["hi"]]
        say("    NE diff {:+.2f} [{:+.2f}, {:+.2f}]   frac_closed diff {:+.3f} [{:+.3f}, {:+.3f}]   OSR high {}/{} vs low {}/{}".format(
            *diff_ci([e["NE"] for e in hi], [e["NE"] for e in lo]),
            *diff_ci([e["frac_closed"] for e in hi], [e["frac_closed"] for e in lo]),
            sum(e["OSR"] for e in hi), len(hi), sum(e["OSR"] for e in lo), len(lo)))

    say("\n=== D. Episode level: reasoning faithfulness (judge, binary UNFAITHFUL vs not, kappa 0.68) ===")
    if any(e["unfaithful_frac"] is not None for e in eps):
        say("  Only the {} run has judge labels; 'high' = MORE unfaithful steps.".format(FAITH_RUN))
        episode_level([e for e in eps if e["run"] == FAITH_RUN], "unfaithful_frac", "unfaithfulness", say)
    else:
        say("  Not available for {}: no judge labels (labelling needs new judge API calls).".format(split))

    say("\nPLAIN LANGUAGE: written after reviewing the numbers above.")
    out_csv, out_txt = out_paths(split)
    with open(out_csv, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(eps[0]))
        w.writeheader()
        w.writerows(eps)
    open(out_txt, "w").write("\n".join(lines) + "\n")
    print("\nWrote {}\nWrote {}".format(out_csv, out_txt))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--selfcheck", action="store_true")
    ap.add_argument("--split", choices=list(RUNS_BY_SPLIT), default="val_unseen")
    a = ap.parse_args()
    selfcheck() if a.selfcheck else main(a.split)
