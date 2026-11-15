"""
decision_doubt.py -- decision-doubt modes A and B vs the V6 baseline (val_unseen, 40 episodes, paired by episode).
READ-ONLY (no API). SR = STOP with final DTG <= 3.0 m (metrics.r2r_success), not success_plan; OSR = min DTG <= 3.0 m.

  python analysis/decision_doubt.py   -> analysis/decision_doubt_summary.txt, analysis/decision_doubt.csv
"""
import csv
import os
import sys

import numpy as np

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(_ROOT, "src"))
from vln_grounding import metrics as M  # noqa: E402

SPLIT, R, NB, SEED = "val_unseen", M.SUCCESS_RADIUS, 10000, 42
BASE = "v6_qwen3vlplus_seed100_percqwen3vlflash"
RUNS = {"A": BASE + "_ddA", "B": BASE + "_ddB"}
OUT_TXT = os.path.join(_ROOT, "analysis", "decision_doubt_summary.txt")
OUT_CSV = os.path.join(_ROOT, "analysis", "decision_doubt.csv")


def load(run):
    d = os.path.join(_ROOT, "outputs", run, SPLIT)
    eps = {str(e["episode_id"]): e for e in M.load_jsonl(os.path.join(d, "traces_episodes.jsonl"))}
    f = os.path.join(d, "traces.jsonl")
    steps = M.load_steps(f if os.path.exists(f) else os.path.join(d, "traces.json"))
    return eps, [s for s in steps if str(s["episode_id"]) in eps]  # finished episodes only


def outcome(e):
    dtg = [s["distance_to_goal"] for s in e["steps"]] + [e["metrics"]["distance_to_goal"]]
    return {"SR": M.r2r_success(e), "OSR": float(min(dtg) <= R), "NE": dtg[-1], "stop": float(e["steps"][-1]["action"] == "stop")}


def boot(d):
    d = np.asarray(d, float)
    idx = np.random.default_rng(SEED).integers(0, len(d), (NB, len(d)))
    return np.percentile(d[idx].mean(axis=1), [2.5, 97.5])


def names(trace, canon):
    return {canon.get(str(ev.get("landmark", "")).strip().lower(), str(ev.get("landmark", "")).strip().lower())
            for ev in ((trace or {}).get("evidence") or []) if isinstance(ev, dict) and ev.get("landmark")}


def step_stats(eps, steps):
    dtg = {(str(e["episode_id"]), s["step"]): s["distance_to_goal"] for e in eps.values() for s in e["steps"]}
    fin = {str(k): e["metrics"]["distance_to_goal"] for k, e in eps.items()}
    nxt = lambda eid, t: dtg.get((eid, t + 1), fin[eid])  # noqa: E731  (DTG is logged before the action)
    n = trig = chg = red = inc = 0
    hall_kept = hall_drop = 0
    for s in steps:
        n += 1
        p = s.get("perceiver") or {}
        dd = p.get("decision_doubt")
        if not dd or not dd["triggered"]:
            continue  # loop-breaker steps have no perceiver block -> counted in n, never triggered
        trig += 1
        if dd["changed"]:
            chg += 1
            eid = str(s["episode_id"])
            delta = nxt(eid, s["step_id"]) - dtg[(eid, s["step_id"])]
            red += delta < -0.01
            inc += delta > 0.01
        # hallucinated = cited before doubt, perceived, and absent from the GT semantic mask (psr_detail)
        canon = {str(lm.get("raw_name", "")).strip().lower(): str(lm.get("canonical_name", "")).strip().lower()
                 for lm in p.get("landmarks") or []}
        present = {}
        for x in p.get("psr_detail") or []:
            k = str(x["canonical_name"]).strip().lower()
            present[k] = present.get(k, False) or bool(x["present"])
        after = names(s.get("trace"), canon)
        for nm in names(dd.get("original_trace"), canon):
            if nm in present and not present[nm]:
                if nm in after:
                    hall_kept += 1
                else:
                    hall_drop += 1
    return {"steps": n, "triggered": trig, "changed": chg, "changed_reduced_dtg": red, "changed_increased_dtg": inc,
            "changed_unchanged_dtg": chg - red - inc, "hallucinated_cited": hall_kept + hall_drop,
            "hallucinated_dropped": hall_drop, "hallucinated_kept": hall_kept}


def pct(a, b):
    return a / b if b else float("nan")


def main():
    beps, _ = load(BASE)
    base = {k: outcome(e) for k, e in beps.items()}
    L, rows = [], []
    L.append("DECISION DOUBT vs V6 baseline ({}; qwen3-vl-flash perceiver, qwen3-vl-plus reasoner, seed 100, "
             "--no-thinking, 60 steps). SR = stop within {} m. CIs: paired episode bootstrap, {} resamples, seed {}.".format(
                 SPLIT, R, NB, SEED))
    for mode, run in RUNS.items():
        eps, steps = load(run)
        ids = sorted(set(eps) & set(base))
        assert len(ids) == len(eps), "episodes missing from the baseline"
        st = step_stats(eps, steps)
        L.append("\nMode {} ({}), {} paired episodes, {} steps".format(mode, run, len(ids), st["steps"]))
        L.append("  doubt triggered      {:5.1%} of steps ({}/{})".format(pct(st["triggered"], st["steps"]), st["triggered"], st["steps"]))
        L.append("  action changed       {:5.1%} of steps ({}/{}); {:.1%} of triggered".format(
            pct(st["changed"], st["steps"]), st["changed"], st["steps"], pct(st["changed"], st["triggered"])))
        L.append("  changed actions      reduced DTG {:.1%}, increased {:.1%}, unchanged (turns/blocked) {:.1%}  (n={})".format(
            pct(st["changed_reduced_dtg"], st["changed"]), pct(st["changed_increased_dtg"], st["changed"]),
            pct(st["changed_unchanged_dtg"], st["changed"]), st["changed"]))
        L.append("  hallucinated cited   dropped after doubt {:.1%}, kept {:.1%}  (n={} landmark citations on triggered steps)".format(
            pct(st["hallucinated_dropped"], st["hallucinated_cited"]), pct(st["hallucinated_kept"], st["hallucinated_cited"]),
            st["hallucinated_cited"]))
        rows += [{"mode": mode, "metric": k, "value": v, "baseline": "", "diff": "", "ci_low": "", "ci_high": "",
                  "n": st["steps"], "run_id": run} for k, v in st.items()]
        L.append("  {:<6}{:>9}{:>10}{:>10}   95% CI".format("", "doubt", "baseline", "diff"))
        oc = {k: outcome(e) for k, e in eps.items()}
        for k in ("SR", "OSR", "NE", "stop"):
            a, b = np.array([oc[i][k] for i in ids]), np.array([base[i][k] for i in ids])
            lo, hi = boot(a - b)
            L.append("  {:<6}{:>9.3f}{:>10.3f}{:>+10.3f}   [{:+.3f}, {:+.3f}]".format(k, a.mean(), b.mean(), (a - b).mean(), lo, hi))
            rows.append({"mode": mode, "metric": k, "value": round(a.mean(), 4), "baseline": round(b.mean(), 4),
                         "diff": round((a - b).mean(), 4), "ci_low": round(lo, 4), "ci_high": round(hi, 4),
                         "n": len(ids), "run_id": run})
    L.append("\nNotes: 'changed' DTG effect is the executed revised action's own effect (DTG logged before each action); "
             "turns never change DTG. Hallucinated = landmark cited before doubt that the perceiver listed but the GT "
             "semantic mask does not contain (psr_detail); cited names not in the perceiver list are not counted. "
             "stop = episode ended with a stop action (incl. loop-breaker stops).")
    text = "\n".join(L) + "\n"
    print(text)
    open(OUT_TXT, "w").write(text)
    with open(OUT_CSV, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print("Wrote {}\nWrote {}".format(OUT_TXT, OUT_CSV))


if __name__ == "__main__":
    main()
