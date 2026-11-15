"""
reasoner_dagger_nav.py -- closed-loop navigation: reasoner_dagger (DAgger iteration 1, checkpoint-200) vs
reasoner_ft vs the zero-shot base 4B on the same 44 multiscene episodes (11 buildings): ground-truth
perception, --region-line, --progress-memory, 150 steps, --rotation-break-threshold 13 (same-direction
stop at 13 turns; oscillation guard only on mixed left/right runs of 6). Paired by episode. READ-ONLY.
Per-episode metrics come from reasoner_ft_nav.per_episode (same definitions):
  SR = last action stop AND final DTG <= 3 m;  OSR = min DTG <= 3 m at any step
  spin stop = episode ended by the same-direction (rotation) breaker, i.e. 13 same-direction turns in place
  multi-floor = |goal height - start height| > 1.5 m

  python analysis/reasoner_dagger_nav.py
"""
import csv
import os
import sys

import numpy as np
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import reasoner_ft_nav as N  # noqa: E402

RUNS = {"reasoner_dagger": "v6_reasonerdagger_seed100_percgroundtruth_pm_rg_rb13", **N.RUNS}
ORDER = ["reasoner_dagger", "reasoner_ft", "base_4b"]
OUT_CSV = os.path.join(N._ROOT, "analysis", "reasoner_dagger_nav.csv")
OUT_TXT = os.path.join(N._ROOT, "analysis", "reasoner_dagger_nav_summary.txt")


PLAIN = """
DAgger removed the spin but not the underlying failure. reasoner_ft spun in place in all 44 episodes until
the same-direction breaker stopped it at step 13. reasoner_dagger never spins (0/44). Instead, in 30 of 44
episodes it alternates left and right at the start and the mixed-direction breaker stops it at step 7
(31/44 oscillation stops in total, one at step 71). This is the same missing-heading problem in a different
form: the model still cannot tell from its text input which way to face. In the other 13 episodes it moves
and stops on its own, but only once within 3 m (an SR success at 0.17 m). Its other own stops are 3.4-20 m
from the goal. SR 1/44 and OSR 2/44 are not distinguishable from reasoner_ft (0/44, 0/44) or the base 4B
(2/44, 4/44) at N=44 (all McNemar p >= 0.5). Final distance and fraction closed do not differ either.
Neither fine-tuned model reaches a multi-floor goal except one OSR visit by reasoner_dagger.
This matches the held-out accuracy: checkpoint-200 is below reasoner_ft on both the original val set
(40.6% vs 63.5%) and the DAgger val states (42.9% vs 51.1%), with near-chance turn direction.
"""


def main():
    res = {k: N.per_episode(v) for k, v in RUNS.items()}
    ids = sorted(set.intersection(*(set(r) for r in res.values())))
    E = {k: [res[k][i] for i in ids] for k in ORDER}
    for k in ORDER:
        for x in E[k]:
            x["spin_stop"] = int(x["forced_reason"] == "rotation")
            x["osc_stop"] = int(x["forced_reason"] == "oscillation")
    L = []
    say = lambda s="": (print(s), L.append(s))  # noqa: E731
    say("DAgger vs FINE-TUNED vs BASE 4B REASONER -- closed-loop navigation, {} paired multiscene episodes ({} buildings),".format(
        len(ids), len({x["scene"] for x in E["reasoner_ft"]})))
    say("ground-truth perception, region line, progress memory, {} steps, rotation-break 13 (oscillation guard mixed-only).".format(N.CAP))
    say("reasoner_dagger = DAgger iteration 1, checkpoint-200 (best val loss; chosen by action accuracy on the DAgger val states).")
    say("Parse failures: " + ", ".join("{} {}".format(k, sum(x["parse_fail"] for x in E[k])) for k in ORDER))
    say("\n  {:<26}".format("") + "".join("{:>17}".format(k) for k in ORDER))
    rows = [("spin-stop share", "spin_stop"), ("oscillation-stop share", "osc_stop"), ("forced stop (any breaker)", "forced_stop"),
            ("own (reasoner) stop", "own_stop"), ("stop within 3 m", "stop_within_3m"), ("own stop within 3 m", "own_stop_within_3m"),
            ("SR", "SR"), ("OSR", "OSR"), ("final distance (m)", "NE"), ("fraction closed", "frac_closed"), ("steps used", "steps")]
    for lab, k in rows:
        cnt = k not in ("NE", "frac_closed", "steps")
        say("  {:<26}".format(lab) + "".join(
            "{:>17}".format("{}/{} ({:.0%})".format(sum(x[k] for x in E[m]), len(ids), np.mean([x[k] for x in E[m]])) if cnt
                            else "{:.3f}".format(np.mean([x[k] for x in E[m]]))) for m in ORDER))
    say("\nPAIRED TESTS (reasoner_dagger vs each; McNemar exact for binary, Wilcoxon + episode bootstrap 95% CI for continuous)")
    for other in ("reasoner_ft", "base_4b"):
        say("  vs {}".format(other))
        for lab, k in (("spin stop", "spin_stop"), ("SR", "SR"), ("OSR", "OSR"), ("stop within 3 m", "stop_within_3m")):
            d_only, o_only, p = N.mcnemar([x[k] for x in E["reasoner_dagger"]], [x[k] for x in E[other]])
            say("    {:<20} dagger-only {:2d} / {}-only {:2d}  p={:.3g}".format(lab, d_only, other, o_only, p))
        for lab, k in (("final distance (m)", "NE"), ("fraction closed", "frac_closed"), ("steps used", "steps")):
            a, b = np.array([x[k] for x in E["reasoner_dagger"]]), np.array([x[k] for x in E[other]])
            dd = a - b
            w = stats.wilcoxon(a, b).pvalue if np.any(dd != 0) else 1.0
            say("    {:<20} diff (dagger - {}) {:+.3f} [{:+.3f}, {:+.3f}]  Wilcoxon p={:.3g}".format(lab, other, dd.mean(), *N.boot_diff(dd), w))
    say("\nMULTI-FLOOR vs SINGLE-FLOOR")
    for mf, lab in ((1, "multi-floor"), (0, "single-floor")):
        sel = [i for i, x in enumerate(E["reasoner_ft"]) if x["multi_floor"] == mf]
        say("  {:<13} n={:2d}  ".format(lab, len(sel)) + " | ".join(
            "{} SR {:.3f} OSR {:.3f} NE {:.2f} spin {}".format(m, np.mean([E[m][i]["SR"] for i in sel]), np.mean([E[m][i]["OSR"] for i in sel]),
                                                          np.mean([E[m][i]["NE"] for i in sel]), sum(E[m][i]["spin_stop"] for i in sel)) for m in ORDER))
    say("\nPLAIN LANGUAGE")
    for line in PLAIN.strip("\n").split("\n"):
        say(line)
    with open(OUT_CSV, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["model"] + list(E["reasoner_ft"][0]))
        w.writeheader()
        for m in ORDER:
            for x in E[m]:
                w.writerow(dict(model=m, **x))
    open(OUT_TXT, "w").write("\n".join(L) + "\n")
    print("\nWrote {}\nWrote {}".format(OUT_CSV, OUT_TXT))


if __name__ == "__main__":
    main()
