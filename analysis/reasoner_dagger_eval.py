"""
reasoner_dagger_eval.py -- held-out action accuracy of the DAgger reasoner checkpoints vs reasoner_ft and
the base 4B, on two val sets:
  original : data/reasoner_sft/val.jsonl (695; = the first 695 lines of data/reasoner_dagger/val.jsonl),
             comparable with the reasoner_ft numbers in analysis/reasoner_ft_accuracy.txt
  dagger   : the 929 DAgger val states (17 held-out DAgger episodes; lines 696+ of data/reasoner_dagger/val.jsonl)
Same querying, parsing and cache as analysis/reasoner_ft_eval.py (temperature 0, max_tokens 600), 4 workers.

  python analysis/reasoner_dagger_eval.py
"""
import json
import os
import sys

import numpy as np
from scipy.stats import binomtest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import reasoner_ft_eval as R  # noqa: E402

R.WORKERS = 4
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DAG_VAL = os.path.join(ROOT, "data", "reasoner_dagger", "val.jsonl")
OUT_TXT = os.path.join(ROOT, "analysis", "reasoner_dagger_accuracy.txt")
SETS = {"original": ["reasoner_dagger", "reasoner_dagger_last", "reasoner_ft", "qwen-vl-4b-base"],
        "dagger": ["reasoner_dagger", "reasoner_dagger_last", "reasoner_ft", "qwen-vl-4b-base"]}


def load(which):
    orig = [json.loads(l)["messages"] for l in open(R.VAL, encoding="utf-8")]
    allv = [json.loads(l)["messages"] for l in open(DAG_VAL, encoding="utf-8")]
    assert allv[:len(orig)] == orig, "dagger val does not start with the original val"
    return orig if which == "original" else allv[len(orig):]


def main():
    L = []
    say = lambda s="": (print(s), L.append(s))  # noqa: E731
    say("DAgger REASONER ACTION ACCURACY (held out by episode; temperature 0, max_tokens 600, wenxiao).")
    say("reasoner_dagger = checkpoint-200 (best val loss), reasoner_dagger_last = checkpoint-1842.")
    for which, models in SETS.items():
        say("\n" + "=" * 100)
        say("VAL SET: {} ({})".format(which, "original SFT val, 695 expert-route examples -- comparable with reasoner_ft"
                                      if which == "original" else "929 DAgger val states from 17 held-out episodes"))
        R.load_val = lambda which=which: load(which)
        res = {m: R.run(m) for m in models}
        for m in models:
            R.report(m, res[m], say)
        say("\n  paired McNemar exact vs reasoner_ft (model-only right / ft-only right):")
        cf = [g == p for g, p, _ in res["reasoner_ft"]]
        for m in models:
            if m == "reasoner_ft":
                continue
            c = [g == p for g, p, _ in res[m]]
            a = sum(x and not y for x, y in zip(c, cf))
            b = sum(y and not x for x, y in zip(c, cf))
            say("    {:<22} acc {:.1%} vs {:.1%}   {}/{}  p={:.3g}".format(
                m, np.mean(c), np.mean(cf), a, b, binomtest(b, a + b, 0.5).pvalue if a + b else 1.0))
    open(OUT_TXT, "w").write("\n".join(L) + "\n")
    print("\nWrote " + OUT_TXT)


if __name__ == "__main__":
    main()
