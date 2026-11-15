"""
dagger_checkpoint_compare.py -- reasoner_dagger (checkpoint-200) vs reasoner_dagger_last (checkpoint-1842),
with reasoner_ft and the base 4B for reference, on three state sets, from the cached responses only (no API):
  original val (695), DAgger val (929)  -- see analysis/reasoner_dagger_eval.py
  open-loop eval-building states (4,655) -- see analysis/openloop_eval.py
Metrics: action accuracy; turn-direction accuracy = among states where the expert says turn AND the model
says turn, the share with the same direction (chance = 50%); turn->forward = share of expert-turn states
where the model says move_forward. Paired McNemar (ckpt-1842 vs ckpt-200) on accuracy and on turn direction
(over states where both models say a turn). Open-loop: building-clustered bootstrap CI on the difference.

  python analysis/dagger_checkpoint_compare.py
"""
import json
import os
import sys
from collections import defaultdict

import numpy as np
from scipy.stats import binomtest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import openloop_eval as OL  # noqa: E402
import reasoner_dagger_eval as DV  # noqa: E402
from vln_grounding.vlm_client import _extract_json, normalise_action  # noqa: E402

MODELS = ["reasoner_dagger", "reasoner_dagger_last", "reasoner_ft", "qwen-vl-4b-base"]
TURNS = ("turn_left", "turn_right")
OUT_TXT = os.path.join(OL._ROOT, "analysis", "dagger_checkpoint_compare.txt")


def parse(raw):
    obj = _extract_json(raw) or {}
    act, ok = normalise_action(obj.get("action"))
    return act if ok and obj.get("action") else "INVALID"


def rows_for(msgs_list, golds, scenes=None):
    caches = {m: OL.load_cache(m) for m in MODELS}
    rows = []
    for i, (msgs, g) in enumerate(zip(msgs_list, golds)):
        h = OL.key(msgs)
        r = {"expert": g, "scene": scenes[i] if scenes else None}
        for m in MODELS:
            assert h in caches[m], ("uncached", m)
            r[m] = parse(caches[m][h])
        rows.append(r)
    return rows


def acc(rs, m):
    return np.mean([r[m] == r["expert"] for r in rs])


def turn_dir(rs, m):
    t = [r for r in rs if r["expert"] in TURNS and r[m] in TURNS]
    return (np.mean([r[m] == r["expert"] for r in t]) if t else np.nan), len(t)


def turn_fwd(rs, m):
    t = [r for r in rs if r["expert"] in TURNS]
    return np.mean([r[m] == "move_forward" for r in t]) if t else np.nan


def mcn(a, b):
    x = sum(p and not q for p, q in zip(a, b))
    y = sum(q and not p for p, q in zip(a, b))
    return x, y, (binomtest(y, x + y, 0.5).pvalue if x + y else 1.0)


def clustered(rs, fn, B=2000):
    by = defaultdict(list)
    for r in rs:
        by[r["scene"]].append(r)
    sc, rng, d = sorted(by), np.random.default_rng(0), []
    for _ in range(B):
        s = [r for k in rng.choice(sc, len(sc)) for r in by[k]]
        d.append(fn(s, "reasoner_dagger_last") - fn(s, "reasoner_dagger"))
    return np.nanpercentile(d, [2.5, 97.5])


def main():
    L = []
    say = lambda s="": (print(s), L.append(s))  # noqa: E731
    say("DAgger CHECKPOINT COMPARISON -- ckpt-200 (reasoner_dagger, best val loss) vs ckpt-1842 (reasoner_dagger_last),")
    say("both trained from the base 4B on original + DAgger data; reasoner_ft and base for reference. Cached responses only.")
    sets = []
    for which in ("original", "dagger"):
        ms = DV.load(which)
        sets.append(("{} val ({})".format(which, len(ms)), rows_for(ms, [json.loads(m[2]["content"])["action"] for m in ms])))
    xs = [x for x in OL.load_states() if x["expert"] is not None]
    sets.append(("open-loop eval states ({})".format(len(xs)), rows_for([x["messages"] for x in xs], [x["expert"] for x in xs],
                                                                       [x["scene"] for x in xs])))
    for name, rs in sets:
        say("\n" + name + "  | expert labels " + str({a: sum(r["expert"] == a for r in rs) for a in OL.ACTIONS}))
        say("  {:<22} {:>9} {:>26} {:>15}".format("model", "accuracy", "turn-direction acc (n)", "turn->forward"))
        for m in MODELS:
            td, n = turn_dir(rs, m)
            say("  {:<22} {:>9.3f} {:>18.3f} ({:>5}) {:>15.3f}".format(m, acc(rs, m), td, n, turn_fwd(rs, m)))
        a = mcn([r["reasoner_dagger_last"] == r["expert"] for r in rs], [r["reasoner_dagger"] == r["expert"] for r in rs])
        both = [r for r in rs if r["expert"] in TURNS and r["reasoner_dagger"] in TURNS and r["reasoner_dagger_last"] in TURNS]
        t = mcn([r["reasoner_dagger_last"] == r["expert"] for r in both], [r["reasoner_dagger"] == r["expert"] for r in both])
        say("  ckpt-1842 vs ckpt-200: accuracy {:+.3f}  McNemar 1842-only {} / 200-only {} p={:.3g}".format(
            acc(rs, "reasoner_dagger_last") - acc(rs, "reasoner_dagger"), *a))
        say("                         turn direction (n={} states where both turn) McNemar 1842-only {} / 200-only {} p={:.3g}".format(len(both), *t))
        if rs[0]["scene"]:
            say("                         building-clustered 95% CI of the difference: accuracy [{:+.3f}, {:+.3f}], "
                "turn direction [{:+.3f}, {:+.3f}]".format(*clustered(rs, acc), *clustered(rs, lambda s, m: turn_dir(s, m)[0])))
    open(OUT_TXT, "w").write("\n".join(L) + "\n")
    print("\nWrote " + OUT_TXT)


if __name__ == "__main__":
    main()
