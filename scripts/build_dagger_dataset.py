"""
build_dagger_dataset.py -- aggregate one DAgger iteration (scripts/collect_dagger.py) with the original
reasoner SFT raw pool (data/reasoner_sft/raw_pool.jsonl.gz) into data/reasoner_dagger/{train,val}.jsonl.

Priorities, in order (T = TARGET examples):
  1. ALL DAgger states where model and expert disagree, and ALL DAgger STOP states;
  2. ALL STOP examples from the raw pool (fills STOP toward 15% of T);
  3. DAgger agreement states (subsample) and raw-pool off-route far steps, until DAgger + off-route
     >= MIN_DAGGER_OFFROUTE of T;
  4. raw-pool on-route far steps fill each action class toward forward 45% / turns 40%;
     raw-pool near-goal non-STOP steps are not added (only DAgger brings near-goal non-STOP states).
The unannotated-area episode filter (same rule as the original build) runs first.

Split by episode. Episodes of the ORIGINAL val set (data/reasoner_sft/val.jsonl) never enter train, and
val.jsonl = the original val examples unchanged + 5% of DAgger episodes, so val accuracy on the original
val set stays comparable to reasoner_ft.

  python scripts/build_dagger_dataset.py              (T = 20000)
  python scripts/build_dagger_dataset.py --fit-stop   (T = all STOPs / 0.15; used for the delivered set)
"""
import ast
import glob
import gzip
import json
import os
import random
import sys
import zipfile
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import build_reasoner_sft_dataset as SFT  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "data", "reasoner_dagger")
TARGET, STOP_SHARE, MIN_DAGGER_OFFROUTE, NEAR_CAP, SEED = 20000, 0.15, 0.30, SFT.NEAR_CAP, 0
TURNS = ("turn_left", "turn_right")


def key(x):
    return (x["source"], x["run"], x["episode_id"])


def recent(x):
    line = next(l for l in x["messages"][1]["content"].split("\n") if l.startswith("Recent actions:"))
    v = line.split(":", 1)[1].strip()
    return [] if v == "none yet" else ast.literal_eval(v)


def mid_spin(x):
    r = recent(x)[-3:]
    return len(r) == 3 and len(set(r)) == 1 and r[0] in TURNS


def disagreement(x):
    m, e = x.get("model_action"), x["label"]
    if "model_action" not in x or m == e:
        return None
    if e == "stop":
        return "missed_stop"
    if m == "stop":
        return "false_stop"
    if m in TURNS and e == "move_forward":
        return "turn_vs_forward"
    if m == "move_forward" and e in TURNS:
        return "forward_vs_turn"
    return "wrong_direction_turn"


def build(fit_stop=False):
    rng = random.Random(SEED)
    dag = [json.loads(l) for f in sorted(glob.glob(os.path.join(OUT, "collected", "shard*.jsonl.gz")))
           for l in gzip.open(f, "rt", encoding="utf-8")]
    pool = [json.loads(l) for l in gzip.open(SFT.RAW_POOL, "rt", encoding="utf-8")]
    assert not {x["scene"] for x in dag + pool} & SFT.FORBIDDEN_SCENES, "val_unseen scene in data"
    n_dag_raw = len(dag)
    dag, dag_drop = SFT.episode_filter(dag)
    pool, pool_drop = SFT.episode_filter(pool)

    # original val: its episodes are held out of train; its examples are reused verbatim in val
    orig_val = [l for l in open(os.path.join(SFT.OUT_DIR, "val.jsonl"))]
    orig_prompts = {json.loads(l)["messages"][1]["content"] for l in orig_val}
    val_eps = {key(x) for x in pool if x["messages"][1]["content"] in orig_prompts}
    pool = [x for x in pool if key(x) not in val_eps]

    # DAgger episode split (5% to val)
    dk = sorted({key(x) for x in dag})
    rng.shuffle(dk)
    dval = set(dk[:max(1, round(0.05 * len(dk)))])
    dag_val = [x for x in dag if key(x) in dval]
    dag = [x for x in dag if key(x) not in dval]

    near = lambda x: x["dtg"] <= SFT.M.SUCCESS_RADIUS and x["label"] != "stop"  # noqa: E731
    keep = [x for x in dag if disagreement(x) or x["label"] == "stop"]
    keep += [x for x in pool if x["label"] == "stop"]
    T = round(sum(x["label"] == "stop" for x in keep) / STOP_SHARE) if fit_stop else TARGET
    dag_agree = [x for x in dag if not disagreement(x) and x["label"] != "stop"]
    off = [x for x in pool if x["source"] == "B_off_route" and x["label"] != "stop" and not near(x)]
    rng.shuffle(dag_agree)
    rng.shuffle(off)
    # step 3: alternate DAgger-agreement / off-route until the share is reached (half each)
    need = max(0, round(MIN_DAGGER_OFFROUTE * T) - sum(x["source"] != "A_on_route" for x in keep))
    keep += dag_agree[:need - need // 2] + off[:need // 2]
    for cls, labels in (("move_forward", ("move_forward",)), ("turns", TURNS)):
        want = round(SFT.TARGET_MIX[cls] * T) - sum(x["label"] in labels for x in keep)
        far = [x for x in pool if x["source"] == "A_on_route" and not near(x) and x["label"] in labels]
        rng.shuffle(far)
        keep += far[:max(0, want)]

    train, val = keep, dag_val
    assert not {key(x) for x in train} & ({key(x) for x in val} | val_eps)
    assert not orig_prompts & {x["messages"][1]["content"] for x in train}
    with open(os.path.join(OUT, "train.jsonl"), "w") as fh:
        for x in train:
            fh.write(json.dumps({"messages": x["messages"]}, ensure_ascii=False) + "\n")
    with open(os.path.join(OUT, "val.jsonl"), "w") as fh:
        fh.writelines(orig_val)
        for x in val:
            fh.write(json.dumps({"messages": x["messages"]}, ensure_ascii=False) + "\n")
    stats(train, val, orig_val, n_dag_raw, dag + dag_val, dag_drop, pool_drop, len(val_eps), T, fit_stop)
    with zipfile.ZipFile(os.path.join(OUT, "reasoner_dagger.zip"), "w", zipfile.ZIP_DEFLATED) as z:
        for n in ("train.jsonl", "val.jsonl", "stats.txt"):
            z.write(os.path.join(OUT, n), "reasoner_dagger/" + n)


def stats(train, val, orig_val, n_dag_raw, dag_all, dag_drop, pool_drop, n_val_eps, T, fit_stop):
    L = []
    say = L.append
    n = len(train)
    pct = lambda k: "{:6d} ({:5.1f}%)".format(k, 100.0 * k / n)  # noqa: E731
    E = [json.loads(l) for f in sorted(glob.glob(os.path.join(OUT, "collected", "shard*_episodes.jsonl"))) for l in open(f)]
    say("REASONER DAgger DATASET (iteration 1) -- reasoner_ft rollouts on R2R-CE TRAIN, beta=0.5 expert mixing,")
    say("ground-truth perception + region line + progress memory, 'Current step: t/150', loop-breakers off, 60-step cap.")
    say("Merged with the original raw pool (data/reasoner_sft/raw_pool.jsonl.gz). No val_unseen/multiscene scene (asserted).")
    say("")
    say("COLLECTION")
    say("  episodes {} in {} scenes | states {} | ends {}".format(len(E), len({e["scene"] for e in E}), n_dag_raw,
                                                               dict(Counter(e["end"] for e in E))))
    say("  unannotated-area filter dropped: DAgger {} episodes, raw pool {} episodes".format(len(dag_drop), len(pool_drop)))
    say("  acted: {}".format(dict(Counter(x["acted"] for x in dag_all))))
    say("")
    say("DAgger POOL (after filter, train+val episodes): {} states".format(len(dag_all)))
    say("  mid-spin (last 3 executed actions = same-direction turn): {}".format(sum(mid_spin(x) for x in dag_all)))
    d = Counter(disagreement(x) for x in dag_all)
    say("  disagreements: {} ({:.1f}%) -- {}".format(sum(v for k, v in d.items() if k), 100.0 * sum(v for k, v in d.items() if k) / len(dag_all),
                                                 {k: v for k, v in d.items() if k}))
    say("")
    say("FINAL TRAIN SET: {} examples ({} episodes) | target T = {} ({})".format(n, len({key(x) for x in train}), T,
        "--fit-stop: T = all STOP examples / {:.2f}; on-route filler shrunk".format(STOP_SHARE) if fit_stop else "fixed"))
    for s, c in sorted(Counter(x["source"] for x in train).items()):
        say("  source {:<12} {}".format(s, pct(c)))
    say("  DAgger + off-route       {}   (target >= {:.0f}%)".format(pct(sum(x["source"] != "A_on_route" for x in train)), 100 * MIN_DAGGER_OFFROUTE))
    for lab, c in sorted(Counter(x["label"] for x in train).items()):
        say("  label  {:<12} {}".format(lab, pct(c)))
    say("  STOP from DAgger {} / raw pool {}".format(sum(x["label"] == "stop" and x["source"] == "C_dagger" for x in train),
                                                 sum(x["label"] == "stop" and x["source"] != "C_dagger" for x in train)))
    say("  near-goal (DTG <= 3 m) non-STOP {}   (cap {:.0f}%)".format(pct(sum(x["dtg"] <= 3 and x["label"] != "stop" for x in train)), 100 * NEAR_CAP))
    say("")
    say("  mid-spin states (all sources, from 'Recent actions'): {}".format(pct(sum(mid_spin(x) for x in train))))
    say("  mid-spin DAgger states                               {}".format(pct(sum(mid_spin(x) and x["source"] == "C_dagger" for x in train))))
    dt = Counter(disagreement(x) for x in train)
    say("  DAgger disagreement states                           {}".format(pct(sum(v for k, v in dt.items() if k))))
    for k, lab in (("turn_vs_forward", "model turn, expert forward"), ("forward_vs_turn", "model forward, expert turn"),
                   ("wrong_direction_turn", "wrong-direction turn"), ("missed_stop", "missed stop (expert stop)"),
                   ("false_stop", "false stop (model stop)")):
        say("    {:<30} {}   of which mid-spin {}".format(lab, pct(dt[k]), sum(mid_spin(x) for x in train if disagreement(x) == k)))
    say("  DAgger states where the model acted {} / the expert acted {}".format(
        sum(x.get("acted") == "model" for x in train), sum(x.get("acted") == "expert" for x in train)))
    say("")
    say("VAL SET: {} examples = original val {} (unchanged; its {} episodes held out of train) + DAgger val {} ({} episodes)".format(
        len(orig_val) + len(val), len(orig_val), n_val_eps, len(val), len({key(x) for x in val})))
    say("  Accuracy on the original val set (data/reasoner_sft/val.jsonl) stays comparable with reasoner_ft.")
    open(os.path.join(OUT, "stats.txt"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--fit-stop", action="store_true",
                    help="size the set so all STOP examples are STOP_SHARE of it (drops on-route filler) instead of TARGET")
    build(ap.parse_args().fit_stop)
