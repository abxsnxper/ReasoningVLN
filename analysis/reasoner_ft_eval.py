"""
reasoner_ft_eval.py -- action accuracy of a reasoner model on data/reasoner_sft/val.jsonl
(the held-out 5% split, by episode). Sends the example's system + user messages exactly as
trained, temperature 0, via the wenxiao gateway; parses {"action": ...}. Responses cached in
analysis/reasoner_ft_cache/<model>.jsonl (re-runs never call twice).

  python analysis/reasoner_ft_eval.py --model qwen-vl-4b-reasoner-ft
  python analysis/reasoner_ft_eval.py --model qwen-vl-4b-base        # once served
  python analysis/reasoner_ft_eval.py --compare qwen-vl-4b-reasoner-ft qwen-vl-4b-base
"""
import argparse
import hashlib
import json
import os
import sys
import threading
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(_ROOT, "src"))
try:
    from dotenv import load_dotenv
    load_dotenv(os.path.join(_ROOT, ".env"))
except Exception:  # noqa: BLE001
    pass
from vln_grounding.vlm_client import _client, _create_chat_completion, _extract_json, normalise_action  # noqa: E402

VAL = os.path.join(_ROOT, "data", "reasoner_sft", "val.jsonl")
CACHE_DIR = os.path.join(_ROOT, "analysis", "reasoner_ft_cache")
OUT_TXT = os.path.join(_ROOT, "analysis", "reasoner_ft_accuracy.txt")
ACTIONS = ["stop", "move_forward", "turn_left", "turn_right"]
WORKERS = 8


def load_val():
    return [json.loads(l)["messages"] for l in open(VAL, encoding="utf-8")]


def run(model):
    exs = load_val()
    os.makedirs(CACHE_DIR, exist_ok=True)
    path = os.path.join(CACHE_DIR, model + ".jsonl")
    cache = {}
    if os.path.exists(path):
        for l in open(path):
            r = json.loads(l)
            if not r["raw"].startswith("api_error"):
                cache[r["h"]] = r
    client, lock = _client("wenxiao"), threading.Lock()

    def one(msgs):
        h = hashlib.sha256(json.dumps(msgs[:2]).encode()).hexdigest() + "-600"
        if h in cache:
            return cache[h]
        try:
            resp = _create_chat_completion(client, timeout=60.0, max_retries=2, model=model, temperature=0,
                                           max_tokens=600, messages=msgs[:2])
            raw = resp.choices[0].message.content or ""
        except Exception as exc:  # noqa: BLE001
            raw = "api_error: " + str(exc)[:150]
        rec = {"h": h, "raw": raw}
        if not raw.startswith("api_error"):
            with lock, open(path, "a") as fh:
                fh.write(json.dumps(rec) + "\n")
        return rec

    with ThreadPoolExecutor(WORKERS) as ex:
        recs = list(ex.map(one, exs))
    out = []
    for msgs, rec in zip(exs, recs):
        gold = json.loads(msgs[2]["content"])["action"]
        obj = _extract_json(rec["raw"]) or {}
        pred, valid = normalise_action(obj.get("action"))
        out.append((gold, pred if valid and obj.get("action") else "INVALID", rec["raw"]))
    return out


def report(model, out, say):
    n = len(out)
    acc = np.mean([g == p for g, p, _ in out])
    say("\n{} on val.jsonl ({} examples): accuracy {:.1%}; invalid/unparseable outputs {}".format(
        model, n, acc, sum(p == "INVALID" for _, p, _ in out)))
    for a in ACTIONS:
        xs = [(g, p) for g, p, _ in out if g == a]
        say("  {:<13} n={:4d}  recall {:.1%}   precision {:.1%}".format(
            a, len(xs), np.mean([g == p for g, p in xs]) if xs else float("nan"),
            (sum(g == p == a for g, p, _ in out) / max(1, sum(p == a for _, p, _ in out)))))
    cols = ACTIONS + ["INVALID"]
    say("  confusion (rows = expert label, cols = model):")
    say("    {:<13}".format("") + "".join("{:>14}".format(c) for c in cols))
    cm = Counter((g, p) for g, p, _ in out)
    for a in ACTIONS:
        say("    {:<13}".format(a) + "".join("{:>14}".format(cm[(a, c)]) for c in cols))
    return acc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", action="append")
    ap.add_argument("--compare", nargs=2)
    a = ap.parse_args()
    lines = []
    say = lambda s="": (print(s), lines.append(s))  # noqa: E731
    say("REASONER ACTION ACCURACY -- data/reasoner_sft/val.jsonl (held out by episode; ground-truth perception, "
        "region line, progress memory; expert labels). Temperature 0, wenxiao gateway.")
    models = a.compare or a.model or []
    res = {m: run(m) for m in models}
    for m in models:
        report(m, res[m], say)
    if a.compare:
        from scipy.stats import binomtest
        m1, m2 = a.compare
        c1 = [g == p for g, p, _ in res[m1]]
        c2 = [g == p for g, p, _ in res[m2]]
        b01 = sum(1 for x, y in zip(c1, c2) if not x and y)
        b10 = sum(1 for x, y in zip(c1, c2) if x and not y)
        say("\npaired (McNemar exact): {} right & {} wrong on {} examples, the reverse on {}; p={:.3g}".format(
            m1, m2, b10, b01, binomtest(b01, b01 + b10, 0.5).pvalue if b01 + b10 else 1.0))
    open(OUT_TXT, "w").write("\n".join(lines) + "\n")
    print("\nWrote " + OUT_TXT)


if __name__ == "__main__":
    main()
