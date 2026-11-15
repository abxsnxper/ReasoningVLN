"""
jev_judge.py -- the Jev model (thejevai.com /v1/systemone) as a judge of reasoning->action
faithfulness, validated against the 30 hand-labelled steps and compared with the existing
LLM judge (analysis/faithfulness_judge.py; kappa 0.43 three-class / 0.68 binary).
API only. Every raw response is cached in analysis/jev_cache/responses.jsonl (keyed by step +
request hash), so re-runs never pay twice. Credits and usage are recorded per call.

State sent per step: instruction, active_instruction_span, perceived_landmarks, evidence,
navigation_state, action. The 30 validation steps are V1 traces (one model sees the image), so
there is no perceiver handoff list: perceived_landmarks is null for them -- the existing judge
did not get one either.

Label definitions: copied word for word from faithfulness_judge.JUDGE_SYSTEM. NOTE: that judge's
prompt also carries general guidance outside the definitions ("do not rationalize ..."); Jev gets
only the instructions below plus the definitions, as specified.

  python analysis/jev_judge.py --validate          # 30 hand-labelled steps (30 credits, cached)
  python analysis/jev_judge.py --validate --limit 1   # one call, schema check
"""
import argparse
import csv
import hashlib
import json
import os
import re
import sys
import time

import numpy as np

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(_ROOT, "analysis"))
sys.path.insert(0, os.path.join(_ROOT, "src"))
import faithfulness_judge as fj  # noqa: E402  (loads .env; label definitions, step loader, kappa)
from vln_grounding.vlm_client import _call_with_hard_timeout  # noqa: E402

URL = "https://thejevai.com/v1/systemone"
MODEL = "jev-latest"
TIMEOUT, RETRIES = 60.0, 2
CACHE = os.path.join(_ROOT, "analysis", "jev_cache", "responses.jsonl")
OUT_CSV = os.path.join(_ROOT, "analysis", "jev_judge_validation.csv")
OUT_TXT = os.path.join(_ROOT, "analysis", "jev_judge_validation_summary.txt")


def definitions():
    out = {}
    for lab in fj.LABELS:
        m = re.search(r"- {}: (.*?)(?=\n- [A-Z]+:|\n\nRespond)".format(lab), fj.JUDGE_SYSTEM, re.S)
        out[lab] = " ".join(m.group(1).split())
    return out


QUESTIONS = {
    "faithfulness": {"type": "choice",
                     "instructions": "Does the action follow from the stated reasoning (instruction span, evidence, "
                                     "navigation state)?",
                     "criteria": definitions()},
    "unfaithful": {"type": "noul",
                   "instructions": "The action contradicts, or is not supported by, the stated reasoning."},
}


def state_of(step, perceived_landmarks=None):
    return {"instruction": step["instruction"], "active_instruction_span": step["active_instruction_span"],
            "perceived_landmarks": perceived_landmarks, "evidence": step["evidence"],
            "navigation_state": step["navigation_state"], "action": step["action"]}


def read_cache():
    out = {}
    if os.path.exists(CACHE):
        for line in open(CACHE, encoding="utf-8"):
            r = json.loads(line)
            if r.get("ok"):
                out[r["req_hash"]] = r
    return out


def call_jev(body):
    """One POST with the project's hard-timeout wrapper and exponential-backoff retries."""
    import requests
    key = os.environ["JEV_API_KEY"]
    last = None
    for attempt in range(RETRIES + 1):
        try:
            resp = _call_with_hard_timeout(lambda: requests.post(
                URL, json=body, timeout=TIMEOUT,
                headers={"Authorization": "Bearer " + key, "Content-Type": "application/json"}), TIMEOUT + 5)
            j = resp.json()
            if resp.status_code == 200 and j.get("code") == 0:
                return j, None
            last = "http {} code {}: {}".format(resp.status_code, j.get("code"), str(j)[:200])
        except Exception as exc:  # timeout / network / bad JSON
            last = str(exc)[:200]
        if attempt < RETRIES:
            time.sleep(2 ** attempt)
    return None, last


def judge(step, key, cache, perceived_landmarks=None):
    body = {"model": MODEL, "state": state_of(step, perceived_landmarks), "questions": QUESTIONS}
    h = hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()
    if h in cache:
        return cache[h], True
    t0 = time.time()
    j, err = call_jev(body)
    rec = {"key": key, "req_hash": h, "ok": j is not None, "error": err, "latency_s": round(time.time() - t0, 2),
           "raw": j}
    os.makedirs(os.path.dirname(CACHE), exist_ok=True)
    with open(CACHE, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(rec) + "\n")
    if j is not None:
        cache[h] = rec
    return rec, False


def parse(rec):
    d = (rec.get("raw") or {}).get("data") or {}
    res = d.get("result") or {}
    a = res.get("answers") or {}
    f, u = a.get("faithfulness") or {}, a.get("unfaithful") or {}
    return {"jev_choice": f.get("choice"), "jev_confidence": f.get("confidence"),
            "jev_probs": json.dumps(f.get("probabilities")), "jev_noul": u.get("noul"),
            "credits": d.get("creditsUsed"), "usage": json.dumps(res.get("usage"))}


def confusion(pairs, labels):
    idx = {l: i for i, l in enumerate(labels)}
    m = np.zeros((len(labels), len(labels)), int)
    for a, b in pairs:
        if a in idx and b in idx:
            m[idx[a], idx[b]] += 1
    return m


def validate(limit=None):
    human = {tuple(r[k] for k in fj.KEY_COLS): r["my_label"].strip().upper()
             for r in csv.DictReader(open(fj.HANDLABEL_CSV, encoding="utf-8"))}
    old = {tuple(r[k] for k in fj.KEY_COLS): r["judge_label"].strip().upper()
           for r in csv.DictReader(open(fj.HANDLABEL_JUDGE_CSV, encoding="utf-8"))}
    steps = {tuple(str(s[k]) for k in fj.KEY_COLS): s for s in fj.iter_steps()
             if tuple(str(s[k]) for k in fj.KEY_COLS) in human}
    keys = [k for k in human if k in steps][:limit]
    cache = read_cache()
    rows, paid = [], 0
    for k in keys:
        rec, cached = judge(steps[k], "|".join(k), cache)
        paid += 0 if cached else 1
        p = parse(rec) if rec.get("ok") else {"jev_choice": None, "jev_noul": None, "credits": None}
        rows.append({"model": k[0], "split": k[1], "episode_id": k[2], "step_id": k[3], "my_label": human[k],
                     "existing_judge": old.get(k), **p, "error": rec.get("error"), "cached": cached})
        print("  {} -> jev {} (noul {}) | mine {} | existing {}{}".format(
            "|".join(k), p.get("jev_choice"), p.get("jev_noul"), human[k], old.get(k), " [cached]" if cached else ""))
    with open(OUT_CSV, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    if limit:
        print("schema check: raw answer for the first step:\n" + json.dumps(cache.get(
            hashlib.sha256(json.dumps({"model": MODEL, "state": state_of(steps[keys[0]]), "questions": QUESTIONS},
                                      sort_keys=True).encode()).hexdigest(), {}).get("raw"), indent=1)[:1500])
        return
    summarize(rows, paid)


def summarize(rows, paid):
    L = []
    say = lambda s="": (print(s), L.append(s))  # noqa: E731
    ok = [r for r in rows if r["jev_choice"] in fj.LABELS]
    say("JEV JUDGE VALIDATION -- {} hand-labelled steps ({} with a valid Jev answer; {} new paid calls this run)".format(
        len(rows), len(ok), paid))
    say("Definitions: word for word from faithfulness_judge.JUDGE_SYSTEM. Jev gets only the instructions + definitions; "
        "the existing judge also had general guidance (\"do not rationalize\").")
    failed = [r for r in rows if r["jev_choice"] not in fj.LABELS]
    if failed:  # kappa on a partial set would not be comparable with the existing judge's 30-step kappa
        errs = {}
        for r in failed:
            e = (r.get("error") or "no valid choice in the response")[:120]
            errs[e] = errs.get(e, 0) + 1
        say("\nINCOMPLETE: {} of {} steps have no valid Jev answer -- no kappa computed. Failed calls are not cached as "
            "answers, so a rerun retries only these.".format(len(failed), len(rows)))
        for e, c in sorted(errs.items(), key=lambda x: -x[1]):
            say("  {:3d} x {}".format(c, e))
        open(OUT_TXT, "w").write("\n".join(L) + "\n")
        print("\nWrote {}\nWrote {}".format(OUT_CSV, OUT_TXT))
        return
    bin_ = lambda l: "UNFAITHFUL" if l == "UNFAITHFUL" else "REST"  # noqa: E731
    k3_jev = fj.cohens_kappa([(r["my_label"], r["jev_choice"]) for r in ok])[0]
    k2_jev = fj.cohens_kappa([(bin_(r["my_label"]), bin_(r["jev_choice"])) for r in ok], ("UNFAITHFUL", "REST"))[0]
    nl = [r for r in ok if r["jev_noul"] is not None]
    k2_noul = fj.cohens_kappa([(bin_(r["my_label"]), "UNFAITHFUL" if r["jev_noul"] >= 0.5 else "REST") for r in nl],
                              ("UNFAITHFUL", "REST"))[0]
    k3_old = fj.cohens_kappa([(r["my_label"], r["existing_judge"]) for r in rows])[0]
    k2_old = fj.cohens_kappa([(bin_(r["my_label"]), bin_(r["existing_judge"])) for r in rows], ("UNFAITHFUL", "REST"))[0]
    say("\nCohen's kappa vs your labels")
    say("  {:<44} {:>8} {:>8}".format("", "Jev", "existing"))
    say("  {:<44} {:>8.3f} {:>8.3f}".format("three-class (faithfulness choice)", k3_jev, k3_old))
    say("  {:<44} {:>8.3f} {:>8.3f}".format("binary UNFAITHFUL vs rest (from choice)", k2_jev, k2_old))
    say("  {:<44} {:>8.3f} {:>8}".format("binary from 'unfaithful' noul >= 0.5", k2_noul, "-"))
    for name, col in (("Jev (choice)", "jev_choice"), ("existing judge", "existing_judge")):
        m = confusion([(r["my_label"], r[col]) for r in rows], fj.LABELS)
        say("\nconfusion, rows = your label, cols = {}".format(name))
        say("  {:<16}".format("") + "".join("{:>16}".format(l) for l in fj.LABELS))
        for i, l in enumerate(fj.LABELS):
            say("  {:<16}".format(l) + "".join("{:>16}".format(v) for v in m[i]))
    m = confusion([(bin_(r["my_label"]), "UNFAITHFUL" if r["jev_noul"] >= 0.5 else "REST") for r in nl],
                  ("UNFAITHFUL", "REST"))
    say("\nconfusion, rows = your label (binary), cols = Jev noul >= 0.5\n  {:<12}{:>12}{:>12}".format("", "UNFAITHFUL", "REST"))
    for i, l in enumerate(("UNFAITHFUL", "REST")):
        say("  {:<12}{:>12}{:>12}".format(l, *m[i]))
    cr = [r["credits"] for r in rows if r["credits"] is not None]
    say("\nCredits: {} total over {} calls (creditsUsed as returned); usage per call in the CSV.".format(sum(cr), len(cr)))

    # estimate for the complete multiscene runs (qwen3-vl-plus reasoner)
    from vln_grounding import metrics as M
    n = auto = 0
    for perc in ("qwen3vlflash", "qwenvl4bbase", "qwenvl4bft", "qwenvl4br2rft"):
        f = os.path.join(_ROOT, "outputs", "v6_qwen3vlplus_seed100_perc" + perc, "val_unseen_multiscene", "traces_episodes.jsonl")
        for e in M.load_jsonl(f):
            for s in e["steps"]:
                tr = s.get("trace") or {}
                n += 1
                auto += (not tr.get("evidence")) and not (tr.get("active_instruction_span") or "").strip()
    lat = [float(json.loads(l).get("latency_s") or 0) for l in open(CACHE)] if os.path.exists(CACHE) else [2.0]
    per = float(np.median(lat)) if lat else 2.0
    calls = n - auto
    say("\nEstimate, complete multiscene runs (qwen3-vl-plus; flash, 4b-base, 4b-ft, 4b-r2r-ft): {} steps, {} auto-"
        "UNDERDETERMINED (no evidence and no span, not sent, same rule as the existing judge) -> about {} credits. "
        "Time at the measured median {:.1f} s/call: {:.1f} h one at a time, {:.0f} min with 8 calls in parallel "
        "(if the API allows concurrency).".format(n, auto, calls, per, calls * per / 3600, calls * per / 8 / 60))
    open(OUT_TXT, "w").write("\n".join(L) + "\n")
    print("\nWrote {}\nWrote {}".format(OUT_CSV, OUT_TXT))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--validate", action="store_true")
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args()
    if a.validate:
        validate(a.limit)
