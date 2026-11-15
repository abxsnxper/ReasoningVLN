"""
physical_labels.py -- hand labels for the physical (Pioneer) runs in runs/run*/ and the metrics computed from them.
READ-ONLY on runs/. Two sheets, filled with y/n (blank = not labelled yet; the scorer uses labelled rows only):
  analysis/physical_frame_categories.csv  one row per (run, step, canonical_name) for in-vocabulary names; first-cited rows first
      category_visible   an object of this canonical category is visible in the frame
  analysis/physical_landmark_labels.csv   one row per perceiver landmark per step
      object_real        raw_name describes something actually in the frame
      canonical_correct  the canonical name fits this specific object

  python analysis/physical_labels.py --init   -> both sheets (an existing sheet is never overwritten)
                                                 + analysis/physical_contact_sheet.html (regenerated every time)
  python analysis/physical_labels.py          -> analysis/physical_labels_summary.txt

Metrics (in-vocabulary = canonical_name in configs/verifier_v1.yaml landmark_categories, 21 names):
  robot LSR                  share of steps whose FIRST cited evidence landmark is in-vocabulary and has category_visible = y
  strict robot LSR           same steps, first cited landmark has object_real = y AND canonical_correct = y
  unsupported-decision rate  share of the same steps with category_visible = n
  perceiver precision        share of in-vocabulary landmarks with category_visible = y (joined from the category sheet)
  category-error rate        share of in-vocabulary object_real = y landmarks with canonical_correct = n
  raw name real              share of all landmarks with object_real = y
Steps with no evidence or citing an off-vocabulary category are left out of LSR and counted. Off-vocabulary canonical
names are reported on their own. 95% CIs: percentile bootstrap resampling runs (clusters), ratio of summed counts.
"""
import csv
import glob
import html
import json
import os
import re
import sys

import numpy as np
import yaml

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CAT_SHEET = os.path.join(_ROOT, "analysis", "physical_frame_categories.csv")
LM_SHEET = os.path.join(_ROOT, "analysis", "physical_landmark_labels.csv")
HTML_OUT = os.path.join(_ROOT, "analysis", "physical_contact_sheet.html")
OUT_TXT = os.path.join(_ROOT, "analysis", "physical_labels_summary.txt")
VOCAB = set(yaml.safe_load(open(os.path.join(_ROOT, "configs", "verifier_v1.yaml")))["landmark_categories"])
NB, SEED = 10000, 42
CAT_COLS = ["run", "step", "frame", "instruction", "canonical_name", "first_cited", "raw_names", "category_visible"]
LM_COLS = ["run", "step", "frame", "lm_idx", "raw_name", "canonical_name", "in_vocab", "confidence", "first_cited",
           "object_real", "canonical_correct"]


def load_runs():
    """{run: [step dicts]} from runs/run*/traces_<stamp>.jsonl (the per-step file; not *_episodes.jsonl)."""
    out = {}
    for f in sorted(glob.glob(os.path.join(_ROOT, "runs", "run*", "traces_*.jsonl"))):
        if f.endswith("_episodes.jsonl"):
            continue
        run = os.path.basename(os.path.dirname(f))
        steps = [json.loads(l) for l in open(f) if l.strip()]
        assert len({s["step"] for s in steps}) == len(steps), "duplicate steps in " + f
        out[run] = sorted(steps, key=lambda s: s["step"])
    return out


def canon(lm):
    return str(lm.get("canonical_name", "")).strip().lower()


def frame(run, s):
    return os.path.join("runs", run, os.path.basename(s["frame_path"]))


def first_cited(step):
    """Index into step['landmarks'] of the first cited evidence landmark, None if no evidence, -1 if it matches no
    perceiver landmark. Evidence names either a canonical name, a raw name, or 'canon (raw: "x", ...)'."""
    ev = [e for e in ((step.get("trace") or {}).get("evidence") or []) if isinstance(e, dict) and e.get("landmark")]
    if not ev:
        return None
    name = str(ev[0]["landmark"]).strip().lower()
    lms = [(str(l.get("raw_name", "")).strip().lower(), canon(l)) for l in step["landmarks"]]
    m = re.match(r'^(.*?)\s*\(raw:\s*"([^"]*)"', name)
    if m:
        c0, raw = m.groups()
        hits = [i for i, (r, c) in enumerate(lms) if r == raw and c == c0] or [i for i, (r, _) in enumerate(lms) if r == raw]
    else:
        hits = [i for i, (_, c) in enumerate(lms) if c == name] or [i for i, (r, _) in enumerate(lms) if r == name]
    return hits[0] if hits else -1


def cited_canon(s):
    fc = first_cited(s)
    return canon(s["landmarks"][fc]) if fc is not None and fc >= 0 else None


def write_csv(path, cols, rows):
    if os.path.exists(path):
        print("{} exists; not overwriting".format(path))
        return
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)
    print("Wrote {} ({} rows)".format(path, len(rows)))


def init():
    runs = load_runs()
    cats, lms = [], []
    for run, steps in runs.items():
        for s in steps:
            assert os.path.exists(os.path.join(_ROOT, frame(run, s))), frame(run, s)
            fc, cc = first_cited(s), cited_canon(s)
            raws = {}
            for i, lm in enumerate(s["landmarks"]):
                c = canon(lm)
                raws.setdefault(c, []).append(str(lm.get("raw_name", "")))
                lms.append({"run": run, "step": s["step"], "frame": frame(run, s), "lm_idx": i, "raw_name": lm.get("raw_name", ""),
                            "canonical_name": c, "in_vocab": "y" if c in VOCAB else "n", "confidence": lm.get("confidence", ""),
                            "first_cited": "y" if fc == i else "", "object_real": "", "canonical_correct": ""})
            for c, r in raws.items():
                if c in VOCAB:
                    cats.append({"run": run, "step": s["step"], "frame": frame(run, s), "instruction": s["instruction"],
                                 "canonical_name": c, "first_cited": "y" if c == cc else "", "raw_names": "; ".join(r),
                                 "category_visible": ""})
    cats.sort(key=lambda r: r["first_cited"] != "y")  # stable: first-cited rows first, each block in run/step order
    write_csv(CAT_SHEET, CAT_COLS, cats)
    write_csv(LM_SHEET, LM_COLS, lms)
    contact_sheet(runs)


def contact_sheet(runs):
    e = html.escape
    P = ["<!doctype html><meta charset='utf-8'><title>Physical runs contact sheet</title><style>"
         "body{font:13px sans-serif;margin:16px;background:#fff;color:#111}"
         ".step{display:flex;gap:16px;border-top:1px solid #ccc;padding:10px 0}img{width:480px;height:auto}"
         "table{border-collapse:collapse}td,th{border:1px solid #ccc;padding:2px 6px;text-align:left}"
         ".fc{background:#fff3b0;font-weight:bold}.off{color:#999}h2{margin-top:32px}</style>"]
    for run, steps in runs.items():
        P.append("<h2>{} &mdash; {}</h2>".format(e(run), e(steps[0]["instruction"])))
        for s in steps:
            fc, cc = first_cited(s), cited_canon(s)
            ev = ((s.get("trace") or {}).get("evidence") or [{}])[:1]
            cited = e(str(ev[0].get("landmark", "none"))) if ev else "none"
            P.append("<div class='step'><img src='../{}' loading='lazy'><div>".format(e(frame(run, s))))
            P.append("<b>{} step {}</b> &middot; action {} &middot; first cited: {}<br><br>".format(
                e(run), s["step"], e(str(s.get("action"))), cited))
            P.append("<table><tr><th>category (category_visible)</th></tr>")
            for c in dict.fromkeys(canon(l) for l in s["landmarks"]):
                if c in VOCAB:
                    P.append("<tr><td class='{}'>{}</td></tr>".format("fc" if c == cc else "", e(c)))
            P.append("</table><br><table><tr><th>#</th><th>raw_name</th><th>canonical</th><th>conf</th></tr>")
            for i, lm in enumerate(s["landmarks"]):
                cls = "fc" if i == fc else ("off" if canon(lm) not in VOCAB else "")
                P.append("<tr class='{}'><td>{}</td><td>{}</td><td>{}</td><td>{}</td></tr>".format(
                    cls, i, e(str(lm.get("raw_name", ""))), e(canon(lm)), e(str(lm.get("confidence", "")))))
            P.append("</table></div></div>")
    P.append("<p>Yellow = first cited landmark / its category. Grey = canonical name outside the 21-category vocabulary.</p>")
    open(HTML_OUT, "w").write("\n".join(P))
    print("Wrote " + HTML_OUT)


def yn(v, where):
    """True/False for y/n, None for blank (not labelled yet)."""
    v = str(v).strip().lower()
    if not v:
        return None
    assert v in ("y", "n"), "bad value {!r} at {}".format(v, where)
    return v == "y"


def boot(num, den):
    """Point estimate and 95% percentile CI of sum(num)/sum(den), resampling runs (arrays indexed by run)."""
    num, den = np.asarray(num, float), np.asarray(den, float)
    if den.sum() == 0:
        return None
    idx = np.random.default_rng(SEED).integers(0, len(den), (NB, len(den)))
    d = den[idx].sum(axis=1)
    r = num[idx].sum(axis=1)[d > 0] / d[d > 0]
    return num.sum() / den.sum(), np.percentile(r, 2.5), np.percentile(r, 97.5)


def fmt(num, den):
    b = boot(num, den)
    return "  -  (n=0)" if b is None else "{:5.1%} [{:5.1%}, {:5.1%}]  ({:.0f}/{:.0f})".format(b[0], b[1], b[2], sum(num), sum(den))


def score():
    cv = {}
    for r in csv.DictReader(open(CAT_SHEET)):
        cv[(r["run"], int(r["step"]), r["canonical_name"])] = yn(r["category_visible"], "{} step {} {}".format(
            r["run"], r["step"], r["canonical_name"]))
    lab = {}
    for r in csv.DictReader(open(LM_SHEET)):
        w = "{} step {} lm {}".format(r["run"], r["step"], r["lm_idx"])
        lab[(r["run"], int(r["step"]), int(r["lm_idx"]))] = (yn(r["object_real"], w), yn(r["canonical_correct"], w))

    runs = load_runs()
    M = ["lsr", "strict", "unsup", "prec", "cerr", "real"]
    num = {m: [] for m in M}
    den = {m: [] for m in M}
    noev = offcite = unmatched = cited_total = 0
    off = {}  # off-vocabulary canonical -> [n, real_y, real_n_lab, cc_y, cc_n_lab]
    for run, steps in runs.items():
        n = dict.fromkeys(M, 0)
        d = dict.fromkeys(M, 0)
        for s in steps:
            k = (run, s["step"])
            fc = first_cited(s)
            if fc is None:
                noev += 1
            elif fc == -1:
                unmatched += 1
            elif canon(s["landmarks"][fc]) not in VOCAB:
                offcite += 1
            else:
                cited_total += 1
                v = cv[k + (canon(s["landmarks"][fc]),)]
                if v is not None:
                    d["lsr"] += 1
                    d["unsup"] += 1
                    n["lsr"] += v
                    n["unsup"] += not v
                real, cc = lab[k + (fc,)]
                if real is not None and cc is not None:
                    d["strict"] += 1
                    n["strict"] += real and cc
            for i, lm in enumerate(s["landmarks"]):
                c = canon(lm)
                real, cc = lab[k + (i,)]
                if real is not None:
                    d["real"] += 1
                    n["real"] += real
                if c not in VOCAB:
                    o = off.setdefault(c, [0, 0, 0, 0, 0])
                    o[0] += 1
                    if real is not None:
                        o[1] += real
                        o[2] += 1
                    if cc is not None:
                        o[3] += cc
                        o[4] += 1
                    continue
                v = cv[k + (c,)]
                if v is not None:
                    d["prec"] += 1
                    n["prec"] += v
                if real and cc is not None:
                    d["cerr"] += 1
                    n["cerr"] += not cc
        for m in M:
            num[m].append(n[m])
            den[m].append(d[m])

    names = {"lsr": "robot LSR", "strict": "strict robot LSR", "unsup": "unsupported-decision rate", "prec": "perceiver precision",
             "cerr": "category-error rate", "real": "raw name real"}
    L = ["PHYSICAL RUNS -- hand-labelled perceiver landmarks ({} runs, {} steps, {} landmarks). Source: runs/run*/traces_*.jsonl; "
         "labels: {}, {}.".format(len(runs), sum(map(len, runs.values())), len(lab), os.path.relpath(CAT_SHEET, _ROOT),
                                  os.path.relpath(LM_SHEET, _ROOT)),
         "Labelled rows only (n = labelled denominator). 95% CI: percentile bootstrap over the {} runs, {} resamples, seed {}.".format(
             len(runs), NB, SEED),
         "LSR / unsupported-decision denominator: {} steps whose first cited landmark is in-vocabulary.".format(cited_total), ""]
    for m in M:
        L.append("{:<28}{}".format(names[m], fmt(num[m], den[m])))
    L.append("\nPer run (point estimate, labelled/total)")
    L.append("{:<6}".format("run") + "".join("{:>24}".format(names[m][:22]) for m in M))
    for j, run in enumerate(runs):
        L.append("{:<6}".format(run) + "".join("{:>24}".format(
            "{:.1%} ({}/{})".format(num[m][j] / den[m][j], num[m][j], den[m][j]) if den[m][j] else "-") for m in M))
    L.append("\nSteps left out of LSR: {} with no evidence, {} citing an off-vocabulary category, {} citing a name that matches "
             "no perceiver landmark.".format(noev, offcite, unmatched))
    L.append("\nOFF-VOCABULARY canonical names (outside the 21 categories; excluded from the metrics above): {} of {} landmarks".format(
        sum(o[0] for o in off.values()), len(lab)))
    for c, o in sorted(off.items()):
        L.append("  {:<14} n={:<3} raw name real {}/{} labelled   canonical_correct {}/{} labelled".format(c, o[0], o[1], o[2], o[3], o[4]))
    text = "\n".join(L) + "\n"
    print(text)
    open(OUT_TXT, "w").write(text)
    print("Wrote " + OUT_TXT)


if __name__ == "__main__":
    # self-checks: citation matcher on the three evidence formats seen in runs/, and the cluster bootstrap
    s = {"landmarks": [{"raw_name": "orange cone", "canonical_name": "table"}, {"raw_name": "desk", "canonical_name": "table"},
                       {"raw_name": "yellow bin", "canonical_name": "bin"}]}
    ev = lambda n: dict(s, trace={"evidence": [{"landmark": n}]})  # noqa: E731
    assert first_cited(ev("table")) == 0 and first_cited(ev('table (raw: "desk", left, confidence 0.9)')) == 1
    assert first_cited(ev("yellow bin")) == 2 and first_cited(ev("sofa")) == -1 and first_cited(s) is None
    assert boot([0, 0], [0, 0]) is None and boot([2, 2], [4, 4]) == (0.5, 0.5, 0.5)
    init() if "--init" in sys.argv else score()
