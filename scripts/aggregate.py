"""
Aggregate VLN grounding runs into the plan's §6.3 / §6.4 metrics and §6.6
tables. CLI wrapper around vln_grounding.metrics (the library functions).

  python scripts/aggregate.py --runs outputs
  python scripts/aggregate.py --runs outputs/v1_qwen3vlplus_seed100/val_unseen
  python scripts/aggregate.py --episodes a_episodes.jsonl b_episodes.jsonl
  python scripts/aggregate.py --relabel --runs outputs   # add success_plan/spl_plan in place

--relabel folds in what used to be the separate relabel_success.py: it adds
plan-defined success_plan/spl_plan (§6.3, DTG-based) to each episode record,
writing back to the same *_episodes.jsonl files (a .bak copy is made once
per file). NOTE: this does a full read-then-rewrite of each file -- do not
run it against a run that's still actively being written to by a live
scripts/run_vln.py process (the in-flight process's next append could be
silently lost when this overwrites the file with a stale in-memory copy).
Safe to run against any run that has already finished.
"""

import argparse
import csv
import glob
import json
import os
import shutil
import sys

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(_PROJECT_ROOT, "src"))

from vln_grounding import metrics


# --------------------------------------------------------------------------- #
# printing
# --------------------------------------------------------------------------- #
def f(x, nd=3):
    if x is None:
        return "-"
    if isinstance(x, float):
        return ("{:." + str(nd) + "f}").format(x)
    return str(x)


def print_main(rows):
    print("\n=== Main table (§6.6): task metrics ===")
    cols = [("model", "model", 16), ("condition", "cond", 5),
            ("split", "split", 11), ("N", "N", 4),
            ("SR", "SR", 6), ("SR_stop", "SRstop", 7), ("SPL", "SPL", 6),
            ("DTG", "DTG", 6), ("L", "steps", 6), ("C", "coll", 5),
            ("StopR", "stopR", 6), ("FailR", "failR", 6)]
    head = " ".join(h.ljust(w) for _, h, w in cols)
    print(head); print("-" * len(head))
    for r in rows:
        print(" ".join(f(r.get(k)).ljust(w) for k, _, w in cols))


def print_grounding(rows):
    gr = [r for r in rows if r.get("condition") != "V0"]
    if not gr:
        return
    print("\n=== Grounding table (§6.6): §6.4 metrics (V1+) ===")
    cols = [("model", "model", 16), ("condition", "cond", 5),
            ("split", "split", 11),
            ("TPR", "TPR", 6), ("LSR", "LSR", 6), ("SRA", "SRA", 6),
            ("ILA", "ILA", 6), ("AEC", "AEC", 6), ("UAR", "UAR", 6),
            ("GSR", "GSR", 6), ("SUR", "SUR", 6), ("PSR", "PSR", 6),
            ("auto_verifiable_steps", "AVsteps", 8)]
    head = " ".join(h.ljust(w) for _, h, w in cols)
    print(head); print("-" * len(head))
    for r in gr:
        print(" ".join(f(r.get(k)).ljust(w) for k, _, w in cols))


def print_errors(rows):
    gr = [r for r in rows if r.get("condition") != "V0" and r.get("errors")]
    if not gr:
        return
    print("\n=== Error taxonomy (§6.6): step error labels ===")
    for r in gr:
        tot = sum(r["errors"].values()) or 1
        print("{} {} {}:".format(r.get("model", "?"), r["condition"], r["split"]))
        for lbl in metrics.ERROR_LABELS:
            c = r["errors"].get(lbl, 0)
            if c:
                print("   {:<28} {:>5}  ({:.1%})".format(lbl, c, c / tot))


def write_csv(rows, path):
    if not rows:
        return
    keys = [k for k in rows[0].keys() if k != "errors"]
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)
    print("\nCSV -> " + path)


# --------------------------------------------------------------------------- #
# --relabel (folded in from the old relabel_success.py)
# --------------------------------------------------------------------------- #
def relabel(path: str) -> None:
    eps = [json.loads(l) for l in open(path) if l.strip()]
    for e in eps:
        m = e.setdefault("metrics", {})
        d = m.get("distance_to_goal")
        S = 1.0 if (d is not None and d <= metrics.SUCCESS_RADIUS) else 0.0
        geo = e.get("geodesic_distance")
        p = metrics.path_length(e)
        m["success_plan"] = S
        m["spl_plan"] = (geo / max(p, geo)) if (S == 1.0 and geo) else 0.0
    if not os.path.exists(path + ".bak"):
        shutil.copy(path, path + ".bak")
    with open(path, "w", encoding="utf-8") as fh:
        for e in eps:
            fh.write(json.dumps(e, ensure_ascii=False) + "\n")
    n = sum(1 for e in eps if e["metrics"]["success_plan"] == 1.0)
    print("{}: {}/{} success_plan (SR {:.3f})".format(path, n, len(eps), n / len(eps) if eps else 0))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="*", default=["outputs"],
                    help="dirs to search for *_episodes.jsonl")
    ap.add_argument("--episodes", nargs="*", default=[],
                    help="explicit *_episodes.jsonl files")
    ap.add_argument("--tau-grnd", type=float, default=metrics.TAU_GRND)
    ap.add_argument("--csv", default="results_table.csv")
    ap.add_argument("--relabel", action="store_true",
                    help="add success_plan/spl_plan to each episode record in place, "
                         "instead of printing/CSV-ing the aggregate tables")
    args = ap.parse_args()

    files = metrics.discover(args.episodes + args.runs)
    if not files:
        print("No *_episodes.jsonl found under:", args.episodes + args.runs)
        return

    if args.relabel:
        for path in files:
            relabel(path)
        return

    rows = []
    for ep_file in files:
        r = metrics.process(ep_file, args.tau_grnd)
        if r:
            rows.append(r)
    rows.sort(key=lambda r: (r["condition"], r["split"]))

    print_main(rows)
    print_grounding(rows)
    print_errors(rows)
    write_csv(rows, args.csv)

    print("\nSR = plan §6.3 (final DTG <= {}m). SR_stop = strict stop-based (habitat)."
          .format(metrics.SUCCESS_RADIUS))
    print("tau_grnd = {} for GSR/SUR -- FREEZE this on the pilot before final runs."
          .format(args.tau_grnd))
    print("AVsteps = auto-verifiable landmark steps (LSR/SRA denominators).")


if __name__ == "__main__":
    main()
