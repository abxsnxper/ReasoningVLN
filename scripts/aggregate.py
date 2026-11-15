"""
Aggregate VLN grounding runs into the plan's §6.3 / §6.4 metrics and §6.6
tables. CLI wrapper around vln_grounding.metrics (the library functions).

  python scripts/aggregate.py --runs outputs
  python scripts/aggregate.py --runs outputs/v1_qwen3vlplus_seed100/val_unseen
  python scripts/aggregate.py --episodes a_episodes.jsonl b_episodes.jsonl
  python scripts/aggregate.py --relabel --runs outputs   # add success_plan/spl_plan in place

--relabel folds in what used to be the separate relabel_success.py: it adds
success_plan/spl_plan (standard R2R-CE: stop within 3 m) to each episode record,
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

import numpy as np

SMOKE_N = 30          # rows with fewer episodes go to the smoke table
N_BOOT = 2000
# hand-maintained run_id prefixes to flag as pending_rerun (qwen3.8-max V6 rerun finished 2026-09-29;
# still-running runs are caught by the incomplete/smoke episode-count check instead)
PENDING_PREFIXES = ()


# --------------------------------------------------------------------------- #
# run identity
# --------------------------------------------------------------------------- #
def run_variant(run_id, cfg, perceiver):
    """Experimental variant from config.json, falling back to the run_id suffix
    (older configs predate some of these keys). NOTE config.json is one per run
    dir and rewritten on every launch, so it reflects the LAST launch's settings."""
    v = [cfg["variant"]] if cfg.get("variant") else []   # explicit label, e.g. gt_oracle
    if cfg.get("think_twice") or run_id.endswith("_tt"):
        v.append("think_twice")
    if cfg.get("decision_doubt") or "_dd" in run_id:
        v.append("decision_doubt_" + (cfg.get("doubt_mode") or run_id.split("_dd")[-1][:1]))
    if cfg.get("perceiver_exclude_categories") or "_ex" in run_id:
        v.append("exclusion")
    if cfg.get("region_line") or "_rg" in run_id:
        v.append("region_line")
    if cfg.get("progress_memory") or run_id.endswith("_pm"):
        v.append("progress_memory")
    if cfg.get("collision_feedback") or run_id.endswith("_cf"):
        v.append("collision_feedback")
    if "ft" in perceiver.split("-"):
        v.append("finetuned")
    return "+".join(v) or "baseline"


def expected_n(split_dir):
    return 44 if split_dir.endswith("multiscene") else 40


def sr_ci(eps):
    """95% percentile-bootstrap CI for SR, resampling episodes."""
    s = np.array([metrics.r2r_success(e) for e in eps])
    idx = np.random.default_rng(0).integers(0, len(s), (N_BOOT, len(s)))
    lo, hi = np.percentile(s[idx].mean(axis=1), [2.5, 97.5])
    return float(lo), float(hi)


def identify(ep_file, row):
    split_dir = os.path.dirname(ep_file)
    run_id = os.path.basename(os.path.dirname(split_dir))
    cfg_path = os.path.join(os.path.dirname(split_dir), "config.json")
    cfg = json.load(open(cfg_path)) if os.path.exists(cfg_path) else {}
    perceiver = (cfg.get("perceiver_model") or "-") if row["condition"].startswith("V6") else "-"
    split = os.path.basename(split_dir)
    status = ("smoke" if row["N"] < SMOKE_N
              else "pending_rerun" if run_id.startswith(PENDING_PREFIXES)
              else "incomplete" if row["N"] < expected_n(split)
              else "complete")
    return {"run_id": run_id, "condition": row["condition"], "split": split,
            "reasoner": row.pop("model"), "perceiver": perceiver,
            "variant": run_variant(run_id, cfg, perceiver), "status": status}


# --------------------------------------------------------------------------- #
# printing
# --------------------------------------------------------------------------- #
def f(x, nd=3):
    if x is None:
        return "-"
    if isinstance(x, float):
        return ("{:." + str(nd) + "f}").format(x)
    return str(x)


def print_main(rows, title="Main table (§6.6): task metrics"):
    print("\n=== {} ===".format(title))
    cols = [("run_id", "run_id", 46), ("condition", "cond", 5), ("split", "split", 22), ("reasoner", "reasoner", 14),
            ("perceiver", "perceiver", 18), ("variant", "variant", 30), ("status", "status", 13),
            ("N", "N", 3), ("SR", "SR", 6), ("SR_CI", "SR 95% CI", 14), ("OSR", "OSR", 6),
            ("SPL", "SPL", 6), ("DTG", "DTG", 6), ("L", "steps", 6),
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
    cols = [("condition", "cond", 5), ("split", "split", 22), ("reasoner", "reasoner", 14),
            ("perceiver", "perceiver", 18), ("variant", "variant", 30),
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
        print("{} {}:".format(r["run_id"], r["split"]))
        for lbl in metrics.ERROR_LABELS:
            c = r["errors"].get(lbl, 0)
            if c:
                print("   {:<28} {:>5}  ({:.1%})".format(lbl, c, c / tot))


def write_csv(rows, path):
    if not rows:
        return
    # union over ALL rows: V0 rows have no grounding keys, so rows[0] alone drops them
    keys = [k for k in dict.fromkeys(k for r in rows for k in r) if k not in ("errors", "SR_CI")]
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
        S = metrics.r2r_success(e)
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
        if not r:
            continue
        row = identify(ep_file, r)
        row["N"] = r.pop("N")
        row["SR_lo"], row["SR_hi"] = sr_ci(metrics.load_jsonl(ep_file))
        row["SR_CI"] = "[{:.3f}, {:.3f}]".format(row["SR_lo"], row["SR_hi"])
        # keep the dir-derived split: multiscene episodes record split=val_unseen
        r.pop("split"), r.pop("condition")
        row.update(r)
        rows.append(row)
    rows.sort(key=lambda r: (r["condition"], r["split"], r["perceiver"], r["variant"], r["run_id"]))
    main_rows = [r for r in rows if r["status"] != "smoke"]
    smoke_rows = [r for r in rows if r["status"] == "smoke"]

    print_main(main_rows)
    print_grounding(main_rows)
    print_errors(main_rows)
    write_csv(main_rows, args.csv)
    write_csv(smoke_rows, os.path.splitext(args.csv)[0] + "_smoke.csv")
    print_main(smoke_rows, "Smoke runs (N < {}), excluded from the main table".format(SMOKE_N))

    print("\nSR = standard R2R-CE (last action stop AND final DTG <= {}m). "
          "SRhab02 = habitat's stored Success (0.2 m default radius), reference only."
          .format(metrics.SUCCESS_RADIUS))
    print("SR 95% CI = percentile bootstrap over episodes ({} resamples); collapses to "
          "[0, 0] when SR = 0. OSR = min DTG <= {}m at any step.".format(N_BOOT, metrics.SUCCESS_RADIUS))
    print("status: pending_rerun = run_id prefix in PENDING_PREFIXES; incomplete = fewer "
          "episodes than expected (40, or 44 for multiscene).")
    print("tau_grnd = {} for GSR/SUR -- FREEZE this on the pilot before final runs."
          .format(args.tau_grnd))
    print("AVsteps = auto-verifiable landmark steps (LSR/SRA denominators).")


if __name__ == "__main__":
    main()
