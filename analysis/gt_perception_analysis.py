"""
gt_perception_analysis.py -- ground-truth perceiver vs flash perceiver, PAIRED on
the same val_unseen episodes (READ-ONLY, no API calls).

This is PERFECT PERCEPTION WITHIN THE 21-CATEGORY VOCABULARY (allow_list.json),
not perfect understanding of the scene: objects outside the vocabulary (pool,
jacuzzi, rug, bar...) and unannotated regions of the MP3D semantic mesh are
invisible to the ground-truth perceiver too.

Definitions (standard R2R-CE, success radius from config, 3.0 m):
  SR  = last action stop AND final DTG <= 3 m     (metrics.r2r_success)
  OSR = min DTG <= 3 m at any step
  NE  = final DTG;  SPL = SR * geo / max(path, geo);  frac_closed = (geo - NE) / geo

Runs on the episode_ids present in BOTH runs, so it can be run mid-way.

  python analysis/gt_perception_analysis.py                        # qwen3-vl-plus reasoner
  python analysis/gt_perception_analysis.py --reasoner qwen38max   # qwen3.8-max reasoner
  python analysis/gt_perception_analysis.py --2x2                  # reasoner x perception
  add --split val_unseen_multiscene to any of these for the 11-scene multiscene set
  (the default val_unseen 40 are ALL scene x8F5xyUWy9e)
"""
import argparse
import csv
import json
import os
import re
import sys

import numpy as np
from scipy import stats

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(_ROOT, "src"))
from vln_grounding import metrics as M  # noqa: E402
from vln_grounding.rollout import load_allow_list  # noqa: E402
from vln_grounding.semantic_support import SYNONYMS, candidate_categories  # noqa: E402

REASONERS = ("qwen3vlplus", "qwen38max")
ALLOW = load_allow_list()


def run_dir(reasoner, perceiver, split):
    return os.path.join(_ROOT, "outputs", "v6_{}_seed100_perc{}".format(reasoner, perceiver), split)


def out_path(stem, reasoner, split, ext):
    # qwen3-vl-plus on val_unseen keeps the plain names; anything else gets suffixes
    suffix = ("" if reasoner == "qwen3vlplus" else "_" + reasoner) + \
             ("" if split == "val_unseen" else "_" + split)
    return os.path.join(_ROOT, "analysis", "{}{}.{}".format(stem, suffix, ext))
R = M.SUCCESS_RADIUS
N_BOOT = 5000


def load(d):
    eps = {str(e["episode_id"]): e for e in M.load_jsonl(os.path.join(d, "traces_episodes.jsonl"))}
    steps = {}
    for s in M.load_steps(M.traces_for(os.path.join(d, "traces_episodes.jsonl"))):
        steps[(str(s["episode_id"]), s["step_id"])] = s
    return eps, steps


def episode_metrics(e):
    geo, ne = e["geodesic_distance"], e["metrics"]["distance_to_goal"]
    sr = M.r2r_success(e)
    path_d = [s["distance_to_goal"] for s in e["steps"]] + [ne]
    return {"SR": sr, "OSR": float(min(path_d) <= R), "NE": ne,
            "SPL": sr * geo / max(M.path_length(e), geo), "frac_closed": (geo - ne) / geo,
            "length": len(e["steps"]), "geo": geo}


def goal_category(instruction):
    """Heuristic: allow-list categories named in the instruction's LAST sentence
    (via the same candidate_categories() synonym map the verifier uses, with a
    naive plural strip). Empty -> goal object outside the 21-category vocabulary."""
    sentences = [x for x in re.split(r"[.!?\n]+", instruction) if x.strip()]
    last = sentences[-1] if sentences else instruction
    cats = set()
    for w in re.findall(r"[a-z]+", last.lower()):
        for form in (w, w[:-1] if w.endswith("s") else w):
            cats |= candidate_categories(form, ALLOW)
            # reverse synonym direction too: "tub" is listed under "bathtub"
            cats |= {c for k, syn in SYNONYMS.items() if form in syn
                     for c in candidate_categories(k, ALLOW)}
    return last.strip(), sorted(cats)


def boot_ci(x, stat=np.mean, seed=0):
    x = np.asarray(x, dtype=float)
    idx = np.random.default_rng(seed).integers(0, len(x), (N_BOOT, len(x)))
    return tuple(np.percentile([stat(x[i]) for i in idx], [2.5, 97.5]))


def mcnemar(a, b):
    """Exact McNemar on paired 0/1 vectors: binomial test on the discordant pairs."""
    b01 = int(sum(1 for x, y in zip(a, b) if x == 0 and y == 1))
    b10 = int(sum(1 for x, y in zip(a, b) if x == 1 and y == 0))
    p = stats.binomtest(b01, b01 + b10, 0.5).pvalue if b01 + b10 else 1.0
    return b01, b10, p


def main(reasoner, split):
    gt_eps, gt_steps = load(run_dir(reasoner, "groundtruth", split))
    fl_eps, _ = load(run_dir(reasoner, "qwen3vlflash", split))
    ids = [i for i in fl_eps if i in gt_eps]  # baseline order
    lines = []
    say = lambda s="": (print(s), lines.append(s))  # noqa: E731

    if not ids:
        sys.exit("no episodes present in both runs yet")
    rows = []
    for i in ids:
        g, f = episode_metrics(gt_eps[i]), episode_metrics(fl_eps[i])
        gs = [gt_steps.get((i, s["step"]), {}) for s in gt_eps[i]["steps"]]
        n_ids = [json.loads((s.get("perceiver") or {}).get("raw_text") or "{}").get("n_semantic_ids")
                 for s in gs]
        # blank = the whole frame is ONE semantic id. Two causes (analysis/blank_frame_audit.py):
        # the camera pressed against a surface (wall contact) OR geometry the MP3D semantic mesh
        # doesn't label (unannotated) -- roughly half each. Descriptive only: filtering on it
        # would select on the outcome.
        blank = np.mean([n is not None and n <= 1 for n in n_ids]) if n_ids else 0.0
        clause, cats = goal_category(gt_eps[i]["instruction"])
        rows.append({"episode_id": i, "instruction": gt_eps[i]["instruction"].strip(),
                     "goal_clause": clause, "goal_categories": ";".join(cats),
                     "goal_in_vocab": int(bool(cats)), "gt_blank_frame_frac": round(float(blank), 3),
                     **{"gt_" + k: v for k, v in g.items()}, **{"flash_" + k: v for k, v in f.items()}})

    def compare(sub, title):
        n = len(sub)
        say("\n--- {} (N = {} paired episodes) ---".format(title, n))
        if n < 2:
            say("  too few episodes")
            return
        for k in ("SR", "OSR"):
            a = [r["flash_" + k] for r in sub]
            b = [r["gt_" + k] for r in sub]
            b01, b10, p = mcnemar(a, b)
            say("  {:<4} flash {:.3f} [{:.3f}, {:.3f}]  GT {:.3f} [{:.3f}, {:.3f}]  "
                "McNemar exact: GT-only {} / flash-only {}  p={:.3g}".format(
                    k, np.mean(a), *boot_ci(a), np.mean(b), *boot_ci(b), b01, b10, p))
        for k in ("NE", "frac_closed", "SPL", "length"):
            a = np.array([r["flash_" + k] for r in sub])
            b = np.array([r["gt_" + k] for r in sub])
            d = b - a
            w = stats.wilcoxon(b, a).pvalue if np.any(d != 0) else 1.0
            say("  {:<11} flash {:.3f}  GT {:.3f}  paired diff (GT - flash) {:+.3f} "
                "[{:+.3f}, {:+.3f}]  Wilcoxon p={:.3g}".format(k, a.mean(), b.mean(), d.mean(), *boot_ci(d), w))

    say("GROUND-TRUTH PERCEPTION vs FLASH PERCEIVER -- paired, {}, reasoner {}".format(split, reasoner))
    scenes = {gt_eps[i]["scene_id"].split("/")[-1] for i in ids}
    say("{} scene(s): {}".format(len(scenes), ", ".join(sorted(scenes))))
    say("This is perfect perception WITHIN THE 21-CATEGORY VOCABULARY, not perfect understanding of")
    say("the scene: out-of-vocabulary objects and unannotated mesh regions are invisible to both arms.")
    say("Reasoner, seed, prompts and all settings are identical; only the landmark list differs.")
    compare(rows, "all paired episodes")

    # ---- stop analysis, GT run: perception is perfect, so stop failures are decisions ----
    say("\n--- stop analysis (ground-truth run) ---")
    reached_no_stop = [r for r in rows if r["gt_OSR"] and not r["gt_SR"]]
    stopped_far = [r for r in rows if gt_eps[r["episode_id"]]["steps"][-1]["action"] == "stop"
                   and r["gt_NE"] > R]
    say("  reached <= {} m but never stopped within it: {}/{}".format(R, len(reached_no_stop), len(rows)))
    say("  stopped > {} m from the goal:                  {}/{}".format(R, len(stopped_far), len(rows)))
    near = []  # (goal category in list?, stopped?) for every GT step within R of the goal
    for r in rows:
        cats = set(r["goal_categories"].split(";")) - {""}
        for s in gt_eps[r["episode_id"]]["steps"]:
            if s["distance_to_goal"] > R:
                continue
            lms = (gt_steps.get((r["episode_id"], s["step"]), {}).get("perceiver") or {}).get("landmarks") or []
            near.append((bool(cats & {lm["canonical_name"] for lm in lms}), s["action"] == "stop", bool(cats)))
    if near:
        in_vocab = [x for x in near if x[2]]
        seen = [x for x in in_vocab if x[0]]
        say("  steps within {} m of goal: {} (stop on {:.1%})".format(R, len(near), np.mean([x[1] for x in near])))
        say("    of those in episodes with an in-vocab goal ({}): goal category in list on {:.1%}".format(
            len(in_vocab), len(seen) / len(in_vocab) if in_vocab else float("nan")))
        say("    reasoner stopped on {} of the {} goal-visible steps".format(sum(x[1] for x in seen), len(seen)))
    oov = [r for r in rows if not r["goal_in_vocab"]]
    say("  goal object NOT in the 21-category vocabulary: {}/{} episodes (heuristic: last sentence of the "
        "instruction; audit goal_clause in the CSV)".format(len(oov), len(rows)))
    say("  blank GT frames (whole view one semantic id: wall contact OR unannotated mesh, see blank_frame_audit): "
        "mean {:.1%} of steps; {}/{} episodes above 50%".format(
        np.mean([r["gt_blank_frame_frac"] for r in rows]) if rows else 0,
        sum(1 for r in rows if r["gt_blank_frame_frac"] > 0.5), len(rows)))

    out_csv = out_path("gt_perception_episodes", reasoner, split, "csv")
    out_txt = out_path("gt_perception_summary", reasoner, split, "txt")
    with open(out_csv, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    open(out_txt, "w").write("\n".join(lines) + "\n")
    print("\nWrote {}\nWrote {}".format(out_csv, out_txt))


def two_by_two(split):
    """Reasoner x perception on the episodes present in ALL four runs. The
    interaction is (GT gain with qwen3.8-max) - (GT gain with qwen3-vl-plus),
    CI by resampling episodes (all four cells share them, so it stays paired)."""
    cells = {(r, p): load(run_dir(r, p, split))[0] for r in REASONERS for p in ("qwen3vlflash", "groundtruth")}
    ids = [i for i in cells[(REASONERS[0], "qwen3vlflash")] if all(i in c for c in cells.values())]
    if not ids:
        sys.exit("no episodes present in all four runs yet")
    lines = []
    say = lambda s="": (print(s), lines.append(s))  # noqa: E731
    say("REASONER x PERCEPTION (2x2), {}, N = {} episodes present in all four runs".format(split, len(ids)))
    say("Ground truth = perfect perception within the 21-category vocabulary, not perfect scene understanding.")
    for k in ("SR", "OSR", "NE", "frac_closed"):
        v = {c: np.array([episode_metrics(eps[i])[k] for i in ids]) for c, eps in cells.items()}
        gain = {r: v[(r, "groundtruth")] - v[(r, "qwen3vlflash")] for r in REASONERS}
        inter = gain["qwen38max"] - gain["qwen3vlplus"]
        say("\n  {}".format(k))
        for r in REASONERS:
            say("    {:<12} flash {:.3f}  GT {:.3f}  GT gain {:+.3f} [{:+.3f}, {:+.3f}]".format(
                r, v[(r, "qwen3vlflash")].mean(), v[(r, "groundtruth")].mean(),
                gain[r].mean(), *boot_ci(gain[r])))
        say("    interaction (qwen38max gain - qwen3vlplus gain) {:+.3f} [{:+.3f}, {:+.3f}]".format(
            inter.mean(), *boot_ci(inter)))
    out_txt = out_path("gt_perception_2x2", "qwen3vlplus", split, "txt")
    open(out_txt, "w").write("\n".join(lines) + "\n")
    print("\nWrote {}".format(out_txt))


def fixes(split, reasoner="qwen3vlplus"):
    """Progress memory x collision feedback, all with ground-truth perception, paired
    on the same episodes. Each fix is compared to plain GT; the interaction is
    (pm+cf gain) - (pm gain) - (cf gain)."""
    cells = {c: load(run_dir(reasoner, "groundtruth" + c, split))
             for c in ("", "_pm", "_cf", "_pm_cf")}
    ids = [i for i in cells[""][0] if all(i in c[0] for c in cells.values())]
    if not ids:
        sys.exit("no episodes present in all four runs yet")
    lines = []
    say = lambda s="": (print(s), lines.append(s))  # noqa: E731
    name = {"": "GT", "_pm": "GT+memory", "_cf": "GT+collision", "_pm_cf": "GT+memory+collision"}
    say("FIXES on top of ground-truth perception, {}, reasoner {}, N = {} paired episodes".format(
        split, reasoner, len(ids)))
    say("Ground truth = perfect perception within the 21-category vocabulary, not perfect scene understanding.")
    m = {c: [episode_metrics(eps[i]) for i in ids] for c, (eps, _) in cells.items()}
    for k in ("SR", "OSR", "NE", "frac_closed", "length"):
        say("\n  {}".format(k))
        base = np.array([x[k] for x in m[""]])
        say("    {:<20} {:.3f}".format(name[""], base.mean()))
        for c in ("_pm", "_cf", "_pm_cf"):
            v = np.array([x[k] for x in m[c]])
            d = v - base
            if k in ("SR", "OSR"):
                b01, b10, p = mcnemar(base, v)
                test = "McNemar: fix-only {} / GT-only {}  p={:.3g}".format(b01, b10, p)
            else:
                test = "Wilcoxon p={:.3g}".format(stats.wilcoxon(v, base).pvalue if np.any(d != 0) else 1.0)
            say("    {:<20} {:.3f}  vs GT {:+.3f} [{:+.3f}, {:+.3f}]  {}".format(
                name[c], v.mean(), d.mean(), *boot_ci(d), test))
        inter = (np.array([x[k] for x in m["_pm_cf"]]) - np.array([x[k] for x in m["_pm"]])
                 - np.array([x[k] for x in m["_cf"]]) + base)
        say("    interaction (memory x collision) {:+.3f} [{:+.3f}, {:+.3f}]".format(inter.mean(), *boot_ci(inter)))

    say("\n  behaviour per cell")
    for c, (eps, steps) in cells.items():
        E = [eps[i] for i in ids]
        stops = [e for e in E if e["steps"][-1]["action"] == "stop"]
        blank = []
        for e in E:
            for s in e["steps"]:
                n = json.loads((steps.get((str(e["episode_id"]), s["step"]), {}).get("perceiver") or {})
                               .get("raw_text") or "{}").get("n_semantic_ids")
                blank.append(n is not None and n <= 1)
        blocked = sum(1 for e in E for a, b in zip(e["steps"], e["steps"][1:])
                      if a["action"] == "move_forward" and abs(b["distance_to_goal"] - a["distance_to_goal"]) < 1e-3)
        n_fwd = sum(1 for e in E for s in e["steps"][:-1] if s["action"] == "move_forward")
        say("    {:<20} stopped {:>2}/{} (>{} m: {:>2})  blank-frame steps {:.1%}  "
            "forward moves with no DTG change {:.1%}  reached-3m-no-stop {}".format(
                name[c], len(stops), len(E), R, sum(1 for e in stops if e["metrics"]["distance_to_goal"] > R),
                np.mean(blank), blocked / n_fwd if n_fwd else 0,
                sum(1 for e in E if episode_metrics(e)["OSR"] and not M.r2r_success(e))))
    say("  (forward moves with no DTG change ~ blocked by a wall; a sideways slide can also leave DTG unchanged)")
    out_txt = out_path("gt_perception_fixes", reasoner, split, "txt")
    open(out_txt, "w").write("\n".join(lines) + "\n")
    print("\nWrote {}".format(out_txt))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--reasoner", choices=REASONERS, default="qwen3vlplus")
    ap.add_argument("--split", default="val_unseen",
                    help="split directory, e.g. val_unseen or val_unseen_multiscene")
    ap.add_argument("--2x2", dest="two_by_two", action="store_true")
    ap.add_argument("--fixes", action="store_true",
                    help="GT vs GT+progress memory / +collision feedback / +both")
    a = ap.parse_args()
    if a.fixes:
        fixes(a.split, a.reasoner)
    elif a.two_by_two:
        two_by_two(a.split)
    else:
        main(a.reasoner, a.split)
