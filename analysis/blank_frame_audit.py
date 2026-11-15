"""
blank_frame_audit.py -- how much of the "perfect perception" runs was the
ground-truth perceiver actually blind? READ-ONLY (re-renders logged poses; no
API calls, no navigation).

A frame is BLANK when the semantic observation has a single id (the whole view is
one label). Each blank frame is classified from the re-rendered depth:
  wall_contact            median depth < 0.5 m (camera pressed against a surface)
  unannotated             median depth >= 0.5 m AND surfaces within 3 m (10th-percentile
                          depth <= 3 m): geometry is there, the MP3D semantic mesh doesn't label it
  unannotated_far         median depth >= 0.5 m, nothing within 3 m
Runs: ground-truth-perception V6 runs on val_unseen_multiscene (44 episodes each).

  python analysis/blank_frame_audit.py
"""
import csv
import os
import sys
from collections import Counter, defaultdict

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(_ROOT, "src"))
sys.path.insert(0, os.path.join(_ROOT, "scripts"))
import measure_perception_miss as pm  # noqa: E402  (chdirs into habitat-lab; teleport helper)

import numpy as np  # noqa: E402
from vln_grounding import metrics as M, rollout  # noqa: E402

RUNS = [("v6_qwen3vlplus_seed100_percgroundtruth", "val_unseen_multiscene", "GT 60"),
        ("v6_qwen3vlplus_seed100_percgroundtruth_cf", "val_unseen_multiscene", "GT+collision 60"),
        ("v6_qwen3vlplus_seed100_percgroundtruth_cf", "val_unseen_multiscene_ms150", "GT+collision 150"),
        ("v6_qwen3vlplus_seed100_percgroundtruth_pm", "val_unseen_multiscene", "GT+memory 60"),
        ("v6_qwen3vlplus_seed100_percgroundtruth_pm_cf", "val_unseen_multiscene", "GT+memory+collision 60"),
        ("v6_qwen38max_seed100_percgroundtruth", "val_unseen_multiscene", "qwen3.8-max GT 60")]
OUT_CSV = os.path.join(_ROOT, "analysis", "blank_frame_audit.csv")
OUT_TXT = os.path.join(_ROOT, "analysis", "blank_frame_audit.txt")
R = M.SUCCESS_RADIUS


def classify(sem, depth_m):
    if np.unique(sem).size > 1:
        return "none"
    if float(np.median(depth_m)) < 0.5:
        return "wall_contact"
    return "unannotated" if float(np.percentile(depth_m, 10)) <= 3.0 else "unannotated_far"


def main():
    env = rollout.build_env("val_unseen", 160, verify=True)
    env_eps = {str(e.episode_id): e for e in env.episodes}
    rows = []
    try:
        for run, split, label in RUNS:
            d = os.path.join(_ROOT, "outputs", run, split)
            eps = M.load_jsonl(os.path.join(d, "traces_episodes.jsonl"))
            tr = {(str(s["episode_id"]), s["step_id"]): s for s in M.load_steps(os.path.join(d, "traces.jsonl"))}
            for e in eps:
                eid = str(e["episode_id"])
                rollout.load_episode(env, env_eps[eid])
                scene = e["scene_id"].split("/")[-1].split(".")[0]
                arrival = min(s["distance_to_goal"] for s in e["steps"]) <= R
                for s in e["steps"]:
                    pose = tr[(eid, s["step"])]["agent_pose"]
                    sem, depth = pm._teleport_and_observe(env, pose["position"], pose["heading_deg"])
                    rows.append({"run": label, "run_id": run, "split": split, "scene": scene, "episode_id": eid,
                                 "step": s["step"], "dtg": round(s["distance_to_goal"], 3),
                                 "near_goal_arrival": int(arrival and s["distance_to_goal"] <= R),
                                 "blank_reason": classify(sem, depth * pm.MAX_DEPTH_M),
                                 "depth_median_m": round(float(np.median(depth)) * pm.MAX_DEPTH_M, 2)})
            print("  {}: {} steps".format(label, sum(r["run"] == label for r in rows)))
    finally:
        env.close()
    with open(OUT_CSV, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    L = []
    say = lambda s="": (print(s), L.append(s))  # noqa: E731
    say("BLANK-FRAME AUDIT of the ground-truth-perception runs (multiscene, re-rendered at logged poses)")
    say("blank = one semantic id in view. wall_contact: median depth < 0.5 m; unannotated: median >= 0.5 m and "
        "surfaces within 3 m (10th-pct depth <= 3 m); unannotated_far: nothing within 3 m.")

    def line(xs):
        c = Counter(x["blank_reason"] for x in xs)
        n = len(xs)
        return "n={:5d}  unannotated {:5.1%}  wall_contact {:5.1%}  unannotated_far {:5.1%}  (any blank {:5.1%})".format(
            n, c["unannotated"] / n, c["wall_contact"] / n, c["unannotated_far"] / n, 1 - c["none"] / n) if n else "n=0"

    say("\nOVERALL (all steps)")
    for _, _, label in RUNS:
        say("  {:<24} {}".format(label, line([r for r in rows if r["run"] == label])))
    say("\nNEAR-GOAL steps of arrival episodes (DTG <= {} m)".format(R))
    for _, _, label in RUNS:
        xs = [r for r in rows if r["run"] == label and r["near_goal_arrival"]]
        say("  {:<24} {}  [{} arrival episodes]".format(label, line(xs), len({x["episode_id"] for x in xs})))
    say("\nPER SCENE (all six runs pooled; unannotated share of steps)")
    by = defaultdict(list)
    for r in rows:
        by[r["scene"]].append(r)
    for sc, xs in sorted(by.items(), key=lambda kv: -np.mean([x["blank_reason"] == "unannotated" for x in kv[1]])):
        say("  {:<12} {}".format(sc, line(xs)))
    say("\nPlain language: written after reviewing the numbers above.")
    open(OUT_TXT, "w").write("\n".join(L) + "\n")
    print("\nWrote {}\nWrote {}".format(OUT_CSV, OUT_TXT))


if __name__ == "__main__":
    main()
