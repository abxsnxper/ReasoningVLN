"""
stairs_check.py -- multi-floor episodes: why does the agent fail to take the stairs to the goal?
EXPLORATORY, READ-ONLY (no API calls; the simulator is used only for navmesh/semantic-scene queries
and to roll out the ShortestPathFollower from each episode's start).

Runs: qwen3-vl-plus V6 runs used in the grounding analyses (val_unseen: flash, 4b, 8b, plus, 30b;
multiscene: flash, 4b-base, 4b-ft, 4b-r2r-ft) + ground-truth multiscene runs (GT, +collision 60/150,
+memory, +memory+collision, qwen3.8-max GT).

  multi-floor   |goal height - start height| > 1.5 m (dataset positions)
  floor change  agent height ever differs from its start height by > 1 m (logged poses)
  near stairs   agent within 3 m of the nearest point of a 'stairs' semantic object's box
  facing stairs heading within 30 deg of the direction to that nearest point (floor plane)

  python analysis/stairs_check.py
"""
import csv
import gzip
import json
import os
import re
import sys
from collections import Counter, defaultdict

import numpy as np

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(_ROOT, "src"))
sys.path.insert(0, os.path.join(_ROOT, "scripts"))
import measure_perception_miss as pm  # noqa: E402,F401  (chdirs into habitat-lab)
from vln_grounding import metrics as M, rollout  # noqa: E402

R = M.SUCCESS_RADIUS
MULTI_M, CLIMB_M, NEAR_STAIRS_M, FACE_DEG = 1.5, 1.0, 3.0, 30.0
RUNS = ([("v6_qwen3vlplus_seed100_perc" + p, "val_unseen", "vlplus+" + n) for p, n in
         (("qwen3vlflash", "flash"), ("qwen3vl4b", "4b"), ("qwen3vl8b", "8b"), ("qwen3vlplus", "plus"),
          ("qwen3vl30ba3b", "30b"))] +
        [("v6_qwen3vlplus_seed100_perc" + p, "val_unseen_multiscene", "vlplus+" + n) for p, n in
         (("qwen3vlflash", "flash"), ("qwenvl4bbase", "4b-base"), ("qwenvl4bft", "4b-ft"), ("qwenvl4br2rft", "4b-r2r-ft"),
          ("groundtruth", "GT"), ("groundtruth_cf", "GT+cf"), ("groundtruth_pm", "GT+pm"), ("groundtruth_pm_cf", "GT+pm+cf"))] +
        [("v6_qwen3vlplus_seed100_percgroundtruth_cf", "val_unseen_multiscene_ms150", "vlplus+GT+cf 150"),
         ("v6_qwen38max_seed100_percgroundtruth", "val_unseen_multiscene", "38max+GT")])
STAIR_WORDS = re.compile(r"\b(stair|stairs|staircase|stairway|steps|step|flight|upstairs|downstairs)\b", re.I)
OUT_CSV = os.path.join(_ROOT, "analysis", "stairs_check.csv")
OUT_TXT = os.path.join(_ROOT, "analysis", "stairs_check_summary.txt")


def box_point(lo, hi, p):
    return np.minimum(np.maximum(p, lo), hi)


def main():
    from habitat.tasks.nav.shortest_path_follower import ShortestPathFollower
    from habitat_sim.errors import GreedyFollowerError
    ds = {str(e["episode_id"]): e for e in json.load(gzip.open(os.path.join(
        _ROOT, "habitat-lab", "data", "datasets", "vln", "mp3d", "r2r", "v1", "val_unseen", "val_unseen.json.gz")))["episodes"]}
    env = rollout.build_env("val_unseen", 500, verify=True)
    env_eps = {str(e.episode_id): e for e in env.episodes}

    data = []  # (run label, run, split, episode record, traces)
    for run, split, label in RUNS:
        f = os.path.join(_ROOT, "outputs", run, split, "traces_episodes.jsonl")
        eps = M.load_jsonl(f)
        tr = {(str(s["episode_id"]), s["step_id"]): s for s in M.load_steps(M.traces_for(f))}
        data += [(label, run, split, e, tr) for e in eps]
    uniq = sorted({str(e["episode_id"]) for _, _, _, e, _ in data}, key=lambda i: env_eps[i].scene_id)

    scene_info, follower_ok = {}, {}
    try:
        for eid in uniq:
            ep = env_eps[eid]
            rollout.load_episode(env, ep)
            sc = ep.scene_id.split("/")[-1].split(".")[0]
            if sc not in scene_info:
                boxes = [(np.array(o.aabb.min, dtype=float), np.array(o.aabb.max, dtype=float))  # magnum Range3D
                         for o in env.sim.semantic_scene.objects
                         if o is not None and o.category is not None and o.category.name() == "stairs"]
                scene_info[sc] = boxes
            if abs(ep.goals[0].position[1] - ep.start_position[1]) > MULTI_M:
                fol = ShortestPathFollower(env.sim, 0.5, return_one_hot=False, stop_on_error=False)
                reached = False
                for _ in range(500):
                    try:
                        a = fol.get_next_action(ep.goals[0].position)
                    except GreedyFollowerError:
                        a = None
                    if a is None:
                        break
                    if int(a) == 0:
                        reached = True
                        break
                    env.step(int(a))
                y0 = ep.start_position[1]
                follower_ok[eid] = (reached, round(float(env.get_metrics()["distance_to_goal"]), 2),
                                    round(float(abs(env.sim.get_agent(0).get_state().position[1] - y0)), 2))
    finally:
        env.close()

    rows, step_rows = [], []
    for label, run, split, e, tr in data:
        eid = str(e["episode_id"])
        d = ds[eid]
        sc = d["scene_id"].split("/")[-2]
        y0, gy = d["start_position"][1], d["goals"][0]["position"][1]
        multi = abs(gy - y0) > MULTI_M
        ys, near, blocked_near, facing_near, list_st, conf_st, cite_st = [], 0, 0, 0, 0, 0, 0
        st = e["steps"]
        for i, s in enumerate(st):
            t = tr[(eid, s["step"])]
            pos = np.array(t["agent_pose"]["position"], dtype=float)
            ys.append(pos[1])
            p = t.get("perceiver") or {}
            list_st += any(lm.get("canonical_name") == "stairs" for lm in p.get("landmarks") or [])
            conf_st += any(x.get("canonical_name") == "stairs" and x.get("present") for x in p.get("psr_detail") or [])
            cite_st += any((ev or {}).get("landmark") == "stairs" for ev in ((s.get("trace") or {}).get("evidence") or []))
            if multi and scene_info[sc]:
                pts = [box_point(lo, hi, pos) for lo, hi in scene_info[sc]]
                k = int(np.argmin([np.linalg.norm(q - pos) for q in pts]))
                dist = float(np.linalg.norm(pts[k] - pos))
                if dist <= NEAR_STAIRS_M:
                    v = (pts[k] - pos)[[0, 2]]
                    h = np.radians(t["agent_pose"]["heading_deg"])
                    fwd = np.array([-np.sin(h), -np.cos(h)])
                    ang = 0.0 if np.linalg.norm(v) < 1e-6 else float(np.degrees(np.arccos(np.clip(fwd @ v / np.linalg.norm(v), -1, 1))))
                    nxt = st[i + 1]["distance_to_goal"] if i + 1 < len(st) else e["metrics"]["distance_to_goal"]
                    fwd_move = s["action"] == "move_forward"
                    blk = fwd_move and abs(nxt - s["distance_to_goal"]) < 1e-3
                    near += 1
                    facing_near += ang <= FACE_DEG
                    step_rows.append({"label": label, "fwd": fwd_move, "blocked": blk, "facing": ang <= FACE_DEG})
        osr = min([s["distance_to_goal"] for s in st] + [e["metrics"]["distance_to_goal"]]) <= R
        rows.append({"run": label, "run_id": run, "split": split, "building": sc, "episode_id": eid,
                     "multi_floor": int(multi), "goal_dy": round(gy - y0, 2), "n_steps": len(st),
                     "max_height_change": round(max(abs(y - y0) for y in ys), 2),
                     "changed_floor": int(max(abs(y - y0) for y in ys) > CLIMB_M),
                     "final_height_vs_goal": round(ys[-1] - gy, 2),
                     "SR": int(M.r2r_success(e)), "OSR": int(osr),
                     "follower_reached": (follower_ok.get(eid) or (None,))[0],
                     "stairs_in_list_share": round(list_st / len(st), 4), "stairs_confirmed_share": round(conf_st / len(st), 4),
                     "stairs_cited_share": round(cite_st / len(st), 4),
                     "instruction_mentions_stairs": int(bool(STAIR_WORDS.search(e["instruction"]))),
                     "steps_near_stairs": near, "facing_stairs_when_near": facing_near})
    with open(OUT_CSV, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    L = []
    say = lambda s="": (print(s), L.append(s))  # noqa: E731
    say("STAIRS CHECK (exploratory, read-only). multi-floor = |goal - start height| > {} m; floor change = agent height "
        "differs from start by > {} m; near stairs = within {} m of a 'stairs' object's box.".format(MULTI_M, CLIMB_M, NEAR_STAIRS_M))
    mf = [r for r in rows if r["multi_floor"]]
    sf = [r for r in rows if not r["multi_floor"]]
    ue = {r["episode_id"] for r in mf}
    say("\n1. MULTI-FLOOR EPISODES: {} unique episodes of {} ({} episode-runs of {})".format(
        len(ue), len({r["episode_id"] for r in rows}), len(mf), len(rows)))
    by_b = defaultdict(set)
    for r in rows:
        if r["multi_floor"]:
            by_b[r["building"]].add(r["episode_id"])
    tot_b = defaultdict(set)
    for r in rows:
        tot_b[r["building"]].add(r["episode_id"])
    say("  per building (multi-floor / all unique episodes): " + ", ".join(
        "{} {}/{}".format(b, len(by_b.get(b, ())), len(tot_b[b])) for b in sorted(tot_b, key=lambda b: -len(by_b.get(b, ())))))
    for name, xs in (("multi-floor", mf), ("same-floor", sf)):
        say("  {:<12} episode-runs {:4d}  SR {:.1%}  OSR {:.1%}".format(name, len(xs), np.mean([r["SR"] for r in xs]),
                                                                       np.mean([r["OSR"] for r in xs])))
    say("  per run (multi-floor episodes only): " + "; ".join(
        "{} n={} OSR {:.0%} changed floor {:.0%}".format(lab, len(xs), np.mean([r["OSR"] for r in xs]),
                                                        np.mean([r["changed_floor"] for r in xs]))
        for lab, xs in sorted(((lab, [r for r in mf if r["run"] == lab]) for lab in dict.fromkeys(r["run"] for r in rows)),
                              key=lambda kv: kv[0]) if xs))

    say("\n2. FLOOR CHANGE AND NAVIGABILITY (multi-floor episodes)")
    say("  agent height changed by > {} m: {}/{} episode-runs ({:.0%}); of those, ended within 1 m of the goal's "
        "height: {}".format(CLIMB_M, sum(r["changed_floor"] for r in mf), len(mf), np.mean([r["changed_floor"] for r in mf]),
                           sum(1 for r in mf if r["changed_floor"] and abs(r["final_height_vs_goal"]) < 1.0)))
    say("  climbed in the goal's direction (sign of max height change matches goal): computed per episode in the CSV "
        "(final_height_vs_goal)")
    fo = {eid: follower_ok[eid] for eid in ue}
    say("  ShortestPathFollower from the start: reached the goal (<= 0.5 m) in {}/{} unique multi-floor episodes; "
        "failures: {}".format(sum(v[0] for v in fo.values()), len(fo),
                              ", ".join("{} (stopped {} m away, height change {} m)".format(k, v[1], v[2])
                                        for k, v in fo.items() if not v[0]) or "none"))

    say("\n3. SEEING AND CITING STAIRS (multi-floor episodes; shares of steps)")
    for lab in dict.fromkeys(r["run"] for r in mf):
        xs = [r for r in mf if r["run"] == lab]
        say("  {:<18} n={:3d}  stairs in list {:5.1%}  confirmed {:5.1%}  cited {:5.1%}  instruction mentions stairs "
            "{:.0%}".format(lab, len(xs), np.mean([r["stairs_in_list_share"] for r in xs]),
                            np.mean([r["stairs_confirmed_share"] for r in xs]), np.mean([r["stairs_cited_share"] for r in xs]),
                            np.mean([r["instruction_mentions_stairs"] for r in xs])))

    say("\n4. STEPS WITHIN {} m OF A STAIRCASE (multi-floor episodes)".format(NEAR_STAIRS_M))
    n_near = len(step_rows)
    fwd = [r for r in step_rows if r["fwd"]]
    say("  near-stairs steps {} ({:.1%} of multi-floor steps); facing the stairs on {:.1%}; forward moves {}, of which "
        "blocked {:.1%}; forward moves while facing the stairs {}, blocked {:.1%}".format(
            n_near, n_near / max(1, sum(r["n_steps"] for r in mf)), np.mean([r["facing"] for r in step_rows]) if step_rows else 0,
            len(fwd), np.mean([r["blocked"] for r in fwd]) if fwd else 0, sum(r["facing"] for r in fwd),
            np.mean([r["blocked"] for r in fwd if r["facing"]]) if any(r["facing"] for r in fwd) else 0))
    say("\nPLAIN LANGUAGE: written after reviewing the numbers above.")
    open(OUT_TXT, "w").write("\n".join(L) + "\n")
    print("\nWrote {}\nWrote {}".format(OUT_CSV, OUT_TXT))


if __name__ == "__main__":
    main()
