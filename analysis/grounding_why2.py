"""
grounding_why2.py -- why is the grounding-progress link weak or reversed in some buildings?
EXPLORATORY, READ-ONLY, no API calls. Same 11 buildings and steps as grounding_moderators.py /
grounding_why.py (qwen3-vl-plus V6, multiscene + val_unseen); reuses grounding_why's cached
per-step path geometry (angle to the next geodesic waypoint >= 0.5 m ahead).

  1 heading direction vs sign   (no rendering)
  2 landmark attraction         (re-renders grounded forward steps that cite a landmark)
  3 case-study maps             (analysis/figs/why_case_*.png)

  python analysis/grounding_why2.py
"""
import csv
import os
import re
import sys
from collections import defaultdict

import numpy as np
from scipy import stats

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(_ROOT, "analysis"))
sys.path.insert(0, os.path.join(_ROOT, "src"))
import grounding_moderators as GM  # noqa: E402
import grounding_progress as G  # noqa: E402
import grounding_why as GW  # noqa: E402

FOCUS = ["oLBMNvg9in8", "8194nk5LbLH", "pLe4wQe7qrG", "EU6Fwq7SyZv", "TbHJrupSAjP", "X7HyMhZNoso"]
OUT_CSV = os.path.join(_ROOT, "analysis", "grounding_why2.csv")
OUT_TXT = os.path.join(_ROOT, "analysis", "grounding_why2_summary.txt")
FIG_DIR = os.path.join(_ROOT, "analysis", "figs")
CLOSER_M, AWAY_M = 0.05, 0.01


def load():
    from vln_grounding import metrics as M
    steps = [r for r in GM.load() if r["split"] != "val_seen"]
    geo = GW.geometry(steps)  # cached
    traces = {}
    for split in ("val_unseen", "val_unseen_multiscene"):
        for run, perc in G.RUNS_BY_SPLIT[split].items():
            d = os.path.join(_ROOT, "outputs", "v6_qwen3vlplus_seed100_perc{}".format(perc), split)
            for s in M.load_steps(M.traces_for(os.path.join(d, "traces_episodes.jsonl"))):
                traces[(split, run, str(s["episode_id"]), s["step_id"])] = s
    for r in steps:
        k = (r["split"], r["run"], r["eid"], r["t"])
        ang = geo[k][0]
        r["cos"] = None if ang is None else float(np.cos(np.radians(ang)))
        tr = traces[k]
        r["pose"] = tr["agent_pose"]
        r["cited"] = [e.get("landmark") for e in (tr.get("trace") or {}).get("evidence") or []
                      if isinstance(e, dict) and e.get("landmark")]
        nxt = traces.get((r["split"], r["run"], r["eid"], r["t"] + 1))
        r["next_pos"] = None if nxt is None else nxt["agent_pose"]["position"]
        r["instruction"] = tr.get("instruction", "")
    return steps


def part1(steps, rho, say, rows_out):
    fwd = [r for r in GM.fwd_rows(steps) if r["cos"] is not None]
    say("1. HEADING DIRECTION vs SIGN (forward steps; cos = alignment with the next waypoint on the geodesic path)")
    say("  {:<12} {:>7} {:>9} {:>11} {:>11} {:>15} {:>17}".format(
        "building", "rho", "mean cos", "cos|ground", "cos|ungrnd", "blocked|ground", "blocked|ungrnd"))
    per = {}
    for b in sorted(rho, key=lambda b: rho[b]):
        rs = [r for r in fwd if r["scene"] == b]
        gr, ug = [r for r in rs if r["g"] > 0], [r for r in rs if r["g"] == 0]
        blk = lambda xs: np.mean([abs(r["dd"]) < 1e-3 for r in xs]) if xs else np.nan  # noqa: E731
        per[b] = {"rho": rho[b], "mean_cos": np.mean([r["cos"] for r in rs]),
                  "cos_grounded": np.mean([r["cos"] for r in gr]), "cos_ungrounded": np.mean([r["cos"] for r in ug]),
                  "blocked_grounded": blk(gr), "blocked_ungrounded": blk(ug)}
        p = per[b]
        say("  {:<12} {:>+7.2f} {:>+9.2f} {:>+11.2f} {:>+11.2f} {:>15.1%} {:>17.1%}{}".format(
            b, p["rho"], p["mean_cos"], p["cos_grounded"], p["cos_ungrounded"], p["blocked_grounded"],
            p["blocked_ungrounded"], "   <- focus" if b in FOCUS else ""))
        rows_out.append(dict(part="1", building=b, **{k: round(float(v), 4) for k, v in p.items()}))
    for key in ("mean_cos", "cos_grounded"):
        x = [per[b][key] for b in per]
        y = [per[b]["rho"] for b in per]
        s, p = stats.spearmanr(x, y)
        r, pp = stats.pearsonr(x, y)
        say("  across 11 buildings: {} vs grounding-progress rho: Spearman {:+.2f} (p={:.2g}), Pearson {:+.2f} (p={:.2g})".format(
            key, s, p, r, pp))
    d = [per[b]["cos_grounded"] - per[b]["cos_ungrounded"] for b in per]
    s, p = stats.spearmanr(d, [per[b]["rho"] for b in per])
    say("  across 11 buildings: (cos|grounded - cos|ungrounded) vs rho: Spearman {:+.2f} (p={:.2g})".format(s, p))
    db = [per[b]["blocked_ungrounded"] - per[b]["blocked_grounded"] for b in per]
    s, p = stats.spearmanr(db, [per[b]["rho"] for b in per])
    say("  across 11 buildings: (blocked|ungrounded - blocked|grounded) vs rho: Spearman {:+.2f} (p={:.2g})".format(s, p))
    return per


def instance_positions(env, objs, id2name, sem, names):
    from vln_grounding.semantic_support import candidate_categories  # noqa: F401
    out = []
    for i in set(np.unique(sem).tolist()):
        if id2name.get(int(i)) in names:
            out.append(GW._center(objs[int(i)].aabb))
    return out


def in_instruction(cat, instruction, allow):
    from vln_grounding.semantic_support import SYNONYMS, candidate_categories
    words = set(re.findall(r"[a-z]+", instruction.lower()))
    words |= {w[:-1] for w in words if w.endswith("s")}
    hits = set()
    for w in words:
        hits |= candidate_categories(w, allow)
        hits |= {c for k, syn in SYNONYMS.items() if w in syn for c in candidate_categories(k, allow)}
    return cat in hits


def part2(steps, rho, say, rows_out, keep_cited):
    sys.path.insert(0, os.path.join(_ROOT, "scripts"))
    import measure_perception_miss as pm  # chdirs into habitat-lab
    from vln_grounding import rollout
    from vln_grounding.semantic_support import build_id2name, candidate_categories
    allow = rollout.load_allow_list()
    todo = [r for r in GM.fwd_rows(steps) if r["g"] > 0 and r["cited"] and r["next_pos"] is not None]
    env = rollout.build_env("val_unseen", 160, verify=True)
    env_eps = {str(e.episode_id): e for e in env.episodes}
    by_ep = defaultdict(list)
    for r in todo:
        by_ep[r["eid"]].append(r)
    res = []
    try:
        for eid in sorted(by_ep, key=lambda e: env_eps[e].scene_id):
            rollout.load_episode(env, env_eps[eid])
            objs = env.sim.semantic_scene.objects
            id2name = build_id2name(env.sim.semantic_scene, key="index")
            for r in by_ep[eid]:
                sem, _ = pm._teleport_and_observe(env, r["pose"]["position"], r["pose"]["heading_deg"])
                p0, p1 = np.array(r["pose"]["position"]), np.array(r["next_pos"])
                for cat in r["cited"]:
                    cs = candidate_categories(cat, allow)
                    inst = instance_positions(env, objs, id2name, sem, cs)
                    rec = {"scene": r["scene"], "ep": r["ep"], "t": r["t"], "cat": cat, "dd": r["dd"],
                           "in_instr": in_instruction(cat, r["instruction"], allow), "matched": bool(inst)}
                    if inst:
                        c = min(inst, key=lambda c: np.linalg.norm(c[[0, 2]] - p0[[0, 2]]))
                        rec["dlm"] = float(np.linalg.norm(c[[0, 2]] - p1[[0, 2]]) - np.linalg.norm(c[[0, 2]] - p0[[0, 2]]))
                        rec["pos"] = c
                        keep_cited[(r["ep"], r["t"])].append(c)
                    res.append(rec)
    finally:
        env.close()
    say("\n2. LANDMARK ATTRACTION (grounded forward steps; landmarks the REASONER cited, matched to the nearest visible "
        "ground-truth instance of that category; distances in the floor plane)")
    say("  {:<12} {:>7} {:>8} {:>9} {:>14} {:>16} {:>16}".format(
        "building", "rho", "steps", "matched", "closer-to-lm", "closer-lm&away", "cited-in-instr"))
    per = {}
    for b in sorted(rho, key=lambda b: rho[b]):
        rs = [x for x in res if x["scene"] == b]
        m = [x for x in rs if x["matched"]]
        st = defaultdict(list)
        for x in m:
            st[(x["ep"], x["t"])].append(x)
        n_st = len(st)
        closer = sum(any(x["dlm"] < -CLOSER_M for x in xs) for xs in st.values())
        att = sum(any(x["dlm"] < -CLOSER_M for x in xs) and xs[0]["dd"] > AWAY_M for xs in st.values())
        per[b] = {"rho": rho[b], "cited": len(rs), "matched_share": len(m) / len(rs) if rs else np.nan,
                  "steps": n_st, "closer_share": closer / n_st if n_st else np.nan,
                  "closer_but_away_share": att / n_st if n_st else np.nan,
                  "cited_in_instruction": np.mean([x["in_instr"] for x in rs]) if rs else np.nan}
        p = per[b]
        say("  {:<12} {:>+7.2f} {:>8} {:>9.0%} {:>14.0%} {:>16.0%} {:>16.0%}{}".format(
            b, p["rho"], p["steps"], p["matched_share"], p["closer_share"], p["closer_but_away_share"],
            p["cited_in_instruction"], "   <- focus" if b in FOCUS else ""))
        rows_out.append(dict(part="2", building=b, **{k: round(float(v), 4) for k, v in p.items()}))
    for key in ("closer_but_away_share", "cited_in_instruction"):
        s, pv = stats.spearmanr([per[b][key] for b in per], [per[b]["rho"] for b in per])
        say("  across 11 buildings: {} vs rho: Spearman {:+.2f} (p={:.2g})".format(key, s, pv))
    return per


def part3(steps, say, keep_cited):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import habitat_sim
    from vln_grounding import rollout
    os.makedirs(FIG_DIR, exist_ok=True)
    picks = []
    for b, n, split in (("oLBMNvg9in8", 2, "val_unseen_multiscene"), ("8194nk5LbLH", 2, "val_unseen_multiscene"),
                        ("x8F5xyUWy9e", 1, "val_unseen")):
        eps = defaultdict(list)
        for r in steps:
            if r["scene"] == b and r["split"] == split and r["run"] == "flash":
                eps[r["ep"]].append(r)
        ranked = sorted(eps.values(), key=lambda rs: -sum(1 for r in rs if r["a"] == "move_forward" and r["g"] > 0))
        picks += [(b, rs) for rs in ranked[:n]]
    env = rollout.build_env("val_unseen", 160, verify=True)
    env_eps = {str(e.episode_id): e for e in env.episodes}
    say("\n3. CASE STUDY MAPS (flash perceiver runs; episodes with the most grounded forward steps)")
    try:
        for i, (b, rs) in enumerate(picks, 1):
            rs = sorted(rs, key=lambda r: r["t"])
            ep = env_eps[rs[0]["eid"]]
            rollout.load_episode(env, ep)
            start, goal = np.array(ep.start_position), np.array(ep.goals[0].position)
            path = habitat_sim.ShortestPath()
            path.requested_start, path.requested_end = start, goal
            env.sim.pathfinder.find_path(path)
            sp = np.array([np.array(p) for p in path.points])
            traj = np.array([r["pose"]["position"] for r in rs])
            lo, hi = env.sim.pathfinder.get_bounds()
            mpp = 0.05
            top = env.sim.pathfinder.get_topdown_view(mpp, float(start[1]))
            fig, ax = plt.subplots(figsize=(7, 7))
            ax.imshow(top, cmap="Greys", extent=[lo[0], lo[0] + top.shape[1] * mpp, lo[2] + top.shape[0] * mpp, lo[2]],
                      alpha=0.35)
            ax.plot(sp[:, 0], sp[:, 2], "--", color="tab:green", lw=2, label="shortest path")
            ax.plot(traj[:, 0], traj[:, 2], "-", color="0.6", lw=0.8)
            sc = ax.scatter(traj[:, 0], traj[:, 2], c=[r["g"] for r in rs], cmap="viridis", s=18, zorder=3,
                            label="agent (colour = confirmed landmarks)")
            cited = [c for r in rs for c in keep_cited.get((r["ep"], r["t"]), [])]
            if cited:
                cc = np.array(cited)
                ax.scatter(cc[:, 0], cc[:, 2], marker="x", color="tab:red", s=40, label="cited landmark instances")
            ax.scatter(*start[[0, 2]], marker="o", s=120, facecolor="none", edgecolor="tab:blue", lw=2, label="start")
            ax.scatter(*goal[[0, 2]], marker="*", s=220, color="tab:orange", label="goal")
            pad = 2.0
            pts = np.vstack([traj[:, [0, 2]], sp[:, [0, 2]]])
            ax.set_xlim(pts[:, 0].min() - pad, pts[:, 0].max() + pad)
            ax.set_ylim(pts[:, 1].max() + pad, pts[:, 1].min() - pad)
            ax.set_aspect("equal")
            ax.set_xlabel("x (m)")
            ax.set_ylabel("z (m)")
            final = rs[-1]["d"][-1]
            ax.set_title("{} ep {} (rho building {}) -- start {:.1f} m, final {:.1f} m".format(
                b, rs[0]["eid"], b, rs[0]["d"][0], final), fontsize=9)
            plt.colorbar(sc, ax=ax, fraction=0.035, label="confirmed landmarks")
            ax.legend(loc="best", fontsize=7)
            out = os.path.join(FIG_DIR, "why_case_{}_{}_ep{}.png".format(i, b, rs[0]["eid"]))
            fig.savefig(out, dpi=110, bbox_inches="tight")
            plt.close(fig)
            fwd = [r for r in rs if r["a"] == "move_forward"]
            say("  {}: {} ep {} -- {} steps, start DTG {:.1f} m, min {:.1f}, final {:.1f}; grounded forward steps {} "
                "(mean DTG change {:+.3f}) vs ungrounded {} ({:+.3f}); instruction: {}".format(
                    os.path.basename(out), b, rs[0]["eid"], len(rs), rs[0]["d"][0], min(rs[0]["d"]), final,
                    sum(r["g"] > 0 for r in fwd), np.mean([r["d"][r["t"] + 1] - r["d"][r["t"]] for r in fwd if r["g"] > 0] or [np.nan]),
                    sum(r["g"] == 0 for r in fwd), np.mean([r["d"][r["t"] + 1] - r["d"][r["t"]] for r in fwd if r["g"] == 0] or [np.nan]),
                    rs[0]["instruction"].strip()[:110]))
    finally:
        env.close()


def main():
    steps = load()
    rho = {r["building"]: float(r["spearman"]) for r in csv.DictReader(open(GW.OUT_CSV)) if r.get("test") == "1"}
    lines, rows = [], []
    say = lambda s="": (print(s), lines.append(s))  # noqa: E731
    say("GROUNDING WHY 2 -- weak / reversed buildings (EXPLORATORY, correlational). Focus: {}. rho = per-building "
        "Spearman(confirmed count, DTG change), forward steps (grounding_why test 1; negative = grounding goes with "
        "progress).\n".format(", ".join(FOCUS)))
    part1(steps, rho, say, rows)
    keep = defaultdict(list)
    part2(steps, rho, say, rows, keep)
    part3(steps, say, keep)
    say("\nPLAIN LANGUAGE: written after reviewing the numbers and maps above.")
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(OUT_CSV, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    open(OUT_TXT, "w").write("\n".join(lines) + "\n")
    print("\nWrote {}\nWrote {}".format(OUT_CSV, OUT_TXT))


if __name__ == "__main__":
    main()
