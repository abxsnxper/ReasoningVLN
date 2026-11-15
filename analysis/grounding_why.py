"""
grounding_why.py -- why does the grounding-progress link vary by building? EXPLORATORY.
READ-ONLY, no API calls. Same 11 buildings and step definitions as grounding_moderators.py
(multiscene + val_unseen, qwen3-vl-plus V6 runs; forward steps; Spearman of confirmed-landmark
count vs single-step DTG change).

  python analysis/grounding_why.py --test1     # noise check: split-half reliability + random effects
"""
import argparse
import csv
import os
import sys
from collections import defaultdict

import numpy as np
from scipy import stats

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(_ROOT, "analysis"))
import grounding_moderators as GM  # noqa: E402  (load() uses only cached blank frames / destinations)
import grounding_progress as G  # noqa: E402

OUT_CSV = os.path.join(_ROOT, "analysis", "grounding_why.csv")
OUT_TXT = os.path.join(_ROOT, "analysis", "grounding_why_summary.txt")
N_SPLITS, B = 200, 1000


def forward_by_building(steps):
    by = defaultdict(lambda: defaultdict(list))  # building -> episode -> forward rows
    for r in GM.fwd_rows(steps):
        by[r["scene"]][r["ep"]].append(r)
    return by


def rho_of(rows):
    return G.spearman(rows, "g", "dd")


def random_effects(z, v):
    """DerSimonian-Laird on Fisher z. Returns (pooled r, lo, hi, I2, tau)."""
    z, v = np.asarray(z), np.asarray(v)
    w = 1 / v
    zf = (w * z).sum() / w.sum()
    q = (w * (z - zf) ** 2).sum()
    k = len(z)
    tau2 = max(0.0, (q - (k - 1)) / (w.sum() - (w ** 2).sum() / w.sum()))
    wr = 1 / (v + tau2)
    zr = (wr * z).sum() / wr.sum()
    se = np.sqrt(1 / wr.sum())
    i2 = max(0.0, (q - (k - 1)) / q) if q > 0 else 0.0
    return np.tanh(zr), np.tanh(zr - 1.96 * se), np.tanh(zr + 1.96 * se), i2, np.sqrt(tau2)


def test1(lines, rows_out):
    say = lambda s="": (print(s), lines.append(s))  # noqa: E731
    steps = [r for r in GM.load() if r["split"] != "val_seen"]
    by = forward_by_building(steps)
    blds = sorted(by)
    say("TEST 1 -- NOISE CHECK (exploratory). {} buildings, forward steps; per-building statistic = Spearman("
        "confirmed-landmark count, single-step DTG change).".format(len(blds)))
    full = {b: rho_of([r for ep in by[b].values() for r in ep]) for b in blds}

    # a) split-half reliability across buildings
    rng = np.random.default_rng(0)
    rs, ha_all, hb_all = [], defaultdict(list), defaultdict(list)
    for _ in range(N_SPLITS):
        ha, hb = [], []
        for b in blds:
            eps = list(by[b])
            perm = rng.permutation(len(eps))
            half = len(eps) // 2
            a = [r for i in perm[:half] for r in by[b][eps[i]]]
            c = [r for i in perm[half:] for r in by[b][eps[i]]]
            va, vb = rho_of(a), rho_of(c)
            ha.append(va)
            hb.append(vb)
            ha_all[b].append(va)
            hb_all[b].append(vb)
        ok = [(x, y) for x, y in zip(ha, hb) if x is not None and y is not None]
        rs.append(stats.pearsonr([x for x, _ in ok], [y for _, y in ok])[0])
    rs = np.array(rs)
    r_mean = float(np.mean(rs))
    sb = lambda r: 2 * r / (1 + r)  # noqa: E731
    say("\n(a) SPLIT-HALF RELIABILITY ({} random episode splits per building)".format(N_SPLITS))
    say("  correlation across buildings between half-A and half-B Spearman: mean {:+.3f} (2.5-97.5% of splits "
        "{:+.3f}..{:+.3f})".format(r_mean, *np.percentile(rs, [2.5, 97.5])))
    say("  Spearman-Brown adjusted (full-data reliability): {:+.3f} (split range {:+.3f}..{:+.3f})".format(
        sb(r_mean), *[sb(x) for x in np.percentile(rs, [2.5, 97.5])]))
    say("  per building: full-data Spearman, and the half-sample Spearman's 2.5-97.5% range across splits:")
    for b in sorted(blds, key=lambda b: full[b]):
        h = [x for x in ha_all[b] + hb_all[b] if x is not None]
        say("    {:<12} eps {:>3}  fwd steps {:>5}  rho {:+.3f}   half-sample range {:+.2f}..{:+.2f}".format(
            b, len(by[b]), sum(len(v) for v in by[b].values()), full[b], *np.percentile(h, [2.5, 97.5])))

    # b) random effects: episode-cluster bootstrap SEs vs step-level SEs
    z, v_boot, v_step = [], [], []
    for b in blds:
        eps = list(by[b])
        zs = []
        for _ in range(B):
            pick = rng.integers(0, len(eps), len(eps))
            val = rho_of([r for i in pick for r in by[b][eps[i]]])
            if val is not None:
                zs.append(np.arctanh(np.clip(val, -0.999, 0.999)))
        n = sum(len(v) for v in by[b].values())
        z.append(np.arctanh(full[b]))
        v_boot.append(np.var(zs, ddof=1))
        v_step.append(1.06 / (n - 3))  # Fieller-style variance of Fisher z for Spearman, steps treated as independent
        rows_out.append({"test": "1", "building": b, "episodes": len(eps), "forward_steps": n,
                         "spearman": round(full[b], 4), "se_z_episode_bootstrap": round(float(np.sqrt(v_boot[-1])), 4),
                         "se_z_step_level": round(float(np.sqrt(v_step[-1])), 4)})
    say("\n(b) RANDOM-EFFECTS POOLING (DerSimonian-Laird on Fisher z)")
    for name, v in (("episode-cluster bootstrap SEs", v_boot), ("step-level SEs (steps independent)", v_step)):
        r, lo, hi, i2, tau = random_effects(z, v)
        say("  {:<36} pooled {:+.3f} [{:+.3f}, {:+.3f}]  I^2 {:.0%}  tau {:.2f}".format(name, r, lo, hi, i2, tau))
    ratio = np.sqrt(np.array(v_boot) / np.array(v_step))
    say("  episode-bootstrap SE / step-level SE per building: median {:.1f}x (range {:.1f}x..{:.1f}x)".format(
        np.median(ratio), ratio.min(), ratio.max()))


# --------------------------------------------------------------------------- #
# tests 2 + 3: per-step geometry (re-rendered, cached)
# --------------------------------------------------------------------------- #
STEP_CACHE = os.path.join(_ROOT, "analysis", "grounding_why_step_cache.csv")
WAYPOINT_M, ALIGN_DEG, ON_ROUTE_M, FLOOR_DY = 0.5, 30.0, 1.5, 2.5


def _center(aabb):
    c = getattr(aabb, "center")
    return np.array(c() if callable(c) else c, dtype=float)


def _seg_dist_xz(p, a, b):
    ab, ap = b - a, p - a
    t = np.clip(ap @ ab / (ab @ ab), 0, 1) if ab @ ab > 0 else 0.0
    return float(np.linalg.norm(ap - t * ab))


def geometry(steps):
    """{(split, run, eid, t): (angle_deg, on_route_count, off_route_count)} -- cached."""
    cache = {}
    if os.path.exists(STEP_CACHE):
        for r in csv.DictReader(open(STEP_CACHE)):
            cache[(r["split"], r["run"], r["eid"], int(r["t"]))] = (
                float(r["angle_deg"]) if r["angle_deg"] else None, int(r["on_route"]), int(r["off_route"]))
    todo = [r for r in steps if (r["split"], r["run"], r["eid"], r["t"]) not in cache]
    if todo:
        sys.path.insert(0, os.path.join(_ROOT, "scripts"))
        sys.path.insert(0, os.path.join(_ROOT, "src"))
        import measure_perception_miss as pm  # chdirs into habitat-lab
        import habitat_sim
        from vln_grounding import metrics as M, rollout
        from vln_grounding.semantic_support import build_id2name, candidate_categories
        poses, dets = {}, {}
        for split in ("val_unseen", "val_unseen_multiscene"):
            for run, perc in G.RUNS_BY_SPLIT[split].items():
                d = os.path.join(_ROOT, "outputs", "v6_qwen3vlplus_seed100_perc{}".format(perc), split)
                for s in M.load_steps(M.traces_for(os.path.join(d, "traces_episodes.jsonl"))):
                    k = (split, run, str(s["episode_id"]), s["step_id"])
                    poses[k] = s["agent_pose"]
                    dets[k] = [x["canonical_name"] for x in (s.get("perceiver") or {}).get("psr_detail") or []
                               if x.get("present")]
        allow = rollout.load_allow_list()
        env = rollout.build_env("val_unseen", 160, verify=True)
        env_eps = {str(e.episode_id): e for e in env.episodes}
        by_ep = defaultdict(list)
        for r in todo:
            by_ep[r["eid"]].append(r)
        try:
            for n, eid in enumerate(sorted(by_ep, key=lambda e: env_eps[e].scene_id), 1):
                rollout.load_episode(env, env_eps[eid])
                goal = np.array(env.current_episode.goals[0].position, dtype=float)
                objs = env.sim.semantic_scene.objects
                id2name = build_id2name(env.sim.semantic_scene, key="index")
                for r in by_ep[eid]:
                    k = (r["split"], r["run"], r["eid"], r["t"])
                    pose = poses[k]
                    pos = np.array(pose["position"], dtype=float)
                    path = habitat_sim.ShortestPath()
                    path.requested_start, path.requested_end = pos, goal
                    angle, on, off = None, 0, 0
                    if env.sim.pathfinder.find_path(path) and len(path.points) >= 2:
                        pts = [np.array(p, dtype=float) for p in path.points]
                        acc, way = 0.0, pts[-1]
                        for a, b in zip(pts, pts[1:]):
                            acc += np.linalg.norm(b - a)
                            if acc >= WAYPOINT_M:
                                way = b
                                break
                        h = np.radians(pose["heading_deg"])
                        fwd = np.array([-np.sin(h), -np.cos(h)])  # habitat: rotation about +y of (0, 0, -1)
                        v = (way - pos)[[0, 2]]
                        if np.linalg.norm(v) > 1e-6:
                            angle = float(np.degrees(np.arccos(np.clip(fwd @ v / np.linalg.norm(v), -1, 1))))
                        if dets[k]:
                            sem, _ = pm._teleport_and_observe(env, pose["position"], pose["heading_deg"])
                            vis = set(np.unique(sem).tolist())
                            for cat in dets[k]:
                                names = candidate_categories(cat, allow)
                                ids = [i for i in vis if id2name.get(int(i)) in names]
                                ds = []
                                for i in ids:
                                    c = _center(objs[int(i)].aabb)
                                    near_floor = [p for p in pts if abs(c[1] - p[1]) < FLOOR_DY]
                                    if len(near_floor) >= 1:
                                        segs = list(zip(pts, pts[1:])) or [(pts[0], pts[0])]
                                        ds.append(min(_seg_dist_xz(c[[0, 2]], a[[0, 2]], b[[0, 2]]) for a, b in segs
                                                      if abs(c[1] - a[1]) < FLOOR_DY or abs(c[1] - b[1]) < FLOOR_DY))
                                if ds and min(ds) <= ON_ROUTE_M:
                                    on += 1
                                else:
                                    off += 1
                    cache[k] = (angle, on, off)
                if n % 50 == 0:
                    print("  geometry: {}/{} episodes".format(n, len(by_ep)))
        finally:
            env.close()
        with open(STEP_CACHE, "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["split", "run", "eid", "t", "angle_deg", "on_route", "off_route"])
            for (sp, run, eid, t), (ang, on, off) in sorted(cache.items()):
                w.writerow([sp, run, eid, t, "" if ang is None else round(ang, 2), on, off])
    return cache


def fe_ols(rows, xs, y="dd"):
    """Episode fixed effects OLS; returns coefficients for regressors xs (None if singular)."""
    by = defaultdict(list)
    for r in rows:
        by[r["ep"]].append(r)
    X, Y = [], []
    for rs in by.values():
        m = np.array([[r[x] for x in xs] for r in rs], float)
        v = np.array([r[y] for r in rs], float)
        X.append(m - m.mean(0))
        Y.append(v - v.mean())
    X, Y = np.vstack(X), np.concatenate(Y)
    if np.linalg.matrix_rank(X) < len(xs):
        return None
    return np.linalg.lstsq(X, Y, rcond=None)[0]


def coef_ci(rows, xs, idx, key):
    est = fe_ols(rows, xs)
    lo, hi = G.cluster_boot(rows, lambda s: (lambda c: None if c is None else c[idx])(fe_ols(s, xs)), key=key)
    return (None if est is None else float(est[idx])), lo, hi


def test23(lines, rows_out):
    say = lambda s="": (print(s), lines.append(s))  # noqa: E731
    steps = [r for r in GM.load() if r["split"] != "val_seen"]
    geo = geometry(steps)
    for r in steps:
        ang, on, off = geo[(r["split"], r["run"], r["eid"], r["t"])]
        r["angle"], r["on"], r["off"] = ang, on, off
        r["aligned"] = None if ang is None else int(ang <= ALIGN_DEG)
        r["cos"] = None if ang is None else float(np.cos(np.radians(ang)))
        r["grounded"] = int(r["g"] > 0)
    ok = [r for r in steps if r["angle"] is not None]
    fwd = [r for r in GM.fwd_rows(ok)]
    blds = sorted({r["scene"] for r in steps})
    say("\nTESTS 2 + 3 (exploratory). {} steps with a valid path ({} without), {} forward steps.".format(
        len(ok), len(steps) - len(ok), len(fwd)))
    al, mis = [r["dd"] for r in fwd if r["aligned"]], [r["dd"] for r in fwd if not r["aligned"]]
    say("  sanity check (heading convention): forward steps aligned within {} deg change DTG by {:+.3f} m on average "
        "(n={}), misaligned by {:+.3f} m (n={})".format(int(ALIGN_DEG), np.mean(al), len(al), np.mean(mis), len(mis)))

    say("\nTEST 2a -- P(aligned) by grounding, per building (all steps with a path)")
    for b in sorted(blds, key=lambda b: G.spearman([r for r in fwd if r["scene"] == b], "g", "dd")):
        rs = [r for r in ok if r["scene"] == b]
        pg = np.mean([r["aligned"] for r in rs if r["grounded"]])
        pn = np.mean([r["aligned"] for r in rs if not r["grounded"]])
        say("  {:<12} P(aligned|grounded) {:.2f}  P(aligned|not) {:.2f}  diff {:+.2f}   (steps {}, grounded {:.0%})".format(
            b, pg, pn, pg - pn, len(rs), np.mean([r["grounded"] for r in rs])))
        rows_out.append({"test": "2a", "building": b, "p_aligned_grounded": round(pg, 4), "p_aligned_not": round(pn, 4)})
    rs = ok
    say("  pooled       P(aligned|grounded) {:.2f}  P(aligned|not) {:.2f}".format(
        np.mean([r["aligned"] for r in rs if r["grounded"]]), np.mean([r["aligned"] for r in rs if not r["grounded"]])))

    say("\nTEST 2b -- forward steps: DTG change ~ confirmed count [+ alignment], episode fixed effects; pooled CIs by "
        "resampling buildings, per-building CIs by resampling episodes")
    for tag, sub, key in [("pooled", fwd, "scene")] + [(b, [r for r in fwd if r["scene"] == b], "ep") for b in blds]:
        base = coef_ci(sub, ["g"], 0, key)
        adj = coef_ci(sub, ["g", "aligned"], 0, key)
        adjc = coef_ci(sub, ["g", "cos"], 0, key)
        # None = not estimable (e.g. no aligned step at all in this building -> alignment is constant)
        shr = lambda a: (1 - a / base[0]) if (a is not None and base[0]) else None  # noqa: E731
        f = lambda x, p="{:+.4f}": "n/a" if x is None or (isinstance(x, float) and np.isnan(x)) else p.format(x)  # noqa: E731
        say("  {:<12} g alone {} [{}, {}] | + aligned {} [{}, {}] (shrink {}) | + cos(angle) {} (shrink {})".format(
            tag, f(base[0]), f(base[1]), f(base[2]), f(adj[0]), f(adj[1]), f(adj[2]), f(shr(adj[0]), "{:.0%}"),
            f(adjc[0]), f(shr(adjc[0]), "{:.0%}")))
        rows_out.append({"test": "2b", "building": tag, "coef_g": base[0], "coef_g_plus_aligned": adj[0],
                         "shrink_aligned": shr(adj[0]), "shrink_cos": shr(adjc[0])})

    say("\nTEST 3 -- forward steps: DTG change ~ on-route count + off-route count (confirmed landmarks; on-route = a "
        "visible instance within {} m of the geodesic path ahead), episode fixed effects".format(ON_ROUTE_M))
    tot_on, tot_off = sum(r["on"] for r in fwd), sum(r["off"] for r in fwd)
    say("  confirmed landmarks on forward steps: on-route {} ({:.0%}), off-route {}".format(
        tot_on, tot_on / max(1, tot_on + tot_off), tot_off))
    for tag, sub, key in [("pooled", fwd, "scene")] + [(b, [r for r in fwd if r["scene"] == b], "ep") for b in blds]:
        c_on = coef_ci(sub, ["on", "off"], 0, key)
        c_off = coef_ci(sub, ["on", "off"], 1, key)
        f = lambda x: "n/a" if x is None or (isinstance(x, float) and np.isnan(x)) else "{:+.4f}".format(x)  # noqa: E731
        say("  {:<12} on-route {} [{}, {}]   off-route {} [{}, {}]   (on-route share {:.0%})".format(
            tag, *map(f, c_on), *map(f, c_off), sum(r["on"] for r in sub) / max(1, sum(r["on"] + r["off"] for r in sub))))
        rows_out.append({"test": "3", "building": tag, "coef_on_route": c_on[0], "coef_off_route": c_off[0]})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test1", action="store_true")
    ap.add_argument("--test23", action="store_true")
    a = ap.parse_args()
    lines, rows = [], []
    if a.test1:
        test1(lines, rows)
    if a.test23:
        old = open(OUT_TXT).read() if os.path.exists(OUT_TXT) else ""
        lines = old.split("\nTESTS 2 + 3")[0].rstrip("\n").split("\n") if old else []  # keep test 1, replace 2+3
        rows = list(csv.DictReader(open(OUT_CSV))) if os.path.exists(OUT_CSV) else []
        rows = [r for r in rows if r.get("test") == "1"]
        test23(lines, rows)
        keys = list(dict.fromkeys(k for r in rows for k in r))
        with open(OUT_CSV, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=keys)
            w.writeheader()
            w.writerows(rows)
        open(OUT_TXT, "w").write("\n".join(lines) + "\n")
        print("\nWrote {}\nWrote {}".format(OUT_CSV, OUT_TXT))
        return
    with open(OUT_CSV, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    open(OUT_TXT, "w").write("\n".join(lines) + "\n")
    print("\nWrote {}\nWrote {}".format(OUT_CSV, OUT_TXT))


if __name__ == "__main__":
    main()
