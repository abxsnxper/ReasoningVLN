"""
grounding_moderators.py -- what separates buildings where grounding tracks progress
from buildings where it doesn't, and does that separation generalise?
READ-ONLY on outputs/ (re-renders logged poses for the blank-frame feature). EXPLORATORY.

Data: qwen3-vl-plus V6 runs. multiscene (flash, 4b-base, 4b-ft, 4b-r2r-ft; 11 buildings)
+ val_unseen (flash, 4b, 8b, plus, 30b; 1 building, x8F5xyUWy9e -- also one of the 11, so
its data is pooled with the multiscene episodes of that building) = 11 distinct buildings.
val_seen (30b, 4b, 8b, plus; 3 buildings) is the out-of-sample set.

Building features: (a) unannotated-blank rate (semantic frame = 1 id, median depth >= 0.5 m,
surfaces within 3 m), (b) blocked-forward rate (forward step, DTG unchanged), (c) mean
confirmed landmarks per frame, (d) share of out-of-vocabulary and of room-type destinations
(LLM-extracted phrase; room-type = phrase contains a room word), (e) perceiver PSR,
(f) mean start DTG.

  python analysis/grounding_moderators.py
"""
import csv
import json
import os
import re
import sys
from collections import defaultdict

import numpy as np
from scipy import stats

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(_ROOT, "analysis"))
sys.path.insert(0, os.path.join(_ROOT, "src"))
import grounding_progress as G  # noqa: E402

G.RUNS_BY_SPLIT["val_seen"] = {"30b": "qwen3vl30ba3b", "4b": "qwen3vl4b", "8b": "qwen3vl8b", "plus": "qwen3vlplus"}
A = lambda *p: os.path.join(_ROOT, "analysis", *p)  # noqa: E731
BLANK_CACHE = A("grounding_moderators_blank_cache.csv")
DEST_CACHE = A("stop_verifier_cache", "destinations_other_splits.jsonl")
OUT_CSV, OUT_TXT = A("grounding_moderators.csv"), A("grounding_moderators_summary.txt")
ROOM_WORDS = {"room", "rooms", "hallway", "hall", "corridor", "bedroom", "bathroom", "kitchen", "closet", "office",
              "lounge", "foyer", "lobby", "entryway", "porch", "deck", "balcony", "garage", "laundry", "library",
              "den", "study", "nursery", "pantry", "patio", "sauna", "spa", "gym", "landing", "basement", "attic"}
FEATURES = ["unannotated_rate", "blocked_fwd_rate", "mean_confirmed", "oov_share", "room_share", "psr", "start_dtg"]
B, K = 1000, 3


# --------------------------------------------------------------------------- #
# per-step blank classification (re-render, cached)
# --------------------------------------------------------------------------- #
def blank_reasons(split_runs):
    cache = {}
    if os.path.exists(BLANK_CACHE):
        for r in csv.DictReader(open(BLANK_CACHE)):
            cache[(r["split"], r["run"], r["episode_id"], int(r["step"]))] = r["blank_reason"]
    todo = defaultdict(list)
    for split, runs in split_runs.items():
        for run, perc in runs.items():
            d = os.path.join(_ROOT, "outputs", "v6_qwen3vlplus_seed100_perc{}".format(perc), split)
            from vln_grounding import metrics as M
            eps = M.load_jsonl(os.path.join(d, "traces_episodes.jsonl"))
            tr = {(str(s["episode_id"]), s["step_id"]): s for s in M.load_steps(M.traces_for(os.path.join(d, "traces_episodes.jsonl")))}
            for e in eps:
                for s in e["steps"]:
                    k = (split, run, str(e["episode_id"]), s["step"])
                    if k not in cache:
                        todo[("val_seen" if split == "val_seen" else "val_unseen", str(e["episode_id"]))].append(
                            (k, tr[(str(e["episode_id"]), s["step"])]["agent_pose"]))
    if todo:
        sys.path.insert(0, os.path.join(_ROOT, "scripts"))
        import measure_perception_miss as pm  # chdirs into habitat-lab
        from vln_grounding import rollout
        import blank_frame_audit as BA
        new = []
        for env_split in ("val_unseen", "val_seen"):
            jobs = {k: v for k, v in todo.items() if k[0] == env_split}
            if not jobs:
                continue
            env = rollout.build_env(env_split, 160, verify=True)
            env_eps = {str(e.episode_id): e for e in env.episodes}
            order = sorted(jobs, key=lambda k: env_eps[k[1]].scene_id)
            try:
                for (_, eid) in order:
                    rollout.load_episode(env, env_eps[eid])
                    for k, pose in jobs[(env_split, eid)]:
                        sem, depth = pm._teleport_and_observe(env, pose["position"], pose["heading_deg"])
                        cache[k] = BA.classify(sem, depth * pm.MAX_DEPTH_M)
                        new.append(k)
            finally:
                env.close()
            print("  re-rendered {} steps for {}".format(sum(1 for k in new if (k[0] == "val_seen") == (env_split == "val_seen")), env_split))
        with open(BLANK_CACHE, "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["split", "run", "episode_id", "step", "blank_reason"])
            for (sp, run, eid, st), v in sorted(cache.items()):
                w.writerow([sp, run, eid, st, v])
    return cache


# --------------------------------------------------------------------------- #
# destinations (same LLM extraction as the stop-verifier work; cached)
# --------------------------------------------------------------------------- #
def destinations(episodes):
    import stop_verifier as SV  # same EXTRACT_PROMPT / EXTRACT_MODEL
    out = {}
    for r in (json.loads(l) for l in open(A("stop_verifier_cache", "destinations.jsonl"))):
        out[("val_unseen", r["key"])] = r  # multiscene episodes are val_unseen episodes
    if os.path.exists(DEST_CACHE):
        for r in (json.loads(l) for l in open(DEST_CACHE)):
            out[(r["split"], r["key"])] = r
    todo = {(sp, eid): instr for (sp, eid), instr in episodes.items() if (sp, eid) not in out}
    if todo:
        client = SV._client("dashscope")
        with open(DEST_CACHE, "a") as fh:
            for (sp, eid), instr in sorted(todo.items()):
                raw = ""
                try:
                    resp = SV._create_chat_completion(
                        client, timeout=SV.TIMEOUT, max_retries=SV.RETRIES, model=SV.EXTRACT_MODEL, temperature=0,
                        max_tokens=150, extra_body={"enable_thinking": False},
                        messages=[{"role": "user", "content": SV.EXTRACT_PROMPT.format(
                            instruction=instr.strip(), vocab=", ".join(SV.ALLOW))}])
                    raw = resp.choices[0].message.content or ""
                except SV.DashScopeCallError as exc:
                    raw = "api_error: " + str(exc)[:120]
                obj = SV._extract_json(raw) or {}
                cat = str(obj.get("category", "")).strip().lower()
                r = {"split": sp, "key": eid, "destination_phrase": obj.get("destination_phrase", ""),
                     "category": cat if cat in SV.ALLOW else "out-of-vocabulary", "raw": raw, "model": SV.EXTRACT_MODEL}
                fh.write(json.dumps(r) + "\n")
                out[(sp, eid)] = r
        print("  extracted {} destinations".format(len(todo)))
    return out


def is_room(phrase):
    return bool(set(re.findall(r"[a-z]+", (phrase or "").lower())) & ROOM_WORDS)


# --------------------------------------------------------------------------- #
# assemble
# --------------------------------------------------------------------------- #
def load():
    steps, eps_meta = [], {}
    for split in ("val_unseen", "val_unseen_multiscene", "val_seen"):
        eps, rows = G.load_all(split)
        for e in eps:
            eps_meta[(split, e["run"], e["episode_id"])] = e
        for r in rows:
            run, eid = r["ep"].split("/", 1)
            steps.append(dict(r, split=split, run=run, eid=eid, ep="{}|{}".format(split, r["ep"])))
    blank = blank_reasons({sp: G.RUNS_BY_SPLIT[sp] for sp in ("val_unseen", "val_unseen_multiscene", "val_seen")})
    from vln_grounding import metrics as M
    instr = {}
    for split in ("val_unseen", "val_unseen_multiscene", "val_seen"):
        for run, perc in G.RUNS_BY_SPLIT[split].items():
            for e in M.load_jsonl(os.path.join(_ROOT, "outputs", "v6_qwen3vlplus_seed100_perc{}".format(perc), split,
                                               "traces_episodes.jsonl")):
                instr[("val_seen" if split == "val_seen" else "val_unseen", str(e["episode_id"]))] = e["instruction"]
    dest = destinations(instr)
    psr = {}
    for split in ("val_unseen", "val_unseen_multiscene", "val_seen"):
        for run, perc in G.RUNS_BY_SPLIT[split].items():
            for s in M.load_steps(M.traces_for(os.path.join(_ROOT, "outputs", "v6_qwen3vlplus_seed100_perc{}".format(perc),
                                                            split, "traces_episodes.jsonl"))):
                psr[(split, run, str(s["episode_id"]), s["step_id"])] = (s.get("perceiver") or {}).get("psr")
    for r in steps:
        e = eps_meta[(r["split"], r["run"], r["eid"])]
        r["scene"] = e["scene"]
        r["blank"] = blank[(r["split"], r["run"], r["eid"], r["t"])]
        dsp = "val_seen" if r["split"] == "val_seen" else "val_unseen"
        d = dest[(dsp, r["eid"])]
        r["oov"], r["room"] = int(d["category"] == "out-of-vocabulary"), int(is_room(d["destination_phrase"]))
        r["psr"] = psr.get((r["split"], r["run"], r["eid"], r["t"]))
        r["start_dtg"] = e["start_dtg"]
    return steps


def building_features(steps):
    by = defaultdict(list)
    for r in steps:
        by[r["scene"]].append(r)
    feats = {}
    for sc, rs in by.items():
        fwd = [r for r in rs if r["a"] == "move_forward"]
        eps = {r["ep"]: r for r in rs}.values()
        ps = [r["psr"] for r in rs if r["psr"] is not None]
        feats[sc] = {"unannotated_rate": np.mean([r["blank"] == "unannotated" for r in rs]),
                     "blocked_fwd_rate": np.mean([abs(r["d"][r["t"] + 1] - r["d"][r["t"]]) < 1e-3 for r in fwd]),
                     "mean_confirmed": np.mean([r["g"] for r in rs]),
                     "oov_share": np.mean([e["oov"] for e in eps]), "room_share": np.mean([e["room"] for e in eps]),
                     "psr": np.mean(ps) if ps else np.nan, "start_dtg": np.mean([e["start_dtg"] for e in eps]),
                     "n_steps": len(rs), "n_eps": len(list(eps))}
    return feats


def fwd_rows(rs, exclude_unannotated=False):
    return [dict(r, dd=r["d"][r["t"] + 1] - r["d"][r["t"]]) for r in rs
            if r["a"] == "move_forward" and not (exclude_unannotated and r["blank"] == "unannotated")]


def k_rows(rs):
    return [dict(r, dk=r["d"][r["t"] + K] - r["d"][r["t"]]) for r in rs if r["t"] + K < len(r["d"])]


def interaction(rows, fz):
    """Episode-FE OLS of DTG change(t..t+K) on [g, g*f]; returns the g*f coefficient."""
    by = defaultdict(list)
    for r in rows:
        by[r["ep"]].append(r)
    X, y = [], []
    for rs in by.values():
        g = np.array([r["g"] for r in rs], float)
        dk = np.array([r["dk"] for r in rs], float)
        f = fz[rs[0]["scene"]]
        gd = g - g.mean()
        X += list(zip(gd, f * gd))
        y += list(dk - dk.mean())
    X, y = np.array(X), np.array(y)
    if np.linalg.matrix_rank(X) < 2:
        return None
    return float(np.linalg.lstsq(X, y, rcond=None)[0][1])


def main():
    steps = load()
    insample = [r for r in steps if r["split"] != "val_seen"]
    oos = [r for r in steps if r["split"] == "val_seen"]
    feats = building_features(insample)
    feats_oos = building_features(oos)
    lines = []
    say = lambda s="": (print(s), lines.append(s))  # noqa: E731
    say("GROUNDING MODERATORS -- EXPLORATORY. qwen3-vl-plus V6 runs; in-sample = multiscene + val_unseen pooled "
        "({} buildings, {} steps); out-of-sample = val_seen ({} buildings, {} steps).".format(
            len(feats), len(insample), len(feats_oos), len(oos)))
    say("Correlational. Building features are computed from the same steps as the slopes they moderate.")

    # 1. per building
    out = []
    say("\n1. PER BUILDING (forward steps: Spearman of confirmed-landmark count vs DTG change)")
    say("  {:<12} {:>5} {:>6} {:>7} {:>8} {:>7} {:>6} {:>6} {:>5} {:>6} {:>9} {:>11}".format(
        "building", "eps", "unann", "blocked", "confirm", "OOV", "room", "PSR", "dtg0", "rho", "rho(excl)", "slope k=3"))
    rho, rho_ex, slope = {}, {}, {}
    for sc in sorted(feats, key=lambda s: G.spearman(fwd_rows([r for r in insample if r["scene"] == s]), "g", "dd")):
        rs = [r for r in insample if r["scene"] == sc]
        rho[sc] = G.spearman(fwd_rows(rs), "g", "dd")
        rho_ex[sc] = G.spearman(fwd_rows(rs, True), "g", "dd")
        slope[sc] = G.demeaned_slope(k_rows(rs), "g", "dk")
        f = feats[sc]
        say("  {:<12} {:>5} {:>6.1%} {:>7.1%} {:>8.2f} {:>7.0%} {:>6.0%} {:>6.2f} {:>5.1f} {:>+6.2f} {:>+9.2f} {:>+11.3f}".format(
            sc, f["n_eps"], f["unannotated_rate"], f["blocked_fwd_rate"], f["mean_confirmed"], f["oov_share"],
            f["room_share"], f["psr"], f["start_dtg"], rho[sc], rho_ex[sc], slope[sc]))
        out.append(dict(building=sc, set="in-sample", **{k: round(float(v), 4) for k, v in f.items()},
                        spearman_fwd=round(rho[sc], 4), spearman_fwd_excl_unannotated=round(rho_ex[sc], 4),
                        slope_k3=round(slope[sc], 4)))
    v1, v2 = np.array(list(rho.values())), np.array(list(rho_ex.values()))
    say("  spread of per-building Spearman: SD {:.3f} -> {:.3f} excluding unannotated-blank steps; range {:+.2f}..{:+.2f} -> "
        "{:+.2f}..{:+.2f}; mean |change| per building {:.3f}".format(v1.std(ddof=1), v2.std(ddof=1), v1.min(), v1.max(),
                                                                     v2.min(), v2.max(), np.mean(np.abs(v1 - v2))))

    # 2. moderation
    say("\n2. STEP-LEVEL MODERATION (EXPLORATORY): DTG change over t..t+{} ~ confirmed_count x feature, episode fixed "
        "effects, feature standardised across the {} buildings; 95% CI by resampling BUILDINGS ({} draws; few clusters, "
        "so treat CIs as rough).".format(K, len(feats), B))
    rows = k_rows(insample)
    by_sc = defaultdict(list)
    for r in rows:
        by_sc[r["scene"]].append(r)
    res = {}
    for fn in FEATURES:
        vals = np.array([feats[s][fn] for s in feats])
        fz = {s: (feats[s][fn] - vals.mean()) / vals.std(ddof=1) if vals.std(ddof=1) > 0 else 0.0 for s in feats}
        coef = interaction(rows, fz)
        lo, hi = G.cluster_boot(rows, lambda s: interaction(s, fz), key="scene")
        res[fn] = (coef, lo, hi)
        say("  {:<18} interaction {:+.4f} m per landmark per SD  [{:+.4f}, {:+.4f}]{}".format(
            fn, coef, lo, hi, "  <- CI excludes 0" if lo > 0 or hi < 0 else ""))
    say("  (negative = higher feature -> grounding goes with MORE progress)")

    # 3. generalisation
    ranked = sorted(FEATURES, key=lambda f: -abs(res[f][0]) / max(1e-9, (res[f][2] - res[f][1])))
    top = ranked[:2]
    say("\n3. GENERALISATION for the two strongest features by |coef| / CI width: {}".format(", ".join(top)))
    scs = sorted(feats)
    for fn in top:
        pred = {}
        for held in scs:
            others = [s for s in scs if s != held]
            b1, b0 = np.polyfit([feats[s][fn] for s in others], [slope[s] for s in others], 1)
            pred[held] = b0 + b1 * feats[held][fn]
        r_p = stats.pearsonr([pred[s] for s in scs], [slope[s] for s in scs])
        r_s = stats.spearmanr([pred[s] for s in scs], [slope[s] for s in scs])
        say("  {:<18} leave-one-building-out: predicted vs observed slope across {} buildings: Pearson {:+.2f} (p={:.2g}), "
            "Spearman {:+.2f} (p={:.2g})".format(fn, len(scs), r_p[0], r_p[1], r_s.statistic, r_s.pvalue))
        b1, b0 = np.polyfit([feats[s][fn] for s in scs], [slope[s] for s in scs], 1)
        oo = []
        for sc in sorted(feats_oos):
            obs = G.demeaned_slope(k_rows([r for r in oos if r["scene"] == sc]), "g", "dk")
            oo.append((sc, b0 + b1 * feats_oos[sc][fn], obs, feats_oos[sc][fn]))
        say("  {:<18} val_seen ({} buildings): ".format(fn, len(oo)) + "; ".join(
            "{} feature {:.3f} predicted {:+.3f} observed {:+.3f}".format(*o[:1], o[3], o[1], o[2]) for o in oo) +
            ("; rank agreement {:+.2f}".format(stats.spearmanr([o[1] for o in oo], [o[2] for o in oo]).statistic)
             if len(oo) >= 3 else ""))
    for sc in sorted(feats_oos):
        f = feats_oos[sc]
        rs = [r for r in oos if r["scene"] == sc]
        out.append(dict(building=sc, set="val_seen (out-of-sample)", **{k: round(float(v), 4) for k, v in f.items()},
                        spearman_fwd=round(G.spearman(fwd_rows(rs), "g", "dd"), 4),
                        spearman_fwd_excl_unannotated=round(G.spearman(fwd_rows(rs, True), "g", "dd"), 4),
                        slope_k3=round(G.demeaned_slope(k_rows(rs), "g", "dk"), 4)))
    with open(OUT_CSV, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)
    say("\n4. PLAIN LANGUAGE: written after reviewing the numbers above.")
    open(OUT_TXT, "w").write("\n".join(lines) + "\n")
    print("\nWrote {}\nWrote {}".format(OUT_CSV, OUT_TXT))


if __name__ == "__main__":
    main()
