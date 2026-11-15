"""
make_figures.py -- thesis Results figures (300 dpi PNG) from existing outputs/. READ-ONLY on outputs/.

  forest_grounding.png  per-building Spearman (grounded-landmark count vs DTG change on forward steps), 11 multiscene
                        buildings, 95% CIs from 1000 episode resamples per building; pooled DerSimonian-Laird estimate
                        on Fisher z -- same data, resampling and pooling as analysis/numeric_summary.py Claim 7.
  stop_failure.png      OSR and SR (SR = STOP with final DTG <= 3 m, metrics.r2r_success; OSR = min DTG <= 3 m).
  action_impact.png     what the cited landmark was (analysis/hallucination_action_impact.csv, 3,267 steps, loop-breaker
                        steps already excluded there) and the DTG outcome of steps acting on a hallucinated landmark.

  python thesis_assets/make_figures.py   -> thesis_assets/figures/{forest_grounding,stop_failure,action_impact}.png (300 dpi)
"""
import glob
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "analysis"))
from vln_grounding import metrics as M  # noqa: E402

OUT = os.path.join(ROOT, "thesis_assets", "figures")
WIDTH = 16 / 2.54  # inches
RED, BLUE, GREEN, LIGHTBLUE, GREY = "#d62728", "#1f77b4", "#2ca02c", "#9ecae1", "0.6"
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "Times", "Nimbus Roman", "STIXGeneral", "DejaVu Serif"],
    "mathtext.fontset": "stix", "font.size": 10, "axes.labelsize": 10, "xtick.labelsize": 10, "ytick.labelsize": 10,
    "legend.fontsize": 10, "figure.facecolor": "white", "savefig.facecolor": "white", "savefig.dpi": 300, "axes.spines.top": False, "axes.spines.right": False,
})


def forest():
    import grounding_progress as G
    B = 1000  # numeric_summary.py B
    eps, rows = G.load_all("val_unseen_multiscene")
    fwd = [dict(r, dd=r["d"][r["t"] + 1] - r["d"][r["t"]]) for r in rows if r["a"] == "move_forward"]
    scene = {e["run"] + "/" + e["episode_id"]: e["scene"] for e in eps}
    per = []
    for sc in sorted(set(scene.values())):
        s = [r for r in fwd if scene[r["ep"]] == sc]
        bys = {}
        for r in s:
            bys.setdefault(r["ep"], []).append(r)
        keys, rng, boot = list(bys), np.random.default_rng(0), []
        for _ in range(B):  # same resampling as numeric_summary.py Claim 7
            v = G.spearman([x for k in rng.choice(keys, len(keys)) for x in bys[k]], "g", "dd")
            if v is not None:
                boot.append(v)
        z = np.arctanh(np.clip(boot, -0.999, 0.999))
        lo, hi = np.percentile(boot, [2.5, 97.5])
        per.append((sc, G.spearman(s, "g", "dd"), lo, hi, np.std(z, ddof=1), len(s), len(keys)))
    # DerSimonian-Laird on Fisher z (numeric_summary.py Claim 7)
    z = np.array([np.arctanh(p[1]) for p in per])
    v = np.array([p[4] ** 2 for p in per])
    w = 1 / v
    zf = (w * z).sum() / w.sum()
    q = (w * (z - zf) ** 2).sum()
    tau2 = max(0.0, (q - (len(z) - 1)) / (w.sum() - (w ** 2).sum() / w.sum()))
    wr = 1 / (v + tau2)
    zr, se = (wr * z).sum() / wr.sum(), np.sqrt(1 / wr.sum())
    pooled = (np.tanh(zr), np.tanh(zr - 1.96 * se), np.tanh(zr + 1.96 * se))
    i2 = max(0.0, (q - (len(z) - 1)) / q) if q > 0 else 0.0
    assert abs(pooled[0] - (-0.077)) < 0.0015 and abs(i2 - 0.91) < 0.006, "pooled estimate differs from numeric_summary.md"

    per.sort(key=lambda p: p[1])
    print("forest_grounding.png -- per building (sorted): rho [95% CI], fwd steps, episodes")
    for sc, r, lo, hi, _, n, ne in per:
        print("  {:<12} {:+.3f} [{:+.3f}, {:+.3f}]  {:4d} steps  {:2d} eps".format(sc, r, lo, hi, n, ne))
    print("  pooled (random effects) {:+.3f} [{:+.3f}, {:+.3f}], I^2 = {:.0%}, tau = {:.2f}".format(*pooled, i2, np.sqrt(tau2)))

    fig, ax = plt.subplots(figsize=(WIDTH, 0.27 * (len(per) + 2) + 0.7))
    ys = np.arange(len(per) + 1, 1, -1)  # top to bottom; pooled at y=0
    for y, (sc, r, lo, hi, *_) in zip(ys, per):
        ax.plot([lo, hi], [y, y], color=BLUE, lw=1.2)
        ax.plot(r, y, "o", color=BLUE, ms=5)
    p, plo, phi = pooled
    ax.fill([plo, p, phi, p], [0, 0.3, 0, -0.3], color=RED)
    ax.axvline(0, color=GREY, lw=0.8, ls="--", zorder=0)
    ax.set_yticks(list(ys) + [0])
    ax.set_yticklabels([p_[0] for p_ in per] + ["Pooled (RE), $I^2$ = {:.0%}".format(i2)])
    ax.set_ylim(-0.8, len(per) + 1.8)
    ax.set_xlabel("Spearman rho (grounding vs. reduction in distance to goal)")
    ax.tick_params(axis="y", length=0)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "forest_grounding.png"))
    plt.close(fig)


def run_eps(run, split):
    """Episodes from <split>/ plus resumed shards <split>_part*/; each episode must appear once."""
    eps = []
    for d in [os.path.join(ROOT, "outputs", run, split)] + sorted(glob.glob(os.path.join(ROOT, "outputs", run, split + "_part*"))):
        eps += M.load_jsonl(os.path.join(d, "traces_episodes.jsonl"))
    ids = [str(e["episode_id"]) for e in eps]
    assert len(ids) == len(set(ids)), "duplicate episodes in " + run
    return eps


def stop_failure():
    # label, run, split, x position
    conds = [
        ("Flash perceiver\nQwen3-VL-Plus\n60 steps", "v6_qwen3vlplus_seed100_percqwen3vlflash", "val_unseen_multiscene", 0.0),
        ("Ground-truth\nperception\nQwen3-VL-Plus\n150 steps\ncollision feedback", "v6_qwen3vlplus_seed100_percgroundtruth_cf",
         "val_unseen_multiscene_ms150", 1.15),
        ("Ground-truth\nperception\nQwen3.8-Max\n60 steps", "v6_qwen38max_seed100_percgroundtruth", "val_unseen_multiscene", 2.3),
        ("Ground-truth\nperception\nQwen3-VL-Plus\n150 steps\nno route cue", "v6_qwen3vlplus_seed100_percgroundtruth_pm_rg_rb13",
         "val_unseen_multiscene", 3.45),
        ("Ground-truth\nperception\nQwen3-VL-Plus\n150 steps\nwith route cue", "v6_qwen3vlplus_seed100_percgroundtruth_pm_rg_rb13_rc2",
         "val_unseen_multiscene", 4.6),
    ]
    data = []
    print("\nstop_failure.png -- OSR / SR (SR = stop within 3 m)")
    for lab, run, split, x in conds:
        eps = run_eps(run, split)
        osr = sum(min([s["distance_to_goal"] for s in e["steps"]] + [e["metrics"]["distance_to_goal"]]) <= M.SUCCESS_RADIUS for e in eps)
        sr = int(sum(M.r2r_success(e) for e in eps))
        data.append((lab, osr, sr, len(eps), x))
        print("  {:<58} OSR {:2d}/{}  SR {:2d}/{}   {}/{}".format(lab.replace("\n", " "), osr, len(eps), sr, len(eps), run, split))

    fig, ax = plt.subplots(figsize=(WIDTH, 3.6))
    x, bw = np.array([d[4] for d in data]), 0.34
    for off, k, col, name in ((-bw / 2, 1, BLUE, "OSR"), (bw / 2, 2, RED, "SR")):
        vals = [100 * d[k] / d[3] for d in data]
        ax.bar(x + off, vals, bw, color=col, label=name)
        for xi, v, d in zip(x + off, vals, data):
            ax.text(xi, v + 0.8, "{}/{}".format(d[k], d[3]), ha="center", va="bottom", fontsize=9)
    ax.set_xticks(x)
    ax.set_xticklabels([d[0] for d in data], fontsize=9)
    ax.set_ylabel("Episodes (%)")
    ax.set_ylim(0, max(100 * d[1] / d[3] for d in data) + 8)
    ax.legend(frameon=False, loc="upper left")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "stop_failure.png"), bbox_inches="tight")
    plt.close(fig)


def action_impact():
    import csv
    rows = list(csv.DictReader(open(os.path.join(ROOT, "analysis", "hallucination_action_impact.csv"))))
    assert len(rows) == 3267 and {r["run_id"] for r in rows} == {"v6_qwen3vlplus_seed100_percqwen3vlflash"}
    n = len(rows)
    cls = [("ACTION-ON-HALLUCINATION", "Hallucinated landmark"), ("ACTION-ON-REAL", "Visible landmark"),
           ("NO-CITATION", "No citation"), ("CITED-OFF-ALLOWLIST", "Off-vocabulary")]
    bar1 = [(lab, sum(r["classification"] == c for r in rows)) for c, lab in cls]
    assert sum(k for _, k in bar1) == n
    hal = [r for r in rows if r["classification"] == "ACTION-ON-HALLUCINATION"]
    bar2 = [("Worsened", sum(r["dtg_worsened"] == "True" for r in hal)),
            ("Improved", sum(r["dtg_improved"] == "True" for r in hal)),
            ("No change", sum(r["dtg_worsened"] != "True" and r["dtg_improved"] != "True" for r in hal))]
    print("\naction_impact.png -- {} hygiene-passing steps (v6 flash, val_seen + val_unseen)".format(n))
    for lab, k in bar1:
        print("  {:<22} {:5d}  {:5.1f}%".format(lab, k, 100 * k / n))
    print("  acted on hallucinated landmark ({}): distance to goal".format(len(hal)))
    for lab, k in bar2:
        print("  {:<22} {:5d}  {:5.1f}%".format(lab, k, 100 * k / len(hal)))

    fig, ax = plt.subplots(figsize=(WIDTH, 2.3))
    colour = {"Hallucinated landmark": RED, "Visible landmark": GREEN, "No citation": BLUE,
              "Off-vocabulary": LIGHTBLUE, "Worsened": RED, "Improved": GREEN, "No change": BLUE}
    small = []
    for y, segs, tot in ((1, bar1, n), (0, bar2, len(hal))):
        left = 0.0
        for lab, k in segs:
            w = 100 * k / tot
            ax.barh(y, w, left=left, height=0.6, color=colour[lab], edgecolor="white", lw=1)
            if w >= 15:  # label wide segments in place; narrow ones go in the legend
                ax.text(left + w / 2, y, "{}\n{:.1f}%".format(lab.replace(" landmark", ""), w), ha="center",
                        va="center", fontsize=9, color="white")
            else:
                small.append(plt.Rectangle((0, 0), 1, 1, color=colour[lab], label="{} {:.1f}%".format(lab, w)))
            left += w
    ax.set_yticks([1, 0])
    ax.set_yticklabels(["All steps\n(n = {:,})".format(n), "Acted on hallucinated\nlandmark (n = {:,})".format(len(hal))])
    ax.set_xlim(0, 100)
    ax.set_ylim(-0.5, 1.5)
    ax.set_xlabel("Share of steps (%)")
    ax.tick_params(axis="y", length=0)
    ax.legend(handles=small, ncol=len(small), frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.38),
              fontsize=9, handlelength=1.2)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "action_impact.png"), dpi=300, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    forest()
    stop_failure()
    action_impact()
    print("\nWrote {}/forest_grounding.png, stop_failure.png and action_impact.png".format(os.path.relpath(OUT, ROOT)))
