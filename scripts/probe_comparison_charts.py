import csv
import os
from collections import Counter, defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ANALYSIS_DIR = os.path.join(_PROJECT_ROOT, "analysis")

COLOR_KINETIC = "#3B7DD8"
COLOR_CROP = "#E8A33D"
COLOR_DEPTH = "#8B8B8B"
COLOR_CROSSMODEL = "#5FA777"
COLOR_BAD = "#D9534F"
COLOR_RESOLVED = "#B7B7B7"


def read_csv(name):
    path = os.path.join(ANALYSIS_DIR, name)
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def annotate_bars(ax, bars, fmt="{:.1%}"):
    for b in bars:
        h = b.get_height()
        ax.annotate(fmt.format(h), xy=(b.get_x() + b.get_width() / 2, h),
                   xytext=(0, 4), textcoords="offset points", ha="center", fontsize=10, fontweight="bold")


# ---------------------------------------------------------------------------
# Extraction (print everything before any plotting)
# ---------------------------------------------------------------------------

def extract_kinetic():
    rows = read_csv("hallucination_view_dependence.csv")
    n = len(rows)
    counts = Counter(r["classification"] for r in rows)
    frac = {k: v / n for k, v in counts.items()}
    print("=== kinetic  (hallucination_view_dependence.csv) ===")
    print("n = {}".format(n))
    for k in ("VIEW-DEPENDENT", "VIEW-STABLE", "RESOLVED-REAL"):
        print("  {:<16} {} / {} = {:.1%}".format(k, counts.get(k, 0), n, frac.get(k, 0.0)))
    print()
    return {"n": n, "counts": counts, "frac": frac, "rows": rows}


def extract_cropping():
    rows = read_csv("crop_recheck.csv")
    halluc = [r for r in rows if r["ground_truth"] == "hallucinated"]
    real = [r for r in rows if r["ground_truth"] == "real"]
    n_h, n_r = len(halluc), len(real)
    halluc_reduction = sum(1 for r in halluc if r["crop_recheck_answer"] == "no") / n_h if n_h else None
    recall_preservation = sum(1 for r in real if r["crop_recheck_answer"] == "yes") / n_r if n_r else None
    print("=== cropping  (crop_recheck.csv) ===")
    print("n_hallucinated = {}   n_real = {}".format(n_h, n_r))
    print("  hallucination_reduction = {:.1%}".format(halluc_reduction))
    print("  recall_preservation     = {:.1%}".format(recall_preservation))
    print()
    return {"n_h": n_h, "n_r": n_r, "hallucination_reduction": halluc_reduction,
            "recall_preservation": recall_preservation, "rows_halluc": halluc}


def extract_depth():
    rows = read_csv("depth_grounding_check.csv")
    n = len(rows)
    n_contra = sum(1 for r in rows if r["classification"] == "DEPTH-CONTRADICTED")
    frac = n_contra / n if n else None
    print("=== depth  (depth_grounding_check.csv) ===")
    print("n = {}   DEPTH-CONTRADICTED = {}   frac = {:.1%}".format(n, n_contra, frac))
    print()
    return {"n": n, "n_contradicted": n_contra, "frac_contradicted": frac}


def extract_crossmodel():
    rows = read_csv("crossmodel_category_check.csv")
    by_t = defaultdict(list)
    for r in rows:
        by_t[r["threshold"]].append(r)
    print("=== cross-model  (crossmodel_category_check.csv) ===")
    out = {}
    for t in sorted(by_t, key=float):
        rs = by_t[t]
        n = len(rs)
        n_dis = sum(1 for r in rs if r["classification"] == "CROSS-DISAGREED")
        n_conf = sum(1 for r in rs if r["classification"] == "CROSS-CONFIRMED")
        frac_dis = n_dis / n if n else None
        frac_conf = n_conf / n if n else None
        print("  threshold={:<5} n={:<3} CROSS-DISAGREED={} ({:.1%})   CROSS-CONFIRMED={} ({:.1%})".format(
            t, n, n_dis, frac_dis, n_conf, frac_conf))
        out[float(t)] = {"n": n, "n_disagreed": n_dis, "frac_disagreed": frac_dis,
                         "n_confirmed": n_conf, "frac_confirmed": frac_conf}
    print()
    return out


def check_residual_overlap(view_stable_rows, crop_halluc_rows):
    vs_keys = {(r["episode_id"], r["step_id"], r["category"], r["split"]) for r in view_stable_rows}
    ch_keys = {(r["episode_id"], r["step_id"], r["landmark_category"], r["split"]) for r in crop_halluc_rows}
    overlap = vs_keys & ch_keys
    print("=== residual overlap check (for Chart 4) ===")
    print("view-stable cases: {}   crop_recheck hallucinated cases: {}   overlap: {}".format(
        len(vs_keys), len(ch_keys), len(overlap)))
    if not overlap:
        print("NO OVERLAP -- crop_recheck.csv's sample and the 12-case view-stable residual "
             "were drawn independently and share zero cases. Chart 4's cropping bar therefore "
             "uses the OVERALL hallucination_reduction rate as a labeled proxy, NOT a "
             "measurement on this exact residual -- shown hatched/lower-opacity to mark that "
             "distinction, unlike depth and cross-model which ARE exact residual measurements "
             "(their CSVs are built directly from these same 12 cases).")
    print()
    return overlap


# ---------------------------------------------------------------------------
# Charts
# ---------------------------------------------------------------------------

def chart1_probe_comparison(kinetic, cropping, depth, crossmodel):
    labels = ["Kinetic\n(viewpoint change)", "Cropping\n(context removal)",
             "Depth\n(geometry check)", "Cross-model\n(OWLv2, thr=0.2)"]
    values = [kinetic["frac"].get("VIEW-DEPENDENT", 0.0), cropping["hallucination_reduction"],
             depth["frac_contradicted"], crossmodel[0.2]["frac_disagreed"]]
    colors = [COLOR_KINETIC, COLOR_CROP, COLOR_DEPTH, COLOR_CROSSMODEL]

    fig, ax = plt.subplots(figsize=(9, 6))
    bars = ax.bar(labels, values, color=colors, width=0.6)
    annotate_bars(ax, bars)
    ax.set_ylim(0, max(values) + 0.15)
    ax.set_ylabel("Fraction of hallucinations caught")
    ax.set_title("Fraction of hallucinations correctly flagged as not really there")
    ax.text(3, values[3] + 0.10,
           "varies 8.3%-33.3%\nacross threshold sweep\n(0.05 / 0.1 / 0.2)",
           ha="center", fontsize=8, style="italic", color="dimgray")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    out = os.path.join(ANALYSIS_DIR, "probe_comparison.png")
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print("saved -> " + out)


def chart2_cropping_tradeoff(cropping):
    labels = ["hallucination_reduction\n(catches hallucinations)", "recall_preservation\n(keeps real detections)"]
    values = [cropping["hallucination_reduction"], cropping["recall_preservation"]]
    colors = [COLOR_CROP, COLOR_BAD]

    fig, ax = plt.subplots(figsize=(7.5, 6))
    bars = ax.bar(labels, values, color=colors, width=0.5)
    annotate_bars(ax, bars)
    ax.axhline(1.0, color="lightgray", linewidth=0.8, linestyle="--")
    ax.set_ylim(0, 1.15)
    ax.set_ylabel("Rate")
    ax.set_title("Cropping tradeoff")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    out = os.path.join(ANALYSIS_DIR, "cropping_tradeoff.png")
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print("saved -> " + out)


def chart3_kinetic_decomposition(kinetic):
    order = ["VIEW-DEPENDENT", "VIEW-STABLE", "RESOLVED-REAL"]
    display_labels = {
        "VIEW-DEPENDENT": "View-dependent\n(catchable by moving)",
        "VIEW-STABLE": "View-stable\n(hard residual)",
        "RESOLVED-REAL": "Resolved-real\n(FOV artifact, not\na true hallucination)",
    }
    colors = {"VIEW-DEPENDENT": COLOR_KINETIC, "VIEW-STABLE": COLOR_BAD, "RESOLVED-REAL": COLOR_RESOLVED}
    counts = [kinetic["counts"].get(k, 0) for k in order]
    fracs = [kinetic["frac"].get(k, 0.0) for k in order]
    labels = [display_labels[k] for k in order]
    slice_colors = [colors[k] for k in order]

    fig, ax = plt.subplots(figsize=(8, 7))
    wedges, _texts, autotexts = ax.pie(
        counts, labels=labels, colors=slice_colors, startangle=90,
        autopct=lambda pct: "{:.1f}%\n(n={})".format(pct, round(pct / 100 * kinetic["n"])),
        pctdistance=0.72, textprops={"fontsize": 9})
    for at in autotexts:
        at.set_fontweight("bold")
        at.set_color("white")
    ax.set_title("Viewpoint-change probe: three-way split of {} sampled hallucination claims".format(kinetic["n"]))
    fig.tight_layout()
    out = os.path.join(ANALYSIS_DIR, "kinetic_decomposition.png")
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print("saved -> " + out)


def chart4_residual_convergence(cropping, depth, crossmodel, overlap):
    labels = ["Cropping*\n(overall rate --\nno case overlap,\nsee note)", "Depth\n(exact, n=12)",
             "Cross-model\n(exact, n=12, thr=0.2)"]
    values = [cropping["hallucination_reduction"], depth["frac_contradicted"], crossmodel[0.2]["frac_disagreed"]]
    colors = [COLOR_CROP, COLOR_DEPTH, COLOR_CROSSMODEL]
    hatches = ["//" if not overlap else None, None, None]

    fig, ax = plt.subplots(figsize=(8.5, 6.5))
    bars = ax.bar(labels, values, color=colors, width=0.55)
    for b, h in zip(bars, hatches):
        if h:
            b.set_hatch(h)
            b.set_edgecolor("dimgray")
    annotate_bars(ax, bars)
    ax.set_ylim(0, max(0.4, max(values) + 0.1))
    ax.set_ylabel("Fraction of the VIEW-STABLE residual caught")
    ax.set_title("Cross-model test")
    if not overlap:
        ax.text(0, values[0] + 0.05, "*proxy, not measured\non this exact residual",
               ha="center", fontsize=7.5, style="italic", color="dimgray")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    out = os.path.join(ANALYSIS_DIR, "residual_convergence.png")
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print("saved -> " + out)


def main():
    kinetic = extract_kinetic()
    cropping = extract_cropping()
    depth = extract_depth()
    crossmodel = extract_crossmodel()

    view_stable_rows = [r for r in kinetic["rows"] if r["classification"] == "VIEW-STABLE"]
    overlap = check_residual_overlap(view_stable_rows, cropping["rows_halluc"])

    os.makedirs(ANALYSIS_DIR, exist_ok=True)
    chart1_probe_comparison(kinetic, cropping, depth, crossmodel)
    chart2_cropping_tradeoff(cropping)
    chart3_kinetic_decomposition(kinetic)
    chart4_residual_convergence(cropping, depth, crossmodel, overlap)


if __name__ == "__main__":
    main()
