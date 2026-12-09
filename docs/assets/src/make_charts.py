"""Charts for the README (docs/assets/*.png).

    python docs/assets/src/make_charts.py docs/assets/src/figure_data.json docs/assets

Every number comes from figure_data.json: the Public scores and probe counts are the ones in
docs/experiment-log.md, the rest are aggregates computed with the scripts next to this file.
Labels are English so the portfolio site can use the same images in every language.
"""
import json
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

DATA, OUT = sys.argv[1], sys.argv[2]
D = json.load(open(DATA, encoding="utf-8"))

plt.rcParams.update({"font.family": "DejaVu Sans", "axes.unicode_minus": False})
INK, MUTED, RULE, SURFACE = "#191919", "#666666", "#e6e6e6", "#ffffff"
BLUE, ORANGE, GRAY = "#257de0", "#f47230", "#b8bcc2"
SEQ = LinearSegmentedColormap.from_list("blue", ["#f4f8fe", "#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"])
DPI = 200


def bare(ax, grid=None):
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(length=0, colors=MUTED, labelsize=9.5)
    if grid:
        ax.grid(axis=grid, color=RULE, lw=0.8)
        ax.set_axisbelow(True)


def head(fig, title, sub, x=0.02, y=0.965, gap=0.058):
    fig.text(x, y, title, fontsize=14.5, fontweight="bold", color=INK, va="top")
    fig.text(x, y - gap, sub, fontsize=10, color=MUTED, va="top")


def hbar(ax, y, v, h, color, r=0.012, aspect=4.0):
    """Horizontal bar from 0: rounded at the data end, square at the baseline (the round start is clipped)."""
    ax.add_patch(FancyBboxPatch((-3 * r, y - h / 2), v + 3 * r, h, boxstyle=f"round,pad=0,rounding_size={r}",
                                fc=color, ec="none", mutation_aspect=aspect, clip_on=True))


def vbar(ax, x, v, w, color, r=0.012, aspect=0.3):
    ax.add_patch(FancyBboxPatch((x - w / 2, -3 * r / aspect), w, v + 3 * r / aspect, boxstyle=f"round,pad=0,rounding_size={r}",
                                fc=color, ec="none", mutation_aspect=aspect, clip_on=True))


def save(fig, name):
    fig.savefig(f"{OUT}/{name}.png", facecolor=SURFACE, dpi=DPI)
    plt.close(fig)
    print("wrote", name)


def public_score_timeline():
    rows = D["public_scores"]
    xs = list(range(len(rows)))
    ys = [r["score"] for r in rows]
    fig, ax = plt.subplots(figsize=(10.4, 4.7))
    fig.subplots_adjust(left=0.065, right=0.975, top=0.80, bottom=0.115)
    head(fig, "Public score of every scored submission",
         "weighted accuracy on the Public rows, in submission order (higher is better)")
    bare(ax, "y")
    ax.plot(xs, ys, color=BLUE, lw=2, solid_joinstyle="round", zorder=3)
    ax.scatter(xs, ys, s=46, color=BLUE, edgecolor=SURFACE, linewidth=2, zorder=4)
    ax.set_xticks(xs)
    ax.set_xticklabels([r["version"] for r in rows], fontsize=9.5, color=INK)
    ax.set_ylim(0.755, 0.94)
    ax.set_yticks([0.76, 0.80, 0.84, 0.88, 0.92])
    ax.set_xlim(-0.5, len(rows) - 0.4)
    notes = {
        "v1": ("0.7947\nfirst ranker", 0, 12, "center"),
        "v4": ("0.7695\ntrained to distrust tonnage", 12, -6, "left"),
        "v6": ("0.8204\npartial names handled", -4, 16, "center"),
        "v10n": ("0.8931\ntrained on damaged copies,\nwider candidate search", -10, 2, "right"),
        "v15m": ("0.8943", 0, -16, "center"),
        "v16k": ("0.9140  best\nlanguage-model reader", 6, 10, "right"),
    }
    for x, r in zip(xs, rows):
        if r["version"] in notes:
            text, dx, dy, ha = notes[r["version"]]
            ax.annotate(text, (x, r["score"]), xytext=(dx, dy), textcoords="offset points", ha=ha,
                        va="bottom" if dy > 0 else ("center" if abs(dy) < 8 else "top"),
                        fontsize=9.5, color=INK, linespacing=1.35)
    save(fig, "public-score-timeline")


def public_breakdown():
    rows = D["public_breakdown"]
    n_h, n_l = D["public_rows"]["hangul"], D["public_rows"]["latin"]
    xs = list(range(len(rows)))
    fig, ax = plt.subplots(figsize=(10.4, 4.7))
    fig.subplots_adjust(left=0.065, right=0.87, top=0.80, bottom=0.17)
    fig.text(0.065, 0.035, "v16k: its reader only changes rows with a Hangul name, so the Latin count is that of v15m and the score gives the Hangul count",
             fontsize=8.8, color=MUTED)
    head(fig, "Public accuracy split by script, decoded from probe submissions",
         f"share of the {n_h} Hangul and {n_l:,} Latin Public rows matched to the right vessel")
    bare(ax, "y")
    for key, n, color, label in (("latin", n_l, ORANGE, "Latin rows"), ("hangul", n_h, BLUE, "Hangul rows")):
        ys = [r[key] / n for r in rows]
        ax.plot(xs, ys, color=color, lw=2, zorder=3)
        ax.scatter(xs, ys, s=46, color=color, edgecolor=SURFACE, linewidth=2, zorder=4)
        ax.text(xs[-1] + 0.18, ys[-1], f"{label}\n{rows[-1][key]:,} of {n:,}", fontsize=9.5, color=INK,
                va="center", linespacing=1.35)
        ax.annotate(f"{ys[0]:.3f}", (xs[0], ys[0]), xytext=(0, -15), textcoords="offset points",
                    ha="center", fontsize=9.5, color=INK)
        ax.annotate(f"{ys[-1]:.3f}", (xs[-1], ys[-1]), xytext=(0, 9), textcoords="offset points",
                    ha="center", fontsize=9.5, color=INK)
    cv = D["grouped_cv"]
    ax.axhline(cv["hangul"], color=GRAY, lw=1.2, zorder=2)
    ax.text(xs[0] - 0.35, cv["hangul"] + 0.006, f"grouped cross-validation on unseen vessels: Hangul {cv['hangul']:.3f}, Latin {cv['latin']:.3f}",
            fontsize=9.5, color=MUTED, va="bottom")
    ax.set_xticks(xs)
    ax.set_xticklabels([r["version"] for r in rows], fontsize=9.5, color=INK)
    ax.set_ylim(0.775, 1.025)
    ax.set_yticks([0.80, 0.85, 0.90, 0.95, 1.00])
    ax.set_xlim(-0.5, len(rows) - 0.5)
    save(fig, "public-breakdown")


def train_vs_public():
    rows = D["train_vs_public"]
    fig, ax = plt.subplots(figsize=(10.4, 4.6))
    fig.subplots_adjust(left=0.395, right=0.93, top=0.80, bottom=0.05)
    head(fig, "What the probes showed: Public rows are not written like train rows",
         "the same measure on the training data and, through probe submissions, on the Public rows")
    bare(ax)
    h = 0.3
    for i, r in enumerate(rows):
        y = len(rows) - 1 - i
        for off, v, color in ((h / 2 + 0.02, r["train"], GRAY), (-h / 2 - 0.02, r["public"], BLUE)):
            hbar(ax, y + off, v, h, color)
            ax.text(v + 0.012, y + off, f"{v * 100:.1f}%", va="center", fontsize=10, color=INK)
        ax.text(-0.02, y + 0.12, r["label"], ha="right", va="center", fontsize=10.5, color=INK)
        ax.text(-0.02, y - 0.2, r["note"], ha="right", va="center", fontsize=8.8, color=MUTED)
    ax.set_xlim(0, 1.08)
    ax.set_ylim(-0.6, len(rows) - 0.3)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.axvline(0, color=RULE, lw=1)
    fig.text(0.775, 0.868, "■", color=GRAY, fontsize=11, va="center")
    fig.text(0.792, 0.868, "train", color=INK, fontsize=9.5, va="center")
    fig.text(0.85, 0.868, "■", color=BLUE, fontsize=11, va="center")
    fig.text(0.867, 0.868, "Public", color=INK, fontsize=9.5, va="center")
    save(fig, "train-vs-public")


def stress_heatmap():
    S = D["stress"]
    versions = S["versions"]
    fig, axes = plt.subplots(1, 2, figsize=(11.6, 7.6), gridspec_kw={"wspace": 0.75})
    fig.subplots_adjust(left=0.215, right=0.985, top=0.79, bottom=0.025)
    head(fig, "Six submissions re-run on the same damaged rows",
         f"accuracy on {S['n']} train rows per cell, call signs unseen. Rerun on {S['date']}; the rankers were trained on these vessels,\n"
         "so read the cells as a comparison between versions and not as an estimate of the test score", y=0.975, gap=0.047)
    for ax, script, title in zip(axes, ("hangul", "latin"), ("Hangul names", "Latin names")):
        modes = S[script]["modes"]
        grid = S[script]["acc"]
        ax.imshow(grid, cmap=SEQ, vmin=0, vmax=1, aspect="auto")
        for i, row in enumerate(grid):
            for j, v in enumerate(row):
                ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=9.2,
                        color="#ffffff" if v > 0.62 else INK)
        ax.set_xticks(range(len(versions)))
        ax.set_xticklabels(versions, fontsize=9.8, color=INK)
        ax.xaxis.tick_top()
        ax.set_yticks(range(len(modes)))
        ax.set_yticklabels([m["label"] for m in modes], fontsize=9.6, color=INK)
        ax.tick_params(length=0)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.set_xticks([x - 0.5 for x in range(1, len(versions))], minor=True)
        ax.set_yticks([y - 0.5 for y in range(1, len(modes))], minor=True)
        ax.grid(which="minor", color=SURFACE, lw=2)
        ax.tick_params(which="minor", length=0)
        ax.set_title(title, fontsize=11.5, fontweight="bold", color=INK, loc="left", pad=30, x=0.0)
    save(fig, "stress-matrix")


def feature_families():
    F = D["feature_families"]
    fams = F["families"]
    fig, ax = plt.subplots(figsize=(10.4, 4.7))
    fig.subplots_adjust(left=0.365, right=0.95, top=0.76, bottom=0.04)
    head(fig, "What the rankers lean on",
         f"share of total split gain by feature family in the final LightGBM LambdaRank models ({F['model']}).\n"
         "Both pairs train on every row; only the Latin pair also sees copies with damaged Latin names", gap=0.055)
    bare(ax)
    h = 0.3
    xmax = max(max(f["hangul"], f["latin"]) for f in fams)
    for i, f in enumerate(fams):
        y = len(fams) - 1 - i
        for off, v, color in ((h / 2 + 0.02, f["hangul"], BLUE), (-h / 2 - 0.02, f["latin"], ORANGE)):
            hbar(ax, y + off, max(v, 0.003), h, color, r=0.006, aspect=3.0)
            ax.text(v + 0.007, y + off, f"{v * 100:.0f}%" if v >= 0.005 else "under 1%", va="center", fontsize=9.8, color=INK)
        ax.text(-0.012, y + 0.13, f["label"], ha="right", va="center", fontsize=10.5, color=INK)
        ax.text(-0.012, y - 0.2, f["note"], ha="right", va="center", fontsize=8.8, color=MUTED)
    ax.set_xlim(0, xmax * 1.15)
    ax.set_ylim(-0.6, len(fams) - 0.3)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.axvline(0, color=RULE, lw=1)
    fig.text(0.575, 0.80, "■", color=BLUE, fontsize=11, va="center")
    fig.text(0.592, 0.80, "pair used on Hangul rows", color=INK, fontsize=9.5, va="center")
    fig.text(0.775, 0.80, "■", color=ORANGE, fontsize=11, va="center")
    fig.text(0.792, 0.80, "pair used on Latin rows", color=INK, fontsize=9.5, va="center")
    save(fig, "feature-families")


def lm_eval():
    L = D["lm_eval"]
    sets = L["sets"]
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(11.6, 5.0), gridspec_kw={"width_ratios": [1.55, 1], "wspace": 0.62})
    fig.subplots_adjust(left=0.235, right=0.955, top=0.70, bottom=0.10)
    head(fig, "Reading Hangul names back into English with a small language model",
         f"notebook evaluation on {L['rows']:,} rows, mean over exact, ±15% and blank tonnage", gap=0.062)
    bare(ax, "x")
    ax.set_title("Pipeline accuracy without and with the reader", fontsize=10.5, fontweight="bold", color=INK, loc="left", pad=30, x=-0.42)
    for i, s in enumerate(sets):
        y = len(sets) - 1 - i
        a, b = s["without"], s["with"]
        ax.plot([a, b], [y, y], color=RULE, lw=3, zorder=2, solid_capstyle="round")
        ax.scatter([a], [y], s=62, color=GRAY, edgecolor=SURFACE, linewidth=2, zorder=3)
        ax.scatter([b], [y], s=62, color=BLUE, edgecolor=SURFACE, linewidth=2, zorder=4)
        if abs(b - a) >= 0.06:
            if a < 0.2:
                ax.text(a, y + 0.3, f"{a:.3f}", ha="center", va="center", fontsize=9.3, color=MUTED)
            else:
                ax.text(a - 0.025, y, f"{a:.3f}", ha="right", va="center", fontsize=9.3, color=MUTED)
            ax.text(b + 0.025, y, f"{b:.3f}", ha="left", va="center", fontsize=9.3, color=INK)
        else:
            ax.text(max(a, b) + 0.025, y, f"{a:.3f} to {b:.3f}", ha="left", va="center", fontsize=9.3, color=INK)
        ax.text(-0.03, y + 0.14, s["label"], ha="right", va="center", fontsize=10, color=INK, transform=ax.get_yaxis_transform())
        ax.text(-0.03, y - 0.2, s["note"], ha="right", va="center", fontsize=8.5, color=MUTED, transform=ax.get_yaxis_transform())
    ax.set_xlim(0, 1.2)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_ylim(-0.6, len(sets) - 0.4)
    ax.set_yticks([])
    ly = 1.045
    ax.scatter([0.02], [ly], s=50, color=GRAY, edgecolor=SURFACE, linewidth=2, clip_on=False, transform=ax.transAxes)
    ax.text(0.045, ly, "no language model", fontsize=9.3, color=INK, va="center", transform=ax.transAxes)
    ax.scatter([0.40], [ly], s=50, color=BLUE, edgecolor=SURFACE, linewidth=2, clip_on=False, transform=ax.transAxes)
    ax.text(0.425, ly, f"with {L['chosen']}", fontsize=9.3, color=INK, va="center", transform=ax.transAxes)

    bare(ax2)
    ax2.set_title("First reading equals the catalog name\n(translated names)", fontsize=10.5, fontweight="bold", color=INK,
                  loc="left", pad=12, x=-0.55, linespacing=1.35)
    models = L["read1_translated"]
    for i, m in enumerate(models):
        y = len(models) - 1 - i
        hbar(ax2, y, m["value"], 0.34, BLUE if m["model"].startswith("Kanana") else GRAY, r=0.008, aspect=3.5)
        ax2.text(m["value"] + 0.012, y, f"{m['value']:.3f}", va="center", fontsize=9.5, color=INK)
        ax2.text(-0.015, y + 0.13, m["model"], ha="right", va="center", fontsize=9.8, color=INK)
        ax2.text(-0.015, y - 0.2, m["prompt"], ha="right", va="center", fontsize=8.5, color=MUTED)
    ax2.set_xlim(0, 0.62)
    ax2.set_ylim(-0.6, len(models) - 0.4)
    ax2.set_xticks([])
    ax2.set_yticks([])
    ax2.axvline(0, color=RULE, lw=1)
    save(fig, "lm-read-eval")


def data_profile():
    P = D["data_profile"]
    fig, axes = plt.subplots(1, 3, figsize=(11.8, 4.7), gridspec_kw={"width_ratios": [0.62, 1.2, 0.95], "wspace": 0.38})
    fig.subplots_adjust(left=0.04, right=0.985, top=0.66, bottom=0.14)
    head(fig, "The data in three aggregates",
         f"{P['train_rows']:,} labelled port-call records and a catalog of {P['catalog_rows']:,} vessels. "
         "Only totals are shown; the competition data is not redistributed", gap=0.062)
    tkw = dict(fontsize=10.5, fontweight="bold", color=INK, loc="left", pad=16, linespacing=1.35)

    ax = axes[0]
    bare(ax)
    ax.set_title("Hangul rows are few\nbut carry most of the score", **tkw)
    for x, (lab, hv) in enumerate((("share of\ntrain rows", P["hangul_row_share"]), ("weight in\nthe score", P["hangul_score_weight"]))):
        ax.add_patch(plt.Rectangle((x - 0.21, 0), 0.42, hv - 0.006, fc=BLUE, ec="none"))
        ax.add_patch(plt.Rectangle((x - 0.21, hv + 0.006), 0.42, 1 - hv - 0.006, fc=ORANGE, ec="none"))
        for name, lo, hi in (("Hangul", 0, hv), ("Latin", hv, 1)):
            pct = f"{(hi - lo) * 100:.1f}".rstrip("0").rstrip(".")
            ax.text(x + 0.26, (lo + hi) / 2, f"{name}\n{pct}%", fontsize=9.3, color=INK, va="center", linespacing=1.3)
        ax.text(x, -0.05, lab, ha="center", va="top", fontsize=9.3, color=INK, linespacing=1.3)
    ax.set_xlim(-0.3, 1.85)
    ax.set_ylim(0, 1)
    ax.set_xticks([])
    ax.set_yticks([])

    ax = axes[1]
    bare(ax, "y")
    ax.set_title("Vessel size in the catalog\nand among the train answers", **tkw)
    bins = P["size_bins"]
    w = 0.3
    for x, b in enumerate(bins):
        for off, v, color in ((-w / 2 - 0.02, b["catalog"], GRAY), (w / 2 + 0.02, b["train"], BLUE)):
            if v > 0.003:
                vbar(ax, x + off, v, w, color, r=0.02, aspect=0.22)
            ax.text(x + off, v + 0.008, f"{v * 100:.0f}%" if v >= 0.005 else "0%", ha="center", fontsize=8.8, color=INK)
    ax.set_xticks(range(len(bins)))
    ax.set_xticklabels([b["label"] for b in bins], fontsize=8.8, color=INK)
    ax.set_xlabel("gross tonnage", fontsize=9, color=MUTED, labelpad=4)
    ax.set_xlim(-0.55, len(bins) - 0.45)
    ax.set_ylim(0, 0.5)
    ax.set_yticks([0, 0.2, 0.4])
    ax.set_yticklabels(["0", "20%", "40%"])
    ax.text(0.02, 0.965, "■", color=GRAY, fontsize=10, transform=ax.transAxes, va="top")
    ax.text(0.055, 0.965, "catalog", color=INK, fontsize=9, transform=ax.transAxes, va="top")
    ax.text(0.22, 0.965, "■", color=BLUE, fontsize=10, transform=ax.transAxes, va="top")
    ax.text(0.255, 0.965, "train answers", color=INK, fontsize=9, transform=ax.transAxes, va="top")

    ax = axes[2]
    bare(ax, "y")
    ax.set_title("Latin train names: edits away\nfrom the catalog name", **tkw)
    ed = P["latin_edit_distance"]
    for x, e in enumerate(ed):
        vbar(ax, x, e["share"], 0.34, BLUE, r=0.02, aspect=0.33)
        ax.text(x, e["share"] + 0.012, f"{e['share'] * 100:.1f}%", ha="center", fontsize=8.8, color=INK)
    ax.set_xticks(range(len(ed)))
    ax.set_xticklabels([e["label"] for e in ed], fontsize=8.8, color=INK)
    ax.set_xlabel("Levenshtein distance after normalisation", fontsize=9, color=MUTED, labelpad=4)
    ax.set_xlim(-0.55, len(ed) - 0.45)
    ax.set_ylim(0, 0.78)
    ax.set_yticks([0, 0.25, 0.5, 0.75])
    ax.set_yticklabels(["0", "25%", "50%", "75%"])
    save(fig, "data-profile")


if __name__ == "__main__":
    public_score_timeline()
    public_breakdown()
    train_vs_public()
    feature_families()
    lm_eval()
    data_profile()
    if "stress" in D:
        stress_heatmap()
