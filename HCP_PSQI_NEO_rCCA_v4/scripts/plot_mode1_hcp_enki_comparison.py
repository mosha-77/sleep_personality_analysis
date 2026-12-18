from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


# ============================================================
# PATHS
# ============================================================

output_dir = Path("figures")
output_dir.mkdir(exist_ok=True)

png_path = output_dir / "mode1_hcp_enki_comparison_boxplot.png"
svg_path = output_dir / "mode1_hcp_enki_comparison_boxplot.svg"
pdf_path = output_dir / "mode1_hcp_enki_comparison_boxplot.pdf"

files = {
    "HCP Young": "results/three_modes_outer_results.csv",
    "eNKI Young": "../ENKI_PSQI_NEO_rCCA_v4/young_18_37/results/three_modes_outer_results.csv",
    "eNKI Middle": "../ENKI_PSQI_NEO_rCCA_v4/middle_38_65/results/three_modes_outer_results.csv",
}

order = ["HCP Young", "eNKI Young", "eNKI Middle"]


# ============================================================
# LOAD REAL MODE 1 HOLD-OUT VALUES
# ============================================================

frames = []

for cohort, path in files.items():
    df = pd.read_csv(path)

    x = df["holdout_r_mode1"].copy()

    frames.append(
        pd.DataFrame({
            "cohort": cohort,
            "r": x,
        })
    )

plot_df = pd.concat(frames, ignore_index=True)


# ============================================================
# AUDIT
# ============================================================

summary = (
    plot_df
    .groupby("cohort")["r"]
    .agg(["count", "mean", "std", "min", "max"])
    .reindex(order)
)

print("\nMODE 1 DATA USED")
print(summary)

assert (summary["count"] == 100).all()

expected = {
    "HCP Young": (0.39023456909262727, 0.05772028537765442),
    "eNKI Young": (0.37257950270460244, 0.1800732690160472),
    "eNKI Middle": (0.43726700171667493, 0.10317503740909165),
}

for cohort in order:
    assert np.isclose(summary.loc[cohort, "mean"], expected[cohort][0])
    assert np.isclose(summary.loc[cohort, "std"], expected[cohort][1])


# ============================================================
# STYLE
# ============================================================

sns.set_theme(style="white")

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
    "font.size": 10.5,
    "axes.labelsize": 13,
    "xtick.labelsize": 11.5,
    "ytick.labelsize": 10.5,
    "axes.linewidth": 0.9,
    "svg.fonttype": "none",
    "pdf.fonttype": 42,
})


# ============================================================
# COLORS
# ============================================================

palette = {
    "HCP Young": "#91C9BE",
    "eNKI Young": "#9DB6DD",
    "eNKI Middle": "#CECECE",
}


# ============================================================
# FIGURE
# ============================================================

fig, ax = plt.subplots(figsize=(8.6, 4.55))


# ============================================================
# BOXPLOTS
# ============================================================

sns.boxplot(
    data=plot_df,
    x="cohort",
    y="r",
    order=order,
    hue="cohort",
    palette=palette,
    legend=False,
    width=0.46,
    showfliers=False,
    saturation=1,
    linewidth=1.0,
    boxprops={
        "edgecolor": "#222222",
        "linewidth": 1.0,
    },
    whiskerprops={
        "color": "#222222",
        "linewidth": 0.95,
    },
    capprops={
        "color": "#222222",
        "linewidth": 0.95,
    },
    medianprops={
        "color": "#111111",
        "linewidth": 1.6,
    },
    ax=ax,
)


# ============================================================
# EXACT DOTS
# ============================================================

rng = np.random.default_rng(2026)

for i, cohort in enumerate(order):

    values = plot_df.loc[
        plot_df["cohort"] == cohort,
        "r"
    ].to_numpy()

    jitter = rng.uniform(-0.145, 0.145, size=len(values))

    ax.scatter(
        i + jitter,
        values,
        s=11,
        color="#111111",
        alpha=0.82,
        edgecolors="none",
        zorder=4,
    )


# ============================================================
# AXES
# ============================================================

ax.set_ylim(-0.10, 0.80)
ax.set_yticks(np.arange(-0.1, 0.81, 0.1))

ax.set_ylabel("Hold-out correlations", labelpad=8)
ax.set_xlabel("Cohort", labelpad=8)


# ============================================================
# X TICK LABELS WITH MEAN ± SD
# ============================================================

labels = []

for cohort in order:
    mean = summary.loc[cohort, "mean"]
    sd = summary.loc[cohort, "std"]
    labels.append(f"{cohort}\n{mean:.3f} ± {sd:.3f}")

ax.set_xticks(range(len(order)))
ax.set_xticklabels(labels, linespacing=1.18)

ax.tick_params(axis="x", length=0, pad=7)
ax.tick_params(axis="y", length=3, width=0.8)


# ============================================================
# ZERO REFERENCE LINE
# ============================================================

ax.axhline(
    0,
    color="#777777",
    linewidth=0.8,
    linestyle="--",
    zorder=0,
)


# ============================================================
# GRID
# ============================================================

ax.set_axisbelow(True)

ax.yaxis.grid(
    True,
    linestyle=(0, (1.5, 4)),
    linewidth=0.55,
    color="#DADADA",
)

ax.xaxis.grid(False)


# ============================================================
# SPINES
# ============================================================

ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
ax.spines["left"].set_color("#333333")
ax.spines["bottom"].set_color("#333333")


# ============================================================
# PANEL LABEL + TITLE
# ============================================================

fig.text(
    0.055,
    0.955,
    "a",
    fontsize=16,
    fontweight="bold",
    ha="left",
    va="top",
)

ax.set_title(
    "Mode 1 hold-out correlations",
    fontsize=14,
    pad=12,
)


# ============================================================
# LAYOUT
# ============================================================

fig.subplots_adjust(
    left=0.115,
    right=0.985,
    top=0.90,
    bottom=0.22,
)


# ============================================================
# SAVE
# ============================================================

for path in [png_path, svg_path, pdf_path]:
    kwargs = {
        "bbox_inches": "tight",
        "facecolor": "white",
    }
    if path.suffix == ".png":
        kwargs["dpi"] = 600
    fig.savefig(path, **kwargs)

plt.close(fig)

print("\nSAVED")
print(png_path)
print(svg_path)
print(pdf_path)
