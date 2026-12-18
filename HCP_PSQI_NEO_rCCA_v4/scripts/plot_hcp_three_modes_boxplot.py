from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


# ============================================================
# PATHS
# ============================================================

input_path = Path("results/three_modes_outer_results.csv")

output_dir = Path("figures")
output_dir.mkdir(exist_ok=True)

png_path = output_dir / "hcp_three_modes_boxplot_clean.png"
svg_path = output_dir / "hcp_three_modes_boxplot_clean.svg"
pdf_path = output_dir / "hcp_three_modes_boxplot_clean.pdf"


# ============================================================
# LOAD REAL HCP DATA
# ============================================================

df = pd.read_csv(input_path)

order = ["Mode 1", "Mode 2", "Mode 3"]

plot_df = pd.DataFrame({
    "mode": (
        ["Mode 1"] * len(df)
        + ["Mode 2"] * len(df)
        + ["Mode 3"] * len(df)
    ),
    "r": pd.concat(
        [
            df["holdout_r_mode1"],
            df["holdout_r_mode2"],
            df["holdout_r_mode3"],
        ],
        ignore_index=True,
    ),
})


# ============================================================
# SUMMARY / AUDIT
# ============================================================

summary = (
    plot_df
    .groupby("mode")["r"]
    .agg(["count", "mean", "std", "min", "max"])
    .reindex(order)
)

print("\nDATA USED")
print(summary)

assert (summary["count"] == 100).all()

expected = {
    "Mode 1": (0.39023456909262727, 0.05772028537765442),
    "Mode 2": (0.20185024794212353, 0.05099864644096408),
    "Mode 3": (0.035217728054163275, 0.056160209518600845),
}

for mode in order:
    assert np.isclose(summary.loc[mode, "mean"], expected[mode][0])
    assert np.isclose(summary.loc[mode, "std"], expected[mode][1])


# ============================================================
# LABELS / COLORS
# ============================================================

p_values = {
    "Mode 1": r"$p$ = 0.0002",
    "Mode 2": r"$p$ = 0.0002",
    "Mode 3": r"$p$ = 0.4589",
}

palette = {
    "Mode 1": "#91C9BE",
    "Mode 2": "#9DB6DD",
    "Mode 3": "#CECECE",
}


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
# FIGURE
# ============================================================

fig, ax = plt.subplots(figsize=(8.2, 4.45))


# ============================================================
# BOXPLOT
# ============================================================

sns.boxplot(
    data=plot_df,
    x="mode",
    y="r",
    order=order,
    hue="mode",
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

for i, mode in enumerate(order):

    values = plot_df.loc[
        plot_df["mode"] == mode,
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

# Keep -0.10 because Mode 3 contains real negative values down to about -0.095
ax.set_ylim(-0.10, 0.60)
ax.set_yticks(np.arange(-0.1, 0.61, 0.1))

ax.set_ylabel("Hold-out correlations", labelpad=8)
ax.set_xlabel("Canonical mode", labelpad=8)


# ============================================================
# X TICK LABELS
# ============================================================

labels = []

for mode in order:
    mean = summary.loc[mode, "mean"]
    sd = summary.loc[mode, "std"]
    labels.append(f"{mode}\n{mean:.3f} ± {sd:.3f}")

ax.set_xticks(range(3))
ax.set_xticklabels(labels, linespacing=1.18)

ax.tick_params(axis="x", length=0, pad=7)
ax.tick_params(axis="y", length=3, width=0.8)


# ============================================================
# REFERENCE LINE AT ZERO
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
# P VALUES
# ============================================================

p_positions = {
    "Mode 1": 0.545,
    "Mode 2": 0.405,
    "Mode 3": 0.190,
}

for i, mode in enumerate(order):
    ax.text(
        i,
        p_positions[mode],
        p_values[mode],
        ha="center",
        va="bottom",
        fontsize=10.5,
    )


# ============================================================
# PANEL LABEL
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


# ============================================================
# LAYOUT
# ============================================================

fig.subplots_adjust(
    left=0.115,
    right=0.985,
    top=0.92,
    bottom=0.21,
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