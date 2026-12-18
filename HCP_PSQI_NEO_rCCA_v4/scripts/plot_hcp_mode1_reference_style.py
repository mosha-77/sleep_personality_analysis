from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch


# ============================================================
# PROJECT PATHS
# ============================================================

PROJECT = Path(__file__).resolve().parents[1]

loadings_path = (
    PROJECT
    / "results"
    / "final_loadings"
    / "canonical_loadings_modes1_2_figure_data.csv"
)

outer_path = PROJECT / "results" / "three_modes_outer_results.csv"

output_dir = PROJECT / "figures"
output_dir.mkdir(exist_ok=True)

png_path = output_dir / "hcp_mode1_reference_style_final.png"
svg_path = output_dir / "hcp_mode1_reference_style_final.svg"
pdf_path = output_dir / "hcp_mode1_reference_style_final.pdf"


# ============================================================
# LOAD AUDITED DATA
# ============================================================

loadings = pd.read_csv(loadings_path)
outer = pd.read_csv(outer_path)

mode1 = loadings.loc[loadings["mode"] == 1].copy()

mode1_r = outer["holdout_r_mode1"].mean()

assert len(outer) == 100
assert np.isclose(
    mode1_r,
    0.39023456909262727,
)


# ============================================================
# READ ONE LOADING
# ============================================================

def get_loading(domain, display_name):

    row = mode1.loc[
        (mode1["domain"] == domain)
        & (mode1["display_name"] == display_name),
        "mean_loading",
    ]

    if len(row) != 1:
        raise ValueError(
            f"Expected one row for "
            f"{domain} / {display_name}; "
            f"found {len(row)}"
        )

    # Global sign flip to match the supplied reference figure.
    # This does NOT change the canonical solution.
    return -float(row.iloc[0])


# ============================================================
# VARIABLE ORDER
# ============================================================

sleep_source_names = [
    "Daytime dysfunction",
    "Subjective sleep quality",
    "Sleep disturbances",
    "Sleep latency",
    "Sleep duration",
    "Sleep medication",
    "Habitual sleep efficiency",
]

sleep_display_labels = [
    "Daytime dysfunction",
    "Subjective sleep quality",
    "Sleep disturbances",
    "Sleep latency",
    "Sleep duration",
    "Sleep medication",
    "Sleep efficiency",
]

neo_names = [
    "Conscientiousness",
    "Extraversion",
    "Agreeableness",
    "Openness",
    "Neuroticism",
]


# ============================================================
# LOAD EXACT VALUES
# ============================================================

sleep_values = np.array([
    get_loading("sleep_X", name)
    for name in sleep_source_names
])

neo_values = np.array([
    get_loading("personality_Y", name)
    for name in neo_names
])


# ============================================================
# AUDIT
# ============================================================

print("\nHCP MODE 1 — VALUES USED")
print("--------------------------------")

for label, value in zip(
    sleep_display_labels,
    sleep_values,
):
    print(f"{label:30s} {value:+.6f}")

for label, value in zip(
    neo_names,
    neo_values,
):
    print(f"{label:30s} {value:+.6f}")

print(
    f"\nMean outer hold-out r = "
    f"{mode1_r:.6f}"
)


# ============================================================
# COLORS
# ============================================================

PURPLE = "#8C4ECF"
TEAL = "#13B4BC"

TEXT = "#111111"
GRID = "#BDBDBD"
BOX_BLUE = "#163A73"


# ============================================================
# TYPOGRAPHY
# ============================================================

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": [
        "Arial",
        "Liberation Sans",
        "DejaVu Sans",
    ],
    "font.size": 12,
    "axes.labelsize": 14,
    "xtick.labelsize": 12,
    "ytick.labelsize": 12,
    "svg.fonttype": "none",
    "pdf.fonttype": 42,
})


# ============================================================
# FIGURE
# ============================================================

fig, ax = plt.subplots(
    figsize=(13.7, 6.5),
    facecolor="white",
)


# ============================================================
# Y POSITIONS
# ============================================================

sleep_y = np.array([
    11.30,
    10.35,
    9.40,
    8.45,
    7.50,
    6.55,
    5.60,
])

neo_y = np.array([
    3.70,
    2.75,
    1.80,
    0.85,
    -0.10,
])


# ============================================================
# BARS
# ============================================================

ax.barh(
    sleep_y,
    sleep_values,
    height=0.48,
    color=PURPLE,
    edgecolor="none",
    zorder=3,
)

ax.barh(
    neo_y,
    neo_values,
    height=0.48,
    color=TEAL,
    edgecolor="none",
    zorder=3,
)


# ============================================================
# VALUE LABELS
# ============================================================

def add_value_labels(y_positions, values):

    for y, value in zip(
        y_positions,
        values,
    ):

        if value < 0:
            x = value - 0.030
            ha = "right"
        else:
            x = value + 0.020
            ha = "left"

        ax.text(
            x,
            y,
            f"{value:+.2f}",
            ha=ha,
            va="center",
            fontsize=12.2,
            color=TEXT,
            zorder=5,
        )


add_value_labels(
    sleep_y,
    sleep_values,
)

add_value_labels(
    neo_y,
    neo_values,
)


# ============================================================
# VARIABLE LABELS
# ============================================================

all_y = np.concatenate([
    sleep_y,
    neo_y,
])

all_labels = (
    sleep_display_labels
    + neo_names
)

ax.set_yticks(all_y)

ax.set_yticklabels(
    all_labels,
    fontsize=12.5,
)

ax.tick_params(
    axis="y",
    length=0,
    pad=10,
)


# ============================================================
# GROUP HEADINGS
# ============================================================

ax.text(
    -1.11,
    12.05,
    "PSQI (Sleep Quality)",
    color=PURPLE,
    fontsize=14,
    fontweight="bold",
    ha="left",
    va="center",
    clip_on=False,
)

ax.text(
    -1.11,
    4.55,
    "NEO (Personality)",
    color=TEAL,
    fontsize=14,
    fontweight="bold",
    ha="left",
    va="center",
    clip_on=False,
)


# ============================================================
# X AXIS
# ============================================================

ax.set_xlim(
    -1.0,
    1.0,
)

ax.set_xticks([
    -1.0,
    -0.5,
    0.0,
    0.5,
    1.0,
])

ax.set_xlabel(
    "Canonical loading",
    fontsize=14,
    fontweight="bold",
    labelpad=4,
)


# ============================================================
# GRID
# ============================================================

ax.set_axisbelow(True)

ax.xaxis.grid(
    True,
    color=GRID,
    linestyle=(0, (1.5, 3.0)),
    linewidth=0.9,
)

ax.yaxis.grid(False)


# ============================================================
# ZERO LINE
# ============================================================

ax.axvline(
    0,
    color="black",
    linewidth=1.25,
    zorder=4,
)


# ============================================================
# SPINES
# ============================================================

ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
ax.spines["left"].set_visible(False)

ax.spines["bottom"].set_color("black")
ax.spines["bottom"].set_linewidth(1.1)


# ============================================================
# LIMITS / TITLE
# ============================================================

ax.set_ylim(
    -0.65,
    12.45,
)

ax.set_title(
    f"PSQI–NEO rCCA • Mode 1 • r = {mode1_r:.3f}",
    fontsize=15,
    fontweight="normal",
    pad=14,
)


# ============================================================
# INTERPRETATION BOX
# ============================================================

# Slightly wider than the previous version
# so the right-side text has enough room.

box_x = 0.155
box_y = 0.020
box_w = 0.735
box_h = 0.110

box = FancyBboxPatch(
    (box_x, box_y),
    box_w,
    box_h,
    transform=fig.transFigure,
    boxstyle=(
        "round,"
        "pad=0.004,"
        "rounding_size=0.007"
    ),
    linewidth=1.4,
    edgecolor=BOX_BLUE,
    facecolor="white",
    clip_on=False,
)

fig.add_artist(box)


# ============================================================
# SEPARATOR
# ============================================================

separator_x = (
    box_x
    + box_w * 0.52
)

separator = plt.Line2D(
    [
        separator_x,
        separator_x,
    ],
    [
        box_y + 0.018,
        box_y + box_h - 0.018,
    ],
    transform=fig.transFigure,
    color=BOX_BLUE,
    linewidth=1.8,
)

fig.add_artist(separator)


# ============================================================
# POSITIVE SIDE
# ============================================================

fig.text(
    box_x + 0.070,
    box_y + 0.059,
    "Positive",
    color=TEAL,
    fontsize=13.2,
    fontweight="bold",
    ha="left",
    va="center",
)

fig.text(
    box_x + 0.132,
    box_y + 0.059,
    "=",
    color=TEXT,
    fontsize=12.5,
    ha="left",
    va="center",
)

fig.text(
    box_x + 0.153,
    box_y + 0.059,
    "better sleep quality /\n"
    "more adaptive personality profile",
    color=TEXT,
    fontsize=10.8,
    ha="left",
    va="center",
    linespacing=1.05,
)


# ============================================================
# NEGATIVE SIDE
# ============================================================

fig.text(
    separator_x + 0.035,
    box_y + 0.059,
    "Negative",
    color=PURPLE,
    fontsize=13.2,
    fontweight="bold",
    ha="left",
    va="center",
)

fig.text(
    separator_x + 0.102,
    box_y + 0.059,
    "=",
    color=TEXT,
    fontsize=12.5,
    ha="left",
    va="center",
)

fig.text(
    separator_x + 0.123,
    box_y + 0.059,
    "poorer sleep quality /\n"
    "more negative personality profile",
    color=TEXT,
    fontsize=10.8,
    ha="left",
    va="center",
    linespacing=1.05,
)


# ============================================================
# LAYOUT
# ============================================================

fig.subplots_adjust(
    left=0.205,
    right=0.955,
    top=0.915,
    bottom=0.235,
)


# ============================================================
# SAVE
# ============================================================

fig.savefig(
    png_path,
    dpi=600,
    facecolor="white",
)

fig.savefig(
    svg_path,
    facecolor="white",
)

fig.savefig(
    pdf_path,
    facecolor="white",
)

plt.close(fig)


print("\nSaved:")
print(png_path)
print(svg_path)
print(pdf_path)