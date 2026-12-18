from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D


# ============================================================
# PATHS
# ============================================================

HCP_PATH = Path(
    "results/final_loadings/"
    "canonical_loadings_modes1_2_figure_data.csv"
)

ENKI_PATH = Path(
    "../ENKI_PSQI_NEO_rCCA_v4/young_18_37/results/"
    "mode_alignment/aligned_loadings_summary_mode1.csv"
)

OUTPUT_DIR = Path("figures")
OUTPUT_DIR.mkdir(exist_ok=True)

PNG_PATH = OUTPUT_DIR / "hcp_vs_enki18_37_mode1_loadings_figure_only.png"
SVG_PATH = OUTPUT_DIR / "hcp_vs_enki18_37_mode1_loadings_figure_only.svg"
PDF_PATH = OUTPUT_DIR / "hcp_vs_enki18_37_mode1_loadings_figure_only.pdf"


# ============================================================
# LOAD DATA
# ============================================================

hcp = pd.read_csv(HCP_PATH)
hcp = hcp.loc[hcp["mode"] == 1].copy()

enki = pd.read_csv(ENKI_PATH)

assert enki["mode"].eq(1).all()


# ============================================================
# VARIABLE ORDER
# ============================================================

sleep_order = [
    "Daytime dysfunction",
    "Subjective sleep quality",
    "Sleep disturbances",
    "Sleep latency",
    "Sleep duration",
    "Sleep medication",
    "Sleep efficiency",
]

personality_order = [
    "Conscientiousness",
    "Extraversion",
    "Agreeableness",
    "Openness",
    "Neuroticism",
]


# ============================================================
# LOOKUPS
# ============================================================

hcp_sleep_lookup = {
    "Daytime dysfunction": "Daytime dysfunction",
    "Subjective sleep quality": "Subjective sleep quality",
    "Sleep disturbances": "Sleep disturbances",
    "Sleep latency": "Sleep latency",
    "Sleep duration": "Sleep duration",
    "Sleep medication": "Sleep medication",
    "Sleep efficiency": "Habitual sleep efficiency",
}

hcp_neo_lookup = {
    "Conscientiousness": "Conscientiousness",
    "Extraversion": "Extraversion",
    "Agreeableness": "Agreeableness",
    "Openness": "Openness",
    "Neuroticism": "Neuroticism",
}

enki_sleep_lookup = {
    "Daytime dysfunction": "psqi_days_dysfunction",
    "Subjective sleep quality": "psqi_sleep_quality",
    "Sleep disturbances": "psqi_sleep_disturbance",
    "Sleep latency": "psqi_sleep_latency",
    "Sleep duration": "psqi_sleep_duration",
    "Sleep medication": "psqi_sleep_meds",
    "Sleep efficiency": "psqi_sleep_efficiency",
}

enki_neo_lookup = {
    "Conscientiousness": "neo_ffi_3_conscientiousness",
    "Extraversion": "neo_ffi_3_extraversion",
    "Agreeableness": "neo_ffi_3_agreeableness",
    "Openness": "neo_ffi_3_openness",
    "Neuroticism": "neo_ffi_3_neuroticism",
}


# ============================================================
# VALUE READERS
# ============================================================

def get_hcp(domain, display_name):
    row = hcp.loc[
        (hcp["domain"] == domain)
        & (hcp["display_name"] == display_name),
        "mean_loading",
    ]

    if len(row) != 1:
        raise ValueError(
            f"HCP lookup failed: {domain} / {display_name}"
        )

    return float(row.iloc[0])


def get_enki(domain, variable):
    row = enki.loc[
        (enki["domain"] == domain)
        & (enki["variable"] == variable),
        "mean_loading",
    ]

    if len(row) != 1:
        raise ValueError(
            f"eNKI lookup failed: {domain} / {variable}"
        )

    return float(row.iloc[0])


# ============================================================
# GLOBAL SIGN ORIENTATION
# Same orientation as successful HCP Mode 1 figure.
# ============================================================

hcp_sleep = np.array([
    -get_hcp("sleep_X", hcp_sleep_lookup[x])
    for x in sleep_order
])

enki_sleep = np.array([
    -get_enki("sleep_X", enki_sleep_lookup[x])
    for x in sleep_order
])

hcp_neo = np.array([
    -get_hcp("personality_Y", hcp_neo_lookup[x])
    for x in personality_order
])

enki_neo = np.array([
    -get_enki("personality_Y", enki_neo_lookup[x])
    for x in personality_order
])


# ============================================================
# AUDIT
# ============================================================

print("\nSLEEP")
print("-" * 70)

for label, h, e in zip(
    sleep_order,
    hcp_sleep,
    enki_sleep,
):
    print(
        f"{label:28s} "
        f"HCP={h:+.6f}   "
        f"eNKI18–37={e:+.6f}"
    )

print("\nPERSONALITY")
print("-" * 70)

for label, h, e in zip(
    personality_order,
    hcp_neo,
    enki_neo,
):
    print(
        f"{label:28s} "
        f"HCP={h:+.6f}   "
        f"eNKI18–37={e:+.6f}"
    )


# ============================================================
# STYLE
# ============================================================

HCP_COLOR = "#149985"
ENKI_COLOR = "#3A66E5"

SLEEP_PURPLE = "#8C4ECF"
PERSONALITY_TEAL = "#13B4BC"

TEXT = "#18324B"
GRID = "#C6CBD2"


plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": [
        "Arial",
        "Liberation Sans",
        "DejaVu Sans",
    ],
    "font.size": 11,
    "axes.labelsize": 12,
    "xtick.labelsize": 10.5,
    "ytick.labelsize": 11.5,
    "svg.fonttype": "none",
    "pdf.fonttype": 42,
})


# ============================================================
# FIGURE
# ============================================================

fig, axes = plt.subplots(
    1,
    2,
    figsize=(12.6, 5.5),
    facecolor="white",
)

ax_sleep, ax_neo = axes


# ============================================================
# DRAW PANEL
# ============================================================

def draw_panel(
    ax,
    labels,
    hcp_values,
    enki_values,
    panel_title,
    panel_color,
):

    n = len(labels)
    y = np.arange(n)[::-1]

    bar_height = 0.30
    offset = 0.17

    # HCP
    ax.barh(
        y + offset,
        hcp_values,
        height=bar_height,
        color=HCP_COLOR,
        edgecolor="none",
        zorder=3,
    )

    # eNKI
    ax.barh(
        y - offset,
        enki_values,
        height=bar_height,
        color=ENKI_COLOR,
        edgecolor="none",
        zorder=3,
    )

    # --------------------------------------------------------
    # NUMERIC LABELS
    # --------------------------------------------------------

    def add_numbers(values, y_positions):

        for value, yy in zip(
            values,
            y_positions,
        ):

            if value < 0:
                x = value - 0.025
                ha = "right"
            else:
                x = value + 0.020
                ha = "left"

            ax.text(
                x,
                yy,
                f"{value:+.2f}",
                fontsize=9.2,
                color="#222222",
                ha=ha,
                va="center",
                zorder=5,
            )

    add_numbers(
        hcp_values,
        y + offset,
    )

    add_numbers(
        enki_values,
        y - offset,
    )

    # --------------------------------------------------------
    # VARIABLE LABELS
    # --------------------------------------------------------

    ax.set_yticks(y)

    ax.set_yticklabels(
        labels,
        fontsize=11.5,
        color=TEXT,
    )

    ax.tick_params(
        axis="y",
        length=0,
        pad=8,
    )

    # --------------------------------------------------------
    # X SCALE
    # --------------------------------------------------------

    ax.set_xlim(-1.0, 1.0)

    ax.set_xticks([
        -1.0,
        -0.5,
        0.0,
        0.5,
        1.0,
    ])

    ax.tick_params(
        axis="x",
        labelsize=10.5,
        colors=TEXT,
    )

    ax.set_xlabel(
        "Canonical loading",
        fontsize=11.5,
        fontweight="bold",
        color="#111111",
        labelpad=6,
    )

    # --------------------------------------------------------
    # PANEL HEADING
    # --------------------------------------------------------

    ax.set_title(
        panel_title,
        fontsize=14.5,
        fontweight="bold",
        color=panel_color,
        loc="left",
        pad=12,
    )

    # --------------------------------------------------------
    # GRID
    # --------------------------------------------------------

    ax.set_axisbelow(True)

    ax.xaxis.grid(
        True,
        color=GRID,
        linestyle=(0, (1.5, 3.0)),
        linewidth=0.8,
    )

    ax.yaxis.grid(False)

    # --------------------------------------------------------
    # ZERO
    # --------------------------------------------------------

    ax.axvline(
        0,
        color="black",
        linewidth=1.15,
        zorder=4,
    )

    # --------------------------------------------------------
    # SPINES
    # --------------------------------------------------------

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_visible(False)

    ax.spines["bottom"].set_color("#222222")
    ax.spines["bottom"].set_linewidth(1.0)


# ============================================================
# PANELS
# ============================================================

draw_panel(
    ax_sleep,
    sleep_order,
    hcp_sleep,
    enki_sleep,
    "Sleep (PSQI)",
    SLEEP_PURPLE,
)

draw_panel(
    ax_neo,
    personality_order,
    hcp_neo,
    enki_neo,
    "Personality (NEO)",
    PERSONALITY_TEAL,
)


# ============================================================
# LEGEND
#
# IMPORTANT:
# Plot area spans x = 0.16 to 0.98.
# Its true center is therefore ~0.57, not 0.50.
# ============================================================

legend_handles = [
    Line2D(
        [0],
        [0],
        marker="s",
        linestyle="None",
        markersize=10,
        markerfacecolor=HCP_COLOR,
        markeredgewidth=0,
    ),
    Line2D(
        [0],
        [0],
        marker="s",
        linestyle="None",
        markersize=10,
        markerfacecolor=ENKI_COLOR,
        markeredgewidth=0,
    ),
]

legend_labels = [
    "HCP-YA (N=1,199)",
    "eNKI Young 18–37 (N=145)",
]

fig.legend(
    legend_handles,
    legend_labels,

    loc="lower center",

    # Centered under the actual two-panel plotting region
    bbox_to_anchor=(0.57, 0.045),

    ncol=2,
    frameon=False,
    fontsize=10.8,

    handletextpad=0.6,
    columnspacing=3.2,

    borderaxespad=0,
)


# ============================================================
# LAYOUT
#
# Slightly more bottom space so legend sits cleanly
# below both x-axis labels.
# ============================================================

fig.subplots_adjust(
    left=0.16,
    right=0.98,
    top=0.90,
    bottom=0.20,
    wspace=0.30,
)


# ============================================================
# SAVE
# ============================================================

fig.savefig(
    PNG_PATH,
    dpi=600,
    bbox_inches="tight",
    facecolor="white",
)

fig.savefig(
    SVG_PATH,
    bbox_inches="tight",
    facecolor="white",
)

fig.savefig(
    PDF_PATH,
    bbox_inches="tight",
    facecolor="white",
)

plt.close(fig)


print("\nSaved:")
print(PNG_PATH)
print(SVG_PATH)
print(PDF_PATH)
