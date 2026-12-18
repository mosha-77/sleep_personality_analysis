from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


PROJECT = Path("HCP_PSQI_NEO_rCCA_v4")
LOADINGS_FILE = (
    PROJECT
    / "results"
    / "mode_alignment"
    / "aligned_loadings_summary_modes1_2.csv"
)
OUTER_FILE = PROJECT / "results" / "three_modes_outer_summary.csv"
PERM_FILE = PROJECT / "results" / "three_modes_permutation_summary.csv"
REDUNDANCY_FILE = (
    PROJECT
    / "results"
    / "mode_alignment"
    / "aligned_redundancy_summary_modes1_2.csv"
)

FIGURE_DIR = PROJECT / "figures" / "final_loadings"
RESULT_DIR = PROJECT / "results" / "final_loadings"

SLEEP_ORDER = [
    "PSQI_Comp1",
    "PSQI_Comp2",
    "PSQI_Comp3",
    "PSQI_Comp4",
    "PSQI_Comp5",
    "PSQI_Comp6",
    "PSQI_Comp7",
]

PERSONALITY_ORDER = [
    "NEOFAC_A",
    "NEOFAC_O",
    "NEOFAC_C",
    "NEOFAC_N",
    "NEOFAC_E",
]

SLEEP_LABELS = {
    "PSQI_Comp1": "Subjective sleep quality",
    "PSQI_Comp2": "Sleep latency",
    "PSQI_Comp3": "Sleep duration",
    "PSQI_Comp4": "Habitual sleep efficiency",
    "PSQI_Comp5": "Sleep disturbances",
    "PSQI_Comp6": "Sleep medication",
    "PSQI_Comp7": "Daytime dysfunction",
}

PERSONALITY_LABELS = {
    "NEOFAC_A": "Agreeableness",
    "NEOFAC_O": "Openness",
    "NEOFAC_C": "Conscientiousness",
    "NEOFAC_N": "Neuroticism",
    "NEOFAC_E": "Extraversion",
}


def load_results():
    loadings = pd.read_csv(LOADINGS_FILE)
    outer = pd.read_csv(OUTER_FILE)
    permutation = pd.read_csv(PERM_FILE)
    redundancy = pd.read_csv(REDUNDANCY_FILE)

    required_loading_columns = {
        "mode",
        "domain",
        "variable",
        "mean_loading",
        "sd_loading",
        "p2_5_loading",
        "p97_5_loading",
        "sign_consistency",
    }
    missing = required_loading_columns.difference(loadings.columns)
    if missing:
        raise RuntimeError(
            f"Loading summary is missing columns: {sorted(missing)}"
        )

    for frame, name in [
        (loadings, "loadings"),
        (outer, "outer summary"),
        (permutation, "permutation summary"),
        (redundancy, "redundancy summary"),
    ]:
        numeric = frame.select_dtypes(include=[np.number])
        if not np.isfinite(numeric.to_numpy(dtype=float)).all():
            raise RuntimeError(f"Non-finite values found in {name}.")

    return loadings, outer, permutation, redundancy


def mode_statistics(
    mode: int,
    outer: pd.DataFrame,
    permutation: pd.DataFrame,
    redundancy: pd.DataFrame,
) -> dict[str, float]:
    outer_row = outer.loc[outer["mode"] == mode].iloc[0]
    perm_row = permutation.loc[permutation["mode"] == mode].iloc[0]
    red_row = redundancy.loc[redundancy["mode"] == mode].iloc[0]

    return {
        "mean_r": float(outer_row["mean_holdout_r"]),
        "sd_r": float(outer_row["sd_holdout_r"]),
        "p_fwer": float(
            perm_row["max_statistic_fwer_p_across_3_modes"]
        ),
        "redundancy_y_percent": float(
            red_row[
                "mean_redundancy_personality_Y_from_sleep_X_percent"
            ]
        ),
    }


def p_text(p_value: float) -> str:
    if p_value < 0.001:
        return "pFWER < .001"
    return f"pFWER = {p_value:.3f}"


def panel_data(
    loadings: pd.DataFrame,
    mode: int,
    domain: str,
) -> pd.DataFrame:
    if domain == "sleep_X":
        order = SLEEP_ORDER
        labels = SLEEP_LABELS
    elif domain == "personality_Y":
        order = PERSONALITY_ORDER
        labels = PERSONALITY_LABELS
    else:
        raise ValueError(f"Unknown domain: {domain}")

    subset = loadings.loc[
        (loadings["mode"] == mode)
        & (loadings["domain"] == domain)
    ].copy()

    subset["variable"] = pd.Categorical(
        subset["variable"],
        categories=order,
        ordered=True,
    )
    subset = subset.sort_values("variable")
    subset["label"] = subset["variable"].astype(str).map(labels)

    if len(subset) != len(order):
        raise RuntimeError(
            f"Mode {mode}, {domain}: expected {len(order)} rows, "
            f"found {len(subset)}."
        )

    return subset


def draw_loading_panel(
    ax,
    data: pd.DataFrame,
    title: str,
    *,
    show_xlabel: bool,
):
    # Reverse so the first questionnaire variable appears at the top.
    plot_data = data.iloc[::-1].reset_index(drop=True)
    y = np.arange(len(plot_data))

    means = plot_data["mean_loading"].to_numpy(dtype=float)
    sds = plot_data["sd_loading"].to_numpy(dtype=float)

    ax.barh(
        y,
        means,
        xerr=sds,
        capsize=3,
        alpha=0.85,
    )
    ax.axvline(0, linewidth=1)
    ax.set_yticks(y)
    ax.set_yticklabels(plot_data["label"])
    ax.set_title(title, fontweight="bold")
    ax.grid(axis="x", linewidth=0.5, alpha=0.35)
    ax.set_axisbelow(True)

    if show_xlabel:
        ax.set_xlabel("Canonical loading (mean r ± SD)")
    else:
        ax.set_xlabel("Canonical loading (mean r ± SD)")

    # Keep symmetric axes across all panels for honest comparison.
    ax.set_xlim(-1.05, 1.05)

    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)


def make_composite(
    loadings: pd.DataFrame,
    outer: pd.DataFrame,
    permutation: pd.DataFrame,
    redundancy: pd.DataFrame,
):
    mode1 = mode_statistics(1, outer, permutation, redundancy)
    mode2 = mode_statistics(2, outer, permutation, redundancy)

    fig, axes = plt.subplots(
        2,
        2,
        figsize=(13.5, 11),
        constrained_layout=True,
    )

    draw_loading_panel(
        axes[0, 0],
        panel_data(loadings, 1, "sleep_X"),
        "a  Mode 1 - PSQI",
        show_xlabel=True,
    )
    draw_loading_panel(
        axes[0, 1],
        panel_data(loadings, 1, "personality_Y"),
        "b  Mode 1 - NEO personality",
        show_xlabel=True,
    )
    draw_loading_panel(
        axes[1, 0],
        panel_data(loadings, 2, "sleep_X"),
        "c  Mode 2 - PSQI",
        show_xlabel=True,
    )
    draw_loading_panel(
        axes[1, 1],
        panel_data(loadings, 2, "personality_Y"),
        "d  Mode 2 - NEO personality",
        show_xlabel=True,
    )

    mode1_text = (
        f"Mode 1: hold-out r = {mode1['mean_r']:.3f} "
        f"(SD = {mode1['sd_r']:.3f}); "
        f"{p_text(mode1['p_fwer'])}; "
        f"personality redundancy = {mode1['redundancy_y_percent']:.2f}%"
    )
    mode2_text = (
        f"Mode 2: hold-out r = {mode2['mean_r']:.3f} "
        f"(SD = {mode2['sd_r']:.3f}); "
        f"{p_text(mode2['p_fwer'])}; "
        f"personality redundancy = {mode2['redundancy_y_percent']:.2f}%"
    )

    fig.suptitle(
        "HCP-YA PSQI-NEO rCCA: canonical loadings of significant modes",
        fontsize=16,
        fontweight="bold",
    )

    fig.text(
        0.5,
        0.955,
        mode1_text,
        ha="center",
        va="top",
        fontsize=10.5,
    )
    fig.text(
        0.5,
        0.485,
        mode2_text,
        ha="center",
        va="top",
        fontsize=10.5,
    )

    fig.text(
        0.5,
        0.008,
        (
            "Bars show mean hold-out canonical loadings across 100 "
            "family-aware outer splits; error bars show descriptive SD. "
            "Canonical signs were oriented so positive PSQI loadings "
            "represent the poorer-sleep side of each mode."
        ),
        ha="center",
        va="bottom",
        fontsize=9,
    )

    for extension in ("png", "pdf", "svg"):
        output = FIGURE_DIR / f"canonical_loadings_modes1_2.{extension}"
        fig.savefig(
            output,
            dpi=350 if extension == "png" else None,
            bbox_inches="tight",
        )
        print(f"Saved: {output}")

    plt.close(fig)


def make_single_mode(
    loadings: pd.DataFrame,
    outer: pd.DataFrame,
    permutation: pd.DataFrame,
    redundancy: pd.DataFrame,
    mode: int,
):
    stats = mode_statistics(mode, outer, permutation, redundancy)

    fig, axes = plt.subplots(
        1,
        2,
        figsize=(13.5, 6.2),
        constrained_layout=True,
    )

    draw_loading_panel(
        axes[0],
        panel_data(loadings, mode, "sleep_X"),
        "PSQI components",
        show_xlabel=True,
    )
    draw_loading_panel(
        axes[1],
        panel_data(loadings, mode, "personality_Y"),
        "NEO personality factors",
        show_xlabel=True,
    )

    fig.suptitle(
        (
            f"HCP-YA PSQI-NEO rCCA - Mode {mode}\n"
            f"hold-out r = {stats['mean_r']:.3f} "
            f"(SD = {stats['sd_r']:.3f}); "
            f"{p_text(stats['p_fwer'])}; "
            f"personality redundancy = "
            f"{stats['redundancy_y_percent']:.2f}%"
        ),
        fontsize=15,
        fontweight="bold",
    )

    fig.text(
        0.5,
        0.01,
        (
            "Mean hold-out canonical loading ± descriptive SD across "
            "100 family-aware outer splits. Positive PSQI loadings "
            "represent the poorer-sleep side."
        ),
        ha="center",
        va="bottom",
        fontsize=9,
    )

    for extension in ("png", "pdf", "svg"):
        output = FIGURE_DIR / f"canonical_loadings_mode{mode}.{extension}"
        fig.savefig(
            output,
            dpi=350 if extension == "png" else None,
            bbox_inches="tight",
        )
        print(f"Saved: {output}")

    plt.close(fig)


def save_figure_table(loadings: pd.DataFrame):
    table = loadings.loc[
        loadings["mode"].isin([1, 2]),
        [
            "mode",
            "domain",
            "variable",
            "mean_loading",
            "sd_loading",
            "p2_5_loading",
            "p97_5_loading",
            "sign_consistency",
        ],
    ].copy()

    table["display_name"] = np.where(
        table["domain"].eq("sleep_X"),
        table["variable"].map(SLEEP_LABELS),
        table["variable"].map(PERSONALITY_LABELS),
    )

    output = RESULT_DIR / "canonical_loadings_modes1_2_figure_data.csv"
    table.to_csv(output, index=False)
    print(f"Saved: {output}")


def main():
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    RESULT_DIR.mkdir(parents=True, exist_ok=True)

    loadings, outer, permutation, redundancy = load_results()

    make_composite(loadings, outer, permutation, redundancy)
    make_single_mode(
        loadings,
        outer,
        permutation,
        redundancy,
        mode=1,
    )
    make_single_mode(
        loadings,
        outer,
        permutation,
        redundancy,
        mode=2,
    )
    save_figure_table(loadings)

    print()
    print("Final loading figures completed successfully.")


if __name__ == "__main__":
    main()
