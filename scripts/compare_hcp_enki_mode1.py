from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


OUTPUT_DIR = Path("outputs/cross_cohort_mode1")
FIGURE_DIR = Path("figures/cross_cohort_mode1")

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
FIGURE_DIR.mkdir(parents=True, exist_ok=True)


COHORTS = {
    "HCP young": {
        "n": 1199,
        "outer": Path(
            "HCP_PSQI_NEO_rCCA_v4/results/"
            "three_modes_outer_summary.csv"
        ),
        "permutation": Path(
            "HCP_PSQI_NEO_rCCA_v4/results/"
            "three_modes_permutation_summary.csv"
        ),
        "loadings": Path(
            "HCP_PSQI_NEO_rCCA_v4/results/mode_alignment/"
            "aligned_loadings_summary_modes1_2.csv"
        ),
    },
    "eNKI young 18–37": {
        "n": 145,
        "outer": Path(
            "ENKI_PSQI_NEO_rCCA_v4/young_18_37/results/"
            "three_modes_outer_summary.csv"
        ),
        "permutation": Path(
            "ENKI_PSQI_NEO_rCCA_v4/young_18_37/results/"
            "three_modes_permutation_summary.csv"
        ),
        "loadings": Path(
            "ENKI_PSQI_NEO_rCCA_v4/young_18_37/results/"
            "mode_alignment/aligned_loadings_summary_mode1.csv"
        ),
    },
    "eNKI middle 38–65": {
        "n": 336,
        "outer": Path(
            "ENKI_PSQI_NEO_rCCA_v4/middle_38_65/results/"
            "three_modes_outer_summary.csv"
        ),
        "permutation": Path(
            "ENKI_PSQI_NEO_rCCA_v4/middle_38_65/results/"
            "three_modes_permutation_summary.csv"
        ),
        "loadings": Path(
            "ENKI_PSQI_NEO_rCCA_v4/middle_38_65/results/"
            "mode_alignment/aligned_loadings_summary_mode1.csv"
        ),
    },
}


SLEEP_MAP = {
    "PSQI_Comp1": "Subjective sleep quality",
    "PSQI_Comp2": "Sleep latency",
    "PSQI_Comp3": "Sleep duration",
    "PSQI_Comp4": "Sleep efficiency",
    "PSQI_Comp5": "Sleep disturbance",
    "PSQI_Comp6": "Sleep medication",
    "PSQI_Comp7": "Daytime dysfunction",
    "psqi_sleep_quality": "Subjective sleep quality",
    "psqi_sleep_latency": "Sleep latency",
    "psqi_sleep_duration": "Sleep duration",
    "psqi_sleep_efficiency": "Sleep efficiency",
    "psqi_sleep_disturbance": "Sleep disturbance",
    "psqi_sleep_meds": "Sleep medication",
    "psqi_days_dysfunction": "Daytime dysfunction",
}

PERSONALITY_MAP = {
    "NEOFAC_A": "Agreeableness",
    "NEOFAC_O": "Openness",
    "NEOFAC_C": "Conscientiousness",
    "NEOFAC_N": "Neuroticism",
    "NEOFAC_E": "Extraversion",
    "neo_ffi_3_agreeableness": "Agreeableness",
    "neo_ffi_3_openness": "Openness",
    "neo_ffi_3_conscientiousness": "Conscientiousness",
    "neo_ffi_3_neuroticism": "Neuroticism",
    "neo_ffi_3_extraversion": "Extraversion",
}

SLEEP_ORDER = [
    "Subjective sleep quality",
    "Sleep latency",
    "Sleep duration",
    "Sleep efficiency",
    "Sleep disturbance",
    "Sleep medication",
    "Daytime dysfunction",
]

PERSONALITY_ORDER = [
    "Agreeableness",
    "Openness",
    "Conscientiousness",
    "Neuroticism",
    "Extraversion",
]


def safe_corr(first: pd.Series, second: pd.Series) -> float:
    first_array = np.asarray(first, dtype=float)
    second_array = np.asarray(second, dtype=float)

    if np.std(first_array) == 0 or np.std(second_array) == 0:
        return np.nan

    return float(np.corrcoef(first_array, second_array)[0, 1])


effect_rows = []
loading_frames = []

for cohort, paths in COHORTS.items():
    for key in ("outer", "permutation", "loadings"):
        if not paths[key].exists():
            raise FileNotFoundError(
                f"Missing {key} file for {cohort}: {paths[key]}"
            )

    outer = pd.read_csv(paths["outer"])
    permutation = pd.read_csv(paths["permutation"])
    loadings = pd.read_csv(paths["loadings"])

    outer_mode1 = outer.loc[outer["mode"] == 1].iloc[0]
    permutation_mode1 = permutation.loc[
        permutation["mode"] == 1
    ].iloc[0]

    effect_rows.append(
        {
            "cohort": cohort,
            "n_subjects": paths["n"],
            "mean_outer_holdout_r": float(
                outer_mode1["mean_holdout_r"]
            ),
            "sd_outer_holdout_r": float(
                outer_mode1["sd_holdout_r"]
            ),
            "median_outer_holdout_r": float(
                outer_mode1["median_holdout_r"]
            ),
            "p2_5_outer_holdout_r": float(
                outer_mode1["p2_5_holdout_r"]
            ),
            "p97_5_outer_holdout_r": float(
                outer_mode1["p97_5_holdout_r"]
            ),
            "fixed_c_permutation_r": float(
                permutation_mode1["observed_mean_holdout_r"]
            ),
            "max_statistic_fwer_p": float(
                permutation_mode1[
                    "max_statistic_fwer_p_across_3_modes"
                ]
            ),
        }
    )

    mode1 = loadings.loc[loadings["mode"] == 1].copy()

    sleep = mode1.loc[mode1["domain"] == "sleep_X"].copy()
    personality = mode1.loc[
        mode1["domain"] == "personality_Y"
    ].copy()

    sleep["variable_label"] = sleep["variable"].map(SLEEP_MAP)
    personality["variable_label"] = personality["variable"].map(
        PERSONALITY_MAP
    )

    if sleep["variable_label"].isna().any():
        unknown = sleep.loc[
            sleep["variable_label"].isna(), "variable"
        ].tolist()
        raise RuntimeError(
            f"Unmapped sleep variables in {cohort}: {unknown}"
        )

    if personality["variable_label"].isna().any():
        unknown = personality.loc[
            personality["variable_label"].isna(), "variable"
        ].tolist()
        raise RuntimeError(
            f"Unmapped personality variables in {cohort}: {unknown}"
        )

    for frame, domain in (
        (sleep, "Sleep"),
        (personality, "Personality"),
    ):
        frame = frame[
            [
                "variable_label",
                "mean_loading",
                "sd_loading",
                "sign_consistency",
            ]
        ].copy()
        frame.insert(0, "domain", domain)
        frame.insert(0, "cohort", cohort)
        loading_frames.append(frame)


effects = pd.DataFrame(effect_rows)
loadings_long = pd.concat(loading_frames, ignore_index=True)

effects.to_csv(
    OUTPUT_DIR / "mode1_effect_size_comparison.csv",
    index=False,
)

loadings_long.to_csv(
    OUTPUT_DIR / "mode1_loadings_comparison_long.csv",
    index=False,
)


correlation_rows = []

for domain, variable_order in (
    ("Sleep", SLEEP_ORDER),
    ("Personality", PERSONALITY_ORDER),
):
    domain_data = loadings_long.loc[
        loadings_long["domain"] == domain
    ]

    wide = domain_data.pivot(
        index="variable_label",
        columns="cohort",
        values="mean_loading",
    ).reindex(variable_order)

    wide.to_csv(
        OUTPUT_DIR
        / f"{domain.lower()}_mode1_loadings_wide.csv"
    )

    cohort_names = list(COHORTS)

    for first_index in range(len(cohort_names)):
        for second_index in range(
            first_index + 1,
            len(cohort_names),
        ):
            first = cohort_names[first_index]
            second = cohort_names[second_index]

            correlation_rows.append(
                {
                    "domain": domain,
                    "cohort_1": first,
                    "cohort_2": second,
                    "loading_pattern_correlation": safe_corr(
                        wide[first],
                        wide[second],
                    ),
                }
            )


correlations = pd.DataFrame(correlation_rows)
correlations.to_csv(
    OUTPUT_DIR / "mode1_loading_pattern_correlations.csv",
    index=False,
)


def plot_loadings(
    domain: str,
    variable_order: list[str],
    output_name: str,
) -> None:
    subset = loadings_long.loc[
        loadings_long["domain"] == domain
    ]

    wide = subset.pivot(
        index="variable_label",
        columns="cohort",
        values="mean_loading",
    ).reindex(variable_order)

    error_wide = subset.pivot(
        index="variable_label",
        columns="cohort",
        values="sd_loading",
    ).reindex(variable_order)

    x = np.arange(len(variable_order))
    width = 0.25

    plt.figure(figsize=(11, 6))

    for position, cohort in enumerate(COHORTS):
        offset = (position - 1) * width

        plt.bar(
            x + offset,
            wide[cohort],
            width,
            yerr=error_wide[cohort],
            capsize=3,
            label=cohort,
        )

    plt.axhline(0, linewidth=0.8)
    plt.xticks(
        x,
        variable_order,
        rotation=35,
        ha="right",
    )
    plt.ylabel("Mean canonical loading")
    plt.title(
        f"Mode 1 {domain.lower()} loadings across cohorts"
    )
    plt.legend()
    plt.tight_layout()
    plt.savefig(
        FIGURE_DIR / output_name,
        dpi=220,
    )
    plt.close()


plot_loadings(
    "Sleep",
    SLEEP_ORDER,
    "mode1_sleep_loadings_three_cohorts.png",
)

plot_loadings(
    "Personality",
    PERSONALITY_ORDER,
    "mode1_personality_loadings_three_cohorts.png",
)


plt.figure(figsize=(8, 5))
x = np.arange(len(effects))

plt.errorbar(
    x,
    effects["mean_outer_holdout_r"],
    yerr=effects["sd_outer_holdout_r"],
    fmt="o",
    capsize=5,
)

plt.xticks(
    x,
    effects["cohort"],
    rotation=20,
    ha="right",
)
plt.ylabel("Mean outer hold-out correlation")
plt.title("Mode 1 generalization across cohorts")
plt.ylim(0, max(0.6, effects["mean_outer_holdout_r"].max() + 0.2))
plt.tight_layout()
plt.savefig(
    FIGURE_DIR / "mode1_holdout_r_three_cohorts.png",
    dpi=220,
)
plt.close()


print("\nMode 1 effect-size comparison:")
print(effects.to_string(index=False))

print("\nMode 1 loading-pattern correlations:")
print(correlations.to_string(index=False))

print("\nSaved outputs:")
for path in sorted(OUTPUT_DIR.glob("*")):
    print(path)

print("\nSaved figures:")
for path in sorted(FIGURE_DIR.glob("*")):
    print(path)
