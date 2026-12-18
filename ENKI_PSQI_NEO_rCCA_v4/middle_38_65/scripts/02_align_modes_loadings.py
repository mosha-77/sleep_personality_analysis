"""
eNKI middle-age PSQI–NEO rCCA Stage 2.

The script refits all three canonical modes to assess mode switching
and weight stability across the 100 outer splits.

Only statistically significant Mode 1 is retained for canonical
loading and redundancy interpretation.
"""

from __future__ import annotations

import gc
import importlib.util
from itertools import combinations
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment


PROJECT = Path("ENKI_PSQI_NEO_rCCA_v4/middle_38_65")
STAGE1_SCRIPT = PROJECT / "scripts" / "run_three_modes.py"
V3_OUTER = (
    PROJECT
    / "reference_core"
    / "results"
    / "paper_method_full_outer_results.csv"
)
V4_OUTER = PROJECT / "results" / "three_modes_outer_results.csv"

RESULTS = PROJECT / "results" / "mode_alignment"
FIGURES = PROJECT / "figures" / "mode_alignment"

N_SPLITS = 100
N_MODES = 3
TOLERANCE = 1e-6
MAX_ALIGNMENT_ITERATIONS = 30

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


def load_python_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not import {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def safe_corr(main_module, first: np.ndarray, second: np.ndarray) -> float:
    value = main_module.safe_corr(first, second)
    return float(value) if np.isfinite(value) else 0.0


def transformed_views(model, X: np.ndarray, Y: np.ndarray):
    views = model.named_steps["scaling"].transform([X, Y])
    views = model.named_steps["deconfounding"].transform(views)
    return (
        np.asarray(views[0], dtype=float),
        np.asarray(views[1], dtype=float),
    )


def variable_loadings(
    main_module,
    features: np.ndarray,
    scores: np.ndarray,
) -> np.ndarray:
    loadings = np.empty((features.shape[1], scores.shape[1]), dtype=float)
    for variable in range(features.shape[1]):
        for mode in range(scores.shape[1]):
            loadings[variable, mode] = main_module.safe_corr(
                features[:, variable],
                scores[:, mode],
            )
    return loadings


def zscore_vector(vector: np.ndarray) -> np.ndarray:
    vector = np.asarray(vector, dtype=float)
    centered = vector - np.mean(vector)
    scale = np.std(centered)
    if not np.isfinite(scale) or scale < 1e-12:
        norm = np.linalg.norm(centered)
        if norm < 1e-12:
            raise RuntimeError("A canonical weight vector has no variation.")
        return centered / norm
    return centered / scale


def mode_similarity_matrices(
    main_module,
    reference_x: np.ndarray,
    reference_y: np.ndarray,
    candidate_x: np.ndarray,
    candidate_y: np.ndarray,
):
    signed_x = np.empty((N_MODES, N_MODES), dtype=float)
    signed_y = np.empty((N_MODES, N_MODES), dtype=float)

    for reference_mode in range(N_MODES):
        for candidate_mode in range(N_MODES):
            signed_x[reference_mode, candidate_mode] = safe_corr(
                main_module,
                reference_x[:, reference_mode],
                candidate_x[:, candidate_mode],
            )
            signed_y[reference_mode, candidate_mode] = safe_corr(
                main_module,
                reference_y[:, reference_mode],
                candidate_y[:, candidate_mode],
            )

    absolute_combined = (
        np.abs(signed_x) + np.abs(signed_y)
    ) / 2.0
    return absolute_combined, signed_x, signed_y


def solve_assignment(
    main_module,
    reference_x: np.ndarray,
    reference_y: np.ndarray,
    candidate_x: np.ndarray,
    candidate_y: np.ndarray,
):
    absolute_combined, signed_x, signed_y = mode_similarity_matrices(
        main_module,
        reference_x,
        reference_y,
        candidate_x,
        candidate_y,
    )

    row_ind, col_ind = linear_sum_assignment(-absolute_combined)
    native_for_aligned = np.empty(N_MODES, dtype=int)
    native_for_aligned[row_ind] = col_ind

    signs = np.ones(N_MODES, dtype=float)
    selected_similarity = np.empty(N_MODES, dtype=float)
    row_margin = np.empty(N_MODES, dtype=float)

    for aligned_mode in range(N_MODES):
        native_mode = native_for_aligned[aligned_mode]

        signed_combined = (
            signed_x[aligned_mode, native_mode]
            + signed_y[aligned_mode, native_mode]
        )
        if abs(signed_combined) < 1e-12:
            signed_combined = signed_x[aligned_mode, native_mode]
        signs[aligned_mode] = 1.0 if signed_combined >= 0 else -1.0

        selected_similarity[aligned_mode] = absolute_combined[
            aligned_mode,
            native_mode,
        ]

        alternatives = np.delete(
            absolute_combined[aligned_mode],
            native_mode,
        )
        row_margin[aligned_mode] = (
            selected_similarity[aligned_mode] - np.max(alternatives)
        )

    return (
        native_for_aligned,
        signs,
        selected_similarity,
        row_margin,
        absolute_combined,
    )


def pairwise_best_match_score(
    main_module,
    first_x: np.ndarray,
    first_y: np.ndarray,
    second_x: np.ndarray,
    second_y: np.ndarray,
) -> float:
    similarity, _, _ = mode_similarity_matrices(
        main_module,
        first_x,
        first_y,
        second_x,
        second_y,
    )
    row_ind, col_ind = linear_sum_assignment(-similarity)
    return float(np.mean(similarity[row_ind, col_ind]))


def select_medoid_split(
    main_module,
    raw_weights_x: np.ndarray,
    raw_weights_y: np.ndarray,
) -> tuple[int, np.ndarray]:
    """
    Choose the split whose three-mode weight solution has the highest average
    best-match similarity to all other splits. This avoids selecting an
    arbitrary first split as the alignment reference.
    """
    pair_scores = np.eye(N_SPLITS, dtype=float)

    for first, second in combinations(range(N_SPLITS), 2):
        score = pairwise_best_match_score(
            main_module,
            raw_weights_x[first],
            raw_weights_y[first],
            raw_weights_x[second],
            raw_weights_y[second],
        )
        pair_scores[first, second] = score
        pair_scores[second, first] = score

    mean_scores = (
        pair_scores.sum(axis=1) - np.diag(pair_scores)
    ) / (N_SPLITS - 1)
    medoid = int(np.argmax(mean_scores))
    return medoid, mean_scores


def align_all_splits(
    main_module,
    raw_weights_x: np.ndarray,
    raw_weights_y: np.ndarray,
    raw_loadings_x: np.ndarray,
    raw_loadings_y: np.ndarray,
    raw_holdout_r: np.ndarray,
):
    medoid, medoid_scores = select_medoid_split(
        main_module,
        raw_weights_x,
        raw_weights_y,
    )

    reference_x = raw_weights_x[medoid].copy()
    reference_y = raw_weights_y[medoid].copy()

    previous_mapping = None
    converged_iteration = None

    for iteration in range(1, MAX_ALIGNMENT_ITERATIONS + 1):
        aligned_weights_x = np.empty_like(raw_weights_x)
        aligned_weights_y = np.empty_like(raw_weights_y)
        aligned_loadings_x = np.empty_like(raw_loadings_x)
        aligned_loadings_y = np.empty_like(raw_loadings_y)
        aligned_holdout_r = np.empty_like(raw_holdout_r)

        mappings = np.empty((N_SPLITS, N_MODES), dtype=int)
        signs = np.empty((N_SPLITS, N_MODES), dtype=float)
        selected_similarities = np.empty((N_SPLITS, N_MODES), dtype=float)
        row_margins = np.empty((N_SPLITS, N_MODES), dtype=float)

        for split in range(N_SPLITS):
            (
                native_for_aligned,
                split_signs,
                selected_similarity,
                row_margin,
                _,
            ) = solve_assignment(
                main_module,
                reference_x,
                reference_y,
                raw_weights_x[split],
                raw_weights_y[split],
            )

            mappings[split] = native_for_aligned
            signs[split] = split_signs
            selected_similarities[split] = selected_similarity
            row_margins[split] = row_margin

            for aligned_mode in range(N_MODES):
                native_mode = native_for_aligned[aligned_mode]
                sign = split_signs[aligned_mode]

                aligned_weights_x[split, :, aligned_mode] = (
                    sign * raw_weights_x[split, :, native_mode]
                )
                aligned_weights_y[split, :, aligned_mode] = (
                    sign * raw_weights_y[split, :, native_mode]
                )
                aligned_loadings_x[split, :, aligned_mode] = (
                    sign * raw_loadings_x[split, :, native_mode]
                )
                aligned_loadings_y[split, :, aligned_mode] = (
                    sign * raw_loadings_y[split, :, native_mode]
                )
                aligned_holdout_r[split, aligned_mode] = (
                    raw_holdout_r[split, native_mode]
                )

        new_reference_x = np.empty_like(reference_x)
        new_reference_y = np.empty_like(reference_y)

        for mode in range(N_MODES):
            normalized_x = np.vstack(
                [
                    zscore_vector(aligned_weights_x[split, :, mode])
                    for split in range(N_SPLITS)
                ]
            )
            normalized_y = np.vstack(
                [
                    zscore_vector(aligned_weights_y[split, :, mode])
                    for split in range(N_SPLITS)
                ]
            )
            new_reference_x[:, mode] = np.mean(normalized_x, axis=0)
            new_reference_y[:, mode] = np.mean(normalized_y, axis=0)

        if (
            previous_mapping is not None
            and np.array_equal(mappings, previous_mapping)
        ):
            converged_iteration = iteration
            reference_x = new_reference_x
            reference_y = new_reference_y
            break

        previous_mapping = mappings.copy()
        reference_x = new_reference_x
        reference_y = new_reference_y

    if converged_iteration is None:
        converged_iteration = MAX_ALIGNMENT_ITERATIONS

    # One final alignment against the converged consensus reference.
    aligned_weights_x = np.empty_like(raw_weights_x)
    aligned_weights_y = np.empty_like(raw_weights_y)
    aligned_loadings_x = np.empty_like(raw_loadings_x)
    aligned_loadings_y = np.empty_like(raw_loadings_y)
    aligned_holdout_r = np.empty_like(raw_holdout_r)

    mappings = np.empty((N_SPLITS, N_MODES), dtype=int)
    signs = np.empty((N_SPLITS, N_MODES), dtype=float)
    selected_similarities = np.empty((N_SPLITS, N_MODES), dtype=float)
    row_margins = np.empty((N_SPLITS, N_MODES), dtype=float)

    for split in range(N_SPLITS):
        (
            native_for_aligned,
            split_signs,
            selected_similarity,
            row_margin,
            _,
        ) = solve_assignment(
            main_module,
            reference_x,
            reference_y,
            raw_weights_x[split],
            raw_weights_y[split],
        )

        mappings[split] = native_for_aligned
        signs[split] = split_signs
        selected_similarities[split] = selected_similarity
        row_margins[split] = row_margin

        for aligned_mode in range(N_MODES):
            native_mode = native_for_aligned[aligned_mode]
            sign = split_signs[aligned_mode]

            aligned_weights_x[split, :, aligned_mode] = (
                sign * raw_weights_x[split, :, native_mode]
            )
            aligned_weights_y[split, :, aligned_mode] = (
                sign * raw_weights_y[split, :, native_mode]
            )
            aligned_loadings_x[split, :, aligned_mode] = (
                sign * raw_loadings_x[split, :, native_mode]
            )
            aligned_loadings_y[split, :, aligned_mode] = (
                sign * raw_loadings_y[split, :, native_mode]
            )
            aligned_holdout_r[split, aligned_mode] = (
                raw_holdout_r[split, native_mode]
            )

    # Scientific sign convention for interpretation:
    # positive sleep loadings = poorer sleep side of each aligned mode.
    scientific_orientation = np.ones(N_MODES, dtype=float)

    for mode in range(N_MODES):
        mean_sleep_loading = np.mean(
            aligned_loadings_x[:, :, mode],
            axis=0,
        )
        anchor = float(np.mean(mean_sleep_loading))

        if abs(anchor) < 1e-12:
            strongest = int(np.argmax(np.abs(mean_sleep_loading)))
            anchor = float(mean_sleep_loading[strongest])

        scientific_orientation[mode] = 1.0 if anchor >= 0 else -1.0

        aligned_weights_x[:, :, mode] *= scientific_orientation[mode]
        aligned_weights_y[:, :, mode] *= scientific_orientation[mode]
        aligned_loadings_x[:, :, mode] *= scientific_orientation[mode]
        aligned_loadings_y[:, :, mode] *= scientific_orientation[mode]
        reference_x[:, mode] *= scientific_orientation[mode]
        reference_y[:, mode] *= scientific_orientation[mode]

    return {
        "medoid": medoid,
        "medoid_scores": medoid_scores,
        "converged_iteration": converged_iteration,
        "reference_x": reference_x,
        "reference_y": reference_y,
        "weights_x": aligned_weights_x,
        "weights_y": aligned_weights_y,
        "loadings_x": aligned_loadings_x,
        "loadings_y": aligned_loadings_y,
        "holdout_r": aligned_holdout_r,
        "mappings": mappings,
        "signs": signs,
        "selected_similarities": selected_similarities,
        "row_margins": row_margins,
        "scientific_orientation": scientific_orientation,
    }


def pairwise_stability(
    main_module,
    vectors: np.ndarray,
) -> dict:
    signed = []
    absolute = []

    for first, second in combinations(range(vectors.shape[0]), 2):
        value = safe_corr(
            main_module,
            vectors[first],
            vectors[second],
        )
        signed.append(value)
        absolute.append(abs(value))

    signed_array = np.asarray(signed, dtype=float)
    absolute_array = np.asarray(absolute, dtype=float)

    return {
        "n_pairs": len(absolute_array),
        "mean_signed_similarity": float(np.mean(signed_array)),
        "sd_signed_similarity": float(np.std(signed_array, ddof=1)),
        "mean_absolute_similarity": float(np.mean(absolute_array)),
        "sd_absolute_similarity": float(np.std(absolute_array, ddof=1)),
        "median_absolute_similarity": float(np.median(absolute_array)),
        "p2_5_absolute_similarity": float(
            np.quantile(absolute_array, 0.025)
        ),
        "p97_5_absolute_similarity": float(
            np.quantile(absolute_array, 0.975)
        ),
    }


def summarize_weight_stability(
    main_module,
    aligned_weights_x: np.ndarray,
    aligned_weights_y: np.ndarray,
) -> pd.DataFrame:
    rows = []

    for mode in range(N_MODES):
        stability_x = pairwise_stability(
            main_module,
            aligned_weights_x[:, :, mode],
        )
        stability_y = pairwise_stability(
            main_module,
            aligned_weights_y[:, :, mode],
        )

        pair_abs_x = []
        pair_abs_y = []
        pair_signed_x = []
        pair_signed_y = []

        for first, second in combinations(range(N_SPLITS), 2):
            corr_x = safe_corr(
                main_module,
                aligned_weights_x[first, :, mode],
                aligned_weights_x[second, :, mode],
            )
            corr_y = safe_corr(
                main_module,
                aligned_weights_y[first, :, mode],
                aligned_weights_y[second, :, mode],
            )
            pair_abs_x.append(abs(corr_x))
            pair_abs_y.append(abs(corr_y))
            pair_signed_x.append(corr_x)
            pair_signed_y.append(corr_y)

        combined_absolute = (
            np.asarray(pair_abs_x) + np.asarray(pair_abs_y)
        ) / 2.0
        combined_signed = (
            np.asarray(pair_signed_x) + np.asarray(pair_signed_y)
        ) / 2.0

        rows.append(
            {
                "mode": mode + 1,
                "domain": "sleep_X",
                **stability_x,
            }
        )
        rows.append(
            {
                "mode": mode + 1,
                "domain": "personality_Y",
                **stability_y,
            }
        )
        rows.append(
            {
                "mode": mode + 1,
                "domain": "combined_mean_XY",
                "n_pairs": len(combined_absolute),
                "mean_signed_similarity": float(
                    np.mean(combined_signed)
                ),
                "sd_signed_similarity": float(
                    np.std(combined_signed, ddof=1)
                ),
                "mean_absolute_similarity": float(
                    np.mean(combined_absolute)
                ),
                "sd_absolute_similarity": float(
                    np.std(combined_absolute, ddof=1)
                ),
                "median_absolute_similarity": float(
                    np.median(combined_absolute)
                ),
                "p2_5_absolute_similarity": float(
                    np.quantile(combined_absolute, 0.025)
                ),
                "p97_5_absolute_similarity": float(
                    np.quantile(combined_absolute, 0.975)
                ),
            }
        )

    return pd.DataFrame(rows)


def save_raw_weights(
    raw_weights_x: np.ndarray,
    raw_weights_y: np.ndarray,
    sleep_vars: list[str],
    personality_vars: list[str],
) -> None:
    rows = []

    for split in range(N_SPLITS):
        for mode in range(N_MODES):
            for variable, value in zip(
                sleep_vars,
                raw_weights_x[split, :, mode],
                strict=True,
            ):
                rows.append(
                    {
                        "split": split + 1,
                        "native_mode": mode + 1,
                        "domain": "sleep_X",
                        "variable": variable,
                        "weight": float(value),
                    }
                )

            for variable, value in zip(
                personality_vars,
                raw_weights_y[split, :, mode],
                strict=True,
            ):
                rows.append(
                    {
                        "split": split + 1,
                        "native_mode": mode + 1,
                        "domain": "personality_Y",
                        "variable": variable,
                        "weight": float(value),
                    }
                )

    pd.DataFrame(rows).to_csv(
        RESULTS / "raw_weights_by_split.csv",
        index=False,
    )


def save_aligned_weights(
    aligned_weights_x: np.ndarray,
    aligned_weights_y: np.ndarray,
    sleep_vars: list[str],
    personality_vars: list[str],
) -> None:
    rows = []

    for split in range(N_SPLITS):
        for mode in range(N_MODES):
            for variable, value in zip(
                sleep_vars,
                aligned_weights_x[split, :, mode],
                strict=True,
            ):
                rows.append(
                    {
                        "split": split + 1,
                        "aligned_mode": mode + 1,
                        "domain": "sleep_X",
                        "variable": variable,
                        "weight": float(value),
                    }
                )

            for variable, value in zip(
                personality_vars,
                aligned_weights_y[split, :, mode],
                strict=True,
            ):
                rows.append(
                    {
                        "split": split + 1,
                        "aligned_mode": mode + 1,
                        "domain": "personality_Y",
                        "variable": variable,
                        "weight": float(value),
                    }
                )

    pd.DataFrame(rows).to_csv(
        RESULTS / "aligned_weights_by_split.csv",
        index=False,
    )


def summarize_alignment(alignment: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows = []

    for split in range(N_SPLITS):
        mapping = alignment["mappings"][split] + 1
        pattern = "-".join(str(value) for value in mapping)

        row = {
            "split": split + 1,
            "native_mode_for_aligned_mode1": mapping[0],
            "native_mode_for_aligned_mode2": mapping[1],
            "native_mode_for_aligned_mode3": mapping[2],
            "permutation_pattern": pattern,
            "identity_order": pattern == "1-2-3",
            "exact_mode2_mode3_swap": pattern == "1-3-2",
            "any_mode_switch": pattern != "1-2-3",
            "mean_selected_similarity": float(
                np.mean(alignment["selected_similarities"][split])
            ),
            "minimum_selected_similarity": float(
                np.min(alignment["selected_similarities"][split])
            ),
            "minimum_assignment_margin": float(
                np.min(alignment["row_margins"][split])
            ),
        }

        for mode in range(N_MODES):
            row[f"sign_used_for_aligned_mode{mode + 1}"] = float(
                alignment["signs"][split, mode]
            )
            row[f"selected_similarity_mode{mode + 1}"] = float(
                alignment["selected_similarities"][split, mode]
            )
            row[f"assignment_margin_mode{mode + 1}"] = float(
                alignment["row_margins"][split, mode]
            )

        rows.append(row)

    by_split = pd.DataFrame(rows)

    counts = (
        by_split["permutation_pattern"]
        .value_counts()
        .rename_axis("permutation_pattern")
        .reset_index(name="n_splits")
    )
    counts["proportion"] = counts["n_splits"] / N_SPLITS

    return by_split, counts


def summarize_loadings_and_redundancy(
    main_module,
    aligned_loadings_x: np.ndarray,
    aligned_loadings_y: np.ndarray,
    aligned_holdout_r: np.ndarray,
):
    loading_rows = []
    redundancy_rows = []

    for split in range(N_SPLITS):
        for mode in (0,):
            holdout_r = float(aligned_holdout_r[split, mode])
            loadings_x = aligned_loadings_x[split, :, mode]
            loadings_y = aligned_loadings_y[split, :, mode]

            for variable, value in zip(
                main_module.SLEEP_VARS,
                loadings_x,
                strict=True,
            ):
                loading_rows.append(
                    {
                        "split": split + 1,
                        "mode": mode + 1,
                        "domain": "sleep_X",
                        "variable": variable,
                        "loading": float(value),
                    }
                )

            for variable, value in zip(
                main_module.PERSONALITY_VARS,
                loadings_y,
                strict=True,
            ):
                loading_rows.append(
                    {
                        "split": split + 1,
                        "mode": mode + 1,
                        "domain": "personality_Y",
                        "variable": variable,
                        "loading": float(value),
                    }
                )

            variance_x = float(np.mean(np.square(loadings_x)))
            variance_y = float(np.mean(np.square(loadings_y)))

            redundancy_rows.append(
                {
                    "split": split + 1,
                    "mode": mode + 1,
                    "holdout_r": holdout_r,
                    "variance_extracted_sleep_X": variance_x,
                    "variance_extracted_personality_Y": variance_y,
                    "redundancy_sleep_X_from_personality_Y": (
                        variance_x * holdout_r**2
                    ),
                    "redundancy_personality_Y_from_sleep_X": (
                        variance_y * holdout_r**2
                    ),
                }
            )

    loadings = pd.DataFrame(loading_rows)
    redundancy = pd.DataFrame(redundancy_rows)

    grouped = loadings.groupby(
        ["mode", "domain", "variable"],
        sort=False,
    )["loading"]

    loading_summary = (
        grouped.agg(
            mean_loading="mean",
            sd_loading="std",
            median_loading="median",
            min_loading="min",
            max_loading="max",
        )
        .reset_index()
    )

    percentiles = (
        grouped.quantile([0.025, 0.975])
        .unstack()
        .rename(
            columns={
                0.025: "p2_5_loading",
                0.975: "p97_5_loading",
            }
        )
        .reset_index()
    )

    mean_absolute = (
        grouped.apply(lambda values: float(np.mean(np.abs(values))))
        .rename("mean_absolute_loading")
        .reset_index()
    )

    sign_consistency = (
        grouped.apply(
            lambda values: float(
                max(
                    np.mean(np.asarray(values) > 0),
                    np.mean(np.asarray(values) < 0),
                )
            )
        )
        .rename("sign_consistency")
        .reset_index()
    )

    loading_summary = (
        loading_summary
        .merge(
            percentiles,
            on=["mode", "domain", "variable"],
            how="left",
        )
        .merge(
            mean_absolute,
            on=["mode", "domain", "variable"],
            how="left",
        )
        .merge(
            sign_consistency,
            on=["mode", "domain", "variable"],
            how="left",
        )
    )

    redundancy_summary_rows = []
    for mode in (1,):
        subset = redundancy.loc[redundancy["mode"] == mode]
        redundancy_summary_rows.append(
            {
                "mode": mode,
                "n_outer_splits": len(subset),
                "mean_holdout_r": float(subset["holdout_r"].mean()),
                "sd_holdout_r": float(
                    subset["holdout_r"].std(ddof=1)
                ),
                "mean_variance_extracted_sleep_X": float(
                    subset["variance_extracted_sleep_X"].mean()
                ),
                "mean_variance_extracted_personality_Y": float(
                    subset[
                        "variance_extracted_personality_Y"
                    ].mean()
                ),
                "mean_redundancy_sleep_X_from_personality_Y": float(
                    subset[
                        "redundancy_sleep_X_from_personality_Y"
                    ].mean()
                ),
                "mean_redundancy_sleep_X_from_personality_Y_percent": float(
                    100
                    * subset[
                        "redundancy_sleep_X_from_personality_Y"
                    ].mean()
                ),
                "mean_redundancy_personality_Y_from_sleep_X": float(
                    subset[
                        "redundancy_personality_Y_from_sleep_X"
                    ].mean()
                ),
                "mean_redundancy_personality_Y_from_sleep_X_percent": float(
                    100
                    * subset[
                        "redundancy_personality_Y_from_sleep_X"
                    ].mean()
                ),
                "median_redundancy_personality_Y_from_sleep_X": float(
                    subset[
                        "redundancy_personality_Y_from_sleep_X"
                    ].median()
                ),
                "sd_redundancy_personality_Y_from_sleep_X": float(
                    subset[
                        "redundancy_personality_Y_from_sleep_X"
                    ].std(ddof=1)
                ),
            }
        )

    redundancy_summary = pd.DataFrame(redundancy_summary_rows)
    return loadings, loading_summary, redundancy, redundancy_summary


def plot_weight_stability(stability: pd.DataFrame) -> None:
    domains = ["sleep_X", "personality_Y", "combined_mean_XY"]
    x = np.arange(1, N_MODES + 1)
    width = 0.24

    plt.figure(figsize=(8, 5))
    for position, domain in enumerate(domains):
        subset = (
            stability.loc[stability["domain"] == domain]
            .sort_values("mode")
        )
        plt.bar(
            x + (position - 1) * width,
            subset["mean_absolute_similarity"],
            width=width,
            label=domain,
        )

    plt.xticks(x, [f"Mode {mode}" for mode in x])
    plt.ylim(0, 1.05)
    plt.ylabel("Mean absolute pairwise weight correlation")
    plt.title("Weight stability across 100 outer splits")
    plt.legend()
    plt.tight_layout()
    plt.savefig(
        FIGURES / "weight_stability_modes1_3.png",
        dpi=220,
    )
    plt.close()


def plot_switching_patterns(pattern_summary: pd.DataFrame) -> None:
    subset = pattern_summary.sort_values("n_splits")
    plt.figure(figsize=(8, max(4.5, 0.55 * len(subset))))
    plt.barh(
        np.arange(len(subset)),
        subset["n_splits"],
    )
    plt.yticks(
        np.arange(len(subset)),
        subset["permutation_pattern"],
    )
    plt.xlabel("Number of outer splits")
    plt.ylabel(
        "Native modes assigned to aligned Modes 1-2-3"
    )
    plt.title("Mode-order patterns before alignment")
    plt.tight_layout()
    plt.savefig(
        FIGURES / "mode_switching_patterns.png",
        dpi=220,
    )
    plt.close()


def plot_loadings(
    loading_summary: pd.DataFrame,
    mode: int,
    domain: str,
    labels: dict[str, str],
    output: Path,
    title: str,
) -> None:
    subset = loading_summary.loc[
        (loading_summary["mode"] == mode)
        & (loading_summary["domain"] == domain)
    ].copy()
    subset["display_label"] = subset["variable"].map(labels)
    subset = subset.sort_values("mean_loading")

    y = np.arange(len(subset))
    plt.figure(figsize=(8, max(4.5, 0.65 * len(subset))))
    plt.barh(
        y,
        subset["mean_loading"],
        xerr=subset["sd_loading"],
        capsize=3,
    )
    plt.axvline(0, linewidth=1)
    plt.yticks(y, subset["display_label"])
    plt.xlabel(
        "Mean aligned hold-out canonical loading "
        "across 100 outer splits"
    )
    plt.title(title)
    plt.tight_layout()
    plt.savefig(output, dpi=220)
    plt.close()


def save_reference_weights(
    reference_x: np.ndarray,
    reference_y: np.ndarray,
    sleep_vars: list[str],
    personality_vars: list[str],
) -> None:
    rows = []

    for mode in range(N_MODES):
        for variable, value in zip(
            sleep_vars,
            reference_x[:, mode],
            strict=True,
        ):
            rows.append(
                {
                    "aligned_mode": mode + 1,
                    "domain": "sleep_X",
                    "variable": variable,
                    "consensus_reference_weight": float(value),
                }
            )

        for variable, value in zip(
            personality_vars,
            reference_y[:, mode],
            strict=True,
        ):
            rows.append(
                {
                    "aligned_mode": mode + 1,
                    "domain": "personality_Y",
                    "variable": variable,
                    "consensus_reference_weight": float(value),
                }
            )

    pd.DataFrame(rows).to_csv(
        RESULTS / "consensus_reference_weights.csv",
        index=False,
    )


def write_summary(
    *,
    alignment: dict,
    alignment_by_split: pd.DataFrame,
    pattern_summary: pd.DataFrame,
    stability: pd.DataFrame,
    loading_summary: pd.DataFrame,
    redundancy_summary: pd.DataFrame,
) -> None:
    identity_count = int(alignment_by_split["identity_order"].sum())
    swap23_count = int(
        alignment_by_split["exact_mode2_mode3_swap"].sum()
    )
    any_switch_count = int(
        alignment_by_split["any_mode_switch"].sum()
    )

    combined = stability.loc[
        stability["domain"] == "combined_mean_XY"
    ].sort_values("mode")

    lines = [
        "# V4 Stage 2: Mode alignment, stability, loadings, and redundancy",
        "",
        "## Alignment procedure",
        "",
        "- All 100 three-mode outer models were refitted using the V3-selected",
        "  mode-1 hyperparameters.",
        "- A medoid outer split was chosen as the initial reference.",
        "- Modes were matched using the Hungarian assignment algorithm.",
        "- The matching criterion was the mean absolute Pearson correlation",
        "  of the X-side and Y-side canonical weight patterns.",
        "- The reference was iteratively updated to a consensus solution.",
        "- Both domains were sign-flipped together.",
        "- Final interpretive orientation makes positive sleep loadings",
        "  represent the poorer-sleep side of each mode.",
        "",
        "## Alignment diagnostics",
        "",
        f"- Medoid outer split: {alignment['medoid'] + 1}",
        f"- Alignment converged after iteration: "
        f"{alignment['converged_iteration']}",
        f"- Native order already 1-2-3: {identity_count}/100 splits",
        f"- Exact native Mode 2/Mode 3 exchange: {swap23_count}/100 splits",
        f"- Any non-identity ordering: {any_switch_count}/100 splits",
        "",
        "## Combined X/Y weight stability",
        "",
        combined[
            [
                "mode",
                "mean_absolute_similarity",
                "median_absolute_similarity",
                "p2_5_absolute_similarity",
                "p97_5_absolute_similarity",
            ]
        ].to_markdown(index=False),
        "",
        "No automatic stability cutoff was imposed. The numerical stability,",
        "assignment similarities, and assignment margins should be reviewed",
        "before interpreting later modes.",
        "",
        "## Mode-switching patterns",
        "",
        pattern_summary.to_markdown(index=False),
        "",
        "## Redundancy: aligned significant modes",
        "",
        redundancy_summary.to_markdown(index=False),
        "",
        "## Canonical loadings",
        "",
        "Loadings are hold-out Pearson correlations between each processed",
        "input variable and its own canonical variate. Only Modes 1 and 2",
        "are summarized because Mode 3 was not significant in the V4",
        "permutation test.",
        "",
        "The detailed loading table is saved as:",
        "",
        "`aligned_loadings_summary_mode1.csv`",
        "",
    ]

    (RESULTS / "stage2_summary.md").write_text(
        "\n".join(lines)
    )


def main() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)

    stage1 = load_python_module(
        STAGE1_SCRIPT,
        "v4_stage1",
    )
    main_module = stage1.load_main_module()

    tuned = (
        pd.read_csv(V3_OUTER)
        .sort_values("split")
        .reset_index(drop=True)
    )
    v4_outer = (
        pd.read_csv(V4_OUTER)
        .sort_values("split")
        .reset_index(drop=True)
    )

    if len(tuned) != N_SPLITS or len(v4_outer) != N_SPLITS:
        raise RuntimeError(
            "Expected 100 completed V3 and V4 outer splits."
        )

    data, X, Y, _, _, groups = stage1.prepare_data(main_module)
    outer_splits = stage1.validate_outer_splits(
        main_module=main_module,
        X=X,
        Y=Y,
        groups=groups,
        tuned=tuned,
    )

    raw_weights_x = np.empty(
        (N_SPLITS, len(main_module.SLEEP_VARS), N_MODES),
        dtype=float,
    )
    raw_weights_y = np.empty(
        (
            N_SPLITS,
            len(main_module.PERSONALITY_VARS),
            N_MODES,
        ),
        dtype=float,
    )
    raw_loadings_x = np.empty_like(raw_weights_x)
    raw_loadings_y = np.empty_like(raw_weights_y)
    raw_holdout_r = np.empty((N_SPLITS, N_MODES), dtype=float)

    print("V4 Stage 2")
    print("Mode stability, switching, alignment, loadings, redundancy")
    print(f"N subjects:       {len(data)}")
    print(f"Outer splits:     {N_SPLITS}")
    print(f"Modes refitted:   {N_MODES}")
    print()

    for split_id, (optimization_idx, holdout_idx) in enumerate(
        outer_splits,
        start=1,
    ):
        saved = tuned.iloc[split_id - 1]
        c_x = float(saved["best_c_x"])
        c_y = float(saved["best_c_y"])

        model = stage1.make_multimode_pipeline(
            main_module,
            c_x,
            c_y,
            N_MODES,
        )
        model.fit([X[optimization_idx], Y[optimization_idx]])

        weights = model.named_steps["rcca"].weights_
        split_weights_x = np.asarray(
            weights[0],
            dtype=float,
        )
        split_weights_y = np.asarray(
            weights[1],
            dtype=float,
        )

        expected_x = (
            len(main_module.SLEEP_VARS),
            N_MODES,
        )
        expected_y = (
            len(main_module.PERSONALITY_VARS),
            N_MODES,
        )

        if split_weights_x.shape != expected_x:
            raise RuntimeError(
                f"Unexpected X weight shape at split {split_id}: "
                f"{split_weights_x.shape}, expected {expected_x}."
            )
        if split_weights_y.shape != expected_y:
            raise RuntimeError(
                f"Unexpected Y weight shape at split {split_id}: "
                f"{split_weights_y.shape}, expected {expected_y}."
            )

        transformed_x, transformed_y = transformed_views(
            model,
            X[holdout_idx],
            Y[holdout_idx],
        )
        scores_x, scores_y = model.named_steps["rcca"].transform(
            [transformed_x, transformed_y]
        )
        scores_x = np.asarray(scores_x, dtype=float)
        scores_y = np.asarray(scores_y, dtype=float)

        split_holdout_r = np.asarray(
            [
                main_module.safe_corr(
                    scores_x[:, mode],
                    scores_y[:, mode],
                )
                for mode in range(N_MODES)
            ],
            dtype=float,
        )

        stored = v4_outer.iloc[split_id - 1]
        stored_r = np.asarray(
            [
                float(stored["holdout_r_mode1"]),
                float(stored["holdout_r_mode2"]),
                float(stored["holdout_r_mode3"]),
            ]
        )

        if not np.allclose(
            split_holdout_r,
            stored_r,
            atol=TOLERANCE,
            rtol=0,
        ):
            difference = float(
                np.max(np.abs(split_holdout_r - stored_r))
            )
            raise RuntimeError(
                f"V4 outer-result replication failed at split "
                f"{split_id}; maximum difference={difference:.3g}."
            )

        raw_weights_x[split_id - 1] = split_weights_x
        raw_weights_y[split_id - 1] = split_weights_y
        raw_loadings_x[split_id - 1] = variable_loadings(
            main_module,
            transformed_x,
            scores_x,
        )
        raw_loadings_y[split_id - 1] = variable_loadings(
            main_module,
            transformed_y,
            scores_y,
        )
        raw_holdout_r[split_id - 1] = split_holdout_r

        print(
            f"split {split_id:03d}/100 | "
            f"native r: "
            f"M1={split_holdout_r[0]: .3f}, "
            f"M2={split_holdout_r[1]: .3f}, "
            f"M3={split_holdout_r[2]: .3f}"
        )

        del model
        gc.collect()

    print()
    print("PASS: all three-mode outer results reproduce V4.")
    print("Selecting medoid and aligning modes...")
    print()

    alignment = align_all_splits(
        main_module,
        raw_weights_x,
        raw_weights_y,
        raw_loadings_x,
        raw_loadings_y,
        raw_holdout_r,
    )

    save_raw_weights(
        raw_weights_x,
        raw_weights_y,
        list(main_module.SLEEP_VARS),
        list(main_module.PERSONALITY_VARS),
    )
    save_aligned_weights(
        alignment["weights_x"],
        alignment["weights_y"],
        list(main_module.SLEEP_VARS),
        list(main_module.PERSONALITY_VARS),
    )
    save_reference_weights(
        alignment["reference_x"],
        alignment["reference_y"],
        list(main_module.SLEEP_VARS),
        list(main_module.PERSONALITY_VARS),
    )

    alignment_by_split, pattern_summary = summarize_alignment(
        alignment
    )
    alignment_by_split.to_csv(
        RESULTS / "alignment_by_split.csv",
        index=False,
    )
    pattern_summary.to_csv(
        RESULTS / "mode_switching_summary.csv",
        index=False,
    )

    stability = summarize_weight_stability(
        main_module,
        alignment["weights_x"],
        alignment["weights_y"],
    )
    stability.to_csv(
        RESULTS / "weight_stability_summary.csv",
        index=False,
    )

    (
        loadings,
        loading_summary,
        redundancy,
        redundancy_summary,
    ) = summarize_loadings_and_redundancy(
        main_module,
        alignment["loadings_x"],
        alignment["loadings_y"],
        alignment["holdout_r"],
    )

    loadings.to_csv(
        RESULTS / "aligned_loadings_by_split_mode1.csv",
        index=False,
    )
    loading_summary.to_csv(
        RESULTS / "aligned_loadings_summary_mode1.csv",
        index=False,
    )
    redundancy.to_csv(
        RESULTS / "aligned_redundancy_by_split_mode1.csv",
        index=False,
    )
    redundancy_summary.to_csv(
        RESULTS / "aligned_redundancy_summary_mode1.csv",
        index=False,
    )

    medoid_frame = pd.DataFrame(
        {
            "split": np.arange(1, N_SPLITS + 1),
            "mean_best_match_similarity_to_other_splits": (
                alignment["medoid_scores"]
            ),
            "selected_as_medoid": (
                np.arange(N_SPLITS) == alignment["medoid"]
            ),
        }
    )
    medoid_frame.to_csv(
        RESULTS / "medoid_selection_scores.csv",
        index=False,
    )

    orientation_frame = pd.DataFrame(
        {
            "aligned_mode": np.arange(1, N_MODES + 1),
            "final_scientific_orientation_multiplier": (
                alignment["scientific_orientation"]
            ),
            "orientation_rule": (
                "Positive sleep loadings represent the poorer-sleep side."
            ),
        }
    )
    orientation_frame.to_csv(
        RESULTS / "scientific_orientation.csv",
        index=False,
    )

    plot_weight_stability(stability)
    plot_switching_patterns(pattern_summary)

    for mode in (1,):
        plot_loadings(
            loading_summary,
            mode,
            "sleep_X",
            SLEEP_LABELS,
            FIGURES / f"mode{mode}_sleep_loadings.png",
            f"Mode {mode}: PSQI canonical loadings",
        )
        plot_loadings(
            loading_summary,
            mode,
            "personality_Y",
            PERSONALITY_LABELS,
            FIGURES / f"mode{mode}_personality_loadings.png",
            f"Mode {mode}: NEO canonical loadings",
        )

    summary_lines = [
        "# eNKI Middle-Age PSQI–NEO rCCA: Stage 2 Summary",
        "",
        f"- Sample: ages 38–65, N = {len(data)}",
        f"- Outer splits: {N_SPLITS}",
        f"- Modes refitted internally: {N_MODES}",
        "",
        "All three modes were refitted to assess mode ordering, "
        "switching, and weight stability.",
        "",
        "Only Mode 1 loadings and redundancy were retained for "
        "scientific interpretation because Modes 2 and 3 were not "
        "significant in the 5,000-permutation analysis.",
        "",
        "Canonical signs are arbitrary. Modes were oriented so that "
        "positive PSQI loadings represent the poorer-sleep side.",
        "",
        "Stage 2 alignment and stability are additional diagnostics "
        "and do not change the permutation inference.",
    ]

    (RESULTS / "stage2_summary.md").write_text(
        "\n".join(summary_lines)
    )

    print("Alignment completed.")
    print(
        f"Medoid split:      {alignment['medoid'] + 1}"
    )
    print(
        "Converged at:      iteration "
        f"{alignment['converged_iteration']}"
    )
    print(
        "Identity order:    "
        f"{int(alignment_by_split['identity_order'].sum())}/100"
    )
    print(
        "Mode 2/3 swaps:    "
        f"{int(alignment_by_split['exact_mode2_mode3_swap'].sum())}/100"
    )
    print(
        "Any switching:     "
        f"{int(alignment_by_split['any_mode_switch'].sum())}/100"
    )
    print()

    print("Weight stability:")
    print(
        stability[
            [
                "mode",
                "domain",
                "mean_absolute_similarity",
                "median_absolute_similarity",
            ]
        ].to_string(index=False)
    )
    print()

    print("Redundancy summary:")
    print(redundancy_summary.to_string(index=False))
    print()

    print("Canonical loading summary:")
    print(
        loading_summary[
            [
                "mode",
                "domain",
                "variable",
                "mean_loading",
                "sd_loading",
                "sign_consistency",
            ]
        ].to_string(index=False)
    )
    print()

    print("Saved results:")
    for path in sorted(RESULTS.glob("*")):
        print(path)
    print()
    print("Saved figures:")
    for path in sorted(FIGURES.glob("*")):
        print(path)
    print()
    print("V4 Stage 2 completed successfully.")


if __name__ == "__main__":
    main()
