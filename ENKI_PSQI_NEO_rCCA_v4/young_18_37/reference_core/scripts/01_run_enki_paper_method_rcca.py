"""
eNKI PSQI–NEO rCCA Mode-1 tuning core.

Adapted from the frozen, audited HCP V3 core used by the V4 analysis.
Dataset-specific changes only:
- eNKI variable names
- eNKI sex coding
- SubjectID grouping instead of HCP Family_ID
- young replication sample aged 18–37

The nested tuning and leakage-safe preprocessing logic are unchanged.
"""

from __future__ import annotations

import argparse
import gc
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import pearsonr
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from cca_zoo.linear import rCCA
from cca_zoo.preprocessing import MultiViewPreprocessing


DATA_PATH = Path("outputs/enki_psqi_neo_young_18_37.csv")
PROJECT = Path("ENKI_PSQI_NEO_rCCA_v4/young_18_37/reference_core")

SLEEP_VARS = [
    "psqi_sleep_quality",
    "psqi_sleep_latency",
    "psqi_sleep_duration",
    "psqi_sleep_efficiency",
    "psqi_sleep_disturbance",
    "psqi_sleep_meds",
    "psqi_days_dysfunction",
]

PERSONALITY_VARS = [
    "neo_ffi_3_agreeableness",
    "neo_ffi_3_openness",
    "neo_ffi_3_conscientiousness",
    "neo_ffi_3_neuroticism",
    "neo_ffi_3_extraversion",
]

GROUP_VAR = "SubjectID"
N_CONFOUNDS = 3
OUTER_RANDOM_STATE = 42
INNER_RANDOM_STATE_BASE = 10000


class ConfoundRemover(BaseEstimator, TransformerMixin):
    """Remove the final n_confounds columns using training-fitted regression."""

    def __init__(self, n_confounds: int):
        self.n_confounds = n_confounds

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        features = X[:, :-self.n_confounds]
        confounds = X[:, -self.n_confounds :]

        design = np.column_stack([np.ones(len(confounds)), confounds])
        self.beta_ = np.linalg.lstsq(design, features, rcond=None)[0]
        return self

    def transform(self, X):
        X = np.asarray(X, dtype=float)
        features = X[:, :-self.n_confounds]
        confounds = X[:, -self.n_confounds :]

        design = np.column_stack([np.ones(len(confounds)), confounds])
        return features - design @ self.beta_


def toolkit_c_grid(n_features: int, n_points: int) -> np.ndarray:
    """
    Match the CCA/PLS Toolkit rCCA default grid:
    1 - logspace(0, -log10(p^2), n_points).
    """
    if n_points < 2:
        raise ValueError("n_points must be at least 2.")

    return 1.0 - np.logspace(
        0.0,
        -np.log10(float(n_features**2)),
        n_points,
    )


def make_pipeline(c_x: float, c_y: float) -> Pipeline:
    return Pipeline(
        [
            (
                "scaling",
                MultiViewPreprocessing(
                    (StandardScaler(), StandardScaler())
                ),
            ),
            (
                "deconfounding",
                MultiViewPreprocessing(
                    (
                        ConfoundRemover(N_CONFOUNDS),
                        ConfoundRemover(N_CONFOUNDS),
                    )
                ),
            ),
            (
                "rcca",
                rCCA(
                    latent_dimensions=1,
                    c=[float(c_x), float(c_y)],
                ),
            ),
        ]
    )


def safe_corr(x: np.ndarray, y: np.ndarray) -> float:
    x = np.asarray(x, dtype=float).ravel()
    y = np.asarray(y, dtype=float).ravel()

    if np.std(x) == 0 or np.std(y) == 0:
        return np.nan

    return float(pearsonr(x, y).statistic)


def score_model(model: Pipeline, X: np.ndarray, Y: np.ndarray) -> float:
    scores = model.transform([X, Y])
    return safe_corr(
        np.asarray(scores[0])[:, 0],
        np.asarray(scores[1])[:, 0],
    )


def extract_weights(model: Pipeline) -> tuple[np.ndarray, np.ndarray]:
    weights = model.named_steps["rcca"].weights_
    return (
        np.asarray(weights[0], dtype=float)[:, 0].copy(),
        np.asarray(weights[1], dtype=float)[:, 0].copy(),
    )


def mean_absolute_weight_similarity(weight_vectors: list[np.ndarray]) -> float:
    """
    CCA/PLS Toolkit stability for rCCA:
    mean absolute Pearson correlation across every pair of weight vectors.
    """
    similarities = []

    for first, second in combinations(weight_vectors, 2):
        value = safe_corr(first, second)
        if np.isfinite(value):
            similarities.append(abs(value))

    if not similarities:
        return np.nan

    return float(np.mean(similarities))


def evaluate_candidate(
    *,
    X_opt: np.ndarray,
    Y_opt: np.ndarray,
    groups_opt: np.ndarray,
    inner_splits: list[tuple[np.ndarray, np.ndarray]],
    c_x: float,
    c_y: float,
) -> dict:
    test_correlations = []
    weights_x = []
    weights_y = []

    for train_idx, test_idx in inner_splits:
        model = make_pipeline(c_x, c_y)
        model.fit([X_opt[train_idx], Y_opt[train_idx]])

        test_correlations.append(
            score_model(
                model,
                X_opt[test_idx],
                Y_opt[test_idx],
            )
        )

        weight_x, weight_y = extract_weights(model)
        weights_x.append(weight_x)
        weights_y.append(weight_y)

        del model
        gc.collect()

    mean_correlation = float(np.nanmean(test_correlations))
    similarity_x = mean_absolute_weight_similarity(weights_x)
    similarity_y = mean_absolute_weight_similarity(weights_y)
    mean_stability = float(np.nanmean([similarity_x, similarity_y]))

    # Exact toolkit principle: Euclidean distance to ideal (1, 1).
    distance = float(
        np.sqrt(
            (1.0 - mean_correlation) ** 2
            + (1.0 - mean_stability) ** 2
        )
    )

    return {
        "c_x": float(c_x),
        "c_y": float(c_y),
        "inner_mean_test_r": mean_correlation,
        "weight_similarity_x": similarity_x,
        "weight_similarity_y": similarity_y,
        "mean_weight_stability": mean_stability,
        "distance_to_ideal": distance,
    }


def append_row(path: Path, row: dict) -> None:
    pd.DataFrame([row]).to_csv(
        path,
        mode="a",
        header=not path.exists(),
        index=False,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--outer", type=int, default=100)
    parser.add_argument("--inner", type=int, default=50)
    parser.add_argument("--grid-points", type=int, default=10)
    parser.add_argument("--tag", type=str, default="full")
    parser.add_argument("--fresh", action="store_true")
    args = parser.parse_args()

    if args.outer < 1 or args.inner < 2:
        raise ValueError("outer must be >=1 and inner must be >=2.")

    results_path = (
        PROJECT / "results" / f"paper_method_{args.tag}_outer_results.csv"
    )
    summary_path = (
        PROJECT / "results" / f"paper_method_{args.tag}_summary.csv"
    )
    grid_path = (
        PROJECT / "results" / f"paper_method_{args.tag}_grids.csv"
    )

    results_path.parent.mkdir(parents=True, exist_ok=True)

    if args.fresh:
        for path in [results_path, summary_path, grid_path]:
            path.unlink(missing_ok=True)

    use_columns = (
        [GROUP_VAR, "dem_sex", "dem_age"]
        + SLEEP_VARS
        + PERSONALITY_VARS
    )

    data = pd.read_csv(DATA_PATH, usecols=use_columns).copy()
    data = data.assign(
        sex_code=data["dem_sex"].map({1: 0, 2: 1}),
        age2=data["dem_age"] ** 2,
    )

    clean_columns = (
        [GROUP_VAR, "sex_code", "dem_age", "age2"]
        + SLEEP_VARS
        + PERSONALITY_VARS
    )
    data = data.dropna(subset=clean_columns).reset_index(drop=True)

    confounds = data[
        ["sex_code", "dem_age", "age2"]
    ].to_numpy(dtype=float)

    sleep = data[SLEEP_VARS].to_numpy(dtype=float)
    personality = data[PERSONALITY_VARS].to_numpy(dtype=float)

    X = np.column_stack([sleep, confounds])
    Y = np.column_stack([personality, confounds])
    groups = data[GROUP_VAR].astype(str).to_numpy()

    c_grid_x = toolkit_c_grid(len(SLEEP_VARS), args.grid_points)
    c_grid_y = toolkit_c_grid(len(PERSONALITY_VARS), args.grid_points)

    pd.DataFrame(
        {
            "sleep_c_grid": pd.Series(c_grid_x),
            "personality_c_grid": pd.Series(c_grid_y),
        }
    ).to_csv(grid_path, index=False)

    if results_path.exists():
        results = pd.read_csv(results_path)
        completed = set(results["split"].astype(int))
        print(f"Resuming: {len(completed)} outer splits completed.")
    else:
        results = pd.DataFrame()
        completed = set()

    outer_cv = GroupShuffleSplit(
        n_splits=args.outer,
        test_size=0.2,
        random_state=OUTER_RANDOM_STATE,
    )

    print("Paper-method rCCA")
    print(f"N subjects:       {len(data)}")
    print(f"Outer splits:     {args.outer}")
    print(f"Inner splits:     {args.inner}")
    print(f"Grid:             {len(c_grid_x)} x {len(c_grid_y)}")
    print("Selection rule:   min distance to correlation=1, stability=1")
    print()

    for split_id, (opt_idx, holdout_idx) in enumerate(
        outer_cv.split(X, Y, groups=groups),
        start=1,
    ):
        if split_id in completed:
            continue

        opt_families = set(groups[opt_idx])
        holdout_families = set(groups[holdout_idx])
        if not opt_families.isdisjoint(holdout_families):
            raise RuntimeError(f"Participant leakage in outer split {split_id}.")

        X_opt = X[opt_idx]
        Y_opt = Y[opt_idx]
        groups_opt = groups[opt_idx]

        inner_cv = GroupShuffleSplit(
            n_splits=args.inner,
            test_size=0.2,
            random_state=INNER_RANDOM_STATE_BASE + split_id,
        )
        inner_splits = list(
            inner_cv.split(X_opt, Y_opt, groups=groups_opt)
        )

        candidate_results = []

        for c_x in c_grid_x:
            for c_y in c_grid_y:
                candidate_results.append(
                    evaluate_candidate(
                        X_opt=X_opt,
                        Y_opt=Y_opt,
                        groups_opt=groups_opt,
                        inner_splits=inner_splits,
                        c_x=float(c_x),
                        c_y=float(c_y),
                    )
                )

        candidates = pd.DataFrame(candidate_results)
        best_index = candidates["distance_to_ideal"].idxmin()
        best = candidates.loc[best_index]

        final_model = make_pipeline(best["c_x"], best["c_y"])
        final_model.fit([X_opt, Y_opt])

        train_r = score_model(final_model, X_opt, Y_opt)
        holdout_r = score_model(
            final_model,
            X[holdout_idx],
            Y[holdout_idx],
        )

        row = {
            "split": split_id,
            "n_optimization": len(opt_idx),
            "n_holdout": len(holdout_idx),
            "best_c_x": best["c_x"],
            "best_c_y": best["c_y"],
            "best_inner_mean_test_r": best["inner_mean_test_r"],
            "best_weight_similarity_x": best["weight_similarity_x"],
            "best_weight_similarity_y": best["weight_similarity_y"],
            "best_mean_weight_stability": best[
                "mean_weight_stability"
            ],
            "best_distance_to_ideal": best["distance_to_ideal"],
            "train_r": train_r,
            "holdout_r": holdout_r,
        }
        append_row(results_path, row)

        print(
            f"split {split_id:03d} | "
            f"c=[{best['c_x']:.4f}, {best['c_y']:.4f}] | "
            f"inner_r={best['inner_mean_test_r']:.3f} | "
            f"stability={best['mean_weight_stability']:.3f} | "
            f"distance={best['distance_to_ideal']:.3f} | "
            f"holdout_r={holdout_r:.3f}"
        )

        del final_model, candidates, candidate_results
        gc.collect()

    results = pd.read_csv(results_path).sort_values("split")

    summary = pd.DataFrame(
        [
            {
                "n_subjects": len(data),
                "n_outer_splits": args.outer,
                "n_inner_splits": args.inner,
                "n_grid_x": len(c_grid_x),
                "n_grid_y": len(c_grid_y),
                "mean_holdout_r": results["holdout_r"].mean(),
                "sd_holdout_r": results["holdout_r"].std(ddof=1),
                "median_holdout_r": results["holdout_r"].median(),
                "mean_train_r": results["train_r"].mean(),
                "sd_train_r": results["train_r"].std(ddof=1),
                "median_best_c_x": results["best_c_x"].median(),
                "median_best_c_y": results["best_c_y"].median(),
                "mean_selected_stability": results[
                    "best_mean_weight_stability"
                ].mean(),
                "mean_selected_inner_r": results[
                    "best_inner_mean_test_r"
                ].mean(),
            }
        ]
    )
    summary.to_csv(summary_path, index=False)

    print()
    print("Summary:")
    print(summary.T)
    print()
    print("Saved:")
    print(results_path)
    print(summary_path)
    print(grid_path)


if __name__ == "__main__":
    main()
