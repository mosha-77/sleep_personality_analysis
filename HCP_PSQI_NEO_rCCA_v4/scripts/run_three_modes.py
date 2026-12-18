from __future__ import annotations

import argparse
import gc
import importlib.util
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


PROJECT = Path("HCP_PSQI_NEO_rCCA_v4")
REFERENCE = PROJECT / "reference_v3"
MAIN_SCRIPT = REFERENCE / "01_run_paper_method_rcca.py"
V3_OUTER = REFERENCE / "v3_outer_results.csv"
V3_PERM_NULL = REFERENCE / "v3_permutation_null.csv"
V3_PERM_OBSERVED = REFERENCE / "v3_permutation_observed_folds.csv"
V3_PERM_SUMMARY = REFERENCE / "v3_permutation_summary.csv"

RESULTS = PROJECT / "results"
FIGURES = PROJECT / "figures"

N_MODES = 3
N_OUTER = 100
OUTER_TEST_SIZE = 0.2
BASE_SEED = 730241
TOLERANCE = 1e-6


def load_main_module():
    spec = importlib.util.spec_from_file_location("v3_main", MAIN_SCRIPT)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not import {MAIN_SCRIPT}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def make_multimode_pipeline(main_module, c_x: float, c_y: float, n_modes: int):
    """
    Preserve the exact V3 preprocessing and rCCA settings, changing only
    the requested number of canonical dimensions.
    """
    model = main_module.make_pipeline(c_x, c_y)
    model.set_params(rcca__latent_dimensions=n_modes)
    return model


def transformed_scores(
    model,
    X: np.ndarray,
    Y: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    views = model.named_steps["scaling"].transform([X, Y])
    views = model.named_steps["deconfounding"].transform(views)
    scores_x, scores_y = model.named_steps["rcca"].transform(views)
    return (
        np.asarray(scores_x, dtype=float),
        np.asarray(scores_y, dtype=float),
    )


def correlations_by_mode(
    main_module,
    model,
    X: np.ndarray,
    Y: np.ndarray,
) -> np.ndarray:
    scores_x, scores_y = transformed_scores(model, X, Y)
    if scores_x.shape[1] != N_MODES or scores_y.shape[1] != N_MODES:
        raise RuntimeError(
            f"Expected {N_MODES} modes, received "
            f"{scores_x.shape[1]} and {scores_y.shape[1]}."
        )
    return np.asarray(
        [
            main_module.safe_corr(scores_x[:, mode], scores_y[:, mode])
            for mode in range(N_MODES)
        ],
        dtype=float,
    )


def fisher_z_means(correlations: np.ndarray) -> np.ndarray:
    correlations = np.asarray(correlations, dtype=float)
    if correlations.ndim != 2 or correlations.shape[1] != N_MODES:
        raise ValueError("Expected a folds × modes correlation matrix.")
    if not np.all(np.isfinite(correlations)):
        raise RuntimeError("A non-finite hold-out correlation was produced.")
    clipped = np.clip(correlations, -0.999999, 0.999999)
    return np.mean(np.arctanh(clipped), axis=0)


def append_row(path: Path, row: dict) -> None:
    pd.DataFrame([row]).to_csv(
        path,
        mode="a",
        header=not path.exists(),
        index=False,
    )


def load_checkpoint(path: Path, id_column: str) -> tuple[pd.DataFrame, set[int]]:
    if not path.exists():
        return pd.DataFrame(), set()
    frame = pd.read_csv(path)
    if id_column not in frame.columns:
        raise RuntimeError(f"Invalid checkpoint file: {path}")
    frame = (
        frame.drop_duplicates(id_column, keep="last")
        .sort_values(id_column)
    )
    return frame, set(frame[id_column].astype(int))


def holm_adjust(p_values: np.ndarray) -> np.ndarray:
    p_values = np.asarray(p_values, dtype=float)
    m = len(p_values)
    order = np.argsort(p_values)
    adjusted = np.empty(m, dtype=float)
    running = 0.0
    for rank, index in enumerate(order):
        candidate = (m - rank) * p_values[index]
        running = max(running, candidate)
        adjusted[index] = min(running, 1.0)
    return adjusted


def prepare_data(main_module):
    use_columns = (
        [main_module.GROUP_VAR, "Gender", "Age_in_Yrs"]
        + list(main_module.SLEEP_VARS)
        + list(main_module.PERSONALITY_VARS)
    )
    data = pd.read_csv(main_module.DATA_PATH, usecols=use_columns).copy()
    data = data.assign(
        sex_code=data["Gender"].map({"M": 0, "F": 1}),
        age2=data["Age_in_Yrs"] ** 2,
    )

    clean_columns = (
        [main_module.GROUP_VAR, "sex_code", "Age_in_Yrs", "age2"]
        + list(main_module.SLEEP_VARS)
        + list(main_module.PERSONALITY_VARS)
    )
    data = data.dropna(subset=clean_columns).reset_index(drop=True)

    confounds = data[["sex_code", "Age_in_Yrs", "age2"]].to_numpy(float)
    sleep = data[main_module.SLEEP_VARS].to_numpy(float)
    personality = data[main_module.PERSONALITY_VARS].to_numpy(float)

    X = np.column_stack([sleep, confounds])
    Y = np.column_stack([personality, confounds])
    groups = data[main_module.GROUP_VAR].astype(str).to_numpy()

    return data, X, Y, personality, confounds, groups


def validate_outer_splits(
    *,
    main_module,
    X: np.ndarray,
    Y: np.ndarray,
    groups: np.ndarray,
    tuned: pd.DataFrame,
) -> list[tuple[np.ndarray, np.ndarray]]:
    outer_cv = main_module.GroupShuffleSplit(
        n_splits=N_OUTER,
        test_size=OUTER_TEST_SIZE,
        random_state=int(main_module.OUTER_RANDOM_STATE),
    )
    outer_splits = list(outer_cv.split(X, Y, groups=groups))

    if len(tuned) != N_OUTER:
        raise RuntimeError("V3 outer results do not contain 100 splits.")

    for split_id, ((optimization_idx, holdout_idx), saved) in enumerate(
        zip(outer_splits, tuned.itertuples(index=False), strict=True),
        start=1,
    ):
        if int(saved.split) != split_id:
            raise RuntimeError(f"V3 split order mismatch at split {split_id}.")
        if not set(groups[optimization_idx]).isdisjoint(groups[holdout_idx]):
            raise RuntimeError(f"Family leakage detected at split {split_id}.")
        if hasattr(saved, "n_optimization"):
            if int(saved.n_optimization) != len(optimization_idx):
                raise RuntimeError(
                    f"Optimization-size mismatch at split {split_id}."
                )
        if hasattr(saved, "n_holdout"):
            if int(saved.n_holdout) != len(holdout_idx):
                raise RuntimeError(
                    f"Hold-out-size mismatch at split {split_id}."
                )

    return outer_splits


def consistency_check(
    *,
    main_module,
    X: np.ndarray,
    Y: np.ndarray,
    outer_splits: list[tuple[np.ndarray, np.ndarray]],
    tuned: pd.DataFrame,
) -> None:
    """
    Confirm that asking for three dimensions does not change dimensions 1–2
    compared with asking for two dimensions.
    """
    output = RESULTS / "two_vs_three_dimension_check.csv"
    rows = []

    for split_id, (optimization_idx, holdout_idx) in enumerate(
        outer_splits[:5],
        start=1,
    ):
        saved = tuned.iloc[split_id - 1]
        c_x = float(saved["best_c_x"])
        c_y = float(saved["best_c_y"])

        model_2 = make_multimode_pipeline(main_module, c_x, c_y, 2)
        model_3 = make_multimode_pipeline(main_module, c_x, c_y, 3)

        model_2.fit([X[optimization_idx], Y[optimization_idx]])
        model_3.fit([X[optimization_idx], Y[optimization_idx]])

        score_2_x, score_2_y = transformed_scores(
            model_2, X[holdout_idx], Y[holdout_idx]
        )
        score_3_x, score_3_y = transformed_scores(
            model_3, X[holdout_idx], Y[holdout_idx]
        )

        r2 = np.asarray(
            [
                main_module.safe_corr(score_2_x[:, m], score_2_y[:, m])
                for m in range(2)
            ]
        )
        r3 = np.asarray(
            [
                main_module.safe_corr(score_3_x[:, m], score_3_y[:, m])
                for m in range(2)
            ]
        )

        differences = np.abs(r2 - r3)
        rows.append(
            {
                "split": split_id,
                "mode1_r_with_2_dimensions": r2[0],
                "mode1_r_with_3_dimensions": r3[0],
                "mode1_absolute_difference": differences[0],
                "mode2_r_with_2_dimensions": r2[1],
                "mode2_r_with_3_dimensions": r3[1],
                "mode2_absolute_difference": differences[1],
            }
        )

        if np.max(differences) > TOLERANCE:
            raise RuntimeError(
                "The 2-vs-3 dimension consistency check failed at "
                f"split {split_id}; maximum difference={np.max(differences):.3g}."
            )

    pd.DataFrame(rows).to_csv(output, index=False)
    print("PASS: 2-vs-3 dimension consistency check.")
    print(f"Saved: {output}")
    print()


def run_outer_analysis(
    *,
    main_module,
    X: np.ndarray,
    Y: np.ndarray,
    outer_splits: list[tuple[np.ndarray, np.ndarray]],
    tuned: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    outer_file = RESULTS / "three_modes_outer_results.csv"
    summary_file = RESULTS / "three_modes_outer_summary.csv"

    checkpoint, completed = load_checkpoint(outer_file, "split")
    print("Three-mode hold-out analysis")
    print(f"Already complete: {len(completed)}/{N_OUTER}")
    print()

    for split_id, (optimization_idx, holdout_idx) in enumerate(
        outer_splits,
        start=1,
    ):
        if split_id in completed:
            continue

        saved = tuned.iloc[split_id - 1]
        c_x = float(saved["best_c_x"])
        c_y = float(saved["best_c_y"])

        model = make_multimode_pipeline(main_module, c_x, c_y, N_MODES)
        model.fit([X[optimization_idx], Y[optimization_idx]])

        train_r = correlations_by_mode(
            main_module, model, X[optimization_idx], Y[optimization_idx]
        )
        holdout_r = correlations_by_mode(
            main_module, model, X[holdout_idx], Y[holdout_idx]
        )

        # The first mode must reproduce the already completed V3 result.
        difference = abs(holdout_r[0] - float(saved["holdout_r"]))
        if difference > TOLERANCE:
            raise RuntimeError(
                f"Mode-1 V3 replication failed at split {split_id}: "
                f"V4={holdout_r[0]:.12f}, V3={float(saved['holdout_r']):.12f}."
            )

        append_row(
            outer_file,
            {
                "split": split_id,
                "best_c_x_from_v3_mode1": c_x,
                "best_c_y_from_v3_mode1": c_y,
                "train_r_mode1": train_r[0],
                "train_r_mode2": train_r[1],
                "train_r_mode3": train_r[2],
                "holdout_r_mode1": holdout_r[0],
                "holdout_r_mode2": holdout_r[1],
                "holdout_r_mode3": holdout_r[2],
                "mode1_difference_from_v3": difference,
            },
        )

        print(
            f"split {split_id:03d}/100 | "
            f"hold-out r: "
            f"M1={holdout_r[0]: .3f}, "
            f"M2={holdout_r[1]: .3f}, "
            f"M3={holdout_r[2]: .3f}"
        )
        del model
        gc.collect()

    outer = (
        pd.read_csv(outer_file)
        .drop_duplicates("split", keep="last")
        .sort_values("split")
    )
    if len(outer) != N_OUTER:
        raise RuntimeError(
            f"Expected {N_OUTER} outer results, found {len(outer)}."
        )

    rows = []
    for mode in range(1, N_MODES + 1):
        train = outer[f"train_r_mode{mode}"]
        holdout = outer[f"holdout_r_mode{mode}"]
        rows.append(
            {
                "mode": mode,
                "n_outer_splits": N_OUTER,
                "mean_train_r": float(train.mean()),
                "sd_train_r": float(train.std(ddof=1)),
                "mean_holdout_r": float(holdout.mean()),
                "sd_holdout_r": float(holdout.std(ddof=1)),
                "median_holdout_r": float(holdout.median()),
                "p2_5_holdout_r": float(holdout.quantile(0.025)),
                "p97_5_holdout_r": float(holdout.quantile(0.975)),
                "proportion_positive_holdout_r": float((holdout > 0).mean()),
            }
        )

    summary = pd.DataFrame(rows)
    summary.to_csv(summary_file, index=False)

    print()
    print("Outer summary:")
    print(summary.to_string(index=False))
    print()
    print(f"Saved: {outer_file}")
    print(f"Saved: {summary_file}")
    print()

    return outer, summary


def evaluate_mapping(
    *,
    main_module,
    outer_splits: list[tuple[np.ndarray, np.ndarray]],
    X: np.ndarray,
    personality: np.ndarray,
    confounds: np.ndarray,
    mapping: np.ndarray,
    c_x: float,
    c_y: float,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Preserve the V3 permutation scheme: one personality-row permutation is
    reused across all 100 outer folds, while confounds remain attached to the
    original participant rows.
    """
    Y_mapped = np.column_stack([personality[mapping], confounds])
    correlations = np.empty((N_OUTER, N_MODES), dtype=float)

    for fold, (optimization_idx, holdout_idx) in enumerate(outer_splits):
        model = make_multimode_pipeline(main_module, c_x, c_y, N_MODES)
        model.fit([X[optimization_idx], Y_mapped[optimization_idx]])
        correlations[fold] = correlations_by_mode(
            main_module,
            model,
            X[holdout_idx],
            Y_mapped[holdout_idx],
        )
        del model

    return correlations, fisher_z_means(correlations)


def plot_null(
    null_values: np.ndarray,
    observed: float,
    mode: int,
    output: Path,
) -> None:
    plt.figure(figsize=(8, 5))
    plt.hist(null_values, bins=40)
    plt.axvline(observed, linestyle="--", linewidth=2)
    plt.xlabel("Fisher-z mean across 100 hold-out correlations")
    plt.ylabel("Number of permutations")
    plt.title(f"Mode {mode} permutation null distribution")
    plt.tight_layout()
    plt.savefig(output, dpi=220)
    plt.close()


def run_permutation_analysis(
    *,
    main_module,
    data: pd.DataFrame,
    X: np.ndarray,
    personality: np.ndarray,
    confounds: np.ndarray,
    outer_splits: list[tuple[np.ndarray, np.ndarray]],
    tuned: pd.DataFrame,
    n_perm: int,
) -> pd.DataFrame:
    null_file = RESULTS / "three_modes_permutation_null.csv"
    observed_file = RESULTS / "three_modes_permutation_observed_folds.csv"
    summary_file = RESULTS / "three_modes_permutation_summary.csv"
    config_file = RESULTS / "three_modes_permutation_config.json"

    c_x = float(tuned["best_c_x"].median())
    c_y = float(tuned["best_c_y"].median())

    config = {
        "n_subjects": int(len(data)),
        "n_outer_splits": N_OUTER,
        "n_modes": N_MODES,
        "n_permutations": int(n_perm),
        "hyperparameter_selection": (
            "cX and cY were optimized in V3 using mode 1 only. "
            "No optimization used modes 2 or 3."
        ),
        "fixed_permutation_c_x": c_x,
        "fixed_permutation_c_y": c_y,
        "permutation_base_seed": BASE_SEED,
        "permutation_scheme": (
            "One personality-row permutation is reused across all 100 outer "
            "folds; confounds remain attached to original participant rows."
        ),
        "test_statistic": (
            "Separate mean Fisher-z across 100 hold-out correlations for "
            "each canonical mode."
        ),
        "multiplicity": (
            "Raw plus-one p-values, Holm-adjusted p-values, and a "
            "permutation max-statistic FWER p-value are saved."
        ),
    }

    if config_file.exists():
        previous = json.loads(config_file.read_text())
        if previous != config:
            raise RuntimeError(
                "Existing V4 permutation configuration differs. "
                "Use --fresh to restart."
            )
    else:
        config_file.write_text(json.dumps(config, indent=2))

    identity = np.arange(len(data), dtype=int)
    observed_r, observed_z = evaluate_mapping(
        main_module=main_module,
        outer_splits=outer_splits,
        X=X,
        personality=personality,
        confounds=confounds,
        mapping=identity,
        c_x=c_x,
        c_y=c_y,
    )

    observed_frame = pd.DataFrame({"split": np.arange(1, N_OUTER + 1)})
    for mode in range(1, N_MODES + 1):
        observed_frame[f"holdout_r_mode{mode}"] = observed_r[:, mode - 1]
    observed_frame.to_csv(observed_file, index=False)

    # Mode 1 must reproduce the completed V3 fixed-median-c permutation input.
    v3_observed = pd.read_csv(V3_PERM_OBSERVED).sort_values("split")
    v3_mode1 = v3_observed["holdout_r_fixed_median_c"].to_numpy(float)
    if not np.allclose(
        observed_r[:, 0],
        v3_mode1,
        atol=TOLERANCE,
        rtol=0,
    ):
        maximum = float(np.max(np.abs(observed_r[:, 0] - v3_mode1)))
        raise RuntimeError(
            "V4 mode 1 does not reproduce the V3 fixed-c observed folds; "
            f"maximum difference={maximum:.3g}."
        )

    checkpoint, completed = load_checkpoint(null_file, "permutation")

    print("Three-mode permutation test")
    print(f"Fixed median c:   [{c_x:.6f}, {c_y:.6f}]")
    print(
        "Observed mean r:  "
        + ", ".join(
            f"M{m + 1}={np.mean(observed_r[:, m]):.6f}"
            for m in range(N_MODES)
        )
    )
    print(
        "Observed mean z:  "
        + ", ".join(
            f"M{m + 1}={observed_z[m]:.6f}"
            for m in range(N_MODES)
        )
    )
    print(f"Target repeats:   {n_perm}")
    print(f"Already complete: {len(completed)}")
    print()

    for permutation_id in range(1, n_perm + 1):
        if permutation_id in completed:
            continue

        rng = np.random.default_rng(BASE_SEED + permutation_id)
        mapping = rng.permutation(len(data))
        null_r, null_z = evaluate_mapping(
            main_module=main_module,
            outer_splits=outer_splits,
            X=X,
            personality=personality,
            confounds=confounds,
            mapping=mapping,
            c_x=c_x,
            c_y=c_y,
        )

        row = {
            "permutation": permutation_id,
            "max_fisher_z_across_modes": float(np.max(null_z)),
        }
        for mode in range(1, N_MODES + 1):
            row[f"mean_holdout_r_mode{mode}"] = float(
                np.mean(null_r[:, mode - 1])
            )
            row[f"fisher_z_mean_mode{mode}"] = float(null_z[mode - 1])
            row[f"equivalent_r_mode{mode}"] = float(
                np.tanh(null_z[mode - 1])
            )

        append_row(null_file, row)

        if permutation_id <= 5 or permutation_id % 10 == 0:
            print(
                f"permutation {permutation_id:04d}/{n_perm} | "
                + ", ".join(
                    f"M{m + 1} z={null_z[m]: .4f}"
                    for m in range(N_MODES)
                )
            )
        if permutation_id % 10 == 0:
            gc.collect()

    null = (
        pd.read_csv(null_file)
        .drop_duplicates("permutation", keep="last")
        .sort_values("permutation")
    )
    null = null[null["permutation"].astype(int) <= n_perm]
    if len(null) != n_perm:
        raise RuntimeError(
            f"Expected {n_perm} permutations, found {len(null)}."
        )

    # Strong replication check: mode 1 must reproduce V3's completed null.
    if n_perm == 5000:
        v3_null = pd.read_csv(V3_PERM_NULL).sort_values("permutation")
        if len(v3_null) == 5000:
            if not np.allclose(
                null["fisher_z_mean_mode1"].to_numpy(float),
                v3_null["fisher_z_mean"].to_numpy(float),
                atol=TOLERANCE,
                rtol=0,
            ):
                maximum = float(
                    np.max(
                        np.abs(
                            null["fisher_z_mean_mode1"].to_numpy(float)
                            - v3_null["fisher_z_mean"].to_numpy(float)
                        )
                    )
                )
                raise RuntimeError(
                    "V4 mode-1 null does not reproduce the V3 null; "
                    f"maximum difference={maximum:.3g}."
                )
            print("PASS: mode-1 permutation null reproduces V3.")

    raw_plus_one = []
    direct_p = []
    extreme_counts = []
    max_stat_p = []

    max_null = null["max_fisher_z_across_modes"].to_numpy(float)

    for mode in range(1, N_MODES + 1):
        null_z = null[f"fisher_z_mean_mode{mode}"].to_numpy(float)
        n_extreme = int(np.sum(null_z >= observed_z[mode - 1]))
        extreme_counts.append(n_extreme)
        direct_p.append(n_extreme / n_perm)
        raw_plus_one.append((n_extreme + 1) / (n_perm + 1))

        n_max_extreme = int(np.sum(max_null >= observed_z[mode - 1]))
        max_stat_p.append((n_max_extreme + 1) / (n_perm + 1))

    raw_plus_one_array = np.asarray(raw_plus_one, dtype=float)
    holm = holm_adjust(raw_plus_one_array)

    rows = []
    for mode in range(1, N_MODES + 1):
        null_z = null[f"fisher_z_mean_mode{mode}"].to_numpy(float)
        rows.append(
            {
                "mode": mode,
                "n_subjects": len(data),
                "n_outer_splits": N_OUTER,
                "n_permutations": n_perm,
                "fixed_c_x": c_x,
                "fixed_c_y": c_y,
                "observed_mean_holdout_r": float(
                    np.mean(observed_r[:, mode - 1])
                ),
                "observed_fisher_z_mean": float(observed_z[mode - 1]),
                "observed_equivalent_r": float(
                    np.tanh(observed_z[mode - 1])
                ),
                "null_mean_fisher_z": float(np.mean(null_z)),
                "null_sd_fisher_z": float(np.std(null_z, ddof=1)),
                "n_null_at_least_observed": extreme_counts[mode - 1],
                "one_sided_p_direct": direct_p[mode - 1],
                "one_sided_p_plus_one": raw_plus_one[mode - 1],
                "holm_adjusted_p_across_3_modes": holm[mode - 1],
                "max_statistic_fwer_p_across_3_modes": max_stat_p[mode - 1],
            }
        )

        plot_null(
            null_z,
            observed_z[mode - 1],
            mode,
            FIGURES / f"mode{mode}_permutation_null.png",
        )

    summary = pd.DataFrame(rows)
    summary.to_csv(summary_file, index=False)

    print()
    print("Permutation summary:")
    print(summary.to_string(index=False))
    print()
    print(f"Saved: {null_file}")
    print(f"Saved: {observed_file}")
    print(f"Saved: {summary_file}")
    print(f"Saved: {config_file}")
    for mode in range(1, N_MODES + 1):
        print(f"Saved: {FIGURES / f'mode{mode}_permutation_null.png'}")
    print()

    return summary


def write_readme(
    outer_summary: pd.DataFrame,
    permutation_summary: pd.DataFrame,
) -> None:
    readme = PROJECT / "README.md"
    lines = [
        "# HCP PSQI–NEO rCCA V4: Three-Mode Extension",
        "",
        "V4 is a separate extension of the completed V3 analysis.",
        "V3 files were not modified.",
        "",
        "## Method",
        "",
        "- Hyperparameters were selected in V3 using mode 1 only.",
        "- The same selected c values were then used to fit three dimensions.",
        "- Modes 1–3 were assessed separately in the hold-out sets.",
        "- The permutation test used the fixed median V3 c values.",
        "- 5,000 permutations were used in the full run.",
        "- Raw, Holm-adjusted, and permutation max-statistic p-values are saved.",
        "",
        "## Outer results",
        "",
        "```text",
        outer_summary.to_string(index=False),
        "```",
        "",
        "## Permutation results",
        "",
        "```text",
        permutation_summary.to_string(index=False),
        "```",
        "",
        "Loadings and redundancy for later modes should only be calculated after",
        "reviewing their hold-out performance, significance, and possible mode",
        "switching across splits.",
        "",
    ]
    readme.write_text("\n".join(lines))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-perm", type=int, default=5000)
    parser.add_argument(
        "--fresh",
        action="store_true",
        help="Delete V4 results and restart the V4 analysis.",
    )
    args = parser.parse_args()

    if args.n_perm < 1:
        raise ValueError("--n-perm must be at least 1.")

    RESULTS.mkdir(parents=True, exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)

    if args.fresh:
        for path in list(RESULTS.glob("*")) + list(FIGURES.glob("*")):
            if path.is_file():
                path.unlink()

    main_module = load_main_module()
    tuned = pd.read_csv(V3_OUTER).sort_values("split").reset_index(drop=True)

    data, X, Y, personality, confounds, groups = prepare_data(main_module)
    if len(data) != 1199:
        raise RuntimeError(f"Expected N=1199, found N={len(data)}.")

    outer_splits = validate_outer_splits(
        main_module=main_module,
        X=X,
        Y=Y,
        groups=groups,
        tuned=tuned,
    )

    print("HCP PSQI–NEO rCCA V4")
    print("Three-mode extension")
    print(f"N subjects:       {len(data)}")
    print(f"Outer splits:     {N_OUTER}")
    print(f"Modes:            {N_MODES}")
    print("Optimization:     inherited from V3 mode 1 only")
    print(f"Permutations:     {args.n_perm}")
    print()

    consistency_check(
        main_module=main_module,
        X=X,
        Y=Y,
        outer_splits=outer_splits,
        tuned=tuned,
    )

    _, outer_summary = run_outer_analysis(
        main_module=main_module,
        X=X,
        Y=Y,
        outer_splits=outer_splits,
        tuned=tuned,
    )

    permutation_summary = run_permutation_analysis(
        main_module=main_module,
        data=data,
        X=X,
        personality=personality,
        confounds=confounds,
        outer_splits=outer_splits,
        tuned=tuned,
        n_perm=args.n_perm,
    )

    write_readme(outer_summary, permutation_summary)

    print("V4 analysis completed successfully.")
    print(f"Saved: {PROJECT / 'README.md'}")


if __name__ == "__main__":
    main()
