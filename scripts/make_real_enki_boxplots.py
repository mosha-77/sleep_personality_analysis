from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

young_path = Path("ENKI_PSQI_NEO_rCCA_v4/young_18_37/results/three_modes_outer_results.csv")
middle_path = Path("ENKI_PSQI_NEO_rCCA_v4/middle_38_65/results/three_modes_outer_results.csv")
out_dir = Path("figures")
out_dir.mkdir(exist_ok=True)

def extract_mode1_values(csv_path):
    df = pd.read_csv(csv_path)

    print(f"\n=== Inspecting: {csv_path} ===")
    print("Columns:", df.columns.tolist())
    print(df.head())

    # Case 1: long format with mode column
    if "mode" in df.columns:
        mode1 = df[df["mode"] == 1].copy()

        candidate_cols = [
            "test_correlation",
            "holdout_correlation",
            "canonical_correlation",
            "corr",
            "r",
            "score",
            "test_score",
            "mean_test_score",
        ]

        for col in candidate_cols:
            if col in mode1.columns:
                vals = pd.to_numeric(mode1[col], errors="coerce").dropna().to_numpy()
                if len(vals) > 0:
                    return vals, col

    # Case 2: wide format
    candidate_cols = [
        "mode1",
        "mode_1",
        "mode1_correlation",
        "mode1_holdout_correlation",
        "mode1_test_correlation",
        "mode1_r",
    ]
    for col in candidate_cols:
        if col in df.columns:
            vals = pd.to_numeric(df[col], errors="coerce").dropna().to_numpy()
            if len(vals) > 0:
                return vals, col

    # Fallback: pick a numeric column that likely represents mode 1
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    likely = [c for c in numeric_cols if "mode1" in c.lower() or "mode_1" in c.lower()]
    if likely:
        col = likely[0]
        vals = pd.to_numeric(df[col], errors="coerce").dropna().to_numpy()
        return vals, col

    raise ValueError(
        f"Could not detect the Mode 1 hold-out correlation column in {csv_path}.\n"
        f"Columns found: {df.columns.tolist()}"
    )

def make_boxplot(values, title, out_path, color):
    mean_val = float(np.mean(values))
    sd_val = float(np.std(values, ddof=1))
    n = len(values)

    fig, ax = plt.subplots(figsize=(5.5, 6.5))

    # Jittered points
    rng = np.random.default_rng(42)
    x = np.ones(n) + rng.uniform(-0.12, 0.12, size=n)
    ax.scatter(x, values, s=12, alpha=0.65)

    # Boxplot
    ax.boxplot(
        [values],
        positions=[1],
        widths=0.35,
        patch_artist=True,
        boxprops=dict(facecolor=color, alpha=0.45),
        medianprops=dict(linewidth=1.5),
        whiskerprops=dict(linewidth=1.2),
        capprops=dict(linewidth=1.2),
    )

    ax.set_xticks([1])
    ax.set_xticklabels([title], rotation=45, ha="right")
    ax.set_ylabel("Hold-out canonical correlations")
    ax.set_title(f"{title}\nMode 1: mean r = {mean_val:.3f}, SD = {sd_val:.3f}, n = {n}")
    ax.grid(axis="y", alpha=0.25)

    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close()

    print(f"\nSaved: {out_path}")
    print(f"{title}: n={n}, mean={mean_val:.6f}, SD={sd_val:.6f}")

# Extract real values
young_vals, young_col = extract_mode1_values(young_path)
middle_vals, middle_col = extract_mode1_values(middle_path)

print(f"\nYoung Mode 1 column used: {young_col}")
print(f"Middle Mode 1 column used: {middle_col}")

# Save individual plots
make_boxplot(
    young_vals,
    "eNKI-RS Young (18–37)",
    out_dir / "enki_young_mode1_real_boxplot.png",
    color="#4C78A8",
)

make_boxplot(
    middle_vals,
    "eNKI-RS Middle (38–65)",
    out_dir / "enki_middle_mode1_real_boxplot.png",
    color="#F58518",
)

# Optional combined figure
fig, ax = plt.subplots(figsize=(7.5, 6.5))
rng = np.random.default_rng(42)

for i, (vals, label, color) in enumerate([
    (young_vals, "eNKI Young", "#4C78A8"),
    (middle_vals, "eNKI Middle", "#F58518"),
], start=1):
    x = np.full(len(vals), i) + rng.uniform(-0.12, 0.12, size=len(vals))
    ax.scatter(x, vals, s=12, alpha=0.65)
    ax.boxplot(
        [vals],
        positions=[i],
        widths=0.35,
        patch_artist=True,
        boxprops=dict(facecolor=color, alpha=0.45),
        medianprops=dict(linewidth=1.5),
        whiskerprops=dict(linewidth=1.2),
        capprops=dict(linewidth=1.2),
    )

ax.set_xticks([1, 2])
ax.set_xticklabels(["eNKI Young", "eNKI Middle"], rotation=45, ha="right")
ax.set_ylabel("Hold-out canonical correlations")
ax.set_title("eNKI-RS Mode 1 hold-out correlations")
ax.grid(axis="y", alpha=0.25)

plt.tight_layout()
combined_path = out_dir / "enki_young_middle_mode1_real_boxplots.png"
plt.savefig(combined_path, dpi=300)
plt.close()

print(f"\nSaved: {combined_path}")
