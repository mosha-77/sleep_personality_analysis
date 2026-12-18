from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import scienceplots
import seaborn as sns


# --------------------------------------------------
# Paths
# --------------------------------------------------
input_path = Path(
    "results/final_loadings/plot_ready/"
    "hcp_mode1_psqi_loadings_plot_ready.csv"
)

output_dir = Path("figures")
output_dir.mkdir(exist_ok=True)

png_path = output_dir / "hcp_mode1_psqi_scienceplots.png"
svg_path = output_dir / "hcp_mode1_psqi_scienceplots.svg"


# --------------------------------------------------
# Load exact plotting values
# --------------------------------------------------
df = pd.read_csv(input_path)

print("\nValues used for plotting:")
print(df.to_string(index=False))


# --------------------------------------------------
# Plot style
# --------------------------------------------------
plt.style.use(["science", "no-latex"])
sns.set_context("paper")


# --------------------------------------------------
# Figure
# --------------------------------------------------
fig, ax = plt.subplots(figsize=(5.2, 3.6))

sns.barplot(
    data=df,
    x="mean_loading",
    y="display_name",
    orient="h",
    ax=ax,
    errorbar=None,
)

# Exact SD from our CSV
ax.errorbar(
    x=df["mean_loading"],
    y=range(len(df)),
    xerr=df["sd_loading"],
    fmt="none",
    capsize=3,
    linewidth=1,
)

ax.axvline(0, linewidth=0.8)

ax.set_xlabel("Canonical loading")
ax.set_ylabel("")
ax.set_title("HCP Mode 1 — PSQI")

fig.tight_layout()

fig.savefig(png_path, dpi=600, bbox_inches="tight")
fig.savefig(svg_path, bbox_inches="tight")

plt.close(fig)

print(f"\nSaved PNG: {png_path}")
print(f"Saved SVG: {svg_path}")