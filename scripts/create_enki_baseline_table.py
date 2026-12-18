from pathlib import Path

import numpy as np
import pandas as pd


INPUT = Path("data/raw/enki_preproc.csv")
BASELINE_OUTPUT = Path("outputs/enki_psqi_neo_baseline.csv")
FOLLOWUP_OUTPUT = Path("outputs/enki_followup_preserved.csv")

PSQI_COLUMNS = [
    "psqi_sleep_quality",
    "psqi_sleep_latency",
    "psqi_sleep_duration",
    "psqi_sleep_efficiency",
    "psqi_sleep_disturbance",
    "psqi_sleep_meds",
    "psqi_days_dysfunction",
]

NEO_COLUMNS = [
    "neo_ffi_3_agreeableness",
    "neo_ffi_3_openness",
    "neo_ffi_3_conscientiousness",
    "neo_ffi_3_neuroticism",
    "neo_ffi_3_extraversion",
]

BASELINE_COLUMNS = [
    "SubjectID",
    "Session",
    "Identifiers",
    "dem_age",
    "dem_age_squared",
    "dem_sex",
    *PSQI_COLUMNS,
    *NEO_COLUMNS,
]


def main() -> None:
    df = pd.read_csv(INPUT)

    baseline = df[df["Session"].str.startswith("BAS", na=False)].copy()
    followup = df[df["Session"] == "FLU1"].copy()

    baseline = baseline[BASELINE_COLUMNS].sort_values("SubjectID").reset_index(drop=True)

    if len(baseline) != 630:
        raise ValueError(f"Expected 630 baseline rows, found {len(baseline)}.")

    if baseline["SubjectID"].duplicated().any():
        raise ValueError("Duplicated baseline SubjectIDs detected.")

    if baseline.isna().any().any():
        raise ValueError("Missing values detected in the baseline analysis variables.")

    age_squared_correct = np.allclose(
        baseline["dem_age_squared"],
        baseline["dem_age"] ** 2,
    )

    if not age_squared_correct:
        raise ValueError("dem_age_squared does not consistently equal dem_age².")

    BASELINE_OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    baseline.to_csv(BASELINE_OUTPUT, index=False)
    followup.to_csv(FOLLOWUP_OUTPUT, index=False)

    print("Baseline table created successfully")
    print("Baseline shape:", baseline.shape)
    print("Unique baseline participants:", baseline["SubjectID"].nunique())
    print("Baseline sessions:")
    print(baseline["Session"].value_counts().sort_index())
    print("Age² verified:", age_squared_correct)
    print("Saved:", BASELINE_OUTPUT)
    print("Follow-up rows preserved:", len(followup))
    print("Saved:", FOLLOWUP_OUTPUT)


if __name__ == "__main__":
    main()
