"""Build the eNKI analysis tables from the raw eNKI phenotype export.

Input : data/raw/enki_preproc.csv  (one row per participant x session)
Output: outputs/enki_psqi_neo_young_18_37.csv
        outputs/enki_psqi_neo_middle_38_65.csv

Rules
- baseline sessions only (BAS1, BAS2, BAS3); follow-up (FLU1) rows are ignored
- complete cases for age, sex, 7 PSQI components and 5 NEO-FFI-3 scales
- one row per participant: the earliest complete baseline session
- age cohorts are inclusive: 18-37 y and 38-65 y
"""
import argparse
from pathlib import Path

import pandas as pd

PSQI = [
    "psqi_sleep_quality", "psqi_sleep_latency", "psqi_sleep_duration",
    "psqi_sleep_efficiency", "psqi_sleep_disturbance", "psqi_sleep_meds",
    "psqi_days_dysfunction",
]
NEO = [
    "neo_ffi_3_agreeableness", "neo_ffi_3_openness",
    "neo_ffi_3_conscientiousness", "neo_ffi_3_neuroticism",
    "neo_ffi_3_extraversion",
]
COLUMNS = ["SubjectID", "Session", "Identifiers", "dem_age",
           "dem_age_squared", "dem_sex", *PSQI, *NEO]
SESSION_ORDER = {"BAS1": 0, "BAS2": 1, "BAS3": 2}
COHORTS = {"young_18_37": (18, 37), "middle_38_65": (38, 65)}


def build(raw: pd.DataFrame, low: int, high: int) -> pd.DataFrame:
    data = raw[raw["Session"].isin(SESSION_ORDER)].copy()
    data["_order"] = data["Session"].map(SESSION_ORDER)
    data = data.dropna(subset=["dem_age", "dem_sex", *PSQI, *NEO])
    data = data[data["dem_age"].between(low, high)]
    data = data.sort_values(["SubjectID", "_order"]).groupby("SubjectID").head(1)
    return data.sort_values("SubjectID")[COLUMNS].reset_index(drop=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=Path("data/raw/enki_preproc.csv"))
    parser.add_argument("--outdir", type=Path, default=Path("outputs"))
    args = parser.parse_args()

    raw = pd.read_csv(args.input)
    args.outdir.mkdir(parents=True, exist_ok=True)
    for name, (low, high) in COHORTS.items():
        table = build(raw, low, high)
        path = args.outdir / f"enki_psqi_neo_{name}.csv"
        table.to_csv(path, index=False)
        print(f"{name}: N={len(table)} -> {path}")


if __name__ == "__main__":
    main()
