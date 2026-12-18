"""Write small synthetic stand-ins for the HCP and eNKI input tables.

Only for checking that the code runs in a fresh environment. The values are
random and carry no scientific meaning.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

rng = np.random.default_rng(0)


def latent_scores(n, n_psqi, n_neo, strength=0.6):
    z = rng.normal(size=n)
    psqi = np.clip(np.round(1 + strength * z[:, None] + rng.normal(size=(n, n_psqi))), 0, 3)
    neo = np.round(30 + 6 * (strength * z[:, None] + rng.normal(size=(n, n_neo))))
    return psqi, neo


def hcp(n_families=70):
    sizes = rng.integers(1, 4, size=n_families)
    family = np.repeat(np.arange(n_families), sizes)
    n = len(family)
    psqi, neo = latent_scores(n, 7, 5)
    frame = pd.DataFrame({
        "Subject": np.arange(100000, 100000 + n),
        "Family_ID": [f"F{f:04d}" for f in family],
        "Gender": rng.choice(["M", "F"], n),
        "Age_in_Yrs": rng.integers(22, 37, n),
    })
    for i in range(7):
        frame[f"PSQI_Comp{i + 1}"] = psqi[:, i]
    for name, col in zip("AOCNE", neo.T):
        frame[f"NEOFAC_{name}"] = col
    return frame


def enki(n_subjects=260):
    psqi, neo = latent_scores(n_subjects, 7, 5)
    age = rng.integers(21, 66, n_subjects)
    frame = pd.DataFrame({
        "SubjectID": [f"A{i:08d}" for i in range(n_subjects)],
        "Session": rng.choice(["BAS1", "BAS2"], n_subjects, p=[0.9, 0.1]),
        "dem_age": age.astype(float),
        "dem_sex": rng.choice([1, 2], n_subjects),
    })
    frame["Identifiers"] = frame["SubjectID"] + "," + frame["Session"]
    frame["dem_age_squared"] = frame["dem_age"] ** 2
    names = ["psqi_sleep_quality", "psqi_sleep_latency", "psqi_sleep_duration",
             "psqi_sleep_efficiency", "psqi_sleep_disturbance", "psqi_sleep_meds",
             "psqi_days_dysfunction"]
    for name, col in zip(names, psqi.T):
        frame[name] = col
    for name, col in zip(["agreeableness", "openness", "conscientiousness",
                          "neuroticism", "extraversion"], neo.T):
        frame[f"neo_ffi_3_{name}"] = col
    # follow-up rows that must be ignored by the prep script
    followup = frame.sample(15, random_state=1).assign(Session="FLU1")
    return pd.concat([frame, followup], ignore_index=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--outdir", type=Path, default=Path("data/raw"))
    args = parser.parse_args()
    args.outdir.mkdir(parents=True, exist_ok=True)
    hcp().to_csv(args.outdir / "hcp_all_columns.csv", index=False)
    enki().to_csv(args.outdir / "enki_preproc.csv", index=False)
    print(f"synthetic data written to {args.outdir}")
