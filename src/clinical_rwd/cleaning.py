
import json
from pathlib import Path

import pandas as pd


INPUT_PATH = Path(
    "data/processed/synthea/observations.parquet"
)

OUTPUT_PATH = Path(
    "data/processed/synthea/observations_clean.parquet"
)

REPORT_PATH = Path(
    "outputs/eda/cleaning_report.json"
)

PATIENT_LEVEL_METRICS = {"QALY", "DALY", "QOLS"}


def clean_observations(
    observations: pd.DataFrame,
) -> tuple[pd.DataFrame, dict]:

    df = observations.copy()
    original_count = len(df)

    # Remove exact duplicate records.
    duplicate_count = int(df.duplicated().sum())
    df = df.drop_duplicates().reset_index(drop=True)

    # Identify patient-level observations.
    patient_level_mask = (
        df["description"].isin(PATIENT_LEVEL_METRICS)
        & df["encounter_id"].isna()
    )

    # Classify observation scope.
    df["observation_scope"] = "encounter"

    df.loc[
        df["encounter_id"].isna(),
        "observation_scope",
    ] = "unknown"

    df.loc[
        patient_level_mask,
        "observation_scope",
    ] = "patient"

    # Validate missing units.
    missing_numeric_units = (
        df["value_type"].eq("numeric")
        & df["units"].isna()
    )

    unexpected_missing_encounters = (
        df["encounter_id"].isna()
        & ~patient_level_mask
    )

    # Sort observations chronologically.
    df = df.sort_values(
        ["patient_id", "observation_date", "code"]
    ).reset_index(drop=True)

    report = {
        "original_records": original_count,
        "cleaned_records": len(df),
        "duplicates_removed": duplicate_count,
        "unique_patients": int(
            df["patient_id"].nunique()
        ),
        "patient_level_observations": int(
            patient_level_mask.sum()
        ),
        "encounter_level_observations": int(
            df["encounter_id"].notna().sum()
        ),
        "unexpected_missing_encounters": int(
            unexpected_missing_encounters.sum()
        ),
        "numeric_observations_missing_units": int(
            missing_numeric_units.sum()
        ),
        "text_observations_missing_units": int(
            (
                df["value_type"].eq("text")
                & df["units"].isna()
            ).sum()
        ),
    }

    return df, report


def main():

    print("Loading processed observations...")

    observations = pd.read_parquet(INPUT_PATH)

    cleaned, report = clean_observations(observations)

    print("\nDATA CLEANING REPORT")
    print(json.dumps(report, indent=2))

    REPORT_PATH.parent.mkdir(
        parents=True, exist_ok=True
    )

    REPORT_PATH.write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )

    if report["unexpected_missing_encounters"] > 0:
        raise ValueError(
            "Unexpected missing encounter references."
        )

    OUTPUT_PATH.parent.mkdir(
        parents=True, exist_ok=True
    )

    cleaned.to_parquet(OUTPUT_PATH, index=False)

    print(f"\nCleaned dataset: {OUTPUT_PATH}")
    print(f"Cleaning report: {REPORT_PATH}")


if __name__ == "__main__":
    main()
