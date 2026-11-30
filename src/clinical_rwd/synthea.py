
import json
from pathlib import Path

import pandas as pd


RAW_DIR = Path("data/raw/synthea")
PROCESSED_DIR = Path("data/processed/synthea")
REPORT_DIR = Path("outputs/eda")


def load_table(filename: str) -> pd.DataFrame:
    """Load a Synthea CSV file and normalize column names."""

    files = list(RAW_DIR.rglob(filename))

    if len(files) != 1:
        raise ValueError(
            f"Expected one {filename}, found {len(files)}"
        )

    df = pd.read_csv(
        files[0],
        dtype="string",
        keep_default_na=False,
        na_values=[""],
    )

    # Standardize column names.
    df.columns = df.columns.str.strip().str.upper()

    return df


def transform_observations(
    observations: pd.DataFrame,
    patients: pd.DataFrame,
) -> tuple[pd.DataFrame, dict]:
    """Normalize observations and validate data quality."""

    required = {
        "DATE", "PATIENT", "ENCOUNTER",
        "CODE", "DESCRIPTION", "VALUE",
        "UNITS", "TYPE",
    }

    missing = required - set(observations.columns)

    if missing:
        raise ValueError(
            f"Missing observation columns: {missing}"
        )

    if "ID" not in patients.columns:
        raise ValueError("Patient ID column is missing")

    df = observations.copy()

    duplicate_rows = int(df.duplicated().sum())

    df.columns = df.columns.str.lower()

    df = df.rename(columns={
        "patient": "patient_id",
        "encounter": "encounter_id",
        "value": "value_raw",
        "type": "value_type",
        "date": "observation_date",
    })

    # Normalize timestamps.
    df["observation_date"] = pd.to_datetime(
        df["observation_date"],
        format="mixed",
        errors="coerce",
        utc=True,
    )

    # Preserve numerical and categorical measurements.
    numeric_mask = (
        df["value_type"]
        .str.lower()
        .eq("numeric")
        .fillna(False)
    )

    df["value_numeric"] = pd.to_numeric(
        df["value_raw"].where(numeric_mask),
        errors="coerce",
    )

    df["value_text"] = df["value_raw"].where(
        ~numeric_mask
    )

    # Validate patient relationships.
    patient_ids = set(patients["ID"].dropna())

    orphan_mask = (
        df["patient_id"].notna()
        & ~df["patient_id"].isin(patient_ids)
    )

    # Produce a data quality report.
    report = {
        "total_observations": len(df),
        "unique_patients": int(
            df["patient_id"].nunique()
        ),
        "unique_observation_codes": int(
            df["code"].nunique()
        ),
        "numeric_observations": int(
            numeric_mask.sum()
        ),
        "non_numeric_observations": int(
            (~numeric_mask).sum()
        ),
        "invalid_dates": int(
            df["observation_date"].isna().sum()
        ),
        "invalid_numeric_values": int(
            (
                numeric_mask
                & df["value_numeric"].isna()
            ).sum()
        ),
        "missing_values": int(
            df["value_raw"].isna().sum()
        ),
        "missing_patient_ids": int(
            df["patient_id"].isna().sum()
        ),
        "missing_encounter_ids": int(
            df["encounter_id"].isna().sum()
        ),
        "orphan_patient_references": int(
            orphan_mask.sum()
        ),
        "duplicate_patient_ids": int(
            patients["ID"].dropna().duplicated().sum()
        ),
        "missing_master_patient_ids": int(
            patients["ID"].isna().sum()
        ),
        "duplicate_rows": duplicate_rows,
        "missing_units": int(
            df["units"].isna().sum()
        ),
    }

    return df, report


def main():
    print("Loading Synthea data...")

    observations = load_table("observations.csv")
    patients = load_table("patients.csv")

    print("Transforming observations...")

    transformed, report = transform_observations(
        observations,
        patients,
    )

    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    report_path = REPORT_DIR / "synthea_quality.json"

    report_path.write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )

    print("\nDATA QUALITY REPORT")
    print(json.dumps(report, indent=2))

    critical_checks = [
        "invalid_dates",
        "invalid_numeric_values",
        "missing_patient_ids",
        "orphan_patient_references",
        "duplicate_patient_ids",
        "missing_master_patient_ids",
    ]

    if any(report[key] > 0 for key in critical_checks):
        raise ValueError(
            "Data quality validation failed. "
            "Review the quality report before proceeding."
        )

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    output_path = PROCESSED_DIR / "observations.parquet"

    transformed.to_parquet(
        output_path,
        index=False,
    )

    print(f"\nProcessed data: {output_path}")
    print(f"Quality report: {report_path}")


if __name__ == "__main__":
    main()
