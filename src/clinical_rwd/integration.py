
import json
from pathlib import Path

import pandas as pd

from clinical_rwd.synthea import load_table

QUARANTINE_DIR = Path("data/processed/quarantine")

PROCESSED_DIR = Path("data/processed/synthea")
REPORT_DIR = Path("outputs/eda")

EVENT_COLUMNS = [
    "patient_id",
    "encounter_id",
    "event_type",
    "event_date",
    "end_date",
    "code",
    "description",
    "value",
    "units",
    "reason",
    "source_table",
]

TABLE_CONFIG = {
    "encounters": ("encounter", "START"),
    "conditions": ("condition", "START"),
    "medications": ("medication", "START"),
    "procedures": ("procedure", "DATE"),
    "allergies": ("allergy", "START"),
    "careplans": ("careplan", "START"),
}


def normalize_dates(series):
    return pd.to_datetime(
        series,
        format="mixed",
        errors="coerce",
        utc=True,
    )


def normalize_events(
    df: pd.DataFrame,
    table_name: str,
    event_type: str,
    date_column: str,
) -> pd.DataFrame:

    encounter_column = (
        "ID" if table_name == "encounters"
        else "ENCOUNTER"
    )

    required = {
        "PATIENT",
        encounter_column,
        date_column,
        "CODE",
        "DESCRIPTION",
    }

    missing = required - set(df.columns)

    if missing:
        raise ValueError(
            f"{table_name}: missing columns {missing}"
        )

    events = pd.DataFrame(index=df.index)

    events["patient_id"] = df["PATIENT"]
    events["encounter_id"] = df[encounter_column]
    events["event_type"] = event_type

    events["event_date"] = normalize_dates(
        df[date_column]
    )

    if "STOP" in df.columns:
        events["end_date"] = normalize_dates(
            df["STOP"]
        )

        invalid_end_dates = (
            df["STOP"].notna()
            & events["end_date"].isna()
        )

        if invalid_end_dates.any():
            raise ValueError(
                f"{table_name}: invalid end dates"
            )
    else:
        events["end_date"] = pd.Series(
            pd.NaT,
            index=events.index,
            dtype="datetime64[ns, UTC]",
    )

    events["code"] = df["CODE"]
    events["description"] = df["DESCRIPTION"]
    events["value"] = pd.NA
    events["units"] = pd.NA

    events["reason"] = (
        df["REASONDESCRIPTION"]
        if "REASONDESCRIPTION" in df.columns
        else pd.NA
    )

    events["source_table"] = table_name

    return events[EVENT_COLUMNS]


def normalize_observations(
    observations: pd.DataFrame,
) -> pd.DataFrame:

    events = observations.rename(
        columns={
            "observation_date": "event_date",
            "value_raw": "value",
        }
    ).copy()

    events["event_type"] = "observation"
    events["end_date"] = pd.Series(
    pd.NaT,
    index=events.index,
    dtype="datetime64[ns, UTC]",
)
    events["reason"] = pd.NA
    events["source_table"] = "observations"

    return events[EVENT_COLUMNS]


def validate_events(
    events: pd.DataFrame,
    patients: pd.DataFrame,
    encounters: pd.DataFrame,
) -> dict:

    patient_ids = set(
        patients["ID"].dropna()
    )

    encounter_ids = set(
        encounters["ID"].dropna()
    )

    missing_patients = events["patient_id"].isna()

    orphan_patients = (
        events["patient_id"].notna()
        & ~events["patient_id"].isin(patient_ids)
    )

    orphan_encounters = (
        events["encounter_id"].notna()
        & ~events["encounter_id"].isin(encounter_ids)
    )

    encounter_patient_map = encounters.set_index(
        "ID"
    )["PATIENT"]

    expected_patient = events["encounter_id"].map(
        encounter_patient_map
    )

    patient_mismatch = (
        expected_patient.notna()
        & events["patient_id"].ne(expected_patient)
    ).fillna(False)

    invalid_date_order = (
        events["end_date"].notna()
        & (
            events["end_date"]
            < events["event_date"]
        )
    )

    report = {
        "total_events": len(events),
        "unique_patients": int(
            events["patient_id"].nunique()
        ),
        "missing_patient_ids": int(
            missing_patients.sum()
        ),
        "orphan_patient_references": int(
            orphan_patients.sum()
        ),
        "orphan_encounter_references": int(
            orphan_encounters.sum()
        ),
        "patient_encounter_mismatches": int(
            patient_mismatch.sum()
        ),
        "invalid_event_dates": int(
            events["event_date"].isna().sum()
        ),
        "invalid_date_order": int(
            invalid_date_order.sum()
        ),
        "missing_encounter_ids": int(
            events["encounter_id"].isna().sum()
        ),
        "events_by_type": {
            str(key): int(value)
            for key, value in
            events["event_type"].value_counts().items()
        },
    }

    return report


def quarantine_invalid_events(
    events: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:

    invalid_date_order = (
        events["event_date"].notna()
        & events["end_date"].notna()
        & (
            events["end_date"]
            < events["event_date"]
        )
    )

    # Separate invalid records.
    quarantined = events.loc[
        invalid_date_order
    ].copy()

    quarantined["quarantine_reason"] = (
        "END_DATE_BEFORE_START_DATE"
    )

    quarantined["duration_days"] = (
        quarantined["end_date"]
        - quarantined["event_date"]
    ).dt.total_seconds() / 86400

    # Retain valid records.
    valid_events = events.loc[
        ~invalid_date_order
    ].copy().reset_index(drop=True)

    # Ensure no records were silently lost.
    if len(events) != (
        len(valid_events) + len(quarantined)
    ):
        raise ValueError(
            "Quarantine record reconciliation failed."
        )

    return valid_events, quarantined

def main():

    print("Loading patient and encounter data...")

    patients = load_table("patients.csv")
    encounters = load_table("encounters.csv")

    # Validate primary keys.
    for name, table in [
        ("patients", patients),
        ("encounters", encounters),
    ]:
        if table["ID"].isna().any():
            raise ValueError(
                f"{name}: missing primary keys"
            )

        if table["ID"].duplicated().any():
            raise ValueError(
                f"{name}: duplicate primary keys"
            )

    event_frames = []

    # Normalize clinical source tables.
    for table_name, config in TABLE_CONFIG.items():

        event_type, date_column = config

        print(f"Processing {table_name}...")

        df = (
            encounters
            if table_name == "encounters"
            else load_table(f"{table_name}.csv")
        )

        normalized = normalize_events(
            df,
            table_name,
            event_type,
            date_column,
        )

        event_frames.append(normalized)

    # Load cleaned observations.
    print("Processing observations...")

    observations = pd.read_parquet(
        PROCESSED_DIR / "observations_clean.parquet"
    )

    event_frames.append(
        normalize_observations(observations)
    )

    # Combine all clinical events.
    print("Combining clinical events...")

    events = pd.concat(
        event_frames,
        ignore_index=True,
    )

    events["event_date"] = normalize_dates(
        events["event_date"]
    )

    events["end_date"] = normalize_dates(
        events["end_date"]
    )

    # Standardize column data types.
    for column in EVENT_COLUMNS:
        if column not in {"event_date", "end_date"}:
            events[column] = events[column].astype(
                "string"
            )

    # Sort events chronologically by patient.
    events = events.sort_values(
        [
            "patient_id",
            "event_date",
            "event_type",
            "code",
        ]
    ).reset_index(drop=True)

    # Validate integrated clinical data.
    
    # Validate the original integrated dataset.
    original_report = validate_events(
        events,
        patients,
        encounters,
    )

    # Preserve the pre-quarantine quality report.
    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    pre_report_path = (
        REPORT_DIR / "integration_pre_quarantine.json"
    )

    pre_report_path.write_text(
        json.dumps(original_report, indent=2),
        encoding="utf-8",
    )

    # Quarantine invalid temporal records.
    original_count = len(events)

    events, quarantined = quarantine_invalid_events(
        events
    )

    QUARANTINE_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    quarantine_path = (
        QUARANTINE_DIR
        / "invalid_temporal_events.parquet"
    )

    quarantined.to_parquet(
        quarantine_path,
        index=False,
    )

    print("\nQUARANTINE SUMMARY")
    print(f"Original events: {original_count:,}")
    print(f"Quarantined events: {len(quarantined):,}")
    print(f"Retained events: {len(events):,}")
    print(f"Quarantine file: {quarantine_path}")

    # Revalidate the retained dataset.
    report = validate_events(
        events,
        patients,
        encounters,
    )

    report["original_events"] = original_count

    report["quarantined_events"] = len(
        quarantined
    )

    report["quarantined_by_type"] = {
        str(key): int(value)
        for key, value in
        quarantined["event_type"].value_counts().items()
    }

    report["record_reconciliation_passed"] = (
        original_count
        == len(events) + len(quarantined)
    )

    report["retention_percentage"] = round(
        len(events) / original_count * 100,
        6,
    ) if original_count else 0.0


    print("\nINTEGRATION QUALITY REPORT")
    print(json.dumps(report, indent=2))

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    report_path = (
        REPORT_DIR / "integration_quality.json"
    )

    report_path.write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )

    critical_checks = [
        "missing_patient_ids",
        "orphan_patient_references",
        "orphan_encounter_references",
        "patient_encounter_mismatches",
        "invalid_event_dates",
        "invalid_date_order",
    ]

    if any(
        report[key] > 0
        for key in critical_checks
    ):
        raise ValueError(
            "Clinical event validation failed. "
            "Review the integration quality report."
        )

    # Save the integrated dataset.
    PROCESSED_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    output_path = (
        PROCESSED_DIR / "clinical_events.parquet"
    )

    events.to_parquet(
        output_path,
        index=False,
    )

    print(f"\nClinical events: {output_path}")
    print(f"Quality report: {report_path}")


if __name__ == "__main__":
    main()
