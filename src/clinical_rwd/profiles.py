
import json
from pathlib import Path

import pandas as pd


INPUT_PATH = Path(
    "data/processed/synthea/clinical_events.parquet"
)

OUTPUT_PATH = Path(
    "data/processed/synthea/patient_profiles.jsonl"
)

REPORT_PATH = Path(
    "outputs/eda/patient_profile_report.json"
)

EVENT_FIELDS = [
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


def serialize_value(value):
    """Convert pandas values into JSON-compatible values."""

    if pd.isna(value):
        return None

    if isinstance(value, pd.Timestamp):
        return value.isoformat()

    return str(value)


def build_patient_profile(
    patient_id: str,
    events: pd.DataFrame,
) -> dict:
    """Build a chronological profile for one patient."""

    events = events.sort_values(
        ["event_date", "event_type", "code"],
        kind="stable",
    )

    event_counts = {
        str(key): int(value)
        for key, value in
        events["event_type"].value_counts().items()
    }

    timeline = []

    for record in events[EVENT_FIELDS].to_dict(
        orient="records"
    ):
        timeline.append({
            key: serialize_value(value)
            for key, value in record.items()
        })

    return {
        "patient_id": str(patient_id),
        "first_event_date": serialize_value(
            events["event_date"].min()
        ),
        "last_event_date": serialize_value(
            events["event_date"].max()
        ),
        "total_events": len(events),
        "total_encounters": int(
            events["encounter_id"].nunique()
        ),
        "event_counts": event_counts,
        "timeline": timeline,
    }


def generate_profiles(
    events: pd.DataFrame,
) -> list[dict]:
    """Generate one profile per unique patient."""

    required = {"patient_id", *EVENT_FIELDS}

    missing = required - set(events.columns)

    if missing:
        raise ValueError(
            f"Missing required columns: {missing}"
        )

    if events.empty:
        raise ValueError("Clinical event dataset is empty.")

    if events["patient_id"].isna().any():
        raise ValueError("Missing patient identifiers.")

    if events["event_date"].isna().any():
        raise ValueError("Missing clinical event dates.")

    profiles = []

    for patient_id, patient_events in events.groupby(
        "patient_id",
        sort=True,
    ):
        profile = build_patient_profile(
            patient_id,
            patient_events,
        )

        profiles.append(profile)

    return profiles


def validate_profiles(
    profiles: list[dict],
    events: pd.DataFrame,
) -> dict:
    """Validate patient and event reconciliation."""

    patient_ids = [
        profile["patient_id"]
        for profile in profiles
    ]

    event_counts = [
        profile["total_events"]
        for profile in profiles
    ]

    encounter_counts = [
        profile["total_encounters"]
        for profile in profiles
    ]

    timeline_events = sum(
        len(profile["timeline"])
        for profile in profiles
    )

    chronological_errors = 0

    for profile in profiles:

        dates = [
            event["event_date"]
            for event in profile["timeline"]
        ]

        if dates != sorted(dates):
            chronological_errors += 1

    expected_patient_ids = set(
        events["patient_id"].astype(str)
    )

    report = {
        "total_profiles": len(profiles),
        "source_patients": len(expected_patient_ids),
        "source_events": len(events),
        "profile_events": sum(event_counts),
        "timeline_events": timeline_events,
        "duplicate_patient_profiles": (
            len(patient_ids) - len(set(patient_ids))
        ),
        "missing_patient_profiles": len(
            expected_patient_ids - set(patient_ids)
        ),
        "unexpected_patient_profiles": len(
            set(patient_ids) - expected_patient_ids
        ),
        "chronological_errors": chronological_errors,
        "event_reconciliation_passed": (
            len(events)
            == sum(event_counts)
            == timeline_events
        ),
        "minimum_events_per_patient": min(event_counts),
        "maximum_events_per_patient": max(event_counts),
        "mean_events_per_patient": round(
            sum(event_counts) / len(profiles),
            2,
        ),
        "median_events_per_patient": float(
            pd.Series(event_counts).median()
        ),
        "mean_encounters_per_patient": round(
            sum(encounter_counts) / len(profiles),
            2,
        ),
    }

    return report


def main():

    print("Loading validated clinical events...")

    events = pd.read_parquet(INPUT_PATH)

    print(f"Clinical events: {len(events):,}")

    print("Generating longitudinal patient profiles...")

    profiles = generate_profiles(events)

    print("Validating patient profiles...")

    report = validate_profiles(profiles, events)

    REPORT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    REPORT_PATH.write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )

    print("\nPATIENT PROFILE QUALITY REPORT")
    print(json.dumps(report, indent=2))

    critical_checks = [
        "duplicate_patient_profiles",
        "missing_patient_profiles",
        "unexpected_patient_profiles",
        "chronological_errors",
    ]

    if any(report[key] > 0 for key in critical_checks):
        raise ValueError(
            "Patient profile validation failed."
        )

    if not report["event_reconciliation_passed"]:
        raise ValueError(
            "Clinical event reconciliation failed."
        )

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with OUTPUT_PATH.open(
        "w",
        encoding="utf-8",
    ) as output:

        for profile in profiles:
            output.write(
                json.dumps(
                    profile,
                    ensure_ascii=False,
                    allow_nan=False,
                ) + "\n"
            )

    print(f"\nPatient profiles: {OUTPUT_PATH}")
    print(f"Quality report: {REPORT_PATH}")


if __name__ == "__main__":
    main()
