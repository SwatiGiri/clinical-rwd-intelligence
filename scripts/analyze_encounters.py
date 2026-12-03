
import json
from pathlib import Path

import pandas as pd


INPUT_PATH = Path(
    "data/processed/synthea/clinical_events.parquet"
)

REPORT_PATH = Path(
    "outputs/eda/encounter_analysis.json"
)


def main():

    print("Loading clinical events...")

    events = pd.read_parquet(INPUT_PATH)

    encounter_events = events.loc[
        events["encounter_id"].notna()
    ].copy()

    print("\nENCOUNTER ANALYSIS")

    encounter_sizes = encounter_events.groupby(
        "encounter_id"
    ).size()

    event_matrix = pd.crosstab(
        encounter_events["encounter_id"],
        encounter_events["event_type"],
    )

    required_types = [
        "condition",
        "medication",
        "observation",
    ]

    for event_type in required_types:
        if event_type not in event_matrix.columns:
            event_matrix[event_type] = 0

    has_condition = event_matrix["condition"] > 0

    has_medication = event_matrix["medication"] > 0

    has_observation = event_matrix["observation"] > 0

    complete_encounters = (
        has_condition
        & has_medication
        & has_observation
    )

    report = {
        "total_clinical_events": len(events),
        "encounter_level_events": len(
            encounter_events
        ),
        "patient_level_events": int(
            events["encounter_id"].isna().sum()
        ),
        "unique_encounters": int(
            encounter_events["encounter_id"].nunique()
        ),
        "minimum_events_per_encounter": int(
            encounter_sizes.min()
        ),
        "maximum_events_per_encounter": int(
            encounter_sizes.max()
        ),
        "mean_events_per_encounter": round(
            float(encounter_sizes.mean()), 2
        ),
        "median_events_per_encounter": float(
            encounter_sizes.median()
        ),
        "encounters_with_conditions": int(
            has_condition.sum()
        ),
        "encounters_with_medications": int(
            has_medication.sum()
        ),
        "encounters_with_observations": int(
            has_observation.sum()
        ),
        "encounters_with_all_three": int(
            complete_encounters.sum()
        ),
    }

    print(json.dumps(report, indent=2))

    observations = encounter_events.loc[
        encounter_events["event_type"].eq(
            "observation"
        )
    ]

    print("\nTOP 30 OBSERVATION TYPES")

    observation_summary = (
        observations.groupby(
            ["code", "description"],
            dropna=False,
        )
        .size()
        .reset_index(name="count")
        .sort_values("count", ascending=False)
    )

    print(
        observation_summary.head(30).to_string(
            index=False
        )
    )

    print("\nTOP 20 CLINICAL CONDITIONS")

    conditions = encounter_events.loc[
        encounter_events["event_type"].eq(
            "condition"
        )
    ]

    print(
        conditions["description"]
        .value_counts()
        .head(20)
        .to_string()
    )

    print("\nTOP 20 MEDICATIONS")

    medications = encounter_events.loc[
        encounter_events["event_type"].eq(
            "medication"
        )
    ]

    print(
        medications["description"]
        .value_counts()
        .head(20)
        .to_string()
    )

    eligible_ids = event_matrix.index[
        complete_encounters
    ]

    if len(eligible_ids) > 0:

        sample_id = eligible_ids[0]

        sample = encounter_events.loc[
            encounter_events["encounter_id"].eq(
                sample_id
            )
        ].sort_values("event_date")

        print("\nSAMPLE COMPLETE ENCOUNTER")

        print(f"Encounter ID: {sample_id}")

        columns = [
            "event_date",
            "end_date",
            "event_type",
            "description",
            "value",
            "units",
        ]

        print(
            sample[columns]
            .head(50)
            .to_string(index=False)
        )

    REPORT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    REPORT_PATH.write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )

    observation_summary.to_csv(
        REPORT_PATH.parent
        / "observation_catalog.csv",
        index=False,
    )

    print(f"\nQuality report: {REPORT_PATH}")


if __name__ == "__main__":
    main()
