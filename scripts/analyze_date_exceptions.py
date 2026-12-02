
from pathlib import Path

import pandas as pd

from clinical_rwd.synthea import load_table
from clinical_rwd.integration import (
    TABLE_CONFIG,
    normalize_events,
    normalize_dates,
)


REPORT_PATH = Path(
    "outputs/eda/invalid_date_records.csv"
)


def main():

    exceptions = []

    for table_name, config in TABLE_CONFIG.items():

        event_type, date_column = config

        df = load_table(f"{table_name}.csv")

        # Tables without end dates cannot have
        # invalid start/end date ordering.
        if "STOP" not in df.columns:
            print(
                f"{table_name}: skipped "
                "(no STOP column)"
            )
            continue

        events = normalize_events(
            df,
            table_name,
            event_type,
            date_column,
        )

        # Ensure both columns are UTC-aware.
        events["event_date"] = normalize_dates(
            events["event_date"]
        )

        events["end_date"] = normalize_dates(
            events["end_date"]
        )

        invalid_mask = (
            events["event_date"].notna()
            & events["end_date"].notna()
            & (
                events["end_date"]
                < events["event_date"]
            )
        )

        invalid = events.loc[
            invalid_mask
        ].copy()

        print(
            f"{table_name}: "
            f"{len(invalid)} invalid date records"
        )

        if invalid.empty:
            continue

        invalid["original_start"] = df.loc[
            invalid.index, date_column
        ]

        invalid["original_stop"] = df.loc[
            invalid.index, "STOP"
        ]

        invalid["duration_seconds"] = (
            invalid["end_date"]
            - invalid["event_date"]
        ).dt.total_seconds()

        invalid["duration_days"] = (
            invalid["duration_seconds"] / 86400
        )

        exceptions.append(invalid)

    if not exceptions:
        print("\nNo invalid date records found.")
        return

    result = pd.concat(
        exceptions,
        ignore_index=True,
    )

    print("\nINVALID DATE RECORDS")

    print(
        result[
            [
                "source_table",
                "description",
                "original_start",
                "original_stop",
                "duration_seconds",
                "duration_days",
            ]
        ].to_string(index=False)
    )

    print("\nEXCEPTIONS BY SOURCE TABLE")

    print(
        result["source_table"].value_counts()
    )

    print(
        f"\nTotal invalid records: {len(result)}"
    )

    REPORT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    result.to_csv(
        REPORT_PATH,
        index=False,
    )

    print(f"\nException report: {REPORT_PATH}")


if __name__ == "__main__":
    main()
