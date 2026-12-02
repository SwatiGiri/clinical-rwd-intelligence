
from pathlib import Path

import pandas as pd


DATA_PATH = Path(
    "data/processed/synthea/observations.parquet"
)


def main():
    df = pd.read_parquet(DATA_PATH)

    print("\nMISSING ENCOUNTER IDs")
    print(
        df[df["encounter_id"].isna()]
        ["description"].value_counts().head(25)
    )

    print("\nMISSING UNITS")
    print(
        df[df["units"].isna()]
        ["description"].value_counts().head(25)
    )

    print("\nMISSING UNITS BY VALUE TYPE")
    print(
        df[df["units"].isna()]
        ["value_type"].value_counts()
    )

    print("\nDUPLICATE OBSERVATIONS")
    print(
        df[df.duplicated(keep=False)]
        ["description"].value_counts().head(25)
    )

    print("\nDUPLICATE SAMPLE RECORDS")
    print(
        df[df.duplicated(keep=False)]
        .head(10).to_string(index=False)
    )


if __name__ == "__main__":
    main()
