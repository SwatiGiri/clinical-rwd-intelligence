
import json
from pathlib import Path

import pandas as pd


DATA_DIR = Path("data/raw/synthea")
OUTPUT_DIR = Path("outputs/eda")


def profile_dataset(path: Path) -> dict:
    df = pd.read_csv(path, low_memory=False)

    return {
        "file": path.name,
        "rows": len(df),
        "columns": len(df.columns),
        "column_names": df.columns.tolist(),
        "data_types": df.dtypes.astype(str).to_dict(),
        "missing_values": df.isnull().sum().to_dict(),
        "unique_values": df.nunique().to_dict(),
        "duplicate_rows": int(df.duplicated().sum()),
        "memory_mb": round(
            df.memory_usage(deep=True).sum() / (1024 ** 2),
            2,
        ),
    }


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    files = sorted(DATA_DIR.rglob("*.csv"))

    if not files:
        raise FileNotFoundError(
            f"No CSV files found in {DATA_DIR}"
        )

    profiles = []

    for path in files:
        print(f"\n{'=' * 60}")
        print(f"Profiling: {path.name}")
        print("=" * 60)

        profile = profile_dataset(path)
        profiles.append(profile)

        print(f"Rows: {profile['rows']:,}")
        print(f"Columns: {profile['columns']}")
        print(f"Duplicate rows: {profile['duplicate_rows']}")
        print(f"Memory: {profile['memory_mb']} MB")
        print(f"Column names: {profile['column_names']}")

        print("\nMissing values:")

        for column, count in profile["missing_values"].items():
            if count > 0:
                print(f"  {column}: {count:,}")

    output = OUTPUT_DIR / "dataset_profile.json"

    output.write_text(
        json.dumps(profiles, indent=2),
        encoding="utf-8",
    )

    print(f"\nProfile saved to: {output}")


if __name__ == "__main__":
    main()
