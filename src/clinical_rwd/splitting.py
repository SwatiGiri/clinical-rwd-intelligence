
import json
import random
from pathlib import Path


INPUT_PATH = Path(
    "data/processed/synthea/patient_profiles.jsonl"
)

OUTPUT_DIR = Path(
    "data/processed/synthea/splits"
)

REPORT_PATH = Path(
    "outputs/eda/dataset_split_report.json"
)

RANDOM_SEED = 42

TRAIN_RATIO = 0.70
VALIDATION_RATIO = 0.15
TEST_RATIO = 0.15


def load_profiles(path: Path) -> list[dict]:
    """Load patient profiles from a JSONL file."""

    profiles = []

    with path.open("r", encoding="utf-8") as file:
        for line in file:
            if line.strip():
                profiles.append(json.loads(line))

    if not profiles:
        raise ValueError("Patient profile dataset is empty.")

    return profiles


def split_profiles(
    profiles: list[dict],
    seed: int = RANDOM_SEED,
) -> dict[str, list[dict]]:
    """Create reproducible patient-level splits."""

    patient_ids = [
        profile["patient_id"]
        for profile in profiles
    ]

    if len(patient_ids) != len(set(patient_ids)):
        raise ValueError("Duplicate patient identifiers.")

    if len(profiles) < 3:
        raise ValueError("At least three patients are required.")

    # Sort before shuffling for reproducibility.
    shuffled = sorted(
        profiles,
        key=lambda profile: profile["patient_id"],
    )

    rng = random.Random(seed)
    rng.shuffle(shuffled)

    total = len(shuffled)

    train_count = int(total * TRAIN_RATIO)

    validation_count = round(
        total * VALIDATION_RATIO
    )

    validation_end = train_count + validation_count

    splits = {
        "train": shuffled[:train_count],
        "validation": shuffled[
            train_count:validation_end
        ],
        "test": shuffled[validation_end:],
    }

    if any(not subset for subset in splits.values()):
        raise ValueError("One or more splits are empty.")

    return splits


def summarize_split(profiles: list[dict]) -> dict:
    """Calculate patient and event distributions."""

    total_events = sum(
        profile["total_events"]
        for profile in profiles
    )

    event_counts = {}

    for profile in profiles:
        for event_type, count in (
            profile["event_counts"].items()
        ):
            event_counts[event_type] = (
                event_counts.get(event_type, 0)
                + count
            )

    return {
        "patients": len(profiles),
        "clinical_events": total_events,
        "mean_events_per_patient": round(
            total_events / len(profiles), 2
        ) if profiles else 0.0,
        "events_by_type": event_counts,
    }


def validate_splits(
    splits: dict[str, list[dict]],
    original_profiles: list[dict],
    seed: int = RANDOM_SEED,
) -> dict:
    """Validate split independence and reconciliation."""

    patient_sets = {
        name: {
            profile["patient_id"]
            for profile in profiles
        }
        for name, profiles in splits.items()
    }

    train_validation_overlap = (
        patient_sets["train"]
        & patient_sets["validation"]
    )

    train_test_overlap = (
        patient_sets["train"]
        & patient_sets["test"]
    )

    validation_test_overlap = (
        patient_sets["validation"]
        & patient_sets["test"]
    )

    original_ids = {
        profile["patient_id"]
        for profile in original_profiles
    }

    combined_ids = set().union(
        *patient_sets.values()
    )

    original_events = sum(
        profile["total_events"]
        for profile in original_profiles
    )

    split_events = sum(
        profile["total_events"]
        for profiles in splits.values()
        for profile in profiles
    )

    split_patient_count = sum(
        len(profiles)
        for profiles in splits.values()
    )

    report = {
        "random_seed": seed,
        "original_patients": len(original_profiles),
        "original_events": original_events,
        "total_split_patients": split_patient_count,
        "total_split_events": split_events,
        "train_validation_overlap": len(
            train_validation_overlap
        ),
        "train_test_overlap": len(
            train_test_overlap
        ),
        "validation_test_overlap": len(
            validation_test_overlap
        ),
        "missing_patients": len(
            original_ids - combined_ids
        ),
        "unexpected_patients": len(
            combined_ids - original_ids
        ),
        "patient_reconciliation_passed": (
            original_ids == combined_ids
            and split_patient_count
            == len(original_profiles)
            == len(combined_ids)
        ),
        "event_reconciliation_passed": (
            original_events == split_events
        ),
        "splits": {
            name: summarize_split(profiles)
            for name, profiles in splits.items()
        },
    }

    return report


def write_jsonl(
    profiles: list[dict],
    path: Path,
) -> None:
    """Write patient profiles to a JSONL file."""

    with path.open("w", encoding="utf-8") as file:
        for profile in profiles:
            file.write(
                json.dumps(
                    profile,
                    ensure_ascii=False,
                    allow_nan=False,
                ) + "\n"
            )


def main():

    print("Loading longitudinal patient profiles...")

    profiles = load_profiles(INPUT_PATH)

    print(f"Total patients: {len(profiles):,}")

    print("Creating patient-level dataset splits...")

    splits = split_profiles(profiles)

    print("Validating dataset splits...")

    report = validate_splits(splits, profiles)

    REPORT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    REPORT_PATH.write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )

    print("\nDATASET SPLIT QUALITY REPORT")
    print(json.dumps(report, indent=2))

    critical_checks = [
        "train_validation_overlap",
        "train_test_overlap",
        "validation_test_overlap",
        "missing_patients",
        "unexpected_patients",
    ]

    if any(report[key] > 0 for key in critical_checks):
        raise ValueError("Dataset split validation failed.")

    if not report["patient_reconciliation_passed"]:
        raise ValueError("Patient reconciliation failed.")

    if not report["event_reconciliation_passed"]:
        raise ValueError("Event reconciliation failed.")

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    manifest = []

    for name, subset in splits.items():

        output_path = OUTPUT_DIR / f"{name}.jsonl"

        write_jsonl(subset, output_path)

        for profile in subset:
            manifest.append({
                "patient_id": profile["patient_id"],
                "split": name,
            })

        print(
            f"\n{name.upper()}: "
            f"{len(subset):,} patients"
        )

        print(f"Output: {output_path}")

    manifest_path = OUTPUT_DIR / "split_manifest.json"

    manifest_path.write_text(
        json.dumps(manifest, indent=2),
        encoding="utf-8",
    )

    print(f"\nSplit manifest: {manifest_path}")
    print(f"Quality report: {REPORT_PATH}")


if __name__ == "__main__":
    main()
