import json

import pandas as pd
import pytest

from clinical_rwd.benchmark import validate_benchmark
from clinical_rwd.narrative import build_example
from clinical_rwd.profiles import build_patient_profile, validate_profiles
from clinical_rwd.splitting import split_profiles, validate_splits

START = "2024-01-01T08:00:00+00:00"
STOP = "2024-01-01T10:00:00+00:00"
FUTURE = "2024-01-02T10:00:00+00:00"


def source_events(encounter_id="encounter"):
    def event(event_type, code, description, **overrides):
        return {
            "encounter_id": encounter_id,
            "event_type": event_type,
            "code": code,
            "description": description,
            "event_date": START,
            "end_date": None,
            "value": None,
            "units": None,
            "reason": None,
            "source_table": event_type,
        } | overrides

    diagnosis = event("condition", "d", "Anémie", end_date=FUTURE)
    return [
        event("encounter", "e", "Office visit", end_date=STOP),
        diagnosis,
        diagnosis.copy(),
        event("medication", "m", "Metformin 500 MG Oral Tablet", end_date=FUTURE),
        event("observation", "2339-0", "Glucose", event_date=STOP, value="145", units="mg/dL"),
        event("observation", "2339-0", "Glucose", value="NaN", units="mg/dL"),
        event("observation", "2339-0", "Glucose", value="149"),
        event("observation", "8310-5", "Body temperature", value="37", units="Cel"),
        event("condition", "future", "Future diagnosis", event_date=FUTURE),
    ]


def write_jsonl(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


@pytest.fixture
def benchmark_files(tmp_path):
    splits_dir = tmp_path / "splits"
    narratives_dir = tmp_path / "narratives"
    splits_dir.mkdir()
    narratives_dir.mkdir()
    manifest = []
    for split in ("train", "validation", "test"):
        patient = f"patient-{split}"
        events = source_events(split)
        manifest.append({"patient_id": patient, "split": split})
        write_jsonl(splits_dir / f"{split}.jsonl", [{"patient_id": patient, "timeline": events}])
        example, _ = build_example(patient, split, events, split)
        write_jsonl(narratives_dir / f"{split}.jsonl", [example])
    (splits_dir / "split_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return splits_dir, narratives_dir


def test_narrative_eligibility_and_reproducibility():
    events = source_events()
    example, excluded = build_example("patient", "encounter", events, "train")

    assert excluded == 1
    assert example["temporal_cutoff"] == STOP
    assert example == build_example("patient", "encounter", events, "train")[0]
    assert all(len(group) == 1 for group in example["reference_annotations"].values())
    assert FUTURE not in example["narrative"]
    assert "Future diagnosis" not in example["narrative"]
    for group in example["reference_annotations"].values():
        fact = group[0]
        assert example["narrative"][fact["start_char"]:fact["end_char"]] == fact["evidence"]

    events[0]["end_date"] = None
    start_only_example, excluded = build_example("patient", "encounter", events, "train")
    assert start_only_example["temporal_cutoff"] == START
    assert not start_only_example["reference_annotations"]["laboratory_results"]
    assert excluded == 2


def test_profile_preserves_chronology_and_split_is_order_independent():
    rows = source_events()
    frame = pd.DataFrame(reversed(rows))
    frame["event_date"] = pd.to_datetime(frame["event_date"])
    frame["end_date"] = pd.to_datetime(frame["end_date"])
    profile = build_patient_profile("p0", frame)
    frame["patient_id"] = "p0"
    assert validate_profiles([profile], frame)["event_reconciliation_passed"]
    dates = [event["event_date"] for event in profile["timeline"]]
    assert dates == sorted(dates)
    profiles = [profile | {"patient_id": f"p{i}"} for i in range(8)]
    splits = split_profiles(profiles)
    assert splits == split_profiles(list(reversed(profiles)))
    report = validate_splits(splits, profiles)
    assert report["patient_reconciliation_passed"] and report["event_reconciliation_passed"]
    assert report["train_test_overlap"] == 0


def test_benchmark_validates_the_whole_population(benchmark_files):
    report = validate_benchmark(*benchmark_files)
    assert all(split["examples"] == 1 for split in report["splits"].values())
    assert report["splits"]["train"]["categories"]["laboratory_results"]["unique_codes"] == 1


@pytest.mark.parametrize(
    ("mutation", "message"),
    [
        ("duplicate", "duplicate example"),
        ("missing", "missing example"),
        ("split", "patient split manifest"),
        ("missing_field", "invalid benchmark fields"),
        ("offset", "evidence"),
        ("code", "source facts differ"),
        ("cutoff", "cutoff mismatch"),
        ("unannotated", "does not cover"),
    ],
)
def test_benchmark_rejects_inconsistent_examples(benchmark_files, mutation, message):
    splits_dir, narratives_dir = benchmark_files
    path = narratives_dir / "train.jsonl"
    example = json.loads(path.read_text())
    lab = example["reference_annotations"]["laboratory_results"][0]
    if mutation == "split":
        example["split"] = "test"
    elif mutation == "missing_field":
        del lab["unit"]
    elif mutation == "offset":
        lab["end_char"] += 1
    elif mutation == "code":
        lab["code"] = "made-up"
    elif mutation == "cutoff":
        example["temporal_cutoff"] = FUTURE
    elif mutation == "unannotated":
        example["narrative"] += " Unannotated text."
    rows = {"duplicate": [example, example], "missing": []}.get(mutation, [example])
    write_jsonl(path, rows)
    with pytest.raises(ValueError, match=message):
        validate_benchmark(splits_dir, narratives_dir)
