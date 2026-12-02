
import pandas as pd

from clinical_rwd.integration import (
    normalize_events,
    validate_events,
    quarantine_invalid_events,
)


def make_patients():
    return pd.DataFrame({
        "ID": ["P001", "P002"]
    })


def make_encounters():
    return pd.DataFrame({
        "ID": ["E001", "E002"],
        "PATIENT": ["P001", "P002"],
    })


def make_medications():
    return pd.DataFrame({
        "PATIENT": ["P001"],
        "ENCOUNTER": ["E001"],
        "START": ["2020-01-01T10:00:00Z"],
        "STOP": ["2020-01-10T10:00:00Z"],
        "CODE": ["12345"],
        "DESCRIPTION": ["Test medication"],
        "REASONDESCRIPTION": ["Test condition"],
    })


def make_events():
    return normalize_events(
        make_medications(),
        "medications",
        "medication",
        "START",
    )


def test_normalize_medication():
    events = make_events()

    assert len(events) == 1
    assert events.iloc[0]["patient_id"] == "P001"
    assert events.iloc[0]["encounter_id"] == "E001"
    assert events.iloc[0]["event_type"] == "medication"
    assert events.iloc[0]["source_table"] == "medications"


def test_valid_event():
    report = validate_events(
        make_events(),
        make_patients(),
        make_encounters(),
    )

    assert report["total_events"] == 1
    assert report["orphan_patient_references"] == 0
    assert report["orphan_encounter_references"] == 0
    assert report["patient_encounter_mismatches"] == 0
    assert report["invalid_date_order"] == 0


def test_orphan_patient():
    events = make_events()

    events.loc[0, "patient_id"] = "UNKNOWN"

    report = validate_events(
        events,
        make_patients(),
        make_encounters(),
    )

    assert report["orphan_patient_references"] == 1


def test_orphan_encounter():
    events = make_events()

    events.loc[0, "encounter_id"] = "UNKNOWN"

    report = validate_events(
        events,
        make_patients(),
        make_encounters(),
    )

    assert report["orphan_encounter_references"] == 1


def test_patient_encounter_mismatch():
    events = make_events()

    events.loc[0, "encounter_id"] = "E002"

    report = validate_events(
        events,
        make_patients(),
        make_encounters(),
    )

    assert report["patient_encounter_mismatches"] == 1


def test_invalid_date_order():
    events = make_events()

    events.loc[0, "end_date"] = pd.Timestamp(
        "2019-12-31T10:00:00Z"
    )

    report = validate_events(
        events,
        make_patients(),
        make_encounters(),
    )

    assert report["invalid_date_order"] == 1


def test_quarantine_invalid_event():
    events = make_events()

    events.loc[0, "end_date"] = pd.Timestamp(
        "2019-12-31T10:00:00Z"
    )

    valid, quarantined = quarantine_invalid_events(
        events
    )

    assert len(valid) == 0
    assert len(quarantined) == 1

    assert (
        quarantined.iloc[0]["quarantine_reason"]
        == "END_DATE_BEFORE_START_DATE"
    )

    assert quarantined.iloc[0]["duration_days"] == -1


def test_quarantine_preserves_valid_events():
    events = make_events()

    valid, quarantined = quarantine_invalid_events(
        events
    )

    assert len(valid) == 1
    assert len(quarantined) == 0


def test_quarantine_record_reconciliation():
    valid_event = make_events()
    invalid_event = make_events()

    invalid_event.loc[0, "end_date"] = pd.Timestamp(
        "2019-12-31T10:00:00Z"
    )

    events = pd.concat(
        [valid_event, invalid_event],
        ignore_index=True,
    )

    valid, quarantined = quarantine_invalid_events(
        events
    )

    assert len(valid) == 1
    assert len(quarantined) == 1

    assert len(events) == (
        len(valid) + len(quarantined)
    )


def test_procedure_without_stop_date():
    procedures = pd.DataFrame({
        "PATIENT": ["P001"],
        "ENCOUNTER": ["E001"],
        "DATE": ["2020-01-01T10:00:00Z"],
        "CODE": ["12345"],
        "DESCRIPTION": ["Test procedure"],
    })

    events = normalize_events(
        procedures,
        "procedures",
        "procedure",
        "DATE",
    )

    assert pd.isna(events.iloc[0]["end_date"])

    assert str(events["end_date"].dt.tz) == "UTC"

    report = validate_events(
        events,
        make_patients(),
        make_encounters(),
    )

    assert report["invalid_date_order"] == 0
