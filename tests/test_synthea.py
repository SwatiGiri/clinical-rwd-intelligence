
import pandas as pd

from clinical_rwd.synthea import transform_observations


def make_observations():
    return pd.DataFrame({
        "DATE": ["2020-01-01T10:00:00Z"],
        "PATIENT": ["P001"],
        "ENCOUNTER": ["E001"],
        "CODE": ["29463-7"],
        "DESCRIPTION": ["Body Weight"],
        "VALUE": ["65.5"],
        "UNITS": ["kg"],
        "TYPE": ["numeric"],
    })


def make_patients():
    return pd.DataFrame({"ID": ["P001"]})


def test_valid_observation():
    df, report = transform_observations(
        make_observations(),
        make_patients(),
    )

    assert len(df) == 1
    assert df.iloc[0]["value_numeric"] == 65.5
    assert report["invalid_numeric_values"] == 0
    assert report["orphan_patient_references"] == 0


def test_invalid_numeric_value():
    observations = make_observations()
    observations.loc[0, "VALUE"] = "invalid"

    _, report = transform_observations(
        observations,
        make_patients(),
    )

    assert report["invalid_numeric_values"] == 1


def test_orphan_patient():
    observations = make_observations()
    observations.loc[0, "PATIENT"] = "UNKNOWN"

    _, report = transform_observations(
        observations,
        make_patients(),
    )

    assert report["orphan_patient_references"] == 1


def test_invalid_date():
    observations = make_observations()
    observations.loc[0, "DATE"] = "invalid-date"

    _, report = transform_observations(
        observations,
        make_patients(),
    )

    assert report["invalid_dates"] == 1


def test_categorical_observation():
    observations = make_observations()
    observations.loc[0, "TYPE"] = "text"
    observations.loc[0, "VALUE"] = "Never smoked"

    df, report = transform_observations(
        observations,
        make_patients(),
    )

    assert df.iloc[0]["value_text"] == "Never smoked"
    assert pd.isna(df.iloc[0]["value_numeric"])
    assert report["non_numeric_observations"] == 1
