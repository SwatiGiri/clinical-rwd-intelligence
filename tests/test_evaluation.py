import pytest

from clinical_rwd.benchmark import BenchmarkExample
from clinical_rwd.encounter_baseline import extract_encounter
from clinical_rwd.evaluation import Evaluation


@pytest.fixture
def example():
    evidence = "Laboratory testing showed Glucose: 145.0 mg/dL."
    return BenchmarkExample.model_validate(
        {
            "schema_version": "1.0",
            "example_id": "patient:encounter",
            "patient_id": "patient",
            "encounter_id": "encounter",
            "split": "validation",
            "temporal_cutoff": "2024-01-01T10:00:00+00:00",
            "generation_method": "template_v1",
            "narrative": evidence,
            "reference_annotations": {
                "diagnoses": [],
                "medications": [],
                "laboratory_results": [
                    {
                        "code": "2339-0",
                        "name": "Glucose",
                        "value": 145.0,
                        "unit": "mg/dL",
                        "evidence": evidence,
                        "start_char": 0,
                        "end_char": len(evidence),
                    }
                ],
            },
        }
    )


def test_template_baseline_and_grounding(example):
    evaluation = Evaluation()
    evaluation.add(example, extract_encounter(example.narrative).model_dump())
    result = evaluation.summary()
    assert result["strict"]["micro"]["f1"] == 1
    assert result["strict"]["macro_f1"] == 1
    assert result["strict_note_exact_match"] == 1
    assert result["evidence_grounding_rate"] == 1


def test_duplicate_and_wrong_unit_are_extraction_errors(example):
    correct = extract_encounter(example.narrative).model_dump()
    fact = correct["laboratory_results"][0]
    output = correct | {"laboratory_results": [fact, fact | {"unit": "mg/dl"}]}
    evaluation = Evaluation()
    evaluation.add(example, output)
    result = evaluation.summary()
    assert result["normalized"]["micro"]["fp"] == 1
    assert result["concept"]["micro"]["fp"] == 1
    assert result["evidence_span_validity"] == 1
    assert result["evidence_grounding_rate"] == 0.5
    assert result["unsupported_fact_rate"] == 0.5


def test_normalized_names_and_numeric_accuracy(example):
    output = extract_encounter(example.narrative).model_dump()
    output["laboratory_results"][0].update(name="  GLUCOSE ", value=146.0)
    evaluation = Evaluation()
    evaluation.add(example, output)
    result = evaluation.summary()
    assert result["strict"]["micro"]["tp"] == 0
    assert result["normalized"]["micro"]["tp"] == 0
    assert result["concept"]["micro"]["tp"] == 1
    assert result["laboratory_value_accuracy"] == 0
    assert result["laboratory_unit_accuracy"] == 1


def test_invalid_output_counts_as_missing_facts(example):
    evaluation = Evaluation()
    evaluation.add(example, {"diagnoses": []})
    result = evaluation.summary()
    assert result["invalid_or_missing_outputs"] == 1
    assert result["strict"]["micro"]["fn"] == 1
    assert result["unsupported_fact_rate"] is None


def test_regex_retains_decimal_values_and_offsets():
    note = "Glucose was measured at 5.5 mmol/L. The recorded medication was Drug A."
    output = extract_encounter(note)
    lab = output.laboratory_results[0]
    med = output.medications[0]
    assert lab.value == 5.5
    assert note[med.start_char : med.end_char] == med.evidence
