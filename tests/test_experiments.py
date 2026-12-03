import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from clinical_rwd.benchmark import load_examples
from clinical_rwd.claude_experiment import (
    make_messages,
    request_extraction,
    select_demonstrations,
    select_validation,
)
from clinical_rwd.judge_experiment import agreement
from clinical_rwd.mlx_experiment import training_record

CHALLENGE = Path("data/synthetic_notes/encounter_challenge_draft.jsonl")


@pytest.fixture
def cases():
    return list(load_examples(CHALLENGE))


def test_draft_challenge_offsets_and_unique_patient_ids(cases):
    assert len(cases) == 12
    assert len({case.patient_id for case in cases}) == len(cases)
    assert any(not any(case.reference_annotations.model_dump().values()) for case in cases)
    for case in cases:
        for facts in case.reference_annotations.model_dump().values():
            for fact in facts:
                assert case.narrative[fact["start_char"] : fact["end_char"]] == fact["evidence"]


def test_few_shot_selection_excludes_shared_text_and_reuses_fixed_validation_sample(cases):
    validation = [row.model_copy(update={"split": "validation"}) for row in cases[:2]]
    train = [row.model_copy(update={"split": "train"}) for row in cases[2:]]
    duplicate_text = train[0].model_copy(update={"narrative": validation[0].narrative})
    sample = select_validation(validation, 2, 42)
    shots = select_demonstrations([duplicate_text, *train[1:]], sample, 3, 42)

    assert select_validation(validation, 2, 42) == sample
    assert all(row.split == "train" and row not in validation for row in shots)
    assert not {row.narrative for row in shots} & {row.narrative for row in sample}
    assert len(make_messages(sample[0], shots)) == 7
    assert list(json.loads(make_messages(sample[0], shots)[-1]["content"])) == ["narrative"]


def test_claude_records_usage_and_resolves_exact_evidence(cases):
    case = cases[0]
    answer = training_record(case)["messages"][-1]["content"]

    def create(**kwargs):
        assert kwargs["output_config"]["format"]["type"] == "json_schema"
        return SimpleNamespace(
            content=[SimpleNamespace(type="text", text=answer)],
            usage=SimpleNamespace(input_tokens=100, output_tokens=50),
            stop_reason="end_turn",
            model="mock-claude",
            _request_id="request",
        )

    client = SimpleNamespace(messages=SimpleNamespace(create=create))
    row = request_extraction(client, "mock-claude", case, [], {}, 1000, (1.0, 2.0))
    assert row["status"] == "ok"
    assert row["estimated_cost_usd"] == pytest.approx(0.0002)
    diagnosis = row["extraction"]["diagnoses"][0]
    assert case.narrative[diagnosis["start_char"] : diagnosis["end_char"]] == diagnosis["evidence"]


def test_judge_agreement_handles_constant_and_empty_ratings():
    assert agreement([])["cohen_kappa"] is None
    assert agreement([(True, True)])["cohen_kappa"] is None
    assert agreement([(True, True), (False, False)])["cohen_kappa"] == 1
    assert agreement([(True, False), (False, True)])["cohen_kappa"] == -1
