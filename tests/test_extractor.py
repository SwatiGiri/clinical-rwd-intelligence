from clinical_rwd.extractor import extract_facts
from clinical_rwd.schema import Assertion, Temporality

def test_present_fact_and_evidence_offsets():
    text = "Patient reports fatigue today."
    facts = extract_facts("N1", text)
    assert len(facts) == 1
    assert facts[0].assertion == Assertion.PRESENT
    assert text[facts[0].start_char:facts[0].end_char] == facts[0].evidence

def test_negation():
    assert extract_facts("N1", "Patient denies chest pain.")[0].assertion == Assertion.ABSENT

def test_uncertainty():
    assert extract_facts("N1", "Possible anemia.")[0].assertion == Assertion.UNCERTAIN

def test_historical():
    assert extract_facts("N1", "History of dizziness.")[0].temporality == Temporality.HISTORICAL

def test_multiple_facts_have_valid_offsets():
    text = "No fatigue, but dizziness is present."
    facts = extract_facts("N1", text)
    assert len(facts) == 2
    for fact in facts:
        assert text[fact.start_char:fact.end_char] == fact.evidence
