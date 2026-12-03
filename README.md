# Clinical RWD Intelligence

A research portfolio project exploring extraction of structured clinical facts from unstructured notes.

**Safety:** Educational prototype only; not for diagnosis, treatment, or clinical decisions. All included notes are synthetic. Never commit PHI, credentials, or secrets.

## Baseline scope
A transparent rule-based extractor identifies a small vocabulary (fatigue, dizziness, chest pain, shortness of breath/dyspnea, type 2 diabetes, anemia) and captures:
- assertion: present, absent, uncertain
- temporality: current or historical
- exact evidence text and zero-based character offsets
- source note identifier

This is deliberately a limited baseline, not a clinically validated NLP system.

## Quick start (Python 3.10+)
```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev]"
pytest
clinical-rwd extract data/synthetic_notes/sample_notes.jsonl --output outputs/extractions.json
```
On Windows, activate with `.venv\Scripts\activate`.

## Roadmap
See [docs/PROJECT_PLAN.md](docs/PROJECT_PLAN.md) for gold-standard annotation, evaluation, robustness, model comparison, and FHIR/OMOP exploration.

## Synthea encounter benchmark

Generate and validate encounter narratives using the existing patient split files:

```bash
python -m clinical_rwd.narrative
python -m clinical_rwd.benchmark
```

See the [benchmark schema and quality results](docs/BENCHMARK.md) for inputs, validation checks, and the observed overlap between patient splits.
