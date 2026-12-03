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

## Research results

A 4-bit Qwen2.5-0.5B-Instruct pilot ran locally on Apple Silicon. QLoRA improved strict micro-F1 from 0.000 to 0.857 on 24 paired validation notes. The adapted model achieved 0.356 on 12 draft challenge notes. The [pilot report](docs/RESEARCH_REPORT.md) explains why formatting contributed to the gain and documents the remaining clinical extraction errors. See the [experiment commands](docs/EXPERIMENTS.md), [adapter model card](docs/MODEL_CARD.md), and [project tracker](docs/PROJECT_PLAN.md).

## Docker

```bash
docker build -t clinical-rwd .
docker run --rm clinical-rwd extract data/synthetic_notes/sample_notes.jsonl --output /tmp/extractions.json
```
