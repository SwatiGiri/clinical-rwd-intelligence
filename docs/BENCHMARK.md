# Synthea encounter benchmark

The task is to extract diagnoses, medications, and laboratory results stated in an encounter narrative. The 19-code laboratory allowlist lives in `src/clinical_rwd/vocabulary.py`. Each eligible encounter contributes one template-generated, source-grounded note. Patient assignments are inherited from the saved train, validation, and test split manifest. Prompt and model development use train and validation. Held-out test notes stay sealed for development.

## Reproduce the benchmark

From the repository root with the project installed and the existing patient splits in `data/processed/synthea/splits/`:

```bash
python -m py_compile src/clinical_rwd/vocabulary.py src/clinical_rwd/narrative.py
python -m clinical_rwd.narrative
python -m clinical_rwd.benchmark
python -m pytest -v
```

The generator writes one JSONL per split to `data/processed/synthea/narratives/` and summary counts to `outputs/eda/narrative_report.json`. The validator reconciles each note against its source patient and encounter, compares the complete set of eligible facts, verifies every evidence span, and writes aggregate diagnostics to `outputs/eda/benchmark_validation.json`.

## Data card and raw-source reproduction

Use the previous-version 1K sample CSV archive from the official Synthea downloads page. The archive used for these results is stored locally as `synthea_1k.zip` and has SHA-256 `4194b18c11eaedcf0d5d5dd448d8ac9661f14381e2ef9f109215dc42266cd38a`. It contains 1,171 synthetic patient IDs. The source is available for research and other secondary uses under the terms described by Synthea. [Official Synthea downloads](https://synthetichealth.github.io/downloads.html)

On a fresh clone, extract the matching archive under `data/raw/synthea/`. Build the upstream artifacts in this order:

```bash
python -m clinical_rwd.synthea
python -m clinical_rwd.cleaning
python -m clinical_rwd.integration
python -m clinical_rwd.profiles
python -m clinical_rwd.splitting
python -m clinical_rwd.narrative
python -m clinical_rwd.benchmark
```

The reference patient split manifest has SHA-256 `0fa119d03cb699a919df31ab86293c1907974edf4f255584b58815aa6ff620c4`. A fresh run from the matching archive reproduced the split manifest, all three narrative files, and the generation report byte for byte. An existing experiment should reuse its saved manifest and split files. The benchmark supports synthetic text extraction studies. Demographic fidelity, disease-level balance, and clinical validity were not evaluated.

## Schema 1.0

Each row contains `schema_version`, `example_id`, `patient_id`, `encounter_id`, `split`, `temporal_cutoff`, `generation_method`, `narrative`, and `reference_annotations`. The example ID joins the synthetic patient and encounter IDs with a colon. The temporal cutoff is the encounter end time, with the start time as a fallback. Event start times at or before that cutoff are eligible. The note contains no condition resolution or medication stop times.

The annotation object has three arrays named `diagnoses`, `medications`, and `laboratory_results`. Every entry has a source `code`, `name`, verbatim `evidence`, and zero-based, half-open Unicode character offsets `start_char` and `end_char` into the narrative. Laboratory entries also have a finite numeric `value` and nonempty source `unit`. An empty array means the note contains no eligible annotation in that category.

## Observed quality

The local Synthea snapshot yielded 25,308 training examples for 819 patients, 4,472 validation examples for 176 patients, and 4,622 test examples for 176 patients. All 34,402 examples passed source and schema validation, and all 1,171 source patients were represented.

Patient separation permits repeated clinical content across splits. Case and whitespace normalization identified 444 distinct narratives shared by train and validation, 421 shared by train and test, and 273 shared by validation and test. Future model comparisons should report performance with and without exact training narrative overlap. Length statistics count whitespace-delimited tokens for a tokenizer-independent description.

These automatically labeled notes originate from synthetic records and share a small template set. They can measure extraction on this benchmark. Independently reviewed examples and a separate challenge set are required to study clinical abbreviations, assertion, temporality, and robustness.
