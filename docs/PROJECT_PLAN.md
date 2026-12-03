# Project plan

## Milestone 1 — Explainable baseline
- [x] Typed extraction schema
- [x] Small rule-based vocabulary
- [x] Assertion, temporality, evidence, and offsets
- [x] Synthetic notes and unit tests

## Milestone 2 — Gold-standard evaluation
- [ ] Define annotation guidelines for concepts, assertion, and temporality
- [ ] Expand synthetic examples with varied phrasing and hard negatives
- [ ] Create adjudicated labels
- [ ] Measure precision, recall, F1, and span-level agreement

## Milestone 3 — Robustness
- [ ] Test negation and uncertainty scope boundaries
- [ ] Add section-aware context and abbreviations
- [ ] Track false positives and false negatives

## Milestone 4 — Model comparison
- [ ] Compare baseline with a clinical transformer or LLM extraction prompt
- [ ] Use the same held-out gold set for every system
- [ ] Evaluate evidence faithfulness and structured-output validity

## Milestone 5 — RWD representation
- [ ] Add separately evaluated terminology mapping
- [ ] Preserve source provenance and transformation history
- [ ] Explore FHIR-compatible resources and OMOP concepts

## Safeguards
Use synthetic data unless real-data access is explicitly authorized. Never commit PHI or secrets. This is a research prototype, not a clinically validated system.

## Encounter extraction research tracker

- [x] Synthea ingestion, cleaning, temporal quarantine, and multi-table integration
- [x] Longitudinal profiles and frozen patient-level train, validation, and test assignments
- [x] Encounter narrative generation and full source/annotation validation
- [ ] Independently reviewed challenge set
- [ ] EXP-001 rule-based encounter extraction
- [ ] EXP-002 and EXP-003 Claude zero-shot and few-shot extraction
- [ ] EXP-004 pretrained open-weight model evaluation
- [ ] EXP-005 parameter-efficient fine-tuning and comparison
- [ ] EXP-006 judge agreement against independent reviewers
- [ ] EXP-007 robustness, error analysis, and patient-level uncertainty estimates
- [ ] Final report and model card based on completed experiments
