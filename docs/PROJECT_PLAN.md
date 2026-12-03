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
- [x] Draft challenge corpus and independent review protocol
- [ ] Independent review and adjudication
- [x] EXP-001 rule-based encounter extraction on validation
- [x] EXP-002 and EXP-003 runner, prompt, and offline validation plans
- [ ] Live EXP-002 and EXP-003 Claude comparison
- [x] EXP-004 pretrained Qwen baseline on a fixed 24-patient validation pilot
- [x] EXP-005 local QLoRA training and paired validation comparison
- [x] EXP-006 judge runner and agreement metrics
- [ ] Live judge run and independently reviewed ratings
- [x] EXP-007 draft robustness run, error analysis, and paired patient bootstrap
- [x] Pilot report, training plot, and adapter model card
- [ ] Frozen held-out test comparison and final research report
