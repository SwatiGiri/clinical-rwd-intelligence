# Independent review protocol

The repository includes 12 manually drafted synthetic challenge notes. The initial labels are author-proposed and have not been independently reviewed. Keep this set isolated from training and model selection. Use the encounter ID suffix to locate each case.

- 01–03 cover abbreviations, historical mentions, negation, uncertainty, and temporal status.
- 04–06 cover multiple medications, a combination product, similar lab names, units, and distractors.
- 07–09 cover a corrected preliminary assessment, paraphrases, and repeated lab measurements.
- 10–12 cover a rare concept, numeric distractors, a valid empty output, and general statements about a diagnosis that do not apply to the patient.

## Independent annotation

Assign two reviewers to label from the narrative alone. Hide existing draft annotations, model names, model responses, and other reviewers’ labels. Include affirmed current diagnoses, medications documented as active, and numeric laboratory results reported for the current encounter. Use the exact surface name and units, a numeric value, and verbatim evidence with character offsets. Exclude negated, uncertain, historical-only, future, corrected, or other-person mentions. Include each distinct eligible measurement. Keep an evidence-based reason for exclusions with ambiguous assertion, temporality, or linkage.

Reconcile disagreements with an adjudicator and preserve raw and consensus labels. Record the rubric version, case IDs, changes to draft labels, and disagreement counts. Keep reviewer identities and any non-public notes outside the repository. Report the number of independent reviews completed and per-category agreement before treating the set as reviewed.

## Judge study

After completing reference review, provide blinded predictions to the reviewers in randomized order. Rate correctness, completeness, grounding, unsupported claims, and output quality independently. A human ratings JSONL file has one object per `example_id` with a `ratings` object containing booleans `correct`, `complete`, `grounded`, `unsupported_claim`, and `output_quality` plus a short `rationale`. Pass that file with `--human-ratings` to the judge experiment. Report invalid-output coverage separately and compare judge agreement by extraction system and error type. Reserve model-family bias conclusions until there are enough paired ratings from a different model family.
