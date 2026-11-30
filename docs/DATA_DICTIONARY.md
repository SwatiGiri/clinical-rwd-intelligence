# Data dictionary

Input JSONL records contain `note_id` (string) and `text` (string).

Each extracted fact contains:
- `note_id`: source note identifier
- `concept`: normalized label from the baseline vocabulary
- `assertion`: present, absent, or uncertain
- `temporality`: current, historical, or unknown
- `evidence`: exact matched text
- `start_char`: zero-based inclusive offset
- `end_char`: zero-based exclusive offset

The baseline currently labels a matched fact current unless a historical cue is found. This is a known limitation.

## Synthetic evaluation files

- `data/synthetic_notes/sample_notes.jsonl` contains 1,000 fully synthetic notes.
- `data/synthetic_notes/evaluation_gold.jsonl` contains independent labels for those notes.
- `scripts/generate_evaluation_data.py` deterministically regenerates the 1,000-note corpus and gold labels.
- All synthetic text is fictional and must not be replaced with real patient information.

Gold labels use `note_id` and an array of `facts`. Each fact contains `concept`, `assertion`, and `temporality`. Gold concepts and labels can be compared with extractor results; the extractor output also provides evidence spans and character offsets.

The corpus covers all baseline concepts, present/absent/uncertain assertions, current/historical timing, multiple facts per note, abbreviations (`T2DM`, `dyspnea`), and hard examples that can reveal negation or uncertainty-scope limitations.
