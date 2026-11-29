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
