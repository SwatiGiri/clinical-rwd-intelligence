import json
from pathlib import Path
from clinical_rwd.schema import NoteExtraction

def read_jsonl(path):
    records = []
    with Path(path).open(encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, 1):
            if line.strip():
                try:
                    records.append(json.loads(line))
                except json.JSONDecodeError as exc:
                    raise ValueError(f"Invalid JSON on line {line_no}: {exc}") from exc
    return records

def write_extractions(extractions: list[NoteExtraction], path):
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps([x.model_dump(mode="json") for x in extractions], indent=2), encoding="utf-8")
