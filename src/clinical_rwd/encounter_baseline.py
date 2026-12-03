"""EXP-001: a template-aware regex extractor for Synthea encounter narratives."""

import argparse
import json
import re
from pathlib import Path

from clinical_rwd.benchmark import TEMPLATES, load_examples
from clinical_rwd.evaluation import CATEGORIES, Extraction

SLOTS = re.compile(r"\{(name|value|unit)\}")
GROUPS = {
    "name": r"(?P<name>.+?)",
    "value": r"(?P<value>[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)",
    "unit": r"(?P<unit>\S.*?)",
}


def template_pattern(template: str) -> str:
    parts = SLOTS.split(template)
    pattern = "".join(
        re.escape(part) if index % 2 == 0 else GROUPS[part] for index, part in enumerate(parts)
    )
    return pattern


RULES = [
    (category, re.compile(template_pattern(template)))
    for category, templates in TEMPLATES.items()
    for template in templates
]
# Every supplied template has either a fixed prefix or a name followed by a fixed lab phrase.
# Splitting on a period plus an uppercase letter keeps decimal values intact.
SENTENCE_BOUNDARY = re.compile(r"(?<=\.) (?=[A-Z])")


def extract_encounter(narrative: str) -> Extraction:
    facts: dict[str, list[dict]] = {category: [] for category in CATEGORIES}
    starts = [0, *(match.end() for match in SENTENCE_BOUNDARY.finditer(narrative))]
    ends = [*(start - 1 for start in starts[1:]), len(narrative)]
    for start, end in zip(starts, ends, strict=True):
        sentence = narrative[start:end]
        for category, pattern in RULES:
            match = pattern.fullmatch(sentence)
            if match is None:
                continue
            fact = match.groupdict()
            if category == "laboratory_results":
                fact["value"] = float(fact["value"])
            facts[category].append(
                {**fact, "evidence": sentence, "start_char": start, "end_char": end}
            )
            break
    return Extraction.model_validate(facts)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("narratives", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as output:
        for example in load_examples(args.narratives):
            extraction = extract_encounter(example.narrative)
            output.write(
                json.dumps(
                    {
                        "example_id": example.example_id,
                        "extraction": extraction.model_dump(),
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
    print(f"Predictions: {args.output}")


if __name__ == "__main__":
    main()
