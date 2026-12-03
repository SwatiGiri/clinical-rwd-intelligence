"""Validate encounter narratives against the frozen Synthea patient splits."""

import argparse
import hashlib
import json
import re
from collections import Counter, defaultdict
from datetime import datetime
from itertools import combinations
from pathlib import Path
from statistics import median
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, ValidationError

from clinical_rwd.narrative import (
    DIAGNOSIS_TEMPLATES,
    INPUT_DIR,
    LAB_TEMPLATES,
    MEDICATION_TEMPLATES,
    OUTPUT_DIR,
    SPLIT_NAMES,
    extract_reference_facts,
    get_encounter_cutoff,
    group_encounters,
    parse_date,
)

NonBlank = Annotated[str, StringConstraints(min_length=1, pattern=r"\S")]
TEMPLATES = {
    "diagnoses": DIAGNOSIS_TEMPLATES,
    "medications": MEDICATION_TEMPLATES,
    "laboratory_results": LAB_TEMPLATES,
}


class BenchmarkModel(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)


class Annotation(BenchmarkModel):
    code: NonBlank
    name: NonBlank
    evidence: NonBlank
    start_char: int = Field(ge=0)
    end_char: int = Field(gt=0)


class LaboratoryAnnotation(Annotation):
    value: float
    unit: NonBlank


class References(BenchmarkModel):
    diagnoses: list[Annotation]
    medications: list[Annotation]
    laboratory_results: list[LaboratoryAnnotation]


class BenchmarkExample(BenchmarkModel):
    schema_version: Literal["1.0"]
    example_id: NonBlank
    patient_id: NonBlank
    encounter_id: NonBlank
    split: Literal["train", "validation", "test", "challenge"]
    temporal_cutoff: NonBlank
    generation_method: Literal["template_v1", "manual_challenge_v1"]
    narrative: NonBlank
    reference_annotations: References


def read_jsonl(path: Path):
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if line.strip():
                try:
                    yield line_number, json.loads(line)
                except ValueError:
                    raise ValueError(f"{path}:{line_number}: invalid JSON") from None


def load_examples(path: Path):
    for line_number, record in read_jsonl(path):
        try:
            yield BenchmarkExample.model_validate(record)
        except ValidationError as error:
            fields = ", ".join(
                ".".join(map(str, item["loc"])) or "record"
                for item in error.errors(include_input=False, include_url=False)
            )
            raise ValueError(f"{path}:{line_number}: invalid benchmark fields: {fields}") from None


def load_manifest(path: Path) -> dict[str, str]:
    assignments = {}
    for row in json.loads(path.read_text(encoding="utf-8")):
        patient_id = row["patient_id"]
        split = row["split"]
        if not patient_id or patient_id in assignments or split not in SPLIT_NAMES:
            raise ValueError("Invalid or duplicate patient assignment in split manifest")
        assignments[patient_id] = split
    if set(assignments.values()) != set(SPLIT_NAMES):
        raise ValueError("Split manifest must cover all three splits")
    return assignments


def validate_example(example: BenchmarkExample, cutoff: datetime, expected: dict) -> None:
    if parse_date(example.temporal_cutoff) != cutoff:
        raise ValueError(f"{example.example_id}: encounter cutoff mismatch")
    if not any(expected.values()):
        raise ValueError(f"{example.example_id}: no eligible source facts")

    spans = []
    for category, templates in TEMPLATES.items():
        facts = []
        for annotation in getattr(example.reference_annotations, category):
            start, end = annotation.start_char, annotation.end_char
            fact = annotation.model_dump(exclude={"evidence", "start_char", "end_char"})
            if not 0 <= start < end <= len(example.narrative):
                raise ValueError(f"{example.example_id}: invalid {category} evidence bounds")
            if example.narrative[start:end] != annotation.evidence or not any(
                template.format(**fact) == annotation.evidence for template in templates
            ):
                raise ValueError(f"{example.example_id}: invalid {category} evidence")
            spans.append((start, end))
            facts.append(fact)
        if Counter(map(fact_key, facts)) != Counter(map(fact_key, expected[category])):
            raise ValueError(f"{example.example_id}: {category} source facts differ")

    offset = 0
    for start, end in sorted(spans):
        if start != offset or (end < len(example.narrative) and example.narrative[end] != " "):
            raise ValueError(f"{example.example_id}: evidence does not cover the narrative")
        offset = end + 1
    if offset != len(example.narrative) + 1:
        raise ValueError(f"{example.example_id}: evidence does not cover the narrative")


def fact_key(fact: dict) -> tuple:
    return tuple(sorted(fact.items()))


def distribution(values: list[int]) -> dict:
    """Summarize lengths using a nearest-rank 95th percentile."""
    if not values:
        return {}
    ordered = sorted(values)
    return {
        "min": ordered[0],
        "median": median(ordered),
        "p95": ordered[(95 * len(ordered) + 99) // 100 - 1],
        "max": ordered[-1],
    }


def split_statistics(examples: list[BenchmarkExample], source_patients: int) -> dict:
    counts = Counter(example.patient_id for example in examples)
    concepts = {category: Counter() for category in TEMPLATES}
    category_sets = Counter()
    for example in examples:
        present = []
        for category, coverage in concepts.items():
            annotations = getattr(example.reference_annotations, category)
            coverage.update(annotation.code for annotation in annotations)
            if annotations:
                present.append(category)
        category_sets["+".join(present)] += 1
    return {
        "examples": len(examples),
        "source_patients": source_patients,
        "represented_patients": len(counts),
        "examples_per_patient": distribution(list(counts.values())),
        "category_combinations": dict(category_sets),
        "categories": {
            category: {"annotations": sum(coverage.values()), "unique_codes": len(coverage)}
            for category, coverage in concepts.items()
        },
        "narrative_characters": distribution([len(example.narrative) for example in examples]),
        "whitespace_tokens": distribution([len(example.narrative.split()) for example in examples]),
    }


def validate_benchmark(splits_dir: Path, narratives_dir: Path) -> dict:
    assignments = load_manifest(splits_dir / "split_manifest.json")
    seen_ids = set()
    note_counts = {}
    report = {"schema_version": "1.0", "splits": {}}

    for split in SPLIT_NAMES:
        source_path = splits_dir / f"{split}.jsonl"
        narrative_path = narratives_dir / f"{split}.jsonl"
        examples = list(load_examples(narrative_path))
        by_patient = defaultdict(dict)
        note_counts[split] = Counter()
        for example in examples:
            identity = f"{example.patient_id}:{example.encounter_id}"
            if example.example_id != identity or identity in seen_ids:
                raise ValueError(f"{identity}: invalid or duplicate example identifier")
            if (
                assignments.get(example.patient_id) != split
                or example.split != split
                or example.generation_method != "template_v1"
            ):
                raise ValueError(f"{identity}: example violates the patient split manifest")
            seen_ids.add(identity)
            by_patient[example.patient_id][example.encounter_id] = example
            normalized = re.sub(r"\s+", " ", example.narrative.casefold()).strip()
            note_counts[split][hashlib.sha256(normalized.encode()).digest()] += 1

        source_patients = set()
        for _, profile in read_jsonl(source_path):
            patient_id = profile["patient_id"]
            if patient_id in source_patients or assignments.get(patient_id) != split:
                raise ValueError(f"{patient_id}: duplicate profile or split assignment mismatch")
            source_patients.add(patient_id)
            patient_examples = by_patient.pop(patient_id, {})
            for encounter_id, events in group_encounters(profile).items():
                example = patient_examples.pop(encounter_id, None)
                cutoff = get_encounter_cutoff(events)
                expected = extract_reference_facts(events, cutoff)[0] if cutoff else {}
                if example is None and not any(expected.values()):
                    continue
                if example is None or cutoff is None:
                    raise ValueError(f"{patient_id}:{encounter_id}: missing example or cutoff")
                validate_example(example, cutoff, expected)
            if patient_examples:
                raise ValueError(f"{patient_id}: example references an unknown encounter")

        if by_patient or source_patients != {p for p, s in assignments.items() if s == split}:
            raise ValueError(f"{split}: source patients and manifest do not reconcile")
        report["splits"][split] = split_statistics(examples, len(source_patients))

    overlap = {}
    for left, right in combinations(SPLIT_NAMES, 2):
        shared = note_counts[left].keys() & note_counts[right].keys()
        overlap[f"{left}_{right}"] = {
            "unique_normalized_narratives": len(shared),
            f"{left}_examples": sum(note_counts[left][key] for key in shared),
            f"{right}_examples": sum(note_counts[right][key] for key in shared),
        }
    report["cross_split_narrative_overlap"] = overlap
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--splits-dir", type=Path, default=INPUT_DIR)
    parser.add_argument("--narratives-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument(
        "--report", type=Path, default=Path("outputs/eda/benchmark_validation.json")
    )
    args = parser.parse_args()
    report = validate_benchmark(args.splits_dir, args.narratives_dir)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Validated {sum(split['examples'] for split in report['splits'].values()):,} examples")
    print(f"Report: {args.report}")


if __name__ == "__main__":
    main()
