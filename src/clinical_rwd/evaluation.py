"""Score model outputs against the encounter benchmark, one prediction per example."""

import argparse
import json
import re
import unicodedata
from collections import Counter
from pathlib import Path

from pydantic import Field, ValidationError

from clinical_rwd.benchmark import (
    BenchmarkExample,
    BenchmarkModel,
    NonBlank,
    load_examples,
    read_jsonl,
)

CATEGORIES = ("diagnoses", "medications", "laboratory_results")


class Fact(BenchmarkModel):
    name: NonBlank
    evidence: str | None = None
    start_char: int | None = Field(default=None, ge=0)
    end_char: int | None = Field(default=None, gt=0)


class LaboratoryFact(Fact):
    value: float
    unit: NonBlank


class Extraction(BenchmarkModel):
    diagnoses: list[Fact]
    medications: list[Fact]
    laboratory_results: list[LaboratoryFact]


def ratio(numerator: int, denominator: int) -> float | None:
    return numerator / denominator if denominator else None


def normalize_name(name: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", name).casefold().split())


def narrative_key(narrative: str) -> str:
    return re.sub(r"\s+", " ", narrative.casefold()).strip()


def fact_key(fact, category: str, normalized: bool) -> tuple:
    name = normalize_name(fact.name) if normalized else fact.name
    if category == "laboratory_results":
        unit = fact.unit.strip() if normalized else fact.unit
        return name, fact.value, unit
    return (name,)


def metrics(counts: Counter) -> dict:
    tp, fp, fn = (counts[key] for key in ("tp", "fp", "fn"))
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": ratio(tp, tp + fp),
        "recall": ratio(tp, tp + fn),
        "f1": ratio(2 * tp, 2 * tp + fp + fn),
    }


def add_counts(totals: Counter, predictions: Counter, references: Counter) -> None:
    totals["tp"] += (predictions & references).total()
    totals["fp"] += (predictions - references).total()
    totals["fn"] += (references - predictions).total()


def evidence_key(fact, key: tuple, note: str) -> tuple | None:
    start, end = fact.start_char, fact.end_char
    if (
        start is not None
        and end is not None
        and 0 <= start < end <= len(note)
        and fact.evidence == note[start:end]
    ):
        return key, fact.evidence, start, end
    return None


class Evaluation:
    """Aggregate multiset scores and evidence and laboratory diagnostics."""

    def __init__(self):
        self.examples = self.valid = self.exact = self.normalized_exact = 0
        self.counts = {
            mode: {category: Counter() for category in CATEGORIES}
            for mode in ("strict", "normalized", "concept")
        }
        self.fields = Counter()

    def add(self, example: BenchmarkExample, output: object) -> None:
        self.examples += 1
        try:
            extraction = Extraction.model_validate(output)
        except ValidationError:
            extraction = None
        self.valid += extraction is not None

        strict_equal = normalized_equal = extraction is not None
        for category in CATEGORIES:
            reference = getattr(example.reference_annotations, category)
            predicted = getattr(extraction, category) if extraction is not None else []
            strict_p = Counter(fact_key(fact, category, False) for fact in predicted)
            strict_r = Counter(fact_key(fact, category, False) for fact in reference)
            standard_p = Counter(fact_key(fact, category, True) for fact in predicted)
            standard_r = Counter(fact_key(fact, category, True) for fact in reference)
            concepts_p = Counter(normalize_name(fact.name) for fact in predicted)
            concepts_r = Counter(normalize_name(fact.name) for fact in reference)
            add_counts(self.counts["strict"][category], strict_p, strict_r)
            add_counts(self.counts["normalized"][category], standard_p, standard_r)
            add_counts(self.counts["concept"][category], concepts_p, concepts_r)
            strict_equal &= strict_p == strict_r
            normalized_equal &= standard_p == standard_r

            reference_spans = self.evidence_counter(reference, category, example.narrative)
            predicted_spans = self.evidence_counter(predicted, category, example.narrative)
            self.fields["predicted_facts"] += len(predicted)
            self.fields["valid_evidence_spans"] += predicted_spans.total()
            self.fields["grounded_facts"] += (predicted_spans & reference_spans).total()
            self.fields["unsupported_facts"] += (standard_p - standard_r).total()
            if category == "laboratory_results":
                self.fields["comparable_laboratories"] += (concepts_p & concepts_r).total()
                for index, field in (
                    (1, "laboratory_value_correct"),
                    (2, "laboratory_unit_correct"),
                ):
                    field_p = Counter((key[0], key[index]) for key in standard_p.elements())
                    field_r = Counter((key[0], key[index]) for key in standard_r.elements())
                    self.fields[field] += (field_p & field_r).total()
        self.exact += strict_equal
        self.normalized_exact += normalized_equal

    @staticmethod
    def evidence_counter(facts: list, category: str, note: str) -> Counter:
        spans = Counter()
        for fact in facts:
            span = evidence_key(fact, fact_key(fact, category, True), note)
            if span is not None:
                spans[span] += 1
        return spans

    def summary(self) -> dict:
        result = {
            "examples": self.examples,
            "valid_outputs": self.valid,
            "invalid_or_missing_outputs": self.examples - self.valid,
            "structured_output_validity": ratio(self.valid, self.examples),
            "strict_note_exact_match": ratio(self.exact, self.examples),
            "normalized_note_exact_match": ratio(self.normalized_exact, self.examples),
            "field_counts": dict(self.fields),
        }
        for mode, counts in self.counts.items():
            per_category = {category: metrics(count) for category, count in counts.items()}
            f1s = [row["f1"] for row in per_category.values() if row["f1"] is not None]
            result[mode] = {
                "per_category": per_category,
                "micro": metrics(sum(counts.values(), Counter())),
                "macro_f1": sum(f1s) / len(f1s) if f1s else None,
            }
        for result_key, numerator, denominator in (
            ("evidence_span_validity", "valid_evidence_spans", "predicted_facts"),
            ("evidence_grounding_rate", "grounded_facts", "predicted_facts"),
            ("unsupported_fact_rate", "unsupported_facts", "predicted_facts"),
            ("laboratory_value_accuracy", "laboratory_value_correct", "comparable_laboratories"),
            ("laboratory_unit_accuracy", "laboratory_unit_correct", "comparable_laboratories"),
        ):
            result[result_key] = ratio(self.fields[numerator], self.fields[denominator])
        return result


def score_files(
    reference_path: Path, predictions_path: Path, train_path: Path | None = None
) -> dict:
    predictions = {}
    for line, record in read_jsonl(predictions_path):
        example_id = record.get("example_id") if isinstance(record, dict) else None
        if not isinstance(example_id, str) or not example_id or example_id in predictions:
            raise ValueError(f"{predictions_path}:{line}: invalid or duplicate prediction ID")
        predictions[example_id] = record.get("extraction")
    training_texts = None
    if train_path is not None:
        training_texts = set()
        for example in load_examples(train_path):
            if example.split != "train":
                raise ValueError("Overlap reference must contain training examples only")
            training_texts.add(narrative_key(example.narrative))

    evaluations = {"all": Evaluation()}
    if training_texts is not None:
        evaluations.update(train_overlap=Evaluation(), no_train_overlap=Evaluation())
    seen = set()
    for example in load_examples(reference_path):
        if example.example_id in seen:
            raise ValueError("Duplicate reference example ID")
        seen.add(example.example_id)
        output = predictions.pop(example.example_id, None)
        evaluations["all"].add(example, output)
        if training_texts is not None:
            cohort = (
                "train_overlap"
                if narrative_key(example.narrative) in training_texts
                else "no_train_overlap"
            )
            evaluations[cohort].add(example, output)
    if predictions or not seen:
        raise ValueError("Reference is empty or predictions contain unknown IDs")
    return {group: evaluation.summary() for group, evaluation in evaluations.items()}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("references", type=Path)
    parser.add_argument("predictions", type=Path)
    parser.add_argument("--train-references", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = score_files(args.references, args.predictions, args.train_references)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Scored {report['all']['examples']:,} examples. Report: {args.output}")


if __name__ == "__main__":
    main()
