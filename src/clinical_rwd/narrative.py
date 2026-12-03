
import hashlib
import json
import math
import random
from collections import defaultdict
from datetime import datetime
from pathlib import Path

from clinical_rwd.vocabulary import LAB_CODES


INPUT_DIR = Path(
    "data/processed/synthea/splits"
)

OUTPUT_DIR = Path(
    "data/processed/synthea/narratives"
)

REPORT_PATH = Path(
    "outputs/eda/narrative_report.json"
)

SPLIT_NAMES = ["train", "validation", "test"]

RANDOM_SEED = 42
SCHEMA_VERSION = "1.0"

DIAGNOSIS_TEMPLATES = [
    "The encounter documented {name}.",
    "Clinical findings included {name}.",
    "The condition recorded was {name}.",
]

MEDICATION_TEMPLATES = [
    "The medication record included {name}.",
    "Medication documentation listed {name}.",
    "The recorded medication was {name}.",
]

LAB_TEMPLATES = [
    "{name} was measured at {value} {unit}.",
    "Laboratory testing showed {name}: {value} {unit}.",
    "The reported {name} result was {value} {unit}.",
]


def parse_date(value: str) -> datetime:
    return datetime.fromisoformat(
        value.replace("Z", "+00:00")
    )


def group_encounters(
    profile: dict,
) -> dict[str, list[dict]]:

    encounters = defaultdict(list)

    for event in profile["timeline"]:

        encounter_id = event.get("encounter_id")

        if encounter_id:
            encounters[encounter_id].append(event)

    return dict(encounters)


def get_encounter_cutoff(
    events: list[dict],
) -> datetime | None:

    encounter_records = [
        event
        for event in events
        if event["event_type"] == "encounter"
    ]

    if len(encounter_records) != 1:
        return None

    encounter = encounter_records[0]

    cutoff = (
        encounter.get("end_date")
        or encounter.get("event_date")
    )

    if cutoff is None:
        return None

    return parse_date(cutoff)


def extract_reference_facts(
    events: list[dict],
    cutoff: datetime,
) -> tuple[dict, int]:

    facts = {
        "diagnoses": [],
        "medications": [],
        "laboratory_results": [],
    }

    seen = set()
    future_events = 0

    for event in events:

        event_date = parse_date(
            event["event_date"]
        )

        if event_date > cutoff:
            future_events += 1
            continue

        event_type = event["event_type"]
        code = event.get("code")
        description = event.get("description")

        if not description:
            continue

        if event_type == "condition":

            category = "diagnoses"

            fact = {
                "code": code,
                "name": description,
            }

        elif event_type == "medication":

            category = "medications"

            fact = {
                "code": code,
                "name": description,
            }

        elif (
            event_type == "observation"
            and code in LAB_CODES
        ):

            raw_value = event.get("value")
            unit = event.get("units")

            if raw_value is None or not unit:
                continue

            try:
                numeric_value = float(raw_value)
            except (ValueError, TypeError):
                continue

            if not math.isfinite(numeric_value):
                continue

            category = "laboratory_results"

            fact = {
                "code": code,
                "name": LAB_CODES[code],
                "value": numeric_value,
                "unit": unit,
            }

        else:
            continue

        key = (
            category,
            json.dumps(fact, sort_keys=True),
        )

        if key in seen:
            continue

        seen.add(key)
        facts[category].append(fact)

    return facts, future_events


def make_rng(
    patient_id: str,
    encounter_id: str,
) -> random.Random:

    seed_text = (
        f"{RANDOM_SEED}:{patient_id}:{encounter_id}"
    )

    digest = hashlib.sha256(
        seed_text.encode("utf-8")
    ).hexdigest()

    return random.Random(int(digest[:16], 16))


def generate_narrative(
    facts: dict,
    rng: random.Random,
) -> tuple[str, dict]:

    sentences = []

    for fact in facts["diagnoses"]:

        sentence = rng.choice(
            DIAGNOSIS_TEMPLATES
        ).format(name=fact["name"])

        sentences.append(
            ("diagnoses", fact, sentence)
        )

    for fact in facts["medications"]:

        sentence = rng.choice(
            MEDICATION_TEMPLATES
        ).format(name=fact["name"])

        sentences.append(
            ("medications", fact, sentence)
        )

    for fact in facts["laboratory_results"]:

        sentence = rng.choice(
            LAB_TEMPLATES
        ).format(
            name=fact["name"],
            value=fact["value"],
            unit=fact["unit"],
        )

        sentences.append(
            ("laboratory_results", fact, sentence)
        )

    rng.shuffle(sentences)

    annotations = {
        "diagnoses": [],
        "medications": [],
        "laboratory_results": [],
    }

    parts = []
    offset = 0

    for category, fact, sentence in sentences:

        annotation = {
            **fact,
            "evidence": sentence,
            "start_char": offset,
            "end_char": offset + len(sentence),
        }

        annotations[category].append(annotation)

        parts.append(sentence)

        offset += len(sentence) + 1

    narrative = " ".join(parts)

    return narrative, annotations


def validate_annotations(
    narrative: str,
    annotations: dict,
) -> None:

    for category, facts in annotations.items():

        for fact in facts:

            start = fact["start_char"]
            end = fact["end_char"]

            if not (
                0 <= start < end <= len(narrative)
            ):
                raise ValueError(
                    f"Invalid offsets: {category}"
                )

            evidence = narrative[start:end]

            if evidence != fact["evidence"]:
                raise ValueError(
                    f"Evidence mismatch: {category}"
                )


def build_example(
    patient_id: str,
    encounter_id: str,
    events: list[dict],
    split: str,
) -> tuple[dict | None, int]:

    cutoff = get_encounter_cutoff(events)

    if cutoff is None:
        return None, 0

    facts, future_events = extract_reference_facts(
        events,
        cutoff,
    )

    if not any(facts.values()):
        return None, future_events

    rng = make_rng(
        patient_id,
        encounter_id,
    )

    narrative, annotations = generate_narrative(
        facts,
        rng,
    )

    validate_annotations(
        narrative,
        annotations,
    )

    example = {
        "schema_version": SCHEMA_VERSION,
        "example_id": (
            f"{patient_id}:{encounter_id}"
        ),
        "patient_id": patient_id,
        "encounter_id": encounter_id,
        "split": split,
        "temporal_cutoff": cutoff.isoformat(),
        "generation_method": "template_v1",
        "narrative": narrative,
        "reference_annotations": annotations,
    }

    return example, future_events


def process_split(split: str) -> dict:

    input_path = INPUT_DIR / f"{split}.jsonl"

    output_path = OUTPUT_DIR / f"{split}.jsonl"

    report = {
        "patients_processed": 0,
        "patients_with_examples": 0,
        "encounters_processed": 0,
        "encounters_skipped": 0,
        "examples_generated": 0,
        "future_events_excluded": 0,
        "diagnosis_annotations": 0,
        "medication_annotations": 0,
        "laboratory_annotations": 0,
        "examples_with_all_three": 0,
        "examples_without_diagnoses": 0,
        "examples_without_medications": 0,
        "examples_without_laboratory_results": 0,
    }

    with (
        input_path.open(
            "r", encoding="utf-8"
        ) as source,
        output_path.open(
            "w", encoding="utf-8"
        ) as output,
    ):

        for line in source:

            if not line.strip():
                continue

            profile = json.loads(line)

            patient_id = profile["patient_id"]

            report["patients_processed"] += 1

            encounters = group_encounters(profile)

            patient_examples = 0

            for encounter_id, events in encounters.items():

                report["encounters_processed"] += 1

                example, future_events = build_example(
                    patient_id,
                    encounter_id,
                    events,
                    split,
                )

                report["future_events_excluded"] += (
                    future_events
                )

                if example is None:

                    report["encounters_skipped"] += 1
                    continue

                annotations = example[
                    "reference_annotations"
                ]

                diagnoses = len(
                    annotations["diagnoses"]
                )

                medications = len(
                    annotations["medications"]
                )

                labs = len(
                    annotations["laboratory_results"]
                )

                report["diagnosis_annotations"] += (
                    diagnoses
                )

                report["medication_annotations"] += (
                    medications
                )

                report["laboratory_annotations"] += labs

                if diagnoses and medications and labs:
                    report["examples_with_all_three"] += 1

                if not diagnoses:
                    report["examples_without_diagnoses"] += 1

                if not medications:
                    report["examples_without_medications"] += 1

                if not labs:
                    report[
                        "examples_without_laboratory_results"
                    ] += 1

                output.write(
                    json.dumps(
                        example,
                        ensure_ascii=False,
                        allow_nan=False,
                    ) + "\n"
                )

                report["examples_generated"] += 1

                patient_examples += 1

            if patient_examples:
                report["patients_with_examples"] += 1

    if (
        report["encounters_processed"]
        != report["examples_generated"]
        + report["encounters_skipped"]
    ):
        raise ValueError(
            "Encounter reconciliation failed."
        )

    if report["examples_generated"] == 0:
        raise ValueError(
            f"No examples generated for {split}."
        )

    return report


def main():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    REPORT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    report = {
        "schema_version": SCHEMA_VERSION,
        "random_seed": RANDOM_SEED,
        "generation_method": "template_v1",
        "laboratory_codes": len(LAB_CODES),
        "splits": {},
    }

    for split in SPLIT_NAMES:

        print(f"\nProcessing {split} dataset...")

        split_report = process_split(split)

        report["splits"][split] = split_report

        print(
            json.dumps(split_report, indent=2)
        )

    report["total_examples"] = sum(
        item["examples_generated"]
        for item in report["splits"].values()
    )

    REPORT_PATH.write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )

    print("\nNARRATIVE GENERATION REPORT")

    print(json.dumps(report, indent=2))

    print(f"\nNarrative datasets: {OUTPUT_DIR}")
    print(f"Quality report: {REPORT_PATH}")


if __name__ == "__main__":
    main()
