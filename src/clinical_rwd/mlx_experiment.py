"""Prepare and score the paired local MLX extraction pilot."""

import argparse
import json
import random
import time
from importlib.metadata import version
from pathlib import Path

from pydantic import ValidationError

from clinical_rwd.benchmark import BenchmarkExample
from clinical_rwd.claude_experiment import (
    DATA_DIR,
    locate_evidence,
    read_partition,
    select_validation,
    snapshot,
)
from clinical_rwd.evaluation import CATEGORIES, Extraction, narrative_key, score_files

MODEL_REPO = "mlx-community/Qwen2.5-0.5B-Instruct-4bit"
MODEL_REVISION = "a5339a4131f135d0fdc6a5c8b5bbed2753bbe0f3"
MODEL_PATH = Path("models/qwen2.5-0.5b-instruct-4bit")
PROMPT_VERSION = "mlx-extraction-v1"
PROMPT = (
    "Extract the documented facts as JSON only. Always use all three arrays: "
    '{"diagnoses":[],"medications":[],"laboratory_results":[]}. '
    'Each diagnosis and medication has "name" and "evidence". Each lab has '
    '"name", numeric "value", "unit", and "evidence". '
    "Copy the exact name, unit and full supporting sentence. Leave empty arrays when needed. "
    "Extract only facts stated in the note.\n\nNote:\n"
)


def messages(row: BenchmarkExample) -> list[dict]:
    return [{"role": "user", "content": PROMPT + row.narrative}]


def training_record(row: BenchmarkExample) -> dict:
    facts = {
        category: [
            fact.model_dump(exclude={"code", "start_char", "end_char"})
            for fact in getattr(row.reference_annotations, category)
        ]
        for category in CATEGORIES
    }
    answer = json.dumps(facts, ensure_ascii=False, separators=(",", ":"))
    return {"messages": messages(row) + [{"role": "assistant", "content": answer}]}


def write_jsonl(path: Path, rows) -> None:
    with path.open("w", encoding="utf-8") as output:
        for row in rows:
            output.write(json.dumps(row, ensure_ascii=False) + "\n")


def prepare(args) -> None:
    train = read_partition(args.train, "train")
    validation = read_partition(args.validation, "validation")
    if {row.patient_id for row in train} & {row.patient_id for row in validation}:
        raise ValueError("Training and validation patients overlap")
    # Bound the pilot's output length and avoid training on exact evaluation notes.
    short_validation = [row for row in validation if len(row.narrative) <= 440]
    sample = select_validation(short_validation, args.limit, args.seed)
    sample_patients = {row.patient_id for row in sample}
    sample_texts = {narrative_key(row.narrative) for row in sample}

    def eligible(row):
        return len(row.narrative) <= 440 and narrative_key(row.narrative) not in sample_texts

    training = [row for row in train if eligible(row)]
    random.Random(args.seed).shuffle(training)
    if len(training) < args.train_size:
        raise ValueError("Insufficient eligible training examples")
    training = training[: args.train_size]
    tuning = select_validation(
        [row for row in validation if row.patient_id not in sample_patients and eligible(row)],
        args.tuning_size,
        args.seed,
    )
    args.output.mkdir(parents=True, exist_ok=False)
    write_jsonl(args.output / "train.jsonl", map(training_record, training))
    write_jsonl(args.output / "valid.jsonl", map(training_record, tuning))
    write_jsonl(args.output / "references.jsonl", [row.model_dump() for row in sample])
    (args.output / "manifest.json").write_text(
        json.dumps(
            {
                "prompt_version": PROMPT_VERSION,
                "seed": args.seed,
                "maximum_note_characters": 440,
                "train": snapshot(args.train),
                "validation": snapshot(args.validation),
                "training_ids": [row.example_id for row in training],
                "tuning_ids": [row.example_id for row in tuning],
                "evaluation_ids": [row.example_id for row in sample],
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(
        f"Prepared {len(training)} training, {len(tuning)} tuning, and {len(sample)} evaluation notes"
    )


def download(args) -> None:
    from huggingface_hub import snapshot_download

    snapshot_download(
        MODEL_REPO,
        revision=MODEL_REVISION,
        local_dir=args.model,
        allow_patterns=["*.json", "*.safetensors", "*.txt", "*.jinja", "LICENSE"],
    )


def infer(args) -> None:
    import mlx.core as mx
    from mlx_lm import load, stream_generate
    from mlx_lm.sample_utils import make_sampler

    validation = read_partition(args.references, args.partition)
    model, tokenizer = load(str(args.model), adapter_path=args.adapter)
    sampler = make_sampler(temp=0.0)
    args.output.mkdir(parents=True, exist_ok=False)
    prediction_path = args.output / "predictions.jsonl"
    with prediction_path.open("w", encoding="utf-8") as output:
        for example in validation:
            prompt = tokenizer.apply_chat_template(
                messages(example), tokenize=False, add_generation_prompt=True
            )
            started = time.perf_counter()
            responses = list(
                stream_generate(
                    model, tokenizer, prompt, sampler=sampler, max_tokens=args.max_tokens
                )
            )
            latency = time.perf_counter() - started
            text = "".join(response.text for response in responses)
            extraction = None
            status = "invalid_output"
            if responses and responses[-1].finish_reason == "length":
                status = "max_tokens"
            else:
                try:
                    parsed = Extraction.model_validate_json(text.strip())
                    extraction = locate_evidence(parsed, example.narrative)
                    status = "ok"
                except ValidationError:
                    pass
            output.write(
                json.dumps(
                    {
                        "example_id": example.example_id,
                        "extraction": extraction,
                        "status": status,
                        "raw_output": text,
                        "latency_seconds": latency,
                        "generated_tokens": responses[-1].generation_tokens if responses else 0,
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
            output.flush()

    report = score_files(args.references, prediction_path, args.train)
    report["configuration"] = {
        "experiment": "EXP-005" if args.adapter else "EXP-004",
        "model": MODEL_REPO,
        "model_revision": MODEL_REVISION,
        "local_model_path": str(args.model),
        "adapter": args.adapter,
        "max_tokens": args.max_tokens,
        "temperature": 0,
        "prompt_version": PROMPT_VERSION,
        "references": snapshot(args.references),
        "mlx_lm_version": version("mlx-lm"),
        "peak_memory_bytes": mx.get_peak_memory(),
    }
    (args.output / "metrics.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Scored {len(validation)} examples. Report: {args.output / 'metrics.json'}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True)
    downloader = commands.add_parser("download")
    downloader.add_argument("--model", type=Path, default=MODEL_PATH)
    downloader.set_defaults(action=download)
    preparation = commands.add_parser("prepare")
    preparation.add_argument("--train", type=Path, default=DATA_DIR / "train.jsonl")
    preparation.add_argument("--validation", type=Path, default=DATA_DIR / "validation.jsonl")
    preparation.add_argument("--seed", type=int, default=42)
    preparation.add_argument("--train-size", type=int, default=512)
    preparation.add_argument("--tuning-size", type=int, default=32)
    preparation.add_argument("--limit", type=int, default=24)
    preparation.add_argument("--output", type=Path, required=True)
    preparation.set_defaults(action=prepare)
    inference = commands.add_parser("infer")
    inference.add_argument("--model", type=Path, default=MODEL_PATH)
    inference.add_argument("--train", type=Path, default=DATA_DIR / "train.jsonl")
    inference.add_argument("--references", type=Path, required=True)
    inference.add_argument("--partition", choices=("validation", "challenge"), default="validation")
    inference.add_argument("--adapter")
    inference.add_argument("--max-tokens", type=int, default=640)
    inference.add_argument("--output", type=Path, required=True)
    inference.set_defaults(action=infer)
    args = parser.parse_args()
    if any(
        getattr(args, field, 1) < 1
        for field in ("train_size", "tuning_size", "limit", "max_tokens")
    ):
        parser.error("example counts and token limits must be positive")
    args.action(args)


if __name__ == "__main__":
    main()
