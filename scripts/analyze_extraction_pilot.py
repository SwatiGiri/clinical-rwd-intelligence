"""Summarize paired extraction runs and plot MLX training loss."""

import argparse
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

from clinical_rwd.benchmark import load_examples
from clinical_rwd.evaluation import Evaluation, metrics
from clinical_rwd.judge_experiment import keyed_records


def patient_comparison(reference_path: Path, before_path: Path, after_path: Path) -> dict:
    before = keyed_records(before_path)
    after = keyed_records(after_path)
    patients = defaultdict(lambda: [Counter(), Counter()])
    for reference in load_examples(reference_path):
        for predictions, counts in zip(
            (before, after), patients[reference.patient_id], strict=True
        ):
            output = predictions.pop(reference.example_id)
            scorer = Evaluation()
            scorer.add(reference, output.get("extraction"))
            for category_counts in scorer.counts["strict"].values():
                counts.update(category_counts)
    if before or after or not patients:
        raise ValueError("Both runs must cover the same reference examples")

    def delta(sample):
        base, adapted = Counter(), Counter()
        for counts_before, counts_after in sample:
            base.update(counts_before)
            adapted.update(counts_after)
        return (metrics(adapted)["f1"] or 0.0) - (metrics(base)["f1"] or 0.0)

    units = list(patients.values())
    rng = random.Random(42)
    draws = sorted(delta(rng.choices(units, k=len(units))) for _ in range(2000))
    return {
        "patients": len(units),
        "strict_micro_f1_delta": delta(units),
        "percentile_95_interval": [draws[49], draws[1949]],
        "bootstrap_replicates": len(draws),
        "seed": 42,
    }


def plot_loss(log_path: Path, output_path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    text = re.sub(r"\x1b\[[0-?]*[ -/]*[@-~]", "", log_path.read_text())
    train = re.findall(r"^\s*(\d+)\s+(\d+\.\d+)\s+[▼▲]", text, re.MULTILINE)
    validation = re.findall(r"^\s*(\d+)\s+val\s+(\d+\.\d+)", text, re.MULTILINE)
    if not train or not validation:
        raise ValueError("Log is missing training or validation loss")
    fig, axis = plt.subplots(figsize=(7.2, 3.8), layout="constrained")
    for points, label, color in (
        (train, "Training", "#305F84"),
        (validation, "Validation", "#A6532C"),
    ):
        axis.plot(
            [int(step) for step, _ in points],
            [float(loss) for _, loss in points],
            label=label,
            color=color,
            linewidth=2,
            marker="o",
            markersize=4,
        )
    axis.set(
        title="Qwen2.5-0.5B QLoRA pilot",
        xlabel="Optimizer step",
        ylabel="Completion loss",
        yscale="log",
    )
    axis.grid(axis="y", alpha=0.25, which="both")
    axis.legend(frameon=False)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def plot_evaluation(metrics_paths: list[Path], output_path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    reports = [json.loads(path.read_text())["all"] for path in metrics_paths]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.4), layout="constrained", sharey=True)
    for axis, (cohort, before, after) in zip(
        axes,
        [("Validation (24)", *reports[:2]), ("Draft challenge (12)", *reports[2:])],
        strict=True,
    ):
        for offset, label, color, result in (
            (-0.18, "Pretrained", "#536577", before),
            (0.18, "QLoRA", "#A6532C", after),
        ):
            values = [result["strict"]["micro"]["f1"], result["structured_output_validity"]]
            bars = axis.bar([offset, 1 + offset], values, width=0.35, label=label, color=color)
            axis.bar_label(bars, fmt="%.2f", padding=3, fontsize=8)
        axis.set(
            title=cohort,
            ylim=(0, 1.15),
            xticks=[0, 1],
            xticklabels=["Strict micro-F1", "Valid output rate"],
        )
        axis.grid(axis="y", alpha=0.25)
        axis.set_axisbelow(True)
    axes[1].legend(frameon=False, loc="upper left")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("references", type=Path)
    parser.add_argument("pretrained", type=Path)
    parser.add_argument("adapted", type=Path)
    parser.add_argument("--training-log", type=Path)
    parser.add_argument("--figure", type=Path)
    parser.add_argument("--evaluation-metrics", type=Path, nargs=4, metavar="METRICS")
    parser.add_argument("--evaluation-figure", type=Path)
    args = parser.parse_args()
    if bool(args.training_log) != bool(args.figure):
        parser.error("provide both --training-log and --figure")
    if bool(args.evaluation_metrics) != bool(args.evaluation_figure):
        parser.error("provide both --evaluation-metrics and --evaluation-figure")
    report = patient_comparison(args.references, args.pretrained, args.adapted)
    if args.training_log:
        plot_loss(args.training_log, args.figure)
    if args.evaluation_metrics:
        plot_evaluation(args.evaluation_metrics, args.evaluation_figure)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
