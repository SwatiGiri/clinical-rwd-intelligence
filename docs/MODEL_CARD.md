# Qwen extraction pilot adapter

The adapter targets diagnosis, medication, and numeric lab extraction from short synthetic encounter notes. It uses the Apache 2.0 Qwen2.5-0.5B-Instruct MLX 4-bit checkpoint pinned in the experiment code. It was trained with masked-prompt quantized LoRA and initialized from that base model.

The local checkpoint and generated outputs are excluded from Git. Reproduction requires the benchmark inputs, an Apple Silicon MLX environment, and the repository's experiment configuration. The final local checkpoint reached 0.857 strict micro-F1 on 24 Synthea validation encounters and 0.356 on 12 draft challenge notes. Errors included inappropriate extraction of negated or historical facts and incorrect laboratory values.

The intended use is synthetic extraction research and reproducibility. This adapter is unsuitable for clinical documentation, diagnosis, treatment, clinical decisions, or processing identifiable health data. See the [experimental protocol](EXPERIMENTS.md) and [pilot research report](RESEARCH_REPORT.md).
