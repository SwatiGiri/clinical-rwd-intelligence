# Encounter extraction experiments

## EXP-001 · Template-aware regex baseline

The regex extractor parses the narrative generator's sentence grammar and sees only the note text at prediction time. On all 4,472 validation examples it recovered all 17,781 reference facts with zero false positives or false negatives. Strict micro-F1, note exact match, and evidence grounding were all 1.000. This includes the 2,809 notes shared verbatim after case and whitespace normalization with training, and the 1,663 validation notes without that overlap. The extractor knows the rendering grammar, so this run establishes a benchmark sanity check and a ceiling for this template design.

```bash
python -m clinical_rwd.encounter_baseline \
  data/processed/synthea/narratives/validation.jsonl \
  --output outputs/experiments/exp-001/predictions.jsonl
python -m clinical_rwd.evaluation \
  data/processed/synthea/narratives/validation.jsonl \
  outputs/experiments/exp-001/predictions.jsonl \
  --train-references data/processed/synthea/narratives/train.jsonl \
  --output outputs/experiments/exp-001/metrics.json
```

### Scoring contract

Predictions are JSONL records containing an `example_id` and an `extraction` object with `diagnoses`, `medications`, and `laboratory_results` arrays. Every fact has a name and may supply verbatim evidence and character offsets. Lab facts require a finite numeric value and a nonempty unit. Source codes are reference provenance. Systems score on clinical surface names because source codes are absent from the narrative.

Matching is per note and per category using multisets. Repeated predictions consume separate matches. Strict matching compares exact names, numeric values, and units. Normalized matching applies Unicode NFKC, case folding, and whitespace normalization to names and trims units while preserving their case. Concept matching compares normalized names. The current matcher uses no ontology synonyms, numeric tolerance, or unit conversion.

The scorer reports invalid or missing structures separately and counts their missed facts as false negatives for end-to-end scores. Macro-F1 averages categories with defined F1. Lab component accuracy uses normalized-name matches as the denominator and compares values and units independently. Evidence validity checks verbatim character slices. Grounding requires a normalized fact match and the exact benchmark sentence span. Unsupported fact rate measures unmatched predictions against benchmark labels and serves as an error signal for manual hallucination review. A metric with zero denominator is recorded as JSON null.

## EXP-002 and EXP-003 · Claude validation pilots

The runner defaults to ten validation notes from ten patients, seed 42, and Claude Haiku 5.5. Few-shot mode selects training-only examples, removes exact normalized text matches to any sampled validation note, and favors coverage of the three categories. Both modes use the same patient sample. Generated notes are synthetic. The runner accepts training and validation inputs and writes all generated artifacts to the selected run directory.

```bash
python -m pip install -e '.[claude]'
python -m clinical_rwd.claude_experiment --plan-only \
  --output-dir outputs/experiments/exp-002-plan
python -m clinical_rwd.claude_experiment --plan-only --shots 3 \
  --output-dir outputs/experiments/exp-003-plan
```

For a live run, make `ANTHROPIC_API_KEY` available in the local process environment, omit `--plan-only`, and use fresh output directories. The runner records the prompt version, file hashes, selected example IDs, model and SDK version, token usage, latency, structured output failures, and estimated API cost. Cost estimates use the specified input and output prices per million tokens and the API's reported usage for successful responses. SDK retries are bounded. Model comparisons require live results. Only the offline plans and integration tests have been exercised here.

[Claude structured outputs](https://platform.claude.com/docs/en/build-with-claude/structured-outputs) · [Claude pricing](https://platform.claude.com/docs/en/about-claude/pricing)

## EXP-004 and EXP-005 · Paired Apple Silicon pilot

The pilot used a 4-bit Qwen2.5-0.5B-Instruct checkpoint on an Apple M4 with 24 GiB unified memory. The code pins the MLX checkpoint revision. The upstream model uses Apache 2.0. One encounter each from 24 validation patients formed the paired evaluation set. The prompt and greedy decoder were identical before and after adaptation. The pilot applied a 440-character cap and excluded exact normalized evaluation text from training and validation-loss examples. A further 32 validation patients supplied validation loss and did not appear in the paired evaluation set.

```bash
python -m pip install -e '.[mlx]'
HF_HUB_DISABLE_TELEMETRY=1 python -m clinical_rwd.mlx_experiment download
python -m clinical_rwd.mlx_experiment prepare --output outputs/experiments/mlx-data
HF_HUB_OFFLINE=1 python -m clinical_rwd.mlx_experiment infer \
  --references outputs/experiments/mlx-data/references.jsonl --output outputs/experiments/exp-004
mkdir -p outputs/experiments/exp-005-training
HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 /usr/bin/time -p \
  mlx_lm.lora --config experiments/mlx-lora-pilot.yaml \
  > outputs/experiments/exp-005-training/mlx.log 2>&1
HF_HUB_OFFLINE=1 python -m clinical_rwd.mlx_experiment infer \
  --references outputs/experiments/mlx-data/references.jsonl \
  --adapter checkpoints/exp-005 --output outputs/experiments/exp-005
```

The YAML fixes the seed, update count, batch size, learning rate, and adapter settings. The 192 updates use 384 batch slots, equivalent to 0.75 passes over the 512-example training pool. MLX uses a direct multiplier of 2 for LoRA. This corresponds to alpha 16 under the alpha/rank convention with rank 8. The final step-192 adapter was used for inference. Intermediate and final checkpoints stay local.

```bash
python -m pip install matplotlib
python scripts/analyze_extraction_pilot.py \
  outputs/experiments/mlx-data/references.jsonl \
  outputs/experiments/exp-004/predictions.jsonl \
  outputs/experiments/exp-005/predictions.jsonl \
  --training-log outputs/experiments/exp-005-training/mlx.log \
  --figure docs/images/qlora-loss.png
```

[Upstream Qwen model](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct) · [Pinned MLX conversion](https://huggingface.co/mlx-community/Qwen2.5-0.5B-Instruct-4bit/tree/a5339a4131f135d0fdc6a5c8b5bbed2753bbe0f3) · [MLX LoRA documentation](https://github.com/ml-explore/mlx-lm/blob/main/mlx_lm/LORA.md)

## EXP-006 · Judge agreement

The runner requests structured judgments of correctness, completeness, evidence grounding, unsupported claims, and output quality. It compares binary ratings with the deterministic scorer and optionally with independent reviewer ratings using observed agreement and Cohen’s kappa. Invalid predictions are counted and skipped by the judge, which conditions agreement on parseable outputs. A live API run and independent ratings are pending.

```bash
python -m clinical_rwd.judge_experiment \
  outputs/experiments/mlx-data/references.jsonl \
  outputs/experiments/exp-005/predictions.jsonl \
  --output outputs/experiments/exp-006
```

## EXP-007 · Draft robustness cases

```bash
HF_HUB_OFFLINE=1 python -m clinical_rwd.mlx_experiment infer --partition challenge \
  --references data/synthetic_notes/encounter_challenge_draft.jsonl \
  --output outputs/experiments/exp-007-pretrained
HF_HUB_OFFLINE=1 python -m clinical_rwd.mlx_experiment infer --partition challenge \
  --references data/synthetic_notes/encounter_challenge_draft.jsonl \
  --adapter checkpoints/exp-005 --output outputs/experiments/exp-007-adapter
python scripts/analyze_extraction_pilot.py data/synthetic_notes/encounter_challenge_draft.jsonl \
  outputs/experiments/exp-007-pretrained/predictions.jsonl \
  outputs/experiments/exp-007-adapter/predictions.jsonl
```

See [draft challenge and independent review protocol](CHALLENGE_REVIEW.md) for labeling rules.

To regenerate the comparison plot, add these arguments to the EXP-007 analysis command:

```bash
--evaluation-metrics outputs/experiments/exp-004/metrics.json \
  outputs/experiments/exp-005/metrics.json \
  outputs/experiments/exp-007-pretrained/metrics.json \
  outputs/experiments/exp-007-adapter/metrics.json \
--evaluation-figure docs/images/paired-evaluation.png
```
