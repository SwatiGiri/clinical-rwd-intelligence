# Clinical RWD Intelligence · Synthetic clinical extraction pilot

## Abstract

We constructed and validated 34,402 source-aligned encounter narratives from 1,171 synthetic patients. A template-aware regex recovered all 17,781 annotated facts on the full validation split. In a paired 24-patient pilot, 4-bit Qwen2.5-0.5B-Instruct achieved strict micro-F1 of 0.000 before adaptation and 0.857 after quantized LoRA. Valid outputs increased from 0/24 to 24/24. The adapted model scored 0.356 on 12 separately drafted challenge cases. These results demonstrate local parameter-efficient training and extraction on synthetic notes. The challenge cases await independent review.

## Introduction and research questions

Extracting clinical entities from narrative text requires structured prediction and support for each claim. We ask whether a small instruction model can produce valid and grounded diagnoses, medications, and lab results from synthetic encounter notes, whether domain-specific adaptation improves end-to-end scores, and how the model behaves under changes in clinical wording and assertion.

## Related work

Synthea simulates longitudinal clinical events and provides open synthetic records. LoRA trains low-rank updates while freezing base parameters. QLoRA extends the approach to a low-bit frozen base. This study uses MLX LoRA with a 4-bit quantized Qwen base and completion-only training.

## Dataset and methodology

Seven structured Synthea event tables yielded 443,022 valid events after quarantine of five negative-duration records. Patients were deterministically assigned to train, validation, and test before narrative generation. One synthetic note was generated from each encounter with at least one eligible fact at its temporal cutoff. The benchmark validator checked coverage, patient assignment, source facts, and evidence spans. Latest end time comes from the encounter record and cannot establish the time a clinician knew any fact.

We measure strict multiset extraction over category and name, with exact numeric values and units for labs, plus structural validity and exact evidence grounding. Missing or invalid responses score as missing facts. Exact repeated training text was excluded from the local pilot’s training and validation-loss subsets. The 4,622 held-out test notes were used only for automated benchmark validation and aggregate dataset diagnostics.

## Experimental setup

EXP-001 directly reuses the generator's sentence template grammar. EXP-004 and EXP-005 use identical unassisted greedy generation, the same locked prompt, one evaluation encounter from each of 24 validation patients, and a 640-token output limit. These notes were at most 440 characters. EXP-005 used a 512-example training pool, 32 separate validation-loss patients, rank 8 in 12 layers, batch size 2, and Adam at 0.0002 for 192 steps on an Apple M4 with 24 GiB unified memory. MLX reported 2.200M/494.033M trainable parameters. The run took 142.41 seconds. Inference peak MLX allocation was 0.71 GB pretrained and 0.61 GB adapted on the paired validation sample. Training accelerator utilization was not recorded.

## Results

- **Template validation, 4,472 notes.** Regex strict micro-F1, exact note match, and evidence grounding were 1.000. These scores characterize the template grammar.
- **Paired validation, 24 notes.** Pretrained strict micro-F1 was 0.000, with 0/24 valid responses. The adapter achieved 0.857 F1, 0.818 precision, 0.900 recall, 0.917 exact note match, and 0.818 grounding. The 2,000-replicate paired patient bootstrap interval for the strict micro-F1 difference was [0.667, 1.000].
- **Draft challenge, 12 notes.** Pretrained strict micro-F1 was 0.000 with 0/12 valid. The adapter returned 10/12 valid responses and reached 0.356 F1, 0.296 precision, 0.444 recall, and 0.222 grounding. The paired bootstrap interval for the F1 difference was [0.194, 0.531]. This interval describes resampling of the constructed cases only.
- **Training.** Completion validation loss was 0.597 at the initial evaluation, 0.005 at step 96, and 0.011 at step 192. The reported extraction metrics use the final step-192 checkpoint.

![Strict micro-F1 and output validity for paired validation and draft challenge](images/paired-evaluation.png)

![Training and validation completion loss by optimizer step](images/qlora-loss.png)

## Error analysis

The pretrained model returned fenced lists for 21 of 24 validation examples and hit the generation limit for three. Removing fences alone recovered zero valid schema outputs. The adapted model’s validation errors were concentrated in two lab notes. In one, repeated MCHC entries displaced other findings. In another, it predicted sodium at 20.0 mmol/L instead of the documented 138.3 mmol/L. On the challenge set it extracted ruled-out pneumonia and tentative bronchitis as diagnoses, included discontinued metformin, and failed to recover any exact laboratory result. These are concrete failure modes for an assertion-aware evaluation.

## Discussion

Local adaptation improved structured output adherence and end-to-end task performance for this prompt and small model. The unadapted prompt produced no valid results, so the experiment cannot isolate clinical learning from learning the response format. A matched syntax-constrained or reliably structured pretrained comparator would allow a stronger comparison. Patient-level independence coexists with widespread text overlap across the full benchmark. Draft challenge results indicate that template performance overstates extraction quality under unfamiliar phrasing.

## Limitations

The notes and clinical records are synthetic, templates are repetitive, and the 24-note sample is short and small. The reviewed challenge subset, live Claude comparison, judge calibration, final test evaluation, and independent estimate of hallucinations remain pending. The deterministic unsupported-fact metric includes duplicates and reference mismatches. The small challenge set does not support broad clinical generalization. None of the results establish clinical validity.

## Conclusion

This pilot completed source validation, reusable extraction scoring, a regex control, and a real local pretrained-to-QLoRA comparison. The observed failures motivate independent adjudication and a stronger structured pretrained control before evaluating the sealed test set.

## References

- Walonoski et al. Synthea and synthetic EHR simulation. [JAMIA](https://academic.oup.com/jamia/article/25/3/230/4098271)
- Hu et al. Low-rank adaptation of large language models. [LoRA](https://arxiv.org/abs/2106.09685)
- Dettmers et al. Efficient fine-tuning of quantized LLMs. [QLoRA](https://arxiv.org/abs/2305.14314)
- Qwen. Model details and Apache 2.0 terms. [Qwen2.5-0.5B-Instruct model card](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct)
