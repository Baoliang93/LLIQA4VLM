# Annotation protocol and label identity

The benchmark's offline procedure has three parts:

1. Describe the normal-exposure reference image once. Describe each enhanced image independently with the same structured scene-description prompt.
2. Enumerate reference facts under objects, attributes, relationships and visible text. A text-only VLM judgment assigns each reference fact a matched / partial / missing / contradicted label against the candidate description.
3. Convert each label to credit `1 / 0.5 / 0 / 0`, average fact credits within each available dimension, then aggregate available dimensions with nominal weights `0.4 / 0.2 / 0.2 / 0.2` renormalized over valid dimensions.

Exact caption/judge prompts and their version strings are preserved in [annotation_prompts.json](annotation_prompts.json). The original deterministic conversion and optional exact-fact correction are preserved in [annotation_scoring.py](../lliqa4vlm/annotation_scoring.py). They do not make API calls.

## Which score is the model trained against?

**The released models use the original uncorrected VLM fact assignments.** Their four targets are the archived `judgment.raw_dimension_scores`. The scalar target is reconstructed from those four raw dimensions with the valid-dimension normalization above. Every exported row is checked against the exact scalar target used during training.

The archived raw API records can also contain a corrected top-level `score`. That optional deterministic correction changes a fact to matched when the candidate contains an exactly normalized matching fact. The corrected score is a separate quantity. Do not substitute it for the released manifest's training/evaluation target.

For reproducibility, **`samples.jsonl → scores.<teacher>.total/dimensions` is authoritative**. The raw caption/judgment exports preserve provenance and both score variants where present.

The fourth dimension's archived name, `details`, refers to **visible text and characters**. It is not a texture, sharpness, or general low-level detail label.

Reference images and descriptions are only part of offline annotation. The IQA model's training and inference see enhanced RGB images; inference needs neither references nor descriptions.
