# Portable annotation format

Images are resolved relative to `--data-root`. The training/evaluation manifest contains one JSON object per enhanced image:

```json
{
  "row_index": 1,
  "sample_id": "lol_v1__test__1",
  "scene_id": "8564b2610ac93e55",
  "dataset": "lol_v1",
  "original_split": "test",
  "method": "mirnetv2",
  "image": "enhanced/mirnetv2/lol_v1__test__1.png",
  "image_sha256": "<64-character SHA256>",
  "scores": {
    "qwen": {"total": 70.0, "dimensions": [80.0, 60.0, 60.0, null]},
    "deepseek_flash": {"total": 70.0, "dimensions": [80.0, 60.0, 60.0, null]},
    "gpt6_luna": {"total": 70.0, "dimensions": [80.0, 60.0, 60.0, null]}
  }
}
```

**Scores above are an illustrative schema, not an annotation example.** Dimension order is fixed: objects, attributes, relations, details. `details` denotes visible text/characters. `null` indicates a missing dimension.

The offline VLM total is the weighted average of available dimensions with nominal weights `[0.4,0.2,0.2,0.2]`, renormalized over valid dimensions. This scalar becomes the total prediction target. The network's total score is regressed from features and is not recomputed from its auxiliary scores.

These targets are reconstructed from `judgment.raw_dimension_scores`, matching the original trained checkpoints. Raw annotation archives can additionally contain a corrected top-level `score`; it is not interchangeable with the released manifest target. See [ANNOTATION_PROTOCOL.md](ANNOTATION_PROTOCOL.md).

Each input has exactly ten candidates in this deterministic method order:

```text
mirnetv2, uretinex, snr, iat, retinexformer,
hvi, zerodce, gamma, clahe, msrcr
```

`sample_id` groups the candidates. `scene_id` groups scenes for train/validation/test separation. Neither identifier nor enhancement-method identity is fed into the network. The method order only defines deterministic grouping and tie-breaking for selection metrics.

`splits/split_XX.json` maps every `scene_id` to `train`, `validation` or `test`. The ten files preserve the existing splits; do not generate new random splits to reproduce the released table. The larger `source_splits.json` preserves the original full row-role archive, including unenhanced input rows. The portable manifest excludes those input rows and retains original row IDs for audits.

No API credentials, absolute server paths, image descriptions or reference images are needed by the model's forward pass. Archived reference/enhancement descriptions and judgments can accompany the external annotation release for provenance; training uses only the score fields above.

`source_pairs.jsonl` separately records original low-light/reference image paths and hashes per `sample_id`, using `lowlight/<sample_id>.png` and `reference/<sample_id>.png`. These files are included for provenance and are never read by `QualityData` or the model.
