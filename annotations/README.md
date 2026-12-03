# Annotations

All annotations are included in this repository; no external annotation download is needed. The files occupy approximately 62.4 MB, with the original text records compressed as JSON Lines with gzip.

| File | Contents |
|---|---|
| `samples.jsonl` | 18,040 enhanced-image rows, relative image paths/hashes, scene IDs, and all three teachers' training targets |
| `source_pairs.jsonl` | Paths/hashes for 1,804 original low-light / normal-exposure reference pairs |
| `raw/<teacher>/captions.jsonl.gz` | 19,844 original structured descriptions per teacher: 1,804 references + 18,040 enhancement results |
| `raw/<teacher>/scores.jsonl.gz` | 18,040 original fact-level judgments per teacher |
| `protocol/` | Exact caption/judge prompts and deterministic fact-scoring implementation |
| `provenance.json` | Annotation counts, archived model names and scoring versions |
| `checksums.json` | SHA256 and byte count for each annotation file |

Teacher directories are `qwen`, `deepseek_flash` and `gpt6_luna`, matching the checkpoint IDs. Description and judgment records can be joined using `reference_caption_id` / `candidate_caption_id` and the caption `id`.

**Training/evaluation targets are authoritative in `samples.jsonl`.** They use the original `raw_dimension_scores` and valid-dimension weighted totals, exactly as used to train the released checkpoints. The raw judgment records additionally retain optional exact-fact-corrected scores; these are separate quantities and must not replace the manifest targets.

Dimension order is objects, attributes, relations, details. The archived `details` field means visible text/characters. Missing dimensions remain `null` and are masked in training.

Verify the committed files without downloading images or model weights:

```bash
python scripts/verify_annotations.py
```

Read a compressed description file with standard Python:

```python
import gzip
import json

with gzip.open("annotations/raw/qwen/captions.jsonl.gz", "rt", encoding="utf-8") as f:
    description = json.loads(next(f))
```

See [data schema](../docs/DATA.md) and [annotation protocol](../docs/ANNOTATION_PROTOCOL.md) for details. Image and model-weight downloads are listed separately in the main README.
