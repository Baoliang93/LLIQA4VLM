# Full checkpoint re-evaluation

All30 validation-selected checkpoints were exported with bitwise tensor equality and fully tested again from enhanced RGB using the standalone release implementation. All10 scene splits and all3 teacher label sets were checked against the original experiments.

Mean ± sample standard deviation over10 splits:

| Teacher | Global PLCC | Global SRCC | Within-input PLCC | Within-input SRCC | Selected true score |
|---|---:|---:|---:|---:|---:|
| qwen | 0.7052 ± 0.0255 | 0.5843 ± 0.0327 | 0.4234 ± 0.0135 | 0.3658 ± 0.0170 | 60.6616 ± 0.6290 |
| deepseek_flash | 0.7263 ± 0.0269 | 0.5963 ± 0.0295 | 0.4927 ± 0.0172 | 0.4496 ± 0.0134 | 69.9678 ± 0.9906 |
| gpt6_luna | 0.7658 ± 0.0228 | 0.6301 ± 0.0298 | 0.4523 ± 0.0117 | 0.4318 ± 0.0156 | 63.3541 ± 1.0802 |

Maximum per-image score difference: 0.0000152588 points on0–100. Maximum auxiliary-score difference: 0.0000228882 points.

Maximum absolute metric changes versus the archived tests:

- global_plcc: 3.59088692115e-09
- global_srcc: 6.10600560003e-07
- within_plcc: 2.0283859925e-08
- within_srcc: 0
- selected_mean: 0

CUDA index-add fusion is not guaranteed bitwise reproducible. Repeating fusion eight times on identical precomputed task features reproduced floating-point differences of the same size; see numerical_diagnostics.json. The complete frozen model state, view packs, loss values and loss gradients match the original implementation.

Targets use raw_dimension_scores, the exact original training target definition. No labels, weights, test partitions, score calibration or model selection were changed during verification.

per_split.csv contains paired original/retested metrics for every checkpoint. Each teacher directory contains full metrics, prediction differences and source/exported checkpoint hashes. Raw prediction arrays are preserved in the server-side verification archive; the public evaluation commands regenerate them from the released weights. All VLM annotation records are committed in annotations/.
