# From Human Vision to VLM Perception: Rethinking Low-Light Image Enhancement Quality

**LLIQA4VLM** — Code, data splits, and checkpoints for the paper.

[![Figure 1: Different criteria, different enhancement choices.](figures/fig1.png)](figures/fig1.pdf)

*Figure 1. Different criteria, different choices. Human-oriented appearance and VLM semantic perception emphasize different evidence and favor different enhancement outputs. Highlights identify the best scores among ten enhancers.*

LLIQA4VLM predicts the quality of an enhanced low-light image for a target vision-language model (VLM). It is a **no-reference** predictor: inference uses the enhanced RGB image alone. Separate checkpoints learn the quality labels produced by Qwen, DeepSeek and GPT.

This repository contains the **original complete model**, its training and inference code, ten immutable scene-disjoint splits, a manifest for all **30 trained checkpoints**, and fresh checkpoint re-evaluation reports. Experimental ablations are outside this release.

## Model

```text
Enhanced RGB
  ├─ whole image resized to 256×256
  └─ 256×256 crops from three aspect-preserving image scales
         ↓ shared SigLIP2 ViT-B/16 with Q/V LoRA
         ↓ patch tokens from blocks 3, 6, 9 and 12
         ↓ four image-generated task queries attend to every selected depth
         ↓ task-dependent depth gates and residual FFNs
         ↓ fixed multi-view fusion of corresponding task features
         ├─ four auxiliary dimension regressors
         └─ concatenate four task features → overall quality regressor
```

- **Backbone:** [SigLIP2 ViT-B/16, 256px](https://huggingface.co/timm/ViT-B-16-SigLIP2-256). The original visual weights are frozen; rank-8, alpha-16 LoRA updates Q and V in all twelve blocks.
- **Features:** 256 spatial tokens per view at depths 3/6/9/12, projected from 768 to 128 channels. No CLS token or text encoder is used.
- **Queries:** four spatial-softmax pooling maps over the current image's final-depth features produce four image-dependent queries. These are learned through the quality objectives, rather than fixed text embeddings or reference-image inputs.
- **Auxiliary tasks:** objects, attributes, relations and visible text. The archived fourth dimension is named `details`; it means readable text/characters, **not generic image texture**.
- **Overall score:** an MLP regresses from the concatenated four 128-dimensional task features. Predicted dimension scores and missing-label masks do not enter this MLP.
- **Output:** higher is better, on a 0–100 scale. Scores supervise agreement with the corresponding VLM-derived labels, rather than human MOS.

### View recipe

For an image of size `W×H`, let `s=min(W,H)`. Preserve aspect ratio at short edges `[s, round((s+256)/2), 256]` and crop 256×256 regions.

| View | Training | Validation / test | Feature weight |
|---|---|---|---:|
| Whole image | Resize to 256×256 | Same | 1/2 |
| Original short edge | 6 random crops | Full-coverage endpoint grid | 1/4 |
| Middle short edge | 5 random crops | Full-coverage endpoint grid | 5/24 |
| Short edge 256 | 1 random crop | Full-coverage endpoint grid | 1/24 |

Each scale's weight is divided equally among its crops. Identical resized-image/crop coordinates are merged by summing their weights; a duplicate 256×256 whole-image view is encoded once. Task features are fused **before** score regression. Training coordinates depend on split, update, input image ID and scale, so different enhancement methods for the same input receive identical coordinates.

## Installation

Tested with Python 3.12, PyTorch 2.8.0/CUDA 12.8, OpenCLIP 3.3.0, timm 1.0.20, NumPy 2.2.6 and Pillow 11.3.0. CUDA is recommended for reproducing the released BF16 inference results.

```bash
git clone https://github.com/Baoliang93/LLIQA4VLM.git
cd LLIQA4VLM
python -m venv .venv
source .venv/bin/activate
pip install -e .
python -m unittest discover -s tests -v
```

`configs/full_model.json` records the released recipe. Training constants in `lliqa4vlm/train.py` implement that recipe directly.

## Downloads

**Annotations are included directly in this repository:** [annotations/](annotations/). Only the image dataset and model weights use external downloads. Their links below are placeholders on the reserved `example.com` domain and will be replaced with hosted release URLs. The same locations are recorded in [downloads.json](downloads.json).

| Asset | Link | Contents |
|---|---|---|
| Image dataset | [Dataset placeholder](https://example.com/LLIQA4VLM/ae18e246c4e44831b79888339d7c3495/dataset.tar) | Enhanced images, original low-light inputs and normal-exposure references |
| Annotations | [Included in this repository](annotations/) | Training labels, source-pair manifest, and original VLM descriptions/judgments (~62.4 MB) |
| Model weights | [Checkpoint placeholder](https://example.com/LLIQA4VLM/ae18e246c4e44831b79888339d7c3495/weights.tar) | Shared public visual base + 3×10 adapted checkpoints |

The shared visual state is about **372 MB**, and all thirty LoRA/quality-head checkpoints together are about **161 MB** (decimal MB). Optimizer states are omitted from inference weights. Every exported adapted tensor is checked against the original validation-selected checkpoint. SHA256 values and the selected training updates are in [checkpoints/manifest.json](checkpoints/manifest.json).

Expected extracted asset layout:

```text
assets/
├── enhanced/
│   └── <method>/<sample_id>.png
├── lowlight/<sample_id>.png
├── reference/<sample_id>.png
└── weights/
    ├── base_visual.pt
    ├── qwen/split_00.pt ... split_09.pt
    ├── deepseek_flash/split_00.pt ... split_09.pt
    └── gpt6_luna/split_00.pt ... split_09.pt
```

The committed `annotations/` directory is separate from the extracted `assets/` directory. Use `annotations/samples.jsonl` as the training/evaluation manifest.

`qwen`, `deepseek_flash` and `gpt6_luna` are the archived teacher IDs used in the annotations and checkpoint filenames. Predicting these labels locally does not require any VLM API key.

Verify downloaded assets:

```bash
python scripts/verify_assets.py assets
```

## Dataset and splits

The benchmark contains **18,040 enhanced images**, from **1,804 low-light inputs** grouped into **1,295 scenes**. Each input has the same ten enhancement candidates: MIRNet-v2, URetinex-Net, SNR-Aware, IAT, Retinexformer, HVI-CIDNet, Zero-DCE, gamma, CLAHE and MSRCR. The underlying images come from LOL-v1 and the real/synthetic subsets of LOL-v2.

| Source subset | Low-light inputs | Enhanced images |
|---|---:|---:|
| LOL-v1 evaluation set | 15 | 150 |
| LOL-v2 real, original train + test | 789 | 7,890 |
| LOL-v2 synthetic, original train + test | 1,000 | 10,000 |
| Total | 1,804 | 18,040 |

- Ten independent **60% / 20% / 20% train / validation / test** scene-group splits; these are not ten-fold cross-validation.
- All candidates of the same input, and all inputs assigned to the same scene, stay in one role.
- All three teachers share the exact same splits.
- The original split file is preserved byte-for-byte as [splits/source_splits.json](splits/source_splits.json). The ten `splits/split_XX.json` files provide the same scene assignments in a portable interface.
- The committed [annotation manifest](annotations/samples.jsonl) retains the original `row_index` for prediction/result audits. It contains enhanced images only; the unenhanced input rows are not training/evaluation candidates.

Each `samples.jsonl` row contains `sample_id`, `scene_id`, dataset/method identifiers, a relative image path, its SHA256, and each teacher's total plus four dimension labels. See [docs/DATA.md](docs/DATA.md).

The released training targets use the original VLM fact assignments (`raw_dimension_scores`), as in the archived experiments. Raw annotation records also retain an optional deterministic exact-fact-corrected score; that is a separate score and must not replace the manifest targets. Exact prompts and label definitions are in [docs/ANNOTATION_PROTOCOL.md](docs/ANNOTATION_PROTOCOL.md).

Normal-exposure reference images were used by the **offline annotation procedure**. They are unnecessary for training or inference of this no-reference model. Missing dimension labels remain missing and are masked during auxiliary supervision. The offline annotation total renormalizes weights over valid dimensions; missing dimensions are not assigned zero.

The image archive also preserves the 1,804 original low-light inputs and 1,804 normal-exposure references for annotation provenance. Their image paths and hashes are in `annotations/source_pairs.jsonl`; the no-reference model only reads the enhanced-image manifest.

## Single-image inference

```bash
python -m lliqa4vlm.infer assets/enhanced/zerodce/IMAGE_ID.png \
  --base-weights assets/weights/base_visual.pt \
  --weights assets/weights/qwen/split_00.pt \
  --device cuda:0
```

This prints the total score and four auxiliary scores. The released crop recipe expects both image dimensions to be at least 256 pixels.

## Evaluate a released checkpoint

```bash
python -m lliqa4vlm.evaluate \
  --manifest annotations/samples.jsonl \
  --split-file splits/split_00.json \
  --data-root assets \
  --teacher qwen \
  --base-weights assets/weights/base_visual.pt \
  --weights assets/weights/qwen/split_00.pt \
  --output runs/qwen/split_00 \
  --device cuda:0
```

The default evaluation uses 32 images per batch and encoder chunks of 128 views, BF16 visual features, FP32 quality modules and TF32 disabled. Every image is decoded from RGB and checked against its SHA256. Predictions and auxiliary outputs are saved in `predictions.npz`; metrics and execution hashes are saved separately.

To evaluate all thirty checkpoints on explicitly selected GPUs:

```bash
python scripts/evaluate_all.py \
  --manifest annotations/samples.jsonl \
  --data-root assets \
  --weights-root assets/weights \
  --output runs/retest \
  --gpus 0 1
```

The script runs one evaluation process per specified GPU and summarizes the completed results in `summary.json` and `summary.csv`.

### Metrics

- **Global PLCC/SRCC:** raw predicted scores versus VLM labels over all held-out enhanced images. No nonlinear score calibration or test-set fitting.
- **Within-input PLCC/SRCC:** compute a correlation across the ten enhancement results for each input, then average valid groups. Constant groups are excluded for that correlation.
- **Selected mean:** choose the highest predicted candidate for each input, then average its **actual VLM label**. This is not the mean predicted score.
- Oracle, regret, fixed-method and random-selection comparisons are also retained. The best fixed method is selected using training labels only.

## Train

```bash
python -m lliqa4vlm.train \
  --manifest annotations/samples.jsonl \
  --split-file splits/split_00.json \
  --data-root assets \
  --teacher qwen \
  --base-weights assets/weights/base_visual.pt \
  --output runs/train_qwen_split00 \
  --device cuda:0
```

The training objective is

```text
L = SmoothL1(total, target)
  + 0.2 × masked SmoothL1(dimensions, dimension targets)
  + 0.2 × mean within-input SoftSRCC loss
  + 0.2 × whole-batch SoftSRCC loss.
```

Scores are normalized to [0,1]; Smooth L1 beta is 0.05. Differentiable rank uses the original fast-soft-sort L2 operator with regularization 0.01 and hard average target ranks. All-tied target lists are skipped.

Training uses a physical batch of **128 images**, sampling sixteen input groups with list lengths 6–10 conditional on a total of 128. LoRA and the new head both use AdamW LR `1e-4`, weight decay `1e-4`, gradient clipping 5, and cosine scheduling over at most 1,000 updates. Validation runs every 24 updates. Selection and early stopping use **validation global hard SRCC**, with at least 128 updates and patience eight validation checks. Step zero participates in checkpoint selection. Test labels are never used for checkpoint selection.

Training starts from the shared public visual base and newly seeded head/LoRA, not from any trained IQA checkpoint. An existing `last.pt` in the same output directory resumes that fit. Testing is a separate command so that checkpoint selection remains explicit.

## Reproducibility verification

**All30 checkpoints passed fresh RGB re-evaluation using the cleaned implementation.** Reports in [reports/](reports/) record source/exported checkpoint hashes, prediction differences and every split's metrics. The following results are mean ± sample standard deviation over the ten held-out splits.

| Teacher | Global PLCC | Global SRCC | Within-input PLCC | Within-input SRCC | Selected true score |
|---|---:|---:|---:|---:|---:|
| qwen | 0.7052 ± 0.0255 | 0.5843 ± 0.0327 | 0.4234 ± 0.0135 | 0.3658 ± 0.0170 | 60.6616 ± 0.6290 |
| deepseek_flash | 0.7263 ± 0.0269 | 0.5963 ± 0.0295 | 0.4927 ± 0.0172 | 0.4496 ± 0.0134 | 69.9678 ± 0.9906 |
| gpt6_luna | 0.7658 ± 0.0228 | 0.6301 ± 0.0298 | 0.4523 ± 0.0117 | 0.4318 ± 0.0156 | 63.3541 ± 1.0802 |

The migration audit checks every split's scene grouping, candidate order, teacher targets, missing dimension labels and exact list sampling; whole-image pixels, random training crops and deterministic evaluation view packs; complete model-state equality; and numerical prediction agreement. Small floating-point differences are reported rather than silently rounded away.

The original CUDA `index_add` view fusion can change the last few floating-point bits between runs. A diagnostic that repeats fusion on **identical precomputed task features** reproduces the observed roughly `1.5e-5` score-point variation. This is consistent with [PyTorch's CUDA accumulation reproducibility note](https://docs.pytorch.org/docs/2.8/generated/torch.Tensor.index_add_.html). Re-evaluation reports retain the actual prediction and metric differences; no weights or labels are adjusted to force equality.

## Repository layout

```text
lliqa4vlm/       Standalone model, RGB views, dataset, loss, train/evaluate/infer
annotations/     Training labels, original descriptions/judgments and exact prompts
configs/         Released full-model recipe
splits/          Original split archive and ten portable scene splits
checkpoints/     SHA256 inventory and validation-selected updates for 30 weights
reports/         Fresh checkpoint verification and result summaries
scripts/         Evaluate all weights, summarize results, verify downloaded assets
tests/           Deterministic geometry, LoRA, auxiliary-head and rank-loss tests
docs/            Data format and release notes
downloads.json   Dataset/weight download placeholders; in-repository annotation path
```

## Acknowledgments and licenses

The backbone is provided through [OpenCLIP](https://github.com/mlfoundations/open_clip), [timm](https://github.com/huggingface/pytorch-image-models) and the [SigLIP2 model release](https://huggingface.co/timm/ViT-B-16-SigLIP2-256). Differentiable rank uses [fast-soft-sort](https://github.com/google-research/fast-soft-sort), vendored at commit `6a52ce79869ab16e1e0f39149a84f50f8ad648c5` with its Apache-2.0 license. Only import paths were adapted for packaging; its numeric implementation is unchanged.

New project code is MIT-licensed. Upstream code, backbone weights and original datasets retain their own licenses and terms; this repository's license does not replace them.
