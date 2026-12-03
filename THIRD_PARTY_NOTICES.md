# Third-party components

- SigLIP2 ViT-B/16: https://huggingface.co/timm/ViT-B-16-SigLIP2-256 (Apache-2.0 model card).
- OpenCLIP: https://github.com/mlfoundations/open_clip (external dependency).
- timm: https://github.com/huggingface/pytorch-image-models (external dependency).
- fast-soft-sort: https://github.com/google-research/fast-soft-sort, commit `6a52ce79869ab16e1e0f39149a84f50f8ad648c5`.
  Included under `lliqa4vlm/third_party/fast_soft_sort/`, retaining its Apache-2.0 license and source provenance. Imports in `pytorch_ops.py` and `numpy_ops.py` are made relative to support installation as part of this package; numerical operations are unchanged.

The project MIT license applies to new project code, not to the bundled Apache-2.0 component or externally distributed datasets/model weights.
