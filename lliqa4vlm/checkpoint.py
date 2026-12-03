"""Portable, state-dict-only base and adapted checkpoints."""
import torch

from .model import LLIQA4VLM
from .utils import sha256

BACKBONE = "ViT-B-16-SigLIP2-256"


def load_model(base_weights, weights=None, device="cuda", encoder_chunk=128, bf16=True):
    import open_clip
    base = torch.load(base_weights, map_location="cpu", weights_only=True)
    if base.get("format") != "lliqa4vlm-base-v1" or base["backbone"] != BACKBONE:
        raise ValueError("Unsupported base checkpoint")
    native = open_clip.create_model(BACKBONE, pretrained=None)
    visual = native.visual
    del native
    visual.load_state_dict(base["visual"], strict=True)
    model = LLIQA4VLM(visual, encoder_chunk=encoder_chunk, bf16=bf16)
    del base
    if weights is not None:
        adapted = torch.load(weights, map_location="cpu", weights_only=True)
        if adapted.get("format") != "lliqa4vlm-adapted-v1":
            raise ValueError("Unsupported adapted checkpoint")
        if adapted["base_sha256"] != sha256(base_weights):
            raise ValueError("Base checkpoint SHA256 mismatch")
        expected = set(model.adapted_state())
        if set(adapted["adapted"]) != expected:
            raise ValueError("Adapted parameter keys differ from the released architecture")
        status = model.load_state_dict(adapted["adapted"], strict=False)
        if status.unexpected_keys or expected & set(status.missing_keys):
            raise ValueError("Failed to load every head/LoRA parameter")
        model.teacher_name = adapted["teacher"]
        model.split_index = adapted["split"]
    return model.to(device)
