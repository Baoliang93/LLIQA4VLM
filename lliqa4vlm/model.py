"""The original complete four-task, four-depth, multi-view model.

State names deliberately match the trained model. This module imports no
experiment scripts, image manifests, teacher annotations or reference images.
"""
from contextlib import nullcontext
import math

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from .utils import seed_everything


class LoRAQKV(nn.Module):
    """Independent rank-8 Q/V adapters; K and original weights stay frozen."""
    def __init__(self, base, rank=8, alpha=16):
        super().__init__()
        self.base = base.requires_grad_(False)
        self.rank, self.scale = rank, alpha / rank
        d = base.in_features
        if base.out_features != 3 * d:
            raise ValueError("Expected a fused QKV projection")
        self.q_a = nn.Parameter(torch.empty(rank, d))
        self.q_b = nn.Parameter(torch.zeros(d, rank))
        self.v_a = nn.Parameter(torch.empty(rank, d))
        self.v_b = nn.Parameter(torch.zeros(d, rank))
        nn.init.kaiming_uniform_(self.q_a, a=math.sqrt(5))
        nn.init.kaiming_uniform_(self.v_a, a=math.sqrt(5))

    def forward(self, x):
        q = F.linear(F.linear(x, self.q_a), self.q_b)
        v = F.linear(F.linear(x, self.v_a), self.v_b)
        return self.base(x) + torch.cat([q, torch.zeros_like(q), v], -1) * self.scale


class TaskQualityHead(nn.Module):
    """Four image-derived task queries; dimension scores never feed MOS."""
    def __init__(self):
        super().__init__()
        d = 128
        self.project = nn.ModuleList([
            nn.Sequential(nn.LayerNorm(768), nn.Linear(768, d), nn.GELU()) for _ in range(4)])
        self.select = nn.Linear(d, 4)
        self.cross = nn.ModuleList([nn.MultiheadAttention(d, 4, batch_first=True) for _ in range(4)])
        self.norm = nn.ModuleList([nn.LayerNorm(d) for _ in range(4)])
        self.gate = nn.ModuleList([nn.Linear(d, 1) for _ in range(4)])
        self.fuse = nn.ModuleList([
            nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 256), nn.GELU(), nn.Linear(256, d))
            for _ in range(4)])
        self.sub = nn.ModuleList([
            nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 64), nn.GELU(), nn.Linear(64, 1))
            for _ in range(4)])
        self.total = nn.Sequential(nn.LayerNorm(512), nn.Linear(512, 128), nn.GELU(),
                                   nn.Dropout(.1), nn.Linear(128, 1))

    def task_features(self, layers):
        z = [p(layers[:, i]) for i, p in enumerate(self.project)]
        weights = self.select(z[-1]).transpose(1, 2).softmax(-1)
        query = weights @ z[-1]
        per_layer = torch.stack([
            norm(query + attention(query, x, x, need_weights=False)[0])
            for x, attention, norm in zip(z, self.cross, self.norm)], 2)
        tasks = []
        for k in range(4):
            weight = self.gate[k](per_layer[:, k]).squeeze(-1).softmax(-1)
            x = (weight[..., None] * per_layer[:, k]).sum(1)
            tasks.append(x + self.fuse[k](x))
        return torch.stack(tasks, 1)

    def scores(self, tasks):
        dimensions = torch.cat([head(tasks[:, k]) for k, head in enumerate(self.sub)], 1).sigmoid()
        total = self.total(tasks.flatten(1)).flatten().sigmoid()
        return total, dimensions


class LLIQA4VLM(nn.Module):
    depths = (3, 6, 9, 12)

    def __init__(self, visual, encoder_chunk=128, bf16=True):
        super().__init__()
        if len(visual.trunk.blocks) != 12 or visual.trunk.num_prefix_tokens != 0:
            raise ValueError("Expected the released SigLIP2 ViT-B/16, 256px visual tower")
        self.encoder_chunk, self.bf16 = encoder_chunk, bf16
        seed_everything()
        self.visual = visual.float().requires_grad_(False)
        for block in self.visual.trunk.blocks:
            block.attn.qkv = LoRAQKV(block.attn.qkv)
        self.visual.eval()
        if hasattr(self.visual, "set_grad_checkpointing"):
            self.visual.set_grad_checkpointing(False)
        seed_everything()
        self.head = TaskQualityHead()

    def train(self, mode=True):
        super().train(mode)
        self.visual.eval()
        return self

    def extract_layers(self, pixels):
        captured, handles = {}, []
        for depth in self.depths:
            module = self.visual.trunk.norm if depth == 12 else self.visual.trunk.blocks[depth - 1]
            handles.append(module.register_forward_hook(
                lambda module, args, output, d=depth: captured.__setitem__(d, output)))
        try:
            context = torch.autocast("cuda", dtype=torch.bfloat16) if pixels.is_cuda and self.bf16 else nullcontext()
            with context:
                self.visual(pixels)
        finally:
            for handle in handles:
                handle.remove()
        prefix = self.visual.trunk.num_prefix_tokens
        return torch.stack([captured[d][:, prefix:].float() for d in self.depths], 1)

    def encode_views(self, pixels):
        return self.head.task_features(self.extract_layers(pixels))

    def forward(self, pack, checkpoint_views=True):
        """Return normalized total/dimension scores, each in [0,1]."""
        features = []
        for pixels in pack["pixels"].split(self.encoder_chunk):
            if self.training and torch.is_grad_enabled() and checkpoint_views:
                x = checkpoint(self.encode_views, pixels, use_reentrant=False, preserve_rng_state=True)
            else:
                x = self.encode_views(pixels)
            features.append(x)
        tasks = torch.cat(features)
        fused = tasks.new_zeros(pack["batch_size"], 4, 128).index_add(
            0, pack["image_indices"], tasks * pack["view_weights"][:, None, None])
        return self.head.scores(fused)

    def adapted_state(self):
        trainable = {name for name, p in self.named_parameters() if p.requires_grad}
        return {name: value.detach().cpu().clone() for name, value in self.state_dict().items()
                if name.startswith("head.") or name in trainable}
