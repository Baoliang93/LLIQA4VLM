"""Exact whole-image + three-scale RGB view recipe."""
import hashlib
import math

import numpy as np
from PIL import Image
import torch
from torchvision import transforms
from torchvision.transforms import InterpolationMode

SIZE = 256
TRAIN_COUNTS = (6, 5, 1)
SCALE_WEIGHTS = np.array(TRAIN_COUNTS, dtype=float) / sum(TRAIN_COUNTS) * .5
GLOBAL_TRANSFORM = transforms.Compose([
    transforms.Resize((SIZE, SIZE), interpolation=InterpolationMode.BICUBIC, antialias=True),
    transforms.ToTensor(), transforms.Normalize([.5] * 3, [.5] * 3)])


def scale_shapes(width, height):
    short = min(width, height)
    if short < SIZE:
        raise ValueError("The released recipe requires both image dimensions >=256")
    return [(round(width * edge / short), round(height * edge / short))
            for edge in [short, round((short + SIZE) / 2), SIZE]]


def grid_boxes(width, height):
    axes = []
    for length in (width, height):
        span = length - SIZE
        count = max(1, math.ceil(span / (SIZE / 2)) + 1)
        axes.append([round(value) for value in np.linspace(0, span, count)])
    return [(x, y, x + SIZE, y + SIZE) for y in axes[1] for x in axes[0]]


def crop_plan(width, height, split, sample_id, step=None):
    plans = []
    for scale, ((w, h), count) in enumerate(zip(scale_shapes(width, height), TRAIN_COUNTS)):
        if step is None:
            boxes = grid_boxes(w, h)
        else:
            digest = hashlib.sha256(f"20261021:{split}:{step}:{sample_id}:{scale}".encode()).digest()
            rng = np.random.default_rng(int.from_bytes(digest[:8], "little"))
            boxes = []
            for _ in range(count):
                x, y = int(rng.integers(w - SIZE + 1)), int(rng.integers(h - SIZE + 1))
                boxes.append((x, y, x + SIZE, y + SIZE))
        plans.append({"shape_wh": (w, h), "boxes_xyxy": boxes,
                      "scale_weight": float(SCALE_WEIGHTS[scale])})
    return plans


def image_views(image, split=0, sample_id="inference", step=None):
    image = image.convert("RGB")
    global_pixels = GLOBAL_TRANSFORM(image).numpy()
    unique = {}
    for scale in crop_plan(*image.size, split, sample_id, step):
        shape, boxes = scale["shape_wh"], scale["boxes_xyxy"]
        weight = scale["scale_weight"] / len(boxes)
        for box in boxes:
            key = ("global",) if shape == (SIZE, SIZE) and box == (0, 0, SIZE, SIZE) else (shape, box)
            unique[key] = unique.get(key, 0.) + weight
    global_weight = .5 + unique.pop(("global",), 0.)
    locals_, weights, resized = [], [], {}
    for (shape, box), weight in unique.items():
        if shape not in resized:
            resized[shape] = image if shape == image.size else image.resize(shape, Image.Resampling.BICUBIC)
        locals_.append(np.asarray(resized[shape].crop(box), dtype=np.uint8))
        weights.append(weight)
    local_pixels = np.stack(locals_).transpose(0, 3, 1, 2).copy() if locals_ else np.empty((0, 3, SIZE, SIZE), np.uint8)
    if abs(global_weight + sum(weights) - 1) > 1e-12:
        raise RuntimeError("View weights must sum to one")
    return global_pixels, local_pixels, weights, global_weight


def pack_views(results, device):
    """All global views first, then local views grouped by image, as trained."""
    n = len(results)
    if n == 0:
        raise ValueError("Empty image batch")
    global_pixels = torch.from_numpy(np.stack([x[0] for x in results])).to(device)
    local = np.concatenate([x[1] for x in results])
    local_pixels = torch.from_numpy(local).to(device).float().div_(127.5).sub_(1.)
    owners = np.concatenate([np.full(len(x[2]), i, dtype=np.int64) for i, x in enumerate(results)])
    return {"pixels": torch.cat([global_pixels, local_pixels]),
            "image_indices": torch.from_numpy(np.r_[np.arange(n), owners]).to(device),
            "view_weights": torch.tensor([x[3] for x in results] + [w for x in results for w in x[2]],
                                         device=device, dtype=torch.float32),
            "batch_size": n}
