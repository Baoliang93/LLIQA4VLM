"""Original total, masked dimension, within-group and batch objectives."""
import numpy as np
import torch
from torch.nn import functional as F
from scipy.stats import rankdata

from .third_party.fast_soft_sort.pytorch_ops import soft_rank


def soft_srcc_loss(prediction, target, lengths):
    if sum(lengths) != len(prediction):
        raise ValueError("List lengths must sum to the physical batch size")
    values = []
    for x, y in zip(prediction.split(lengths), target.split(lengths)):
        if len(x) < 3:
            continue
        ranks = rankdata(y.detach().cpu().numpy(), method="average")
        if np.std(ranks) < 1e-12:
            continue
        r = soft_rank(x.to("cpu").reshape(1, -1), regularization="l2",
                      regularization_strength=.01).flatten()
        truth = torch.as_tensor(ranks, dtype=r.dtype, device=r.device)
        r, truth = r - r.mean(), truth - truth.mean()
        rho = (r * truth).sum() / (r.norm().clamp_min(1e-4) * truth.norm())
        values.append((1 - rho).to(prediction.device))
    return torch.stack(values).mean() if values else prediction.sum() * 0


def quality_loss(prediction, dimensions, target, dimension_targets, lengths):
    main = F.smooth_l1_loss(prediction, target / 100, beta=.05)
    valid = torch.isfinite(dimension_targets)
    aux = F.smooth_l1_loss(dimensions[valid], dimension_targets[valid] / 100, beta=.05) if valid.any() else dimensions.sum() * 0
    group = soft_srcc_loss(prediction, target, lengths)
    batch = soft_srcc_loss(prediction, target, [len(prediction)])
    return main + .2 * aux + .2 * group + .2 * batch, {
        "main": main, "aux": aux, "group_soft_srcc": group, "batch_soft_srcc": batch}
