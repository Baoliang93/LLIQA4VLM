"""Raw global correlations and mean within-input ten-candidate correlations."""
import numpy as np
from scipy.stats import pearsonr, spearmanr, rankdata

from .utils import METHODS, DIMENSIONS


def correlation(target, prediction):
    q, p = np.asarray(target).flatten(), np.asarray(prediction).flatten()
    if len(q) < 3 or q.std() < 1e-12 or p.std() < 1e-12:
        return {"n": len(q), "plcc": None, "srcc": None}
    return {"n": len(q), "plcc": float(pearsonr(q, p).statistic),
            "srcc": float(spearmanr(q, p).statistic)}


def within_correlation(q, p):
    valid = (q.std(1) > 1e-12) & (p.std(1) > 1e-12)
    a, c = q[valid] - q[valid].mean(1, keepdims=True), p[valid] - p[valid].mean(1, keepdims=True)
    return float(((a * c).sum(1) / np.sqrt((a * a).sum(1) * (c * c).sum(1))).mean()) if valid.any() else None


def quality_metrics(data, role, prediction, dimensions=None):
    ids = data.groups[role]
    q = data.y[ids]
    p = np.asarray(prediction).reshape(q.shape)
    selected = q[np.arange(len(q)), p.argmax(1)]
    oracle = q.max(1)
    regret = oracle - selected
    fixed = int(data.y[data.groups["train"]].mean(0).argmax())
    unique = (np.abs(q - oracle[:, None]) <= 1e-8).sum(1) < 10
    result = {"n": len(q), "selected_mean": float(selected.mean()), "oracle_mean": float(oracle.mean()),
              "regret": float(regret.mean()), "best_fixed_train_method": METHODS[fixed],
              "best_fixed_mean": float(q[:, fixed].mean()), "gain_vs_fixed": float((selected - q[:, fixed]).mean()),
              "random_expected_mean": float(q.mean()),
              "top1_accuracy_excluding_allties": float((regret[unique] <= 1e-8).mean()) if unique.any() else None,
              "near_best_1": float((regret <= 1).mean()), "near_best_5": float((regret <= 5).mean()),
              "within_plcc": within_correlation(q, p),
              "within_srcc": within_correlation(rankdata(q, axis=1), rankdata(p, axis=1)),
              "global": correlation(q, p), "mae": float(abs(q - p).mean()),
              "rmse": float(np.sqrt(np.mean((q - p)**2)))}
    if dimensions is not None:
        truth, d = data.dim[ids.flatten()], np.asarray(dimensions)
        result["dimensions"] = {}
        for k, name in enumerate(DIMENSIONS):
            valid = np.isfinite(truth[:, k])
            result["dimensions"][name] = {"valid": int(valid.sum()), "coverage": float(valid.mean()),
                "correlation": correlation(truth[valid, k], d[valid, k]),
                "mae": float(abs(truth[valid, k] - d[valid, k]).mean()) if valid.any() else None}
    return result
