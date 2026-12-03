"""Fresh RGB inference and held-out evaluation of a released checkpoint."""
import argparse
from pathlib import Path
import time

import numpy as np
import torch

from .checkpoint import load_model
from .data import QualityData
from .metrics import quality_metrics
from .utils import TEACHERS, configure_runtime, save_json, sha256


@torch.no_grad()
def evaluate(model, data, role="test", image_batch=32, progress=None):
    model.eval()
    previous_step = data.training_step
    data.training_step = None
    ids = data.groups[role].flatten()
    out, sub = [], []
    try:
        for at in range(0, len(ids), image_batch):
            p, d = model(data.pixels_for(ids[at:at + image_batch]))
            out.extend((p * 100).cpu().tolist())
            sub.extend((d * 100).cpu().tolist())
            if progress is not None:
                progress(min(at + image_batch, len(ids)), len(ids))
    finally:
        data.training_step = previous_step
    p, d = np.array(out), np.array(sub)
    if not np.isfinite(p).all() or not np.isfinite(d).all():
        raise ValueError("Nonfinite model outputs")
    return quality_metrics(data, role, p, d), p, d


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--split-file", required=True)
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--teacher", required=True, choices=TEACHERS)
    parser.add_argument("--base-weights", required=True)
    parser.add_argument("--weights", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--role", choices=["train", "validation", "test"], default="test")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--encoder-chunk", type=int, default=128)
    parser.add_argument("--image-batch", type=int, default=32)
    args = parser.parse_args()
    configure_runtime()
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    tic = time.time()
    data = QualityData(args.manifest, args.split_file, args.data_root, args.teacher, args.device)
    model = load_model(args.base_weights, args.weights, args.device, args.encoder_chunk)
    if model.teacher_name != args.teacher or model.split_index != data.split:
        raise ValueError("Checkpoint teacher/split does not match the requested evaluation")
    result, p, d = evaluate(model, data, args.role, args.image_batch,
        lambda completed, total: save_json(output / "status.json", {"completed": completed, "total": total}))
    ids = data.groups[args.role].flatten()
    np.savez_compressed(output / "predictions.npz", row_indices=data.original_indices(ids),
        utility=p, target=data.y[ids], dimension_predictions=d, dimension_targets=data.dim[ids])
    save_json(output / "metrics.json", result)
    save_json(output / "evaluation.json", {"teacher": args.teacher, "split": data.split, "role": args.role,
        "weights_sha256": sha256(args.weights), "base_sha256": sha256(args.base_weights),
        "manifest_sha256": sha256(args.manifest), "split_sha256": sha256(args.split_file),
        "seconds": time.time() - tic, "image_batch": args.image_batch,
        "encoder_chunk": args.encoder_chunk, "fresh_rgb_inference": True})
    data.close()
    print(result["global"], "within SRCC", result["within_srcc"], flush=True)


if __name__ == "__main__":
    main()
