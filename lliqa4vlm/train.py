"""Train the released complete model on one teacher and immutable scene split."""
import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch

from .checkpoint import load_model
from .data import QualityData
from .evaluate import evaluate
from .losses import quality_loss
from .utils import TEACHERS, configure_runtime, read_json, save_checkpoint, save_json, sha256


def train(args):
    configure_runtime()
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    if (output / "fit_results.json").exists():
        completed = read_json(output / "fit_results.json")
        expected = {"teacher": args.teacher, "split": read_json(args.split_file)["index"],
                    "base_sha256": sha256(args.base_weights),
                    "manifest_sha256": sha256(args.manifest), "split_sha256": sha256(args.split_file)}
        if any(completed.get(k) != v for k, v in expected.items()):
            raise ValueError("Completed output belongs to a different experiment")
        if sha256(output / "best.pt") != completed["best_sha256"]:
            raise ValueError("Completed best checkpoint SHA256 mismatch")
        print("Training already complete; selected checkpoint verified.", flush=True)
        return
    data = QualityData(args.manifest, args.split_file, args.data_root, args.teacher, args.device)
    model = load_model(args.base_weights, device=args.device, encoder_chunk=args.encoder_chunk)
    opt = torch.optim.AdamW([
        {"params": [p for p in model.visual.parameters() if p.requires_grad], "lr": 1e-4},
        {"params": model.head.parameters(), "lr": 1e-4}], weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 1000)
    identity = {"teacher": args.teacher, "split": data.split, "base_sha256": sha256(args.base_weights),
                "manifest_sha256": sha256(args.manifest), "split_sha256": sha256(args.split_file)}
    save_json(output / "protocol.json", {**identity, "physical_batch": 128,
        "loss_weights": [1, .2, .2, .2], "max_steps": 1000, "minimum_steps": 128,
        "validation_steps": 24, "patience": 8, "selection": "validation global hard SRCC",
        "encoder_chunk": args.encoder_chunk})
    first, best, best_step, stale, elapsed = 0, -float("inf"), 0, 0, 0.
    tic = time.time()

    def weights(step):
        return {"format": "lliqa4vlm-adapted-v1", **identity,
                "adapted": model.adapted_state(), "step": step,
                "best_step": best_step, "validation_global_srcc": best}

    def training_checkpoint(step):
        return {"weights": weights(step), "optimizer": opt.state_dict(),
                "scheduler": scheduler.state_dict(), "step": step, "best": best,
                "best_step": best_step, "stale": stale, "elapsed": elapsed + time.time() - tic,
                "rng": torch.get_rng_state(), "cuda_rng": torch.cuda.get_rng_state(args.device)}

    if (output / "last.pt").exists():
        z = torch.load(output / "last.pt", map_location="cpu", weights_only=True)
        if any(z["weights"].get(k) != v for k, v in identity.items()):
            raise ValueError("Resume checkpoint belongs to a different experiment")
        model.load_state_dict(z["weights"]["adapted"], strict=False)
        opt.load_state_dict(z["optimizer"])
        scheduler.load_state_dict(z["scheduler"])
        first, best, best_step, stale, elapsed = z["step"], z["best"], z["best_step"], z["stale"], z["elapsed"]
        torch.set_rng_state(z["rng"])
        torch.cuda.set_rng_state(z["cuda_rng"], args.device)
    else:
        result, _, _ = evaluate(model, data, "validation")
        best = result["global"]["srcc"]
        save_json(output / "validation_000000.json", result)
        save_checkpoint(output / "best.pt", weights(0))
    done, history = first, []
    for step in range(first, 1000):
        ids, lengths = data.batch(step)
        model.train()
        opt.zero_grad(set_to_none=True)
        p, d = model(data.pixels_for(ids))
        target = torch.tensor(data.y[ids], device=args.device, dtype=torch.float32)
        dimensions = torch.tensor(data.dim[ids], device=args.device, dtype=torch.float32)
        loss, parts = quality_loss(p, d, target, dimensions, lengths)
        if not torch.isfinite(loss):
            raise ValueError("Nonfinite training loss")
        loss.backward()
        if not any(p.grad is not None and p.grad.norm() > 0 for p in model.visual.parameters() if p.requires_grad):
            raise RuntimeError("LoRA receives no gradient")
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 5, error_if_nonfinite=True)
        opt.step()
        opt.zero_grad(set_to_none=True)
        scheduler.step()
        done = step + 1
        history.append({"joint": float(loss.detach()), "gradient_norm": float(norm),
                        **{k: float(v.detach()) for k, v in parts.items()}})
        save_json(output / "status.json", {"stage": "training", "step": done, "best_step": best_step})
        if done % 24 == 0 or done == 1000:
            result, _, _ = evaluate(model, data, "validation")
            save_json(output / f"validation_{done:06d}.json", result)
            if result["global"]["srcc"] > best + 1e-10:
                best, best_step, stale = result["global"]["srcc"], done, 0
                save_checkpoint(output / "best.pt", weights(done))
            else:
                stale += 1
            save_checkpoint(output / "last.pt", training_checkpoint(done))
            record = {"step": done, "best_step": best_step, "stale": stale,
                      "seconds": elapsed + time.time() - tic, "validation": result,
                      "train": {k: float(np.mean([x[k] for x in history])) for k in history[0]}}
            with (output / "training.jsonl").open("a") as handle:
                handle.write(json.dumps(record) + "\n")
            history = []
            print("VAL", args.teacher, data.split, done, result["global"], flush=True)
            if done >= 128 and stale >= 8:
                break
    save_checkpoint(output / "final.pt", weights(done))
    save_json(output / "fit_results.json", {**identity, "steps": done, "best_step": best_step,
        "validation_global_srcc": best, "best_sha256": sha256(output / "best.pt"),
        "seconds": elapsed + time.time() - tic})
    data.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--split-file", required=True)
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--teacher", required=True, choices=TEACHERS)
    parser.add_argument("--base-weights", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--encoder-chunk", type=int, default=128)
    train(parser.parse_args())


if __name__ == "__main__":
    main()
