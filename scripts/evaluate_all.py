"""Evaluate all released teacher/split checkpoints on explicitly chosen GPUs."""
import argparse
import os
from pathlib import Path
import subprocess
import sys
import time


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", required=True)
    p.add_argument("--data-root", required=True)
    p.add_argument("--weights-root", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--splits-root", default="splits")
    p.add_argument("--gpus", type=int, nargs="+", required=True)
    p.add_argument("--teachers", nargs="+", default=["qwen", "deepseek_flash", "gpt6_luna"])
    args = p.parse_args()
    output, weights = Path(args.output), Path(args.weights_root)
    output.mkdir(parents=True, exist_ok=True)
    pending = [(t, s) for t in args.teachers for s in range(10)]
    active, failed = {}, []
    while pending or active:
        for gpu, (process, log, teacher, split) in list(active.items()):
            if process.poll() is None:
                continue
            log.close()
            if process.returncode:
                failed.append([teacher, split, process.returncode])
            del active[gpu]
        for gpu in args.gpus:
            if gpu in active or not pending:
                continue
            teacher, split = pending.pop(0)
            folder = output / teacher / f"split_{split:02d}"
            folder.mkdir(parents=True, exist_ok=True)
            log = (folder / "evaluate.log").open("w")
            cmd = [sys.executable, "-m", "lliqa4vlm.evaluate", "--manifest", args.manifest,
                "--split-file", str(Path(args.splits_root) / f"split_{split:02d}.json"),
                "--data-root", args.data_root, "--teacher", teacher,
                "--base-weights", str(weights / "base_visual.pt"),
                "--weights", str(weights / teacher / f"split_{split:02d}.pt"),
                "--output", str(folder), "--device", "cuda:0"]
            process = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT,
                env={**os.environ, "CUDA_VISIBLE_DEVICES": str(gpu), "OMP_NUM_THREADS": "2", "MKL_NUM_THREADS": "2"})
            active[gpu] = process, log, teacher, split
            print("START", teacher, split, "GPU", gpu, flush=True)
        time.sleep(1)
    if failed:
        raise SystemExit(f"Evaluation failed; inspect logs: {failed}")
    subprocess.run([sys.executable, "scripts/summarize.py", "--results", str(output)], check=True)


if __name__ == "__main__":
    main()
