"""Summarize ten split metrics; standard deviation uses ddof=1."""
import argparse
import csv
from pathlib import Path
import json
import numpy as np

METRICS = ["global_plcc", "global_srcc", "within_plcc", "within_srcc", "selected_mean"]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results", required=True)
    args = p.parse_args()
    root = Path(args.results)
    rows, summaries = [], {}
    for teacher in ["qwen", "deepseek_flash", "gpt6_luna"]:
        values = []
        for split in range(10):
            f = root / teacher / f"split_{split:02d}" / "metrics.json"
            if not f.exists():
                continue
            r = json.loads(f.read_text())
            a = [r["global"]["plcc"], r["global"]["srcc"], r["within_plcc"], r["within_srcc"], r["selected_mean"]]
            values.append(a)
            rows.append({"teacher": teacher, "split": split, **dict(zip(METRICS, a))})
        if values:
            x = np.array(values)
            summaries[teacher] = {"splits": len(values), "mean": dict(zip(METRICS, x.mean(0).tolist())),
                "sample_std": dict(zip(METRICS, x.std(0, ddof=1).tolist())) if len(x) > 1 else None}
    with (root / "summary.csv").open("w") as h:
        writer = csv.DictWriter(h, fieldnames=["teacher", "split"] + METRICS)
        writer.writeheader(); writer.writerows(rows)
    (root / "summary.json").write_text(json.dumps(summaries, indent=2) + "\n")
    print(json.dumps(summaries, indent=2))


if __name__ == "__main__":
    main()
