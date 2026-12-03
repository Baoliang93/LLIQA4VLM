"""Verify committed annotation files with the Python standard library only."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8 * 1024**2), b""):
            h.update(block)
    return h.hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("annotations"))
    args = p.parse_args()
    checks = json.loads((args.root / "checksums.json").read_text())
    for name, expected in checks["files"].items():
        path = args.root / name
        if path.stat().st_size != expected["bytes"] or digest(path) != expected["sha256"]:
            raise SystemExit(f"Checksum mismatch: {path}")
    rows = [json.loads(s) for s in (args.root / "samples.jsonl").read_text().splitlines()]
    assert len(rows) == 18040 and len({r["sample_id"] for r in rows}) == 1804
    for row in rows:
        for label in row["scores"].values():
            pairs = [(v, w) for v, w in zip(label["dimensions"], [.4, .2, .2, .2]) if v is not None]
            reconstructed = sum(v * w for v, w in pairs) / sum(w for _, w in pairs)
            assert abs(reconstructed - label["total"]) < 1e-6
    for teacher in ("qwen", "deepseek_flash", "gpt6_luna"):
        for name, expected_count in [("captions", 19844), ("scores", 18040)]:
            with gzip.open(args.root / "raw" / teacher / (name + ".jsonl.gz"), "rt", encoding="utf-8") as f:
                count = sum(1 for line in f if json.loads(line))
            assert count == expected_count, (teacher, name, count)
    print("Verified all annotation hashes, counts, and 54,120 teacher targets.")


if __name__ == "__main__":
    main()
