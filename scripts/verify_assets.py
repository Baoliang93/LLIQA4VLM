"""Verify the downloaded common base, all30 weights and annotation manifest."""
import argparse
import hashlib
import json
from pathlib import Path


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(8 * 1024**2), b""):
            h.update(block)
    return h.hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", help="Extracted release asset root containing weights/")
    p.add_argument("--manifest", default="checkpoints/manifest.json")
    p.add_argument("--annotations", default="annotations/samples.jsonl",
                   help="Annotation manifest committed in this repository")
    args = p.parse_args()
    manifest = json.loads(Path(args.manifest).read_text())
    annotation = Path(args.annotations)
    if sha256(annotation) != manifest["manifest"]["sha256"]:
        raise SystemExit(f"Annotation SHA256 mismatch: {annotation}")
    print("OK", annotation)
    entries = [manifest["base"]] + manifest["checkpoints"]
    for x in entries:
        path = Path(args.root) / x["file"]
        if sha256(path) != x["sha256"]:
            raise SystemExit(f"SHA256 mismatch: {path}")
        print("OK", x["file"])


if __name__ == "__main__":
    main()
