"""Verify the downloaded common base, all30 weights and annotation manifest."""
import argparse
from pathlib import Path
from lliqa4vlm.utils import read_json, sha256


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", help="Extracted release asset root containing weights/")
    p.add_argument("--manifest", default="checkpoints/manifest.json")
    p.add_argument("--annotations", default="annotations/samples.jsonl",
                   help="Annotation manifest committed in this repository")
    args = p.parse_args()
    manifest = read_json(args.manifest)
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
