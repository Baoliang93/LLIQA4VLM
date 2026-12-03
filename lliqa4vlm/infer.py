"""Predict a total score and four auxiliary dimensions from enhanced RGB."""
import argparse
import json
from PIL import Image
import torch

from .checkpoint import load_model
from .views import image_views, pack_views
from .utils import DIMENSIONS, configure_runtime


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image")
    parser.add_argument("--base-weights", required=True)
    parser.add_argument("--weights", required=True)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    configure_runtime()
    model = load_model(args.base_weights, args.weights, args.device).eval()
    with Image.open(args.image) as image:
        pack = pack_views([image_views(image)], args.device)
    with torch.no_grad():
        total, dimensions = model(pack)
    print(json.dumps({"teacher": model.teacher_name, "split": model.split_index,
                      "score": float(total[0] * 100),
                      "dimensions": dict(zip(DIMENSIONS, (dimensions[0] * 100).cpu().tolist()))}, indent=2))


if __name__ == "__main__":
    main()
