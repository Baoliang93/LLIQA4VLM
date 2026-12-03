"""Portable enhanced-image manifest, immutable scene splits and list sampler."""
from concurrent.futures import ThreadPoolExecutor
from collections import defaultdict
from pathlib import Path
import hashlib
import io
import json

import numpy as np
from PIL import Image

from .utils import METHODS, TEACHERS, read_json
from .views import image_views, pack_views


class QualityData:
    def __init__(self, manifest, split_file, data_root, teacher, device="cuda", workers=4):
        if teacher not in TEACHERS:
            raise ValueError(f"Unknown teacher: {teacher}")
        self.items = [json.loads(line) for line in Path(manifest).read_text().splitlines() if line.strip()]
        self.split_config = read_json(split_file)
        self.split = self.split_config["index"]
        self.data_root, self.teacher, self.device = Path(data_root), teacher, device
        self.y = np.array([x["scores"][teacher]["total"] for x in self.items], dtype=np.float64)
        self.dim = np.array([[np.nan if v is None else v for v in x["scores"][teacher]["dimensions"]]
                             for x in self.items], dtype=np.float64)
        scene_roles = self.split_config["scene_roles"]
        self.roles = np.array([scene_roles[x["scene_id"]] for x in self.items])
        self.groups = {role: [] for role in ("train", "validation", "test")}
        grouped = defaultdict(list)
        for i, x in enumerate(self.items):
            grouped[x["sample_id"]].append(i)
        for _, ids in sorted(grouped.items()):
            ids = sorted(ids, key=lambda i: METHODS.index(self.items[i]["method"]))
            if len(ids) != 10 or len({self.items[i]["method"] for i in ids}) != 10:
                raise ValueError("Each input must have the same ten distinct enhancement candidates")
            if len(set(self.roles[ids])) != 1:
                raise ValueError("A candidate group crosses splits")
            self.groups[self.roles[ids[0]]].append(ids)
        self.groups = {role: np.array(ids, dtype=int) for role, ids in self.groups.items()}
        scenes = [{self.items[int(i)]["scene_id"] for i in gs.flatten()} for gs in self.groups.values()]
        if any(scenes[i] & scenes[j] for i in range(3) for j in range(i + 1, 3)):
            raise ValueError("Scene leakage")
        self.pool = ThreadPoolExecutor(max_workers=workers)
        self.training_step = None

    def batch(self, step, count=128):
        if count != 128:
            raise ValueError("The released training recipe uses physical batch128")
        self.training_step = int(step)
        rng = np.random.default_rng(20261021 + self.split + step)
        ng = max(2, round(count / 8))
        for _ in range(10000):
            lengths = rng.integers(6, 11, size=ng).tolist()
            if sum(lengths) == count:
                break
        else:
            raise RuntimeError("Exact-batch list sampling failed")
        groups = rng.choice(len(self.groups["train"]), ng, replace=False)
        ids = np.concatenate([self.groups["train"][g][rng.choice(10, n, replace=False)]
                              for g, n in zip(groups, lengths)])
        if not (self.roles[ids] == "train").all():
            raise RuntimeError("Non-training sample selected")
        return ids, lengths

    def _views(self, i):
        row = self.items[int(i)]
        raw = (self.data_root / row["image"]).read_bytes()
        if hashlib.sha256(raw).hexdigest() != row["image_sha256"]:
            raise ValueError(f"Image SHA256 mismatch: {row['image']}")
        step = self.training_step if self.roles[int(i)] == "train" else None
        with Image.open(io.BytesIO(raw)) as image:
            return image_views(image, self.split, row["sample_id"], step)

    def pixels_for(self, ids):
        return pack_views(list(self.pool.map(self._views, map(int, np.asarray(ids).flatten()))), self.device)

    def original_indices(self, ids):
        return np.array([self.items[int(i)]["row_index"] for i in np.asarray(ids).flatten()])

    def close(self):
        self.pool.shutdown()
