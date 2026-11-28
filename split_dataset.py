"""Split a flat dataset (root/<class>/*.jpg|bmp|png) into data/train|val|test (70/15/15), stratified per class.

    python split_dataset.py --src raw/NEU-CLS --dst data
"""
import argparse
import random
import shutil
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--src", required=True)
ap.add_argument("--dst", default="data")
ap.add_argument("--seed", type=int, default=42)
a = ap.parse_args()

random.seed(a.seed)
exts = {".jpg", ".jpeg", ".png", ".bmp"}
for cls_dir in sorted(p for p in Path(a.src).iterdir() if p.is_dir()):
    files = sorted(f for f in cls_dir.iterdir() if f.suffix.lower() in exts)
    random.shuffle(files)
    n = len(files)
    cuts = {"train": files[: int(0.7 * n)], "val": files[int(0.7 * n): int(0.85 * n)], "test": files[int(0.85 * n):]}
    for split, items in cuts.items():
        out = Path(a.dst) / split / cls_dir.name
        out.mkdir(parents=True, exist_ok=True)
        for f in items:
            shutil.copy2(f, out / f.name)
    print(cls_dir.name, {k: len(v) for k, v in cuts.items()})
