"""Read the raw Roboflow exports (YOLO format) in data/raw/."""

import csv
import re
from pathlib import Path

import numpy as np

from src.layout import boxes_to_text

RAW_DIR = Path("data/raw")
LABEL_FIXES = Path(__file__).with_name("label_fixes.csv")
FROZEN_SPLIT = Path(__file__).with_name("split.csv")

# Class n of the character dataset is the n-th character here. The dataset has no class for R.
CHAR_CLASSES = "123456789ABCDEFGHKLMNPSTUVXYZ0"


def list_images(source: str) -> dict[str, Path]:
    """Original file name (without Roboflow's '_jpg.rf.<hash>' suffix) -> image path."""
    paths = sorted((RAW_DIR / source).glob("*/images/*"))
    return {re.sub(r"_(jpg|jpeg|png)\.rf\..*", "", p.name, flags=re.IGNORECASE): p for p in paths}


def read_labels(image_path: Path) -> tuple[list[int], np.ndarray]:
    """Classes and boxes (x1, y1, x2, y2, relative to image size). Polygons become boxes."""
    label_path = image_path.parent.parent / "labels" / f"{image_path.stem}.txt"
    classes, boxes = [], []
    for line in label_path.read_text().splitlines():
        cls, *v = line.split()
        v = np.array(v, dtype=float)
        if len(v) == 4:  # cx, cy, w, h
            box = [v[0] - v[2] / 2, v[1] - v[3] / 2, v[0] + v[2] / 2, v[1] + v[3] / 2]
        else:  # x1, y1, x2, y2, x3, y3, ...
            box = [v[::2].min(), v[1::2].min(), v[::2].max(), v[1::2].max()]
        classes.append(int(cls))
        boxes.append(box)
    return classes, np.clip(np.array(boxes, dtype=float).reshape(-1, 4), 0, 1)


def read_frozen_split(task: str) -> dict[str, str]:
    """File name -> train/val/test. Everyone who rebuilds the data gets exactly the split of our reports.

    Without split.csv, prepare_det.py and make_rec_set.py make a new split.
    """
    if not FROZEN_SPLIT.exists():
        return {}
    with open(FROZEN_SPLIT, encoding="utf-8") as f:
        return {row["file"]: row["split"] for row in csv.DictReader(f) if row["task"] == task}


def read_char_texts() -> dict[str, tuple[str, Path]]:
    """Photo name -> (plate text, crop path) for the character dataset.

    Crops are named like '3xemay835'. The part after the first digits is the name of the full
    photo in the parking source ('xemay835'). label_fixes.csv holds corrections made by looking at the
    images; an empty text there means the plate cannot be read.
    """
    data_yaml = (RAW_DIR / "chars" / "data.yaml").read_text()
    names = re.findall(r"'(\d+)'", re.search(r"names: \[(.*)\]", data_yaml).group(1))
    texts = {}
    for name, path in list_images("chars").items():
        classes, boxes = read_labels(path)
        chars = [CHAR_CLASSES[int(names[c])] for c in classes]
        texts[re.sub(r"^\d+(?=[a-zA-Z])", "", name)] = (boxes_to_text(chars, boxes), path)
    with open(LABEL_FIXES, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            texts[row["name"]] = (row["text"], texts[row["name"]][1])
    return texts
