"""Build the plate text recognition dataset. Run prepare_det.py first: both tasks share one split.

Usage: python -m src.data.make_rec_set
Writes data/rec/images/, data/rec/{train,val,test}.csv, data/e2e_test.csv and reports/data_rec.json.
"""

import csv
import json
import random
import shutil
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

from src.charset import is_plate, normalize
from src.data.prepare_det import OUT_DIR as DET_DIR
from src.data.prepare_det import SEED, SHARES
from src.data.sources import list_images, read_char_texts, read_frozen_split, read_labels
from src.data.synth_plates import draw_plate
from src.layout import group_rows
from src.preprocess import crop_box, is_two_row

OUT_DIR = Path("data/rec")
SYNTHETIC = 6000
# Width / height of the text area, to undo the 640x640 stretch of the "ndata" crops.
TEXT_RATIO = {1: 4.6, 2: 1.45}


def crop_from_photo(photo: Path) -> np.ndarray | None:
    """Cut the plate out of a parking photo. Skips photos with several plates (unclear which is labelled)."""
    image = cv2.imread(str(photo))
    h, w = image.shape[:2]
    boxes = read_labels(photo)[1] * [w, h, w, h]
    return crop_box(image, boxes[0]) if len(boxes) == 1 else None


def unstretch_crop(path: Path, rows: int) -> np.ndarray:
    """Cut the text area (with a margin) out of a stretched crop and restore a realistic aspect ratio."""
    image = cv2.imread(str(path))
    h, w = image.shape[:2]
    boxes = read_labels(path)[1] * [w, h, w, h]
    text_area = (*boxes[:, :2].min(axis=0), *boxes[:, 2:].max(axis=0))
    crop = crop_box(image, text_area, pad=0.08)
    height = 64 * rows
    return cv2.resize(crop, (round(height * TEXT_RATIO[rows]), height), interpolation=cv2.INTER_AREA)


def main() -> None:
    with open(DET_DIR / "index.csv", encoding="utf-8") as f:
        index = list(csv.DictReader(f))
    split_of = {r["group"]: r["split"] for r in index if r["source"] == "parking"}
    det_file = {r["name"]: f"{r['split']}/{r['file']}.jpg" for r in index if r["source"] == "parking"}

    photos = list_images("parking")
    labels = {n: v for n, v in read_char_texts().items() if n in photos or n.startswith("ndata")}
    valid = {n: v for n, v in labels.items() if is_plate(v[0])}
    skipped = Counter(invalid_or_unreadable_text=len(labels) - len(valid))

    rng = random.Random(SEED)
    split_by_name = read_frozen_split("rec")
    if not split_by_name:
        # Plates seen only as crops (ndata) have no split yet. Whole plates, not images, are assigned.
        new_texts = sorted({text for text, _ in valid.values()} - set(split_of))
        rng.shuffle(new_texts)
        n_test, n_val = (round(SHARES[s] * len(new_texts)) for s in ("test", "val"))
        for i, text in enumerate(new_texts):
            split_of[text] = "test" if i < n_test else "val" if i < n_test + n_val else "train"
        split_by_name = {name: split_of[text] for name, (text, _) in valid.items()}

    if OUT_DIR.exists():
        shutil.rmtree(OUT_DIR)
    (OUT_DIR / "images").mkdir(parents=True)
    records = defaultdict(list)
    e2e, rule_ok = [], []

    def save(name: str, crop: np.ndarray, text: str, split: str, source: str, rows: int) -> None:
        cv2.imwrite(str(OUT_DIR / "images" / f"{name}.png"), crop)
        records[split].append({"file": f"{name}.png", "text": text, "source": source, "rows": rows})

    for name, (text, path) in valid.items():
        boxes = read_labels(path)[1]
        rows = min(2, len(group_rows(boxes)))
        if name in photos:
            crop = crop_from_photo(photos[name])
            if crop is None:
                skipped["several_plates"] += 1
                continue
            rule_ok.append(is_two_row(crop) == (rows == 2))
            save(name, crop, text, split_by_name[name], "parking", rows)
            if split_by_name[name] == "test" and name in det_file:
                e2e.append([det_file[name], text, rows])
        elif len(boxes) < len(text) - 1:
            skipped["boxes_missing"] += 1
        else:
            save(name, unstretch_crop(path, rows), text, split_by_name[name], "crops", rows)

    for i in range(SYNTHETIC):
        crop, text, rows = draw_plate(rng)
        save(f"synth{i}", crop, normalize(text), "train", "synthetic", rows)

    summary = {
        "skipped": dict(skipped),
        "two_row_rule_accuracy": round(float(np.mean(rule_ok)), 4),
        "splits": {},
    }
    for split in ("train", "val", "test"):
        rows = records[split]
        with open(OUT_DIR / f"{split}.csv", "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, ["file", "text", "source", "rows"])
            writer.writeheader()
            writer.writerows(rows)
        real = [r for r in rows if r["source"] != "synthetic"]
        summary["splits"][split] = {
            "images": len(rows),
            "by_source": dict(Counter(r["source"] for r in rows)),
            "real_by_rows": dict(Counter(r["rows"] for r in real)),
            "real_unique_plates": len({r["text"] for r in real}),
            "real_letters": dict(sorted(Counter(c for r in real for c in r["text"] if c.isalpha()).items())),
        }
    with open("data/e2e_test.csv", "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows([["image", "text", "rows"], *e2e])
    summary["e2e_test_photos"] = len(e2e)
    Path("reports/data_rec.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
