"""Build the plate detection dataset: select, clean, dedupe, split.

Usage: python -m src.data.prepare_det
Writes data/det/{images,labels}/{train,val,test}/, data/det/index.csv and reports/data_det.json.
"""

import csv
import json
import random
import re
import shutil
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

from src.charset import is_plate
from src.data.sources import list_images, read_char_texts, read_frozen_split, read_labels
from src.pipeline import PPOcr
from src.preprocess import crop_box

OUT_DIR = Path("data/det")
OCR_CACHE = Path("data/parking_ocr.json")
SEED = 42
SHARES = {"test": 0.15, "val": 0.15}  # the rest is train
MIN_BOX = 0.005  # smallest allowed box side, relative to the image (about 3 px at 640)
MAX_DUPLICATE_DISTANCE = 10  # of 256 hash bits; different plates are at least ~18 apart

# Only original photos. The parking source also has generated copies (CarLongPlateGen*, crop*, rotate*, ...),
# and the city source has cropped copies of the parking photos (greenpack_*, carlong_*).
KEEP = {
    "parking": re.compile(r"(CarLongPlate|xemay|xemayBigPlate|quandoi|ngoaigiao)\d+"),
    "city": re.compile(r"(Tgmt|Dieu|Hung)_\d+"),
    "street": re.compile(r".*"),
}


def dhash(image: np.ndarray) -> np.ndarray:
    """256-bit difference hash: is each pixel of a 17x16 thumbnail brighter than its left neighbour?"""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    small = cv2.resize(gray, (17, 16), interpolation=cv2.INTER_AREA)
    return (small[:, 1:] > small[:, :-1]).ravel()


def clean_boxes(boxes: np.ndarray) -> np.ndarray:
    sides = boxes[:, 2:] - boxes[:, :2]
    return boxes[(sides >= MIN_BOX).all(axis=1)]


def parking_texts(photos: dict[str, Path]) -> dict[str, str]:
    """Plate text per parking photo, used only to keep photos of one vehicle in the same split.

    Labelled text where available, otherwise the PP-OCR reading (not used as a label anywhere).
    """
    labelled = {name: text for name, (text, _) in read_char_texts().items() if is_plate(text)}
    ocr_texts = json.loads(OCR_CACHE.read_text()) if OCR_CACHE.exists() else {}
    missing = [n for n in photos if n not in labelled and n not in ocr_texts]
    if missing:
        ocr = PPOcr()
        for name in missing:
            image = cv2.imread(str(photos[name]))
            h, w = image.shape[:2]
            boxes = read_labels(photos[name])[1] * [w, h, w, h]
            ocr_texts[name] = ocr.read_line(crop_box(image, boxes[0]))[0] if len(boxes) == 1 else ""
        OCR_CACHE.write_text(json.dumps(ocr_texts))
    return labelled | {n: t for n, t in ocr_texts.items() if is_plate(t)}


def group_name(source: str, name: str, texts: dict[str, str]) -> str:
    """Photos in the same group always go to the same split."""
    if source == "parking":
        return texts.get(name, name)
    prefix, number = re.fullmatch(r"(.*?)(\d+)", name).groups()
    if "frm" in prefix:  # video frames: one group per video
        return prefix
    return f"{prefix}{int(number) // 20}"  # neighbouring shots often show the same vehicle


def assign_splits(records: list[dict]) -> None:
    """Split whole groups at random, per source, until each split has its share of images."""
    rng = random.Random(SEED)
    for source in KEEP:
        groups = defaultdict(list)
        for record in records:
            if record["source"] == source:
                groups[record["group"]].append(record)
        order = sorted(groups)
        rng.shuffle(order)
        total = sum(len(g) for g in groups.values())
        filled = Counter()
        for group in order:
            split = next((s for s, share in SHARES.items() if filled[s] < share * total), "train")
            filled[split] += len(groups[group])
            for record in groups[group]:
                record["split"] = split


def file_stem(record: dict) -> str:
    return f"{record['source']}_{record['name'].strip('-')}"


def main() -> None:
    frozen = read_frozen_split("det")
    log = defaultdict(Counter)
    records, hashes = [], []
    for source, pattern in KEEP.items():
        photos = list_images(source)
        log["downloaded"][source] = len(photos)
        photos = {n: p for n, p in photos.items() if pattern.fullmatch(n)}
        log["not_original"][source] = log["downloaded"][source] - len(photos)
        texts = parking_texts(photos) if source == "parking" and not frozen else {}
        for name, path in photos.items():
            image = cv2.imread(str(path))
            labels = read_labels(path)[1]
            boxes = clean_boxes(labels)
            log["boxes_dropped"][source] += len(labels) - len(boxes)
            if len(labels) and not len(boxes):
                log["all_boxes_bad"][source] += 1
                continue
            image_hash = dhash(image)
            if hashes and (np.array(hashes) != image_hash).sum(axis=1).min() <= MAX_DUPLICATE_DISTANCE:
                log["duplicates"][source] += 1
                continue
            hashes.append(image_hash)
            h, w = image.shape[:2]
            records.append({"name": name, "source": source, "group": group_name(source, name, texts)})
            records[-1] |= {"width": w, "height": h, "boxes": boxes, "path": path}
    if frozen:
        for record in records:
            record["split"] = frozen[file_stem(record)]
    else:
        assign_splits(records)

    if OUT_DIR.exists():
        shutil.rmtree(OUT_DIR)
    for split in ("train", "val", "test"):
        (OUT_DIR / "images" / split).mkdir(parents=True)
        (OUT_DIR / "labels" / split).mkdir(parents=True)
    with open(OUT_DIR / "index.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["file", "split", "source", "name", "group", "width", "height", "plates"])
        for r in records:
            stem = file_stem(r)
            shutil.copy(r["path"], OUT_DIR / "images" / r["split"] / f"{stem}.jpg")
            centre, size = (r["boxes"][:, :2] + r["boxes"][:, 2:]) / 2, r["boxes"][:, 2:] - r["boxes"][:, :2]
            lines = [f"0 {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}" for cx, cy, w, h in np.hstack([centre, size])]
            (OUT_DIR / "labels" / r["split"] / f"{stem}.txt").write_text("\n".join(lines))
            writer.writerow(
                [stem, r["split"], r["source"], r["name"], r["group"], r["width"], r["height"], len(lines)]
            )

    summary = {"seed": SEED, "cleaning": {step: dict(counts) for step, counts in log.items()}, "splits": {}}
    for split in ("train", "val", "test"):
        part = [r for r in records if r["split"] == split]
        summary["splits"][split] = {
            "images": len(part),
            "plates": sum(len(r["boxes"]) for r in part),
            "images_without_plate": sum(len(r["boxes"]) == 0 for r in part),
            "by_source": dict(Counter(r["source"] for r in part)),
        }
    Path("reports").mkdir(exist_ok=True)
    Path("reports/data_det.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
