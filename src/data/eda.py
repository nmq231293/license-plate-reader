"""Figures about the prepared datasets.

Usage: python -m src.data.eda     (writes reports/eda/*.png and reports/eda/eda.json)
"""

import csv
import json
import random
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

from src.data.prepare_det import OUT_DIR as DET_DIR
from src.plots import SERIES, plt
from src.preprocess import prepare_crop

REC_DIR = Path("data/rec")
OUT_DIR = Path("reports/eda")
SPLITS = ("train", "val", "test")
SOURCES = {"parking": "Parking lot", "city": "City", "street": "Street"}


def read_csv(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def split_counts(index: list[dict]) -> None:
    fig, ax = plt.subplots(figsize=(6, 3.6))
    bottom = np.zeros(len(SPLITS))
    for (source, label), colour in zip(SOURCES.items(), SERIES, strict=True):
        counts = np.array([sum(r["split"] == s and r["source"] == source for r in index) for s in SPLITS])
        ax.bar(
            SPLITS, counts, 0.55, bottom=bottom, color=colour, label=label, edgecolor="white", linewidth=1.5
        )
        bottom += counts
    for x, total in enumerate(bottom):
        ax.text(x, total + 60, f"{int(total):,}", ha="center")
    ax.set(title="Detection photos per split and source", ylabel="photos")
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT_DIR / "split_counts.png")


def box_sizes(index: list[dict]) -> dict:
    widths = {source: [] for source in SOURCES}
    for row in index:
        label = DET_DIR / "labels" / row["split"] / f"{row['file']}.txt"
        scale = int(row["width"]) / max(int(row["width"]), int(row["height"])) * 640
        widths[row["source"]] += [float(line.split()[3]) * scale for line in label.read_text().splitlines()]
    fig, axes = plt.subplots(3, 1, figsize=(6, 5.4), sharex=True)
    for ax, (source, label), colour in zip(axes, SOURCES.items(), SERIES, strict=True):
        ax.hist(widths[source], bins=np.arange(0, 400, 10), color=colour, edgecolor="white", linewidth=0.6)
        ax.set_title(f"{label} (median {np.median(widths[source]):.0f} px)")
        ax.set_ylabel("plates")
    axes[-1].set_xlabel("plate width in pixels, at the detector input size (640)")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "plate_width.png")
    return {
        s: {"plates": len(w), "median_width_px": round(float(np.median(w)), 1)} for s, w in widths.items()
    }


def letters(rec: dict[str, list[dict]]) -> None:
    alphabet = "ABCDEFGHKLMNPRSTUVXYZ"
    fig, ax = plt.subplots(figsize=(7.5, 3.4))
    real = [r for s in SPLITS for r in rec[s] if r["source"] != "synthetic"]
    counts = Counter(c for r in real for c in r["text"])
    order = sorted(alphabet, key=lambda c: -counts[c])
    ax.bar(order, [counts[c] for c in order], 0.7, color=SERIES[0])
    for x, c in enumerate(order):
        ax.text(x, counts[c] + 4, counts[c], ha="center", fontsize=7.5)
    ax.set(title="How often each letter appears on the real plates (all splits)", ylabel="plates")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "letters.png")


def detection_samples(index: list[dict]) -> None:
    rng, tiles = random.Random(0), []
    for source in SOURCES:
        for row in rng.sample([r for r in index if r["source"] == source and r["split"] == "train"], 5):
            image = cv2.imread(str(DET_DIR / "images" / "train" / f"{row['file']}.jpg"))
            h, w = image.shape[:2]
            for line in (DET_DIR / "labels" / "train" / f"{row['file']}.txt").read_text().splitlines():
                cx, cy, bw, bh = (float(v) for v in line.split()[1:])
                p1, p2 = ((cx - bw / 2) * w, (cy - bh / 2) * h), ((cx + bw / 2) * w, (cy + bh / 2) * h)
                cv2.rectangle(image, tuple(map(int, p1)), tuple(map(int, p2)), (0, 220, 0), max(2, w // 200))
            tiles.append(cv2.resize(image, (300, 240)))
    grid = np.vstack([np.hstack(tiles[i : i + 5]) for i in range(0, 15, 5)])
    cv2.imwrite(str(OUT_DIR / "detection_samples.jpg"), grid)


def preprocessing_samples(rec: dict[str, list[dict]]) -> None:
    """Recogniser input before and after preprocessing."""
    rng = random.Random(1)
    rows = []
    for source in ("parking", "crops", "synthetic"):
        rows += rng.sample([r for r in rec["train"] if r["source"] == source], 4)
    fig, axes = plt.subplots(len(rows), 2, figsize=(6, 9), width_ratios=[1, 2])
    for (left, right), row in zip(axes, rows, strict=True):
        crop = cv2.imread(str(REC_DIR / "images" / row["file"]))
        left.imshow(crop[:, :, ::-1])
        right.imshow(prepare_crop(crop), cmap="gray", vmin=0, vmax=255)
        right.set_title(f"{row['text']}  ({row['source']})", fontsize=8)
        left.axis("off")
        right.axis("off")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "preprocessing.png")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    index = read_csv(DET_DIR / "index.csv")
    rec = {s: read_csv(REC_DIR / f"{s}.csv") for s in SPLITS}
    split_counts(index)
    summary = {"plate_width": box_sizes(index)}
    letters(rec)
    detection_samples(index)
    preprocessing_samples(rec)
    (OUT_DIR / "eda.json").write_text(json.dumps(summary, indent=2))
    print(summary)


if __name__ == "__main__":
    main()
