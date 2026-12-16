"""Score the models with the same code that the app runs (ONNX on CPU).

Usage: python -m src.evaluate rec    PP-OCR and CRNN on the plate crops of the test split
       python -m src.evaluate det    detector: best threshold on val, then precision/recall on test
       python -m src.evaluate e2e    full pipeline on full test photos
Writes reports/eval_rec.json, reports/eval_det.json and reports/eval_e2e.json.
"""

import csv
import json
import sys
import time
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

from src.metrics import cer, plate_accuracy
from src.pipeline import DET_FILE, REC_FILE, CrnnRecognizer, PlateDetector, PPOcr
from src.preprocess import crop_box

DET_DIR, REC_DIR, WEIGHTS = Path("data/det"), Path("data/rec"), Path("weights")
IOU_MATCH = 0.5


def write_report(name: str, report: dict) -> None:
    Path("reports", name).write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


def latency(seconds: list[float]) -> dict:
    """First call excluded: it includes warm-up."""
    ms = np.array(seconds[1:]) * 1000
    return {
        "p50_ms": round(float(np.percentile(ms, 50)), 1),
        "p95_ms": round(float(np.percentile(ms, 95)), 1),
    }


def timed(function, *args):
    start = time.perf_counter()
    result = function(*args)
    return result, time.perf_counter() - start


def recognizers() -> dict:
    ocr = PPOcr()
    models = {"ppocr_full": ocr, "ppocr_line": ocr.read_line}  # line: no text detection, stitched rows
    if (WEIGHTS / REC_FILE).exists():
        models["crnn"] = CrnnRecognizer(WEIGHTS / REC_FILE)
    return models


# ---------- Recognition ----------


def substitutions(predictions: list[str], targets: list[str]) -> list[list]:
    """Most common character mix-ups, counted on plates where only characters differ, not the length."""
    pairs = Counter()
    for p, t in zip(predictions, targets, strict=True):
        if len(p) == len(t):
            pairs.update(f"{b}->{a}" for a, b in zip(p, t, strict=True) if a != b)
    return [list(item) for item in pairs.most_common(10)]


def evaluate_rec(split: str = "test") -> None:
    with open(REC_DIR / f"{split}.csv", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    crops = [cv2.imread(str(REC_DIR / "images" / r["file"])) for r in rows]
    targets = [r["text"] for r in rows]
    report = {"split": split, "plates": len(rows), "models": {}}
    for name, read in recognizers().items():
        results = [timed(read, crop) for crop in crops]
        predictions = [text for (text, _), _ in results]

        def accuracy_where(column: str, value: str, predictions=predictions) -> float:
            chosen = [i for i, r in enumerate(rows) if r[column] == value]
            return round(plate_accuracy([predictions[i] for i in chosen], [targets[i] for i in chosen]), 4)

        report["models"][name] = {
            "plate_accuracy": round(plate_accuracy(predictions, targets), 4),
            "cer": round(cer(predictions, targets), 4),
            "one_row_accuracy": accuracy_where("rows", "1"),
            "two_row_accuracy": accuracy_where("rows", "2"),
            "parking_accuracy": accuracy_where("source", "parking"),
            "crops_accuracy": accuracy_where("source", "crops"),
            "latency": latency([s for _, s in results]),
            "mix_ups": substitutions(predictions, targets),
        }
    write_report("eval_rec.json", report)


# ---------- Detection ----------


def iou(box: np.ndarray, others: np.ndarray) -> np.ndarray:
    top_left, bottom_right = np.maximum(box[:2], others[:, :2]), np.minimum(box[2:], others[:, 2:])
    overlap = np.clip(bottom_right - top_left, 0, None).prod(axis=1)
    return overlap / ((box[2:] - box[:2]).prod() + (others[:, 2:] - others[:, :2]).prod(axis=1) - overlap)


def match(boxes: np.ndarray, truth: np.ndarray) -> list[bool]:
    """For each predicted box (best score first): does it hit a plate that is not taken yet?"""
    free, hits = np.ones(len(truth), bool), []
    for box in boxes:
        overlaps = np.where(free, iou(box, truth), 0) if len(truth) else np.zeros(1)
        hit = bool(overlaps.max() >= IOU_MATCH)
        hits.append(hit)
        if hit:
            free[overlaps.argmax()] = False
    return hits


def read_truth(label_path: Path, width: int, height: int) -> np.ndarray:
    lines = [line.split()[1:] for line in label_path.read_text().splitlines()]
    v = np.array(lines, dtype=float).reshape(-1, 4)
    return np.hstack([v[:, :2] - v[:, 2:] / 2, v[:, :2] + v[:, 2:] / 2]) * [width, height, width, height]


def run_detector(detector: PlateDetector, split: str) -> list[dict]:
    with open(DET_DIR / "index.csv", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["split"] == split]
    results = []
    for row in rows:
        image = cv2.imread(str(DET_DIR / "images" / split / f"{row['file']}.jpg"))
        (boxes, scores), seconds = timed(detector, image, 0.05)
        truth = read_truth(DET_DIR / "labels" / split / f"{row['file']}.txt", *image.shape[1::-1])
        hits = match(boxes, truth)
        results.append(
            {
                "file": row["file"],
                "source": row["source"],
                "scores": scores,
                "hits": hits,
                "plates": len(truth),
            }
            | {"seconds": seconds}
        )
    return results


def precision_recall(results: list[dict], threshold: float) -> dict:
    kept = [hit for r in results for hit, s in zip(r["hits"], r["scores"], strict=True) if s >= threshold]
    plates = sum(r["plates"] for r in results)
    precision, recall = sum(kept) / max(1, len(kept)), sum(kept) / max(1, plates)
    f1 = 2 * precision * recall / max(1e-9, precision + recall)
    return {"precision": round(precision, 4), "recall": round(recall, 4), "f1": round(f1, 4)}


def evaluate_det() -> None:
    detector = PlateDetector(WEIGHTS / DET_FILE)
    val = run_detector(detector, "val")
    thresholds = [round(t, 2) for t in np.arange(0.1, 0.91, 0.05)]
    threshold = max(thresholds, key=lambda t: precision_recall(val, t)["f1"])
    test = run_detector(detector, "test")
    misses = [
        r["file"]
        for r in test
        if sum(h for h, s in zip(r["hits"], r["scores"], strict=True) if s >= threshold) < r["plates"]
    ]
    report = {
        "threshold_from_val": threshold,
        "val": precision_recall(val, threshold),
        "test": precision_recall(test, threshold),
        "test_by_source": {
            source: precision_recall([r for r in test if r["source"] == source], threshold)
            for source in ("parking", "city", "street")
        },
        "latency": latency([r["seconds"] for r in test]),
        "test_photos_with_a_miss": misses,
    }
    write_report("eval_det.json", report)


# ---------- End to end ----------


def evaluate_e2e() -> None:
    """A plate counts only if it is found (IoU >= 0.5) and its whole text is right."""
    threshold = json.loads(Path("reports/eval_det.json").read_text())["threshold_from_val"]
    detector = PlateDetector(WEIGHTS / DET_FILE)
    with open("data/e2e_test.csv", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    report = {"photos": len(rows), "detection_threshold": threshold, "models": {}}
    for name, read in recognizers().items():
        outcome, seconds, wrong = Counter(), [], []
        for row in rows:
            image = cv2.imread(str(DET_DIR / "images" / row["image"]))
            label = (DET_DIR / "labels" / row["image"]).with_suffix(".txt")
            truth = read_truth(label, *image.shape[1::-1])
            start = time.perf_counter()
            boxes, _ = detector(image, threshold)
            texts = [read(crop_box(image, box))[0] for box in boxes]
            seconds.append(time.perf_counter() - start)
            hits = match(boxes, truth)
            if True not in hits:
                outcome["missed"] += 1
            elif texts[hits.index(True)] == row["text"]:
                outcome["correct"] += 1
            else:
                outcome["misread"] += 1
                wrong.append([row["image"], row["text"], texts[hits.index(True)]])
        report["models"][name] = {
            "accuracy": round(outcome["correct"] / len(rows), 4),
            "detection_miss_rate": round(outcome["missed"] / len(rows), 4),
            "misread_rate": round(outcome["misread"] / len(rows), 4),
            "latency": latency(seconds),
            "misread": wrong,
        }
    write_report("eval_e2e.json", report)


if __name__ == "__main__":
    {"rec": evaluate_rec, "det": evaluate_det, "e2e": evaluate_e2e}[sys.argv[1]]()
