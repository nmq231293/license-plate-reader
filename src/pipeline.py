"""Inference pipeline: detector -> crop -> recogniser. ONNX only, no torch."""

from dataclasses import dataclass
from itertools import combinations
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

from src.charset import ctc_greedy_decode, is_plate, normalize, pretty
from src.layout import boxes_to_text
from src.preprocess import crop_box, is_two_row, prepare_crop, stitch_two_rows, to_tensor

DET_FILE = "plate_det.onnx"
REC_FILE = "plate_rec.onnx"
DET_CONF = 0.4  # best F1 on the validation split, see reports/eval_det.json


@dataclass
class Plate:
    box: tuple[int, int, int, int]  # x1, y1, x2, y2 in image pixels
    text: str  # normalised text
    det_score: float | None  # None in baseline mode (there is no plate detector)
    rec_score: float

    @property
    def display(self) -> str:
        return pretty(self.text)

    @property
    def valid(self) -> bool:
        return is_plate(self.text)


# ---------- YOLO detector ----------


def letterbox(image: np.ndarray, size: int) -> tuple[np.ndarray, float, int, int]:
    """Resize keeping the aspect ratio and pad to size x size. Returns image, scale, left, top."""
    h, w = image.shape[:2]
    scale = size / max(h, w)
    new_w, new_h = round(w * scale), round(h * scale)
    left, top = (size - new_w) // 2, (size - new_h) // 2
    canvas = np.full((size, size, 3), 114, dtype=np.uint8)
    canvas[top : top + new_h, left : left + new_w] = cv2.resize(image, (new_w, new_h))
    return canvas, scale, left, top


def decode_yolo(output: np.ndarray, conf: float, iou: float = 0.5) -> tuple[np.ndarray, np.ndarray]:
    """Turn YOLO ONNX output into (boxes x1y1x2y2, scores), sorted by score.

    Handles both export layouts:
    - NMS-free: (1, N, 6) with x1, y1, x2, y2, score, class
    - raw head: (1, 4 + classes, anchors) with cx, cy, w, h, class scores; needs NMS
    """
    pred = output[0]
    if pred.shape[1] == 6:
        boxes, scores = pred[:, :4], pred[:, 4]
        keep = np.flatnonzero(scores >= conf)
    else:
        pred = pred.T
        scores = pred[:, 4:].max(axis=1)
        pred, scores = pred[scores >= conf], scores[scores >= conf]
        centre, size = pred[:, :2], pred[:, 2:4]
        boxes = np.hstack([centre - size / 2, centre + size / 2])
        xywh = np.hstack([centre - size / 2, size])
        keep = np.array(cv2.dnn.NMSBoxes(xywh.tolist(), scores.tolist(), conf, iou), dtype=int).ravel()
    keep = keep[np.argsort(-scores[keep])]
    return boxes[keep], scores[keep]


class PlateDetector:
    def __init__(self, model_path: str | Path):
        self.session = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
        model_input = self.session.get_inputs()[0]
        self.input_name = model_input.name
        self.size = model_input.shape[2] if isinstance(model_input.shape[2], int) else 640

    def __call__(self, image: np.ndarray, conf: float = 0.25) -> tuple[np.ndarray, np.ndarray]:
        padded, scale, left, top = letterbox(image, self.size)
        blob = padded[:, :, ::-1].transpose(2, 0, 1)[None].astype(np.float32) / 255
        boxes, scores = decode_yolo(self.session.run(None, {self.input_name: blob})[0], conf)
        boxes = (boxes - [left, top, left, top]) / scale
        h, w = image.shape[:2]
        return boxes.clip(0, [w, h, w, h]), scores


# ---------- Recognisers: BGR crop -> (normalised text, score) ----------


class CrnnRecognizer:
    """Own CRNN. The ONNX model outputs softmax probabilities of shape (1, timesteps, classes)."""

    def __init__(self, model_path: str | Path):
        self.session = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name

    def __call__(self, crop: np.ndarray) -> tuple[str, float]:
        tensor = to_tensor(prepare_crop(crop))[None]
        return ctc_greedy_decode(self.session.run(None, {self.input_name: tensor})[0][0])


class PPOcr:
    """Pretrained PP-OCR through RapidOCR."""

    def __init__(self):
        from rapidocr import RapidOCR

        self.engine = RapidOCR()

    def lines(self, image: np.ndarray) -> tuple[np.ndarray, list[str], list[float]]:
        """All text pieces in the image: boxes (N, 4), normalised texts, scores."""
        result = self.engine(image, use_cls=False)
        if result.boxes is None:
            return np.empty((0, 4)), [], []
        quads = np.asarray(result.boxes)  # (N, 4 corners, 2)
        boxes = np.hstack([quads.min(axis=1), quads.max(axis=1)])
        return boxes, [normalize(t) for t in result.txts], list(result.scores)

    def read_line(self, crop: np.ndarray) -> tuple[str, float]:
        """Recognition only: treat the crop as one text line (two-row plates are stitched first)."""
        line = stitch_two_rows(crop) if is_two_row(crop) else crop
        result = self.engine(line, use_det=False, use_cls=False, use_rec=True)
        return normalize(result.txts[0]), float(result.scores[0])

    def __call__(self, crop: np.ndarray) -> tuple[str, float]:
        boxes, texts, scores = self.lines(crop)
        return boxes_to_text(texts, boxes), float(np.mean(scores)) if scores else 0.0


# ---------- Baseline: find plates among all text lines ----------


def _near(a: np.ndarray, b: np.ndarray) -> bool:
    """True if two text boxes are close enough to belong to the same plate."""
    line_height = min(a[3] - a[1], b[3] - b[1])
    x_gap = max(a[0], b[0]) - min(a[2], b[2])
    y_gap = max(a[1], b[1]) - min(a[3], b[3])
    return x_gap < line_height and y_gap < line_height


def find_plates(boxes: np.ndarray, texts: list[str], scores: list[float]) -> list[Plate]:
    """Pick groups of 1-3 neighbouring text pieces whose joined text has the plate format."""
    left = [i for i, text in enumerate(texts) if 0 < len(text) <= 10]
    plates = []
    for size in (1, 2, 3):
        for group in combinations(left, size):
            if not set(group) <= set(left):  # a piece was already used by another plate
                continue
            if any(not any(_near(boxes[i], boxes[j]) for j in group if j != i) for i in group if size > 1):
                continue
            idx = list(group)
            text = boxes_to_text([texts[i] for i in idx], boxes[idx])
            if is_plate(text):
                box = (*boxes[idx, :2].min(axis=0), *boxes[idx, 2:].max(axis=0))
                score = float(np.mean([scores[i] for i in idx]))
                plates.append(Plate(tuple(int(v) for v in box), text, None, score))
                left = [i for i in left if i not in group]
    return plates


# ---------- Full pipeline ----------


class PlateReader:
    """Reads all plates in a BGR image.

    trained mode:  detector weights found -> detect, crop, recognise (CRNN if available, else PP-OCR)
    baseline mode: no detector weights -> PP-OCR reads the whole image, plate-like text is kept
    """

    def __init__(self, weights_dir: str | Path = "weights"):
        det_path, rec_path = Path(weights_dir) / DET_FILE, Path(weights_dir) / REC_FILE
        self.detector = PlateDetector(det_path) if det_path.exists() else None
        use_crnn = self.detector is not None and rec_path.exists()
        self.recognizer = CrnnRecognizer(rec_path) if use_crnn else PPOcr()

    @property
    def mode(self) -> str:
        return "baseline" if self.detector is None else "trained"

    def read(self, image: np.ndarray, conf: float = DET_CONF) -> list[Plate]:
        if self.detector is None:
            return [p for p in find_plates(*self.recognizer.lines(image)) if p.rec_score >= conf]
        plates = []
        for box, det_score in zip(*self.detector(image, conf), strict=True):
            crop = crop_box(image, box)
            if crop.size == 0:
                continue
            text, rec_score = self.recognizer(crop)
            plates.append(Plate(tuple(int(v) for v in box), text, float(det_score), rec_score))
        return plates


def draw_plates(image: np.ndarray, plates: list[Plate]) -> np.ndarray:
    """Draw boxes and texts on a copy of the image."""
    out = image.copy()
    yellow, black = (0, 181, 247), (29, 24, 21)  # BGR
    thickness = max(2, round(max(out.shape[:2]) / 400))
    font, scale, pad = cv2.FONT_HERSHEY_SIMPLEX, thickness / 2.5, 2 * thickness
    for plate in plates:
        x1, y1, x2, y2 = plate.box
        cv2.rectangle(out, (x1, y1), (x2, y2), yellow, thickness)
        (text_width, text_height), _ = cv2.getTextSize(plate.display, font, scale, thickness)
        width, height = text_width + 2 * pad, text_height + 2 * pad
        left = max(0, min(x1, out.shape[1] - width))  # keep the label inside the photo
        bottom = y1 if y1 >= height else min(y2 + height, out.shape[0])
        cv2.rectangle(out, (left, bottom - height), (left + width, bottom), yellow, -1)
        cv2.putText(
            out, plate.display, (left + pad, bottom - pad), font, scale, black, thickness, cv2.LINE_AA
        )
    return out
