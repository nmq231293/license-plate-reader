"""Plate crop preprocessing, shared by training and inference."""

import cv2
import numpy as np

REC_HEIGHT = 32
REC_WIDTH = 192
ROW_OVERLAP = 0.05  # chosen on the validation set with PP-OCR
TWO_ROW_RATIO = 2.0  # crops with w/h below this are treated as two-row plates


def crop_box(image: np.ndarray, box, pad: float = 0.05) -> np.ndarray:
    """Cut box (x1, y1, x2, y2) out of the image with a relative margin."""
    h, w = image.shape[:2]
    x1, y1, x2, y2 = map(float, box)
    dx, dy = (x2 - x1) * pad, (y2 - y1) * pad
    left, top = max(0, int(x1 - dx)), max(0, int(y1 - dy))
    right, bottom = min(w, int(np.ceil(x2 + dx))), min(h, int(np.ceil(y2 + dy)))
    return image[top:bottom, left:right]


def is_two_row(crop: np.ndarray) -> bool:
    h, w = crop.shape[:2]
    return w / h < TWO_ROW_RATIO


def stitch_two_rows(crop: np.ndarray, overlap: float = ROW_OVERLAP) -> np.ndarray:
    """Split a two-row plate at mid-height and place the rows side by side.

    Both halves reach a little past the middle, so tilted characters are not cut off.
    """
    h = crop.shape[0]
    row_height = round(h * (0.5 + overlap))
    return np.hstack([crop[:row_height], crop[h - row_height :]])


def enhance(gray: np.ndarray) -> np.ndarray:
    """CLAHE: local contrast equalisation, helps with shadow, glare and night images."""
    return cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4)).apply(gray)


def resize_pad(gray: np.ndarray, height: int = REC_HEIGHT, width: int = REC_WIDTH) -> np.ndarray:
    """Resize to a fixed height keeping the aspect ratio, then pad on the right."""
    h, w = gray.shape[:2]
    new_w = min(width, max(1, round(w * height / h)))
    resized = cv2.resize(gray, (new_w, height), interpolation=cv2.INTER_LINEAR)
    canvas = np.full((height, width), int(np.median(resized)), dtype=np.uint8)
    canvas[:, :new_w] = resized
    return canvas


def prepare_crop(crop: np.ndarray) -> np.ndarray:
    """BGR or gray crop -> uint8 gray image of shape (REC_HEIGHT, REC_WIDTH)."""
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
    gray = enhance(gray)
    if is_two_row(gray):
        gray = stitch_two_rows(gray)
    return resize_pad(gray)


def to_tensor(gray: np.ndarray) -> np.ndarray:
    """uint8 (H, W) -> float32 (1, H, W) in [-1, 1]."""
    return (gray.astype(np.float32) / 127.5 - 1.0)[None]
