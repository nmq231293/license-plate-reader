"""Draw synthetic Vietnamese plates. They give the recogniser more text variety and rare letters (R)."""

import random

import cv2
import numpy as np
from matplotlib import font_manager
from PIL import Image, ImageDraw, ImageFont

FONT = ImageFont.truetype(font_manager.findfont("DejaVu Sans:bold"), 160)
LETTERS = "ABCDEFGHKLMNPRSTUVXYZ"
COLOURS = [((245, 245, 245), (20, 20, 20))] * 8 + [
    ((250, 190, 20), (20, 20, 20)),
    ((20, 60, 150), (245, 245, 245)),
]


def random_text(rng: random.Random) -> tuple[str, str]:
    """The two parts of a plate, as printed: ('59-X1', '123.45') or ('51G', '123.45')."""
    digits = lambda n: "".join(rng.choice("0123456789") for _ in range(n))  # noqa: E731
    tail = digits(5) if rng.random() < 0.7 else digits(4)
    tail = f"{tail[:3]}.{tail[3:]}" if len(tail) == 5 else tail
    province, letter = str(rng.randint(11, 99)), rng.choice(LETTERS)
    head = rng.choices(
        [
            f"{province}{letter}",
            f"{province}-{letter}{rng.randint(1, 9)}",
            f"{province}-MĐ{rng.randint(1, 9)}",
            f"{province}-{letter}{rng.choice(LETTERS)}",
        ],
        weights=[4, 4, 1, 1],
    )[0]
    return head, tail


def draw_char(char: str, width: int, height: int) -> np.ndarray:
    """One character as a (height, width) mask. Plate letters are narrow, so the glyph is squeezed."""
    left, top, right, bottom = FONT.getbbox(char)
    glyph = Image.new("L", (right - left, bottom - top))
    ImageDraw.Draw(glyph).text((-left, -top), char, fill=255, font=FONT)
    return np.array(glyph.resize((width, height)))


def draw_row(text: str, height: int) -> np.ndarray:
    parts = []
    for char in text:
        if char in "-.":
            part = np.zeros((height, height // 5), np.uint8)
            y = height // 2 if char == "-" else height - height // 8
            part[y - height // 20 : y + height // 20, 2:-2] = 255
        else:
            width = height // 4 if char == "1" else round(height * 0.48)
            part = np.pad(draw_char(char, width, height), ((0, 0), (height // 24, height // 24)))
        parts.append(part)
    return np.hstack(parts)


def draw_plate(rng: random.Random) -> tuple[np.ndarray, str, int]:
    """Returns (BGR crop, text, number of rows)."""
    head, tail = random_text(rng)
    two_rows = "-" in head or rng.random() < 0.4
    rows = [draw_row(head, 100), draw_row(tail, 100)] if two_rows else [draw_row(f"{head}-{tail}", 100)]
    margin = rng.randint(10, 22)
    width = max(r.shape[1] for r in rows)
    rows = [np.pad(r, ((margin // 2, margin // 2), ((width - r.shape[1]) // 2 + margin,) * 2)) for r in rows]
    width = min(r.shape[1] for r in rows)
    mask = np.pad(np.vstack([r[:, :width] for r in rows]), ((margin // 2, margin // 2), (0, 0)))
    alpha = (mask / 255.0)[..., None]
    background, ink = rng.choice(COLOURS)
    plate = np.array(background[::-1]) * (1 - alpha) + np.array(ink[::-1]) * alpha
    return degrade(plate.astype(np.uint8), rng), head + tail, len(rows)


def degrade(plate: np.ndarray, rng: random.Random) -> np.ndarray:
    """Make a clean plate look like a camera crop: tilt, lighting, low resolution, noise."""
    h, w = plate.shape[:2]
    border = round(h * 0.06)
    surround = [rng.randint(0, 120)] * 3
    plate = cv2.copyMakeBorder(plate, border, border, border, border, cv2.BORDER_CONSTANT, value=surround)
    H, W = plate.shape[:2]
    corners = np.float32([[0, 0], [W, 0], [W, H], [0, H]])
    shift = np.float32([[rng.uniform(-0.04, 0.04) * W, rng.uniform(-0.08, 0.08) * H] for _ in range(4)])
    warp = cv2.getPerspectiveTransform(corners, corners + shift)
    plate = cv2.warpPerspective(plate, warp, (W, H), borderValue=surround).astype(np.float32)

    ramp = np.linspace(rng.uniform(0.5, 1.1), rng.uniform(0.5, 1.1), W)[None, :, None]  # uneven light
    plate = plate * ramp + rng.uniform(-10, 30)
    height = rng.randint(24, 70) * (2 if W / H < 2 else 1)
    plate = cv2.resize(
        np.clip(plate, 0, 255).astype(np.uint8), (round(W * height / H), height), interpolation=cv2.INTER_AREA
    )
    plate = cv2.GaussianBlur(plate, (0, 0), rng.uniform(0.3, 1.3))
    noise = np.random.default_rng(rng.randrange(2**32)).normal(0, rng.uniform(1, 9), plate.shape)
    return np.clip(plate + noise, 0, 255).astype(np.uint8)
