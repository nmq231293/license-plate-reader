"""Characters, text normalisation and plate format rules."""

import re

import numpy as np

CHARS = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"
BLANK = 0  # CTC blank class; character i of CHARS is class i + 1
NUM_CLASSES = len(CHARS) + 1

PLATE_RE = re.compile(r"^\d{2}[A-Z]{1,2}\d?\d{4,5}$")
# Lazy \d?? leaves as many digits as possible for the tail (5 rather than 4).
_PARTS_RE = re.compile(r"^(\d{2}[A-Z]{1,2}\d??)(\d{4,5})$")


def normalize(text: str) -> str:
    """Upper-case and keep only characters from CHARS ('51g-123.45' -> '51G12345')."""
    text = text.upper().replace("Đ", "D")
    return "".join(c for c in text if c in CHARS)


def is_plate(text: str) -> bool:
    return PLATE_RE.match(normalize(text)) is not None


def pretty(text: str) -> str:
    """Format for display: '51G12345' -> '51G-123.45'. Unknown formats are only normalised."""
    text = normalize(text)
    match = _PARTS_RE.match(text)
    if match is None:
        return text
    head, tail = match.groups()
    if len(tail) == 5:
        tail = f"{tail[:3]}.{tail[3:]}"
    return f"{head}-{tail}"


def encode(text: str) -> list[int]:
    """Text -> CTC class ids."""
    return [CHARS.index(c) + 1 for c in normalize(text)]


def ctc_greedy_decode(probs: np.ndarray) -> tuple[str, float]:
    """Decode a (timesteps, NUM_CLASSES) probability matrix.

    Take the best class per timestep, merge repeats, then drop blanks.
    Returns the text and the mean probability of the kept characters.
    """
    best = probs.argmax(axis=1)
    text, scores = [], []
    previous = BLANK
    for t, cls in enumerate(best):
        if cls != BLANK and cls != previous:
            text.append(CHARS[cls - 1])
            scores.append(float(probs[t, cls]))
        previous = cls
    return "".join(text), float(np.mean(scores)) if scores else 0.0
