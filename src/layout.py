"""Reading order: turn boxes with text into one string.

Used for both single characters (dataset labels) and OCR pieces (PP-OCR output).
Boxes are (x1, y1, x2, y2).
"""

import numpy as np


def group_rows(boxes: np.ndarray) -> list[list[int]]:
    """Group box indices into rows (top to bottom), each row sorted left to right.

    A box joins the current row when its y-centre is closer to the row's mean
    y-centre than half the median box height.
    """
    boxes = np.asarray(boxes, dtype=float).reshape(-1, 4)
    if len(boxes) == 0:
        return []
    y_centres = (boxes[:, 1] + boxes[:, 3]) / 2
    max_gap = np.median(boxes[:, 3] - boxes[:, 1]) / 2

    rows: list[list[int]] = []
    for i in np.argsort(y_centres):
        if rows and y_centres[i] - y_centres[rows[-1]].mean() < max_gap:
            rows[-1].append(int(i))
        else:
            rows.append([int(i)])
    return [sorted(row, key=lambda i: boxes[i, 0]) for row in rows]


def boxes_to_text(texts: list[str], boxes: np.ndarray) -> str:
    """Join texts in reading order."""
    return "".join(texts[i] for row in group_rows(boxes) for i in row)
