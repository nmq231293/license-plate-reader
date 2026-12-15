"""Recognition metrics."""


def edit_distance(a: str, b: str) -> int:
    """Levenshtein distance (insertions, deletions, substitutions)."""
    row = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        previous, row[0] = row[0], i
        for j, cb in enumerate(b, 1):
            previous, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, previous + (ca != cb))
    return row[-1]


def plate_accuracy(predictions: list[str], targets: list[str]) -> float:
    """Share of plates whose whole text is correct."""
    correct = sum(p == t for p, t in zip(predictions, targets, strict=True))
    return correct / len(targets)


def cer(predictions: list[str], targets: list[str]) -> float:
    """Character error rate: total edits / total target characters."""
    edits = sum(edit_distance(p, t) for p, t in zip(predictions, targets, strict=True))
    return edits / sum(len(t) for t in targets)
