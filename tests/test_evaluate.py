import numpy as np

from src.evaluate import accuracy_per_plate, match, recall_by_width


def test_match_counts_each_plate_once():
    truth = np.array([[0, 0, 10, 10], [20, 0, 30, 10]])
    boxes = np.array([[20, 0, 30, 10], [21, 0, 30, 10], [0, 0, 10, 9], [50, 50, 60, 60]])
    assert match(boxes, truth) == [1, -1, 0, -1]
    assert match(boxes, truth[:0]) == [-1] * 4


def test_recall_by_width():
    results = [{"plate_widths": [10, 30, 35], "plate_scores": [0.1, 0.9, 0.0]}]
    table = recall_by_width(results, threshold=0.4)
    assert table["0-20"] == {"plates": 1, "recall": 0.0}
    assert table["20-40"] == {"plates": 2, "recall": 0.5}


def test_accuracy_per_plate_counts_each_plate_once():
    assert accuracy_per_plate([True, True, True, False], ["A", "A", "A", "B"]) == 0.5
