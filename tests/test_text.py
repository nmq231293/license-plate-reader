import numpy as np
import pytest

from src.charset import CHARS, NUM_CLASSES, ctc_greedy_decode, encode, is_plate, normalize, pretty
from src.layout import boxes_to_text
from src.metrics import cer, edit_distance, plate_accuracy


def one_hot(classes):
    return np.eye(NUM_CLASSES, dtype=np.float32)[classes]


def test_normalize():
    assert normalize("51g-123.45") == "51G12345"
    assert normalize(" 59-X1 123.45\n") == "59X112345"


@pytest.mark.parametrize("text", ["51G12345", "59X112345", "29B1234", "80NN12345"])
def test_is_plate_accepts(text):
    assert is_plate(text)


@pytest.mark.parametrize("text", ["", "HELLO", "12345", "51G123", "5G12345"])
def test_is_plate_rejects(text):
    assert not is_plate(text)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("51G12345", "51G-123.45"),
        ("59X112345", "59X1-123.45"),
        ("29B1234", "29B-1234"),
        ("29B11234", "29B-112.34"),  # ambiguous: the 5-digit tail wins
        ("hello", "HELLO"),
    ],
)
def test_pretty(text, expected):
    assert pretty(text) == expected


def test_ctc_merges_repeats_and_keeps_doubles_split_by_blank():
    five, one = encode("51")
    assert ctc_greedy_decode(one_hot([0, five, five, 0, one, 0, one, one])) == ("511", 1.0)


def test_ctc_all_blank():
    assert ctc_greedy_decode(one_hot([0, 0, 0])) == ("", 0.0)


def test_encode_covers_charset():
    assert encode(CHARS) == list(range(1, NUM_CLASSES))


def test_characters_in_two_rows():
    # Slightly tilted rows, given in shuffled order.
    chars = {
        "5": (0, 0),
        "9": (12, 1),
        "X": (24, 2),
        "1": (36, 3),
        "2": (0, 30),
        "3": (12, 31),
        "4": (24, 32),
    }
    order = ["4", "X", "2", "9", "1", "5", "3"]
    boxes = np.array([[x, y, x + 10, y + 20] for x, y in (chars[c] for c in order)])
    assert boxes_to_text(order, boxes) == "59X1234"


def test_metrics():
    assert edit_distance("51G12345", "51G1234") == 1
    assert plate_accuracy(["A1", "B2"], ["A1", "B3"]) == 0.5
    assert cer(["A1", "B2"], ["A1", "B3"]) == 0.25
