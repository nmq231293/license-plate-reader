from pathlib import Path

from src.pipeline import Plate
from src.web import NOTHING_FOUND, SAMPLES, plate_cards


def test_cards_follow_the_shape_of_the_plate():
    wide, square = (0, 0, 100, 20), (0, 0, 50, 40)
    assert "<span>51G-123.45</span>" in plate_cards([Plate(wide, "51G12345", 0.9, 0.98)])
    assert "<span>51G</span><span>123.45</span>" in plate_cards([Plate(square, "51G12345", 0.9, 0.98)])
    assert plate_cards([]) == NOTHING_FOUND


def test_unusual_text_is_marked_and_escaped():
    html = plate_cards([Plate((0, 0, 100, 20), "<B>", 0.9, 0.5)])
    assert "Unusual format" in html
    assert "<B>" not in html


def test_sample_photos_exist():
    assert all(Path(file).exists() for file, _ in SAMPLES)
