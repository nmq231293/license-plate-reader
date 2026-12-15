import numpy as np

from src.pipeline import PlateReader, decode_yolo, find_plates, letterbox
from src.preprocess import REC_HEIGHT, REC_WIDTH, prepare_crop, stitch_two_rows, to_tensor


def test_decode_yolo_nms_free():
    output = np.array(
        [[[10, 10, 50, 30, 0.6, 0], [0, 0, 5, 5, 0.1, 0], [60, 60, 90, 80, 0.9, 0]]], dtype=np.float32
    )
    boxes, scores = decode_yolo(output, conf=0.25)
    np.testing.assert_allclose(boxes, [[60, 60, 90, 80], [10, 10, 50, 30]])
    np.testing.assert_allclose(scores, [0.9, 0.6])


def test_decode_yolo_raw_head_applies_nms():
    output = np.zeros((1, 5, 8400), dtype=np.float32)
    output[0, :, 0] = [100, 100, 40, 20, 0.9]
    output[0, :, 1] = [101, 100, 40, 20, 0.8]  # overlaps the first box
    output[0, :, 2] = [300, 300, 40, 20, 0.7]
    boxes, scores = decode_yolo(output, conf=0.25)
    np.testing.assert_allclose(boxes, [[80, 90, 120, 110], [280, 290, 320, 310]])
    np.testing.assert_allclose(scores, [0.9, 0.7])


def test_decode_yolo_nothing_found():
    for output in (np.zeros((1, 5, 8400), np.float32), np.zeros((1, 300, 6), np.float32)):
        boxes, scores = decode_yolo(output, conf=0.25)
        assert len(boxes) == len(scores) == 0


def test_letterbox_geometry():
    padded, scale, left, top = letterbox(np.zeros((100, 200, 3), np.uint8), 640)
    assert padded.shape == (640, 640, 3)
    assert (scale, left, top) == (3.2, 0, 160)


def test_find_plates_merges_two_rows_and_ignores_other_text():
    boxes = np.array(
        [[500, 500, 700, 540], [12, 45, 95, 75], [10, 10, 90, 40], [300, 10, 420, 40]], dtype=float
    )
    texts = ["TAXI", "12345", "59X1", "51G67890"]
    plates = find_plates(boxes, texts, [0.9, 0.8, 1.0, 0.7])
    assert {p.text for p in plates} == {"59X112345", "51G67890"}
    two_row = next(p for p in plates if p.text == "59X112345")
    assert two_row.box == (10, 10, 95, 75)
    assert two_row.det_score is None


def test_find_plates_does_not_join_distant_text():
    boxes = np.array([[10, 10, 90, 40], [600, 400, 700, 430]], dtype=float)
    assert find_plates(boxes, ["59X1", "12345"], [1.0, 1.0]) == []


def test_stitch_two_rows():
    crop = np.vstack([np.full((20, 30), 1), np.full((20, 30), 2)]).astype(np.uint8)
    stitched = stitch_two_rows(crop, overlap=0.05)
    assert stitched.shape == (22, 60)  # each half reaches 2 px past the middle
    assert (stitched[:20, :30] == 1).all() and (stitched[2:, 30:] == 2).all()


def test_prepare_crop_shape_and_range():
    rng = np.random.default_rng(0)
    for shape in ((40, 180, 3), (90, 110, 3), (20, 400)):  # one-row, two-row, very wide gray
        tensor = to_tensor(prepare_crop(rng.integers(0, 256, shape, dtype=np.uint8)))
        assert tensor.shape == (1, REC_HEIGHT, REC_WIDTH)
        assert tensor.dtype == np.float32
        assert -1 <= tensor.min() and tensor.max() <= 1


def test_reader_without_weights_is_baseline(tmp_path):
    reader = PlateReader(tmp_path)
    assert reader.mode == "baseline"
    assert reader.read(np.full((200, 300, 3), 255, np.uint8)) == []
