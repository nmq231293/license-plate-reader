import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from api import main
from src.pipeline import Plate


class FakeReader:
    def read(self, image, conf):
        assert image.shape == (60, 100, 3)
        return [Plate((10, 20, 50, 40), "51G12345", 0.9, 0.99)]


@pytest.fixture
def client():
    main.app.state.reader = FakeReader()  # no models needed: without "with", start-up does not run
    return TestClient(main.app)


def test_predict_returns_the_plate(client):
    photo = cv2.imencode(".png", np.zeros((60, 100, 3), np.uint8))[1].tobytes()
    response = client.post("/predict", files={"file": photo})
    assert response.status_code == 200
    plate = response.json()["plates"][0]
    assert plate["display"] == "51G-123.45"
    assert plate["box"] == [10, 20, 50, 40]
    assert client.get("/health").json()["status"] == "ok"


def test_bad_input_is_refused(client):
    assert client.post("/predict", files={"file": b"not an image"}).status_code == 400
    assert client.post("/predict", files={"file": b""}).status_code == 400
    assert client.post("/predict", files={"file": b"0" * (main.MAX_BYTES + 1)}).status_code == 413
    assert client.post("/predict?conf=2", files={"file": b"x"}).status_code == 422
