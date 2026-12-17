"""REST API for the plate reader.

Run: uvicorn api.main:app --port 8000     (interactive documentation at http://localhost:8000/docs)
"""

import logging
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated

import cv2
import numpy as np
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.responses import RedirectResponse
from pydantic import BaseModel

from src.monitor import Monitor
from src.pipeline import DET_CONF, DET_FILE, REC_FILE, PlateReader

MAX_BYTES = 10 * 1024 * 1024

logging.basicConfig(level=logging.INFO)
monitor = Monitor()


class PlateResult(BaseModel):
    text: str  # normalised, for example 51G12345
    display: str  # as printed, for example 51G-123.45
    valid_format: bool
    box: tuple[int, int, int, int]  # x1, y1, x2, y2 in image pixels
    detection_score: float
    reading_score: float


class Prediction(BaseModel):
    plates: list[PlateResult]
    milliseconds: float


class Health(BaseModel):
    status: str  # "ok", or "degraded" when too many recent requests failed
    recent_requests: int
    error_rate: float


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load the models once, before the first request."""
    if not all(Path("weights", name).exists() for name in (DET_FILE, REC_FILE)):
        raise RuntimeError("No models in weights/. Run: python -m src.weights")
    app.state.reader = PlateReader()
    yield


app = FastAPI(
    title="Vietnamese License Plate Reader",
    description="Finds Vietnamese license plates in a photo and reads their text.",
    version="1.1",
    lifespan=lifespan,
)


@app.get("/", include_in_schema=False)
def home() -> RedirectResponse:
    return RedirectResponse("/docs")


@app.get("/health")
def health() -> Health:
    return Health(
        status="degraded" if monitor.alert else "ok",
        recent_requests=len(monitor.requests),
        error_rate=round(monitor.error_rate, 3),
    )


@app.post("/predict")
def predict(
    file: Annotated[UploadFile, File(description="Photo, at most 10 MB")],
    conf: Annotated[float, Query(ge=0.05, le=0.95, description="Minimum detection confidence")] = DET_CONF,
) -> Prediction:
    data = file.file.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        raise HTTPException(413, "The file is larger than 10 MB")
    try:
        image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR) if data else None
    except cv2.error:  # for example an image with too many pixels
        image = None
    if image is None:
        raise HTTPException(400, "The file is not an image that can be read")

    start = time.perf_counter()
    try:
        plates = app.state.reader.read(image, conf)
    except Exception as error:
        monitor.record(time.perf_counter() - start, error=type(error).__name__)
        raise
    seconds = time.perf_counter() - start
    monitor.record(seconds, [p.rec_score for p in plates])
    return Prediction(
        plates=[
            PlateResult(
                text=p.text,
                display=p.display,
                valid_format=p.valid,
                box=p.box,
                detection_score=round(p.det_score, 3),
                reading_score=round(p.rec_score, 3),
            )
            for p in plates
        ],
        milliseconds=round(seconds * 1000, 1),
    )
