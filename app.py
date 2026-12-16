"""Gradio demo (Hugging Face Space entry point)."""

import logging
import os
from functools import cache
from pathlib import Path

import gradio as gr
import spaces
from huggingface_hub import hf_hub_download

from src.pipeline import DET_CONF, DET_FILE, REC_FILE, PlateReader, draw_plates

logging.basicConfig(level=logging.INFO)
log = logging.getLogger("app")

MODE_NOTES = {
    "baseline": "**Baseline mode.** No trained plate detector is loaded yet. A general pretrained OCR model "
    "(PP-OCR) reads all text in the image, and text that looks like a Vietnamese plate is kept.",
    "trained": "**Trained mode.** A fine-tuned YOLO model finds the plates, then a recogniser reads them.",
}


def download_weights() -> None:
    """Fetch ONNX weights from the HF model repo. Missing files leave the app in baseline mode."""
    author = os.environ.get("SPACE_AUTHOR_NAME")  # set by Hugging Face inside a Space
    default_repo = f"{author}/license-plate-reader-weights" if author else None
    repo = os.environ.get("WEIGHTS_REPO", default_repo)
    if repo is None:
        log.info("No weights repo configured, using local weights/ only")
        return
    for filename in (DET_FILE, REC_FILE):
        try:
            hf_hub_download(repo, filename, local_dir="weights")
        except Exception as error:  # the demo must still start without weights
            log.warning("Could not download %s from %s: %s", filename, repo, type(error).__name__)


download_weights()
MODE = "trained" if Path("weights", DET_FILE).exists() else "baseline"
log.info("Running in %s mode", MODE)


@cache
def get_reader() -> PlateReader:
    """Load the models on first use, inside the process that runs them."""
    return PlateReader()


@spaces.GPU(duration=30)  # runs in a worker process on a ZeroGPU Space, does nothing elsewhere
def read_plates(image, conf):
    return get_reader().read(image, conf)


def predict(image, conf):
    if image is None:
        raise gr.Error("Please upload an image first.")
    bgr = image[:, :, ::-1].copy()
    plates = read_plates(bgr, conf)
    rows = [
        [
            p.display,
            "yes" if p.valid else "no",
            "-" if p.det_score is None else f"{p.det_score:.2f}",
            f"{p.rec_score:.2f}",
        ]
        for p in plates
    ]
    return draw_plates(bgr, plates)[:, :, ::-1], rows


demo = gr.Interface(
    fn=predict,
    inputs=[
        gr.Image(type="numpy", label="Image"),
        gr.Slider(0.05, 0.95, value=DET_CONF, step=0.05, label="Minimum confidence"),
    ],
    outputs=[
        gr.Image(label="Result"),
        gr.Dataframe(headers=["Plate", "Valid format", "Detection", "Reading"], label="Plates"),
    ],
    title="Vietnamese License Plate Reader",
    description=MODE_NOTES[MODE],
    flagging_mode="never",
)

if __name__ == "__main__":
    demo.launch()
