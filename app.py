"""Gradio demo (Hugging Face Space entry point)."""

import logging
import os
import time
from functools import cache
from pathlib import Path

import gradio as gr
import spaces
from spaces.zero.errors import ZeroGPUQueueTimeout, ZeroGPUQuotaExceeded

from src import web
from src.monitor import Monitor
from src.pipeline import DET_CONF, DET_FILE, PlateReader, draw_plates
from src.weights import download_weights

logging.basicConfig(level=logging.INFO)
log = logging.getLogger("app")


def prepare_weights() -> None:
    """Fetch the ONNX weights. If that fails, the app uses local weights or starts in baseline mode."""
    author = os.environ.get("SPACE_AUTHOR_NAME")  # set by Hugging Face inside a Space
    repo = os.environ.get("WEIGHTS_REPO") or (f"{author}/license-plate-reader-weights" if author else None)
    if repo is None:
        log.info("No weights repo configured, using local weights/ only")
        return
    try:
        download_weights(repo)
    except Exception as error:  # the demo must still start without weights
        log.warning("Could not download the weights from %s: %s", repo, type(error).__name__)


prepare_weights()
BASELINE = not Path("weights", DET_FILE).exists()
log.info("Running in %s mode", "baseline" if BASELINE else "trained")
monitor = Monitor()


@cache
def get_reader() -> PlateReader:
    """Load the models on first use, inside the process that runs them."""
    return PlateReader()


def run_models(image, conf):
    return get_reader().read(image, conf)


# A free Space must use ZeroGPU: the call runs in a worker process there, and does nothing special elsewhere
run_on_zerogpu = spaces.GPU(duration=15)(run_models)


def read_plates(image, conf):
    try:
        return run_on_zerogpu(image, conf)
    except (ZeroGPUQuotaExceeded, ZeroGPUQueueTimeout) as error:
        # Visitors have a small daily GPU limit. Our models run on the CPU anyway, so no GPU is needed.
        log.info("%s, reading on the CPU", type(error).__name__)
        return run_models(image, conf)


def predict(image, conf):
    """Returns the photo with boxes, the plate cards and the monitoring line."""
    if image is None:
        raise gr.Error("Please choose a photo first.")
    bgr = image[:, :, ::-1].copy()
    start = time.perf_counter()
    try:
        plates = read_plates(bgr, conf)
    except Exception as error:
        monitor.record(time.perf_counter() - start, error=type(error).__name__)
        raise
    monitor.record(time.perf_counter() - start, [p.rec_score for p in plates])
    return draw_plates(bgr, plates)[:, :, ::-1], web.plate_cards(plates), monitor.summary()


def choose_sample(event: gr.SelectData) -> str:
    return web.SAMPLES[event.index][0]


with gr.Blocks(title="Vietnamese License Plate Reader") as demo:
    gr.HTML(web.HERO, padding=False)
    gr.HTML(web.HOW_TO, padding=False)
    if BASELINE:
        gr.Markdown(web.BASELINE_NOTE)

    samples = gr.Gallery(
        web.SAMPLES,
        label="Sample photos",
        show_label=False,
        buttons=[],
        elem_id="samples",
        columns=6,
        height="auto",
        object_fit="cover",
        allow_preview=False,
        interactive=False,
    )
    with gr.Row():
        with gr.Column():
            photo = gr.Image(type="numpy", label="Your photo", height=380)
            button = gr.Button("Read the plates", elem_id="read-button")
            with gr.Accordion("Settings and tips", open=False):
                conf = gr.Slider(
                    0.05,
                    0.95,
                    value=DET_CONF,
                    step=0.05,
                    label="Minimum confidence",
                    info="Lower finds more plates, but also more wrong ones.",
                )
                gr.Markdown(web.TIPS)
        with gr.Column():
            result = gr.Image(label="Plates found", height=380, interactive=False)
            cards = gr.HTML(web.WAITING, padding=False)

    gr.HTML(web.ABOUT, padding=False)
    with gr.Accordion("Service status", open=False):
        status = gr.Markdown(monitor.summary())

    job = {"fn": predict, "inputs": [photo, conf], "outputs": [result, cards, status]}
    button.click(**job, api_name="predict")
    samples.select(choose_sample, None, photo, api_visibility="private").then(**job, api_visibility="private")

font = [gr.themes.GoogleFont("Barlow", weights=(400, 600)), "system-ui", "sans-serif"]
theme = gr.themes.Base(primary_hue="blue", neutral_hue="slate", font=font)

if __name__ == "__main__":
    demo.launch(theme=theme, head=web.HEAD)
