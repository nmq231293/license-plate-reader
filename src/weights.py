"""Download the trained ONNX models from the Hugging Face model repo into weights/.

Usage: python -m src.weights     (repo from WEIGHTS_REPO, default: the author's public repo)
"""

import os

from huggingface_hub import hf_hub_download

from src.pipeline import DET_FILE, REC_FILE

DEFAULT_REPO = "ReynoldJN/license-plate-reader-weights"


def download_weights(repo: str) -> None:
    for filename in (DET_FILE, REC_FILE):
        hf_hub_download(repo, filename, local_dir="weights")


if __name__ == "__main__":
    download_weights(os.environ.get("WEIGHTS_REPO", DEFAULT_REPO))
