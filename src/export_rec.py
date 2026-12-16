"""Export the best CRNN to ONNX and check that it gives the same output as PyTorch.

Usage: python -m src.export_rec     (runs/rec/best.pt -> weights/plate_rec.onnx)
"""

from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
from torch import nn

from src.data.rec_dataset import PlateDataset
from src.models.crnn import CRNN
from src.pipeline import REC_FILE
from src.preprocess import REC_HEIGHT, REC_WIDTH


def main() -> None:
    checkpoint = torch.load("runs/rec/best.pt", map_location="cpu")
    crnn = CRNN()
    crnn.load_state_dict(checkpoint["model"])
    model = nn.Sequential(crnn, nn.Softmax(dim=2)).eval()  # the app expects probabilities

    path = Path("weights") / REC_FILE
    path.parent.mkdir(exist_ok=True)
    example = torch.zeros(1, 1, REC_HEIGHT, REC_WIDTH)
    torch.onnx.export(
        model, (example,), str(path), input_names=["image"], output_names=["probs"], dynamo=False
    )

    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    dataset, worst = PlateDataset("val", limit=20), 0.0
    for image, _ in dataset:
        with torch.no_grad():
            expected = model(image[None]).numpy()
        worst = max(
            worst, float(np.abs(session.run(None, {"image": image[None].numpy()})[0] - expected).max())
        )
    assert worst < 1e-3, f"ONNX differs from PyTorch by {worst}"
    print(f"saved {path} (epoch {checkpoint['epoch']}), largest difference on 20 plates: {worst:.1e}")


if __name__ == "__main__":
    main()
