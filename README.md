---
title: License Plate Reader
emoji: 🚗
colorFrom: blue
colorTo: green
sdk: gradio
sdk_version: 6.33.0
python_version: "3.12"
app_file: app.py
pinned: false
---

# License Plate Reader

Finds Vietnamese license plates in an image and reads their text. Deep Learning course capstone.

**Status:** setup phase. The app runs in *baseline mode*: no plate detector has been trained yet, so a
pretrained OCR model (PP-OCR) reads the whole image and text in the Vietnamese plate format is kept.

**Links:** [demo Space](https://huggingface.co/spaces/ReynoldJN/license-plate-reader) ·
[code](https://github.com/nmq231293/license-plate-reader) ·
[model weights](https://huggingface.co/ReynoldJN/license-plate-reader-weights)

## Planned pipeline

```
image -> YOLO plate detector -> crop + preprocess -> recogniser (own CRNN-CTC or PP-OCR) -> "51G-123.45"
```

All models run as ONNX on CPU. PyTorch is only needed for training.

## Run locally

Python 3.11 or newer, in PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt gradio spaces
python app.py
```

`gradio` and `spaces` are not in `requirements.txt` because the Hugging Face Space installs them itself.

## Test

```powershell
pip install ruff pytest
ruff check .
pytest
```

## Code

| File | Purpose |
|---|---|
| `app.py` | Gradio demo |
| `src/pipeline.py` | Detector, recognisers and the full `PlateReader` |
| `src/preprocess.py` | Crop, contrast, two-row stitching, resize (shared by training and inference) |
| `src/layout.py` | Puts characters or text pieces in reading order |
| `src/charset.py` | Character set, plate format, CTC decoding |
| `src/metrics.py` | Plate accuracy and character error rate |
