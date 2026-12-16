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

**Status:** both models are trained and scored (`reports/eval_*.json`). The full write-up is still to come.

**Links:** [demo Space](https://huggingface.co/spaces/ReynoldJN/license-plate-reader) ·
[code](https://github.com/nmq231293/license-plate-reader) ·
[model weights](https://huggingface.co/ReynoldJN/license-plate-reader-weights)

## Pipeline

```
image -> YOLO plate detector -> crop + preprocess -> recogniser (own CRNN-CTC) -> "51G-123.45"
```

All models run as ONNX on CPU. PyTorch is only needed for training.

## Try the trained models

Needs Python 3.11 or newer, no GPU and no training. In PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt gradio spaces
$env:WEIGHTS_REPO = "ReynoldJN/license-plate-reader-weights"
python app.py
```

On Linux or macOS, use `source .venv/bin/activate` and `export WEIGHTS_REPO=...`. `gradio` and `spaces` are not in
`requirements.txt` because the Hugging Face Space installs them itself. Without `WEIGHTS_REPO`, the app uses the
models in `weights/`, for example your own. With no models there, it falls back to the pretrained PP-OCR.

## Train everything yourself, for free

You need a free [Roboflow](https://app.roboflow.com) account. Its private API key downloads the public source data.

| Where | How |
|---|---|
| Google Colab (free GPU) | [Open `train_free.ipynb` in Colab](https://colab.research.google.com/github/nmq231293/license-plate-reader/blob/main/notebooks/train_free.ipynb), choose a T4 GPU, run all cells |
| Kaggle (free GPU) | Create a notebook, *File > Import Notebook*, choose `notebooks/train_free.ipynb`, switch on GPU and Internet |
| Your own computer | The commands below, or the same notebook in Jupyter |

```powershell
pip install -r requirements-train.txt
$env:ROBOFLOW_API_KEY = "your key"
python -m src.run_all --quick    # optional: 1 epoch, only checks that everything works
python -m src.run_all
```

- **NVIDIA GPU:** first install PyTorch with CUDA, using the command from
  [pytorch.org](https://pytorch.org/get-started/locally/). The default Windows package only uses the CPU.
- **Out of GPU memory:** add `--batch 4`. The default depends on the GPU memory.
- **After an interruption:** run the same command again. It skips finished steps. The detector continues from its last
  epoch, the recogniser starts again.
- `run_all` overwrites the files in `reports/`. `git restore reports` brings back the published numbers.

`notebooks/train_colab.ipynb` is the author's own version. It needs access to a private copy of the prepared data.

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
| `src/run_all.py` | The whole process in one command: data, training, export, scoring |
| `src/pipeline.py` | Detector, recognisers and the full `PlateReader` |
| `src/preprocess.py` | Crop, contrast, two-row stitching, resize (shared by training and inference) |
| `src/layout.py` | Puts characters or text pieces in reading order |
| `src/charset.py` | Character set, plate format, CTC decoding |
| `src/metrics.py` | Plate accuracy and character error rate |
