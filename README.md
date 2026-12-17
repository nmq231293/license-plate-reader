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

**Links:** [live demo](https://reynoldjn-license-plate-reader.hf.space) ·
[demo on Hugging Face](https://huggingface.co/spaces/ReynoldJN/license-plate-reader) ·
[code](https://github.com/nmq231293/license-plate-reader) ·
[model weights](https://huggingface.co/ReynoldJN/license-plate-reader-weights)

## Pipeline

```
image -> YOLO plate detector -> crop + preprocess -> recogniser (own CRNN-CTC) -> "51G-123.45"
```

All models run as ONNX on CPU. PyTorch is only needed for training.

## Results

Measured on test photos that were never used for training or tuning. PP-OCR is a pretrained OCR model, used as the
baseline with the same plate detector.

| | This project (CRNN) | PP-OCR, best setup for each row |
|---|---|---|
| Plate text completely right, 407 plate crops | **93.9%** | 86.5% |
| of these, two-row plates | **92.5%** | 84.6% |
| Found and read completely right, 324 full photos | **92.9%** | 88.6% |
| Median time per full photo, laptop CPU | **78 ms** | 707 ms |

The detector finds 98.1% of the plates in 1,114 test photos, with 97.4% precision. Main limits: tiny or blurred plates,
similar characters such as C and L, and full photos scored on one parking-lot source only.

Documents: [report](https://github.com/nmq231293/license-plate-reader/blob/main/docs/REPORT.md) · [data](https://github.com/nmq231293/license-plate-reader/blob/main/docs/DATA.md) · [model card](https://github.com/nmq231293/license-plate-reader/blob/main/docs/MODEL_CARD.md)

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

## REST API and Docker

The same models are also available as an API, without the web page. With [Docker](https://www.docker.com) running:

```powershell
docker build -t plate-reader .
docker run --rm -p 8000:8000 plate-reader
```

The image contains the models, so the container needs no internet. Without Docker:

```powershell
pip install -r requirements-api.txt
python -m src.weights
uvicorn api.main:app --port 8000
```

Open http://localhost:8000/docs to try it in the browser, or send a photo from PowerShell:

```powershell
curl.exe -F "file=@assets/samples/car.jpg" http://localhost:8000/predict
```

```json
{"plates": [{"text": "30A37519", "display": "30A-375.19", "valid_format": true, "box": [180, 349, 460, 451],
             "detection_score": 0.875, "reading_score": 1.0}], "milliseconds": 102.6}
```

| Address | Purpose |
|---|---|
| `POST /predict?conf=0.4` | Reads the plates in one photo, at most 10 MB. `conf` is the minimum detection confidence |
| `GET /health` | `ok` or `degraded`, with the error rate of the last 100 requests |
| `GET /docs` | Interactive documentation |

The API has no login or request limit. Add both before opening it to the internet.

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

`run_all.py` contains no training code. It only starts these scripts in order, and each one also runs on its own with
`python -m <script>`:

| Step | Script | What it does | Result |
|---|---|---|---|
| `download` | `src.data.download` | Downloads the four public datasets | `data/raw/` |
| `det-data` | `src.data.prepare_det` | Removes bad photos and duplicates, splits the rest | `data/det/` |
| `rec-data` | `src.data.make_rec_set` | Cuts out plates with their text, draws synthetic ones | `data/rec/` |
| `train-rec` | `src.train_rec` | Trains the CRNN that reads plates | `runs/rec/best.pt` |
| `export-rec` | `src.export_rec` | Converts the CRNN to ONNX and checks it | `weights/plate_rec.onnx` |
| `train-det` | `src.train_det` | Trains and converts YOLO26n, which finds plates | `weights/plate_det.onnx` |
| `score-rec` | `src.evaluate rec` | Compares the CRNN with PP-OCR on plate crops | `reports/eval_rec.json` |
| `score-det` | `src.evaluate det` | Chooses the threshold on validation, scores on test | `reports/eval_det.json` |
| `score-e2e` | `src.evaluate e2e` | Scores the full pipeline on whole photos | `reports/eval_e2e.json` |

To continue from one step, use for example `python -m src.run_all --from train-det`.

- **NVIDIA GPU:** first install PyTorch with CUDA, using the command from
  [pytorch.org](https://pytorch.org/get-started/locally/). The default Windows package only uses the CPU.
- **Out of GPU memory:** add `--batch 4`. The default depends on the GPU memory.
- **After an interruption:** run the same command again. It skips finished steps. The detector continues from its last
  epoch, the recogniser starts again.
- `run_all` overwrites the files in `reports/`. `git restore reports` brings back the published numbers.

`notebooks/train_colab.ipynb` is the author's own version. It needs access to a private copy of the prepared data.

## Test

```powershell
pip install -r requirements.txt -r requirements-api.txt ruff pytest httpx
ruff check .
pytest
```

## Code

| File | Purpose |
|---|---|
| `app.py` | Web page (Gradio) |
| `api/main.py` | REST API (FastAPI) |
| `src/run_all.py` | The whole process in one command: data, training, export, scoring |
| `src/pipeline.py` | Detector, recognisers and the full `PlateReader` |
| `src/preprocess.py` | Crop, contrast, two-row stitching, resize (shared by training and inference) |
| `src/layout.py` | Puts characters or text pieces in reading order |
| `src/charset.py` | Character set, plate format, CTC decoding |
| `src/metrics.py` | Plate accuracy and character error rate |
| `src/monitor.py` | Request log, error rate and alert for the web page and the API |
| `src/web.py`, `assets/` | Texts, style and sample photos of the web page |
| `src/weights.py` | Downloads the trained models |
| `src/models/crnn.py` | The CRNN architecture |

## Licence

The code is licensed under [AGPL-3.0](https://github.com/nmq231293/license-plate-reader/blob/main/LICENSE), the same
licence as Ultralytics YOLO, which trains the detector. The photos keep the licences of their sources, listed in
[DATA.md](https://github.com/nmq231293/license-plate-reader/blob/main/docs/DATA.md).
