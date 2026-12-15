# CLAUDE.md — VN License Plate Reader (DL capstone)

## Project
Deep Learning course capstone: a complete pipeline that **detects** Vietnamese license plates in an
image (Object Detection) and **reads** the plate text (Object Recognition / OCR).

- **Hard deadline: 2026-12-20. Target: done by 2026-12-19, and earlier is better.** The phase plan is in
  `PLAN.md`. Speed matters, so choose the simplest approach that is correct and explainable.
- Required for grading: dataset preparation → feature engineering → training → scoring/evaluation.
- Bonus (higher grade): deployment (HuggingFace Space is the main target; FastAPI + Docker is optional),
  monitoring (error rate, alerts).
- The teacher cares most that the student **understands** every step and that the product **works**.
- Documentation (README, model card, data card) must be in English.

## Accounts & links — NOT CREATED YET
None of these exist yet. Phase 0 creates them (see PLAN.md, "Setup"). Update this section once they exist.
- GitHub repo: `license-plate-reader` (public) → https://github.com/<github-user>/license-plate-reader
- HF Space (Gradio, ZeroGPU, public): `license-plate-reader` → https://huggingface.co/spaces/<hf-user>/license-plate-reader
- HF model repo for weights: `license-plate-reader-weights` → https://huggingface.co/<hf-user>/license-plate-reader-weights

## Architecture
```
image ─► YOLO plate detector (fine-tuned, ONNX) ─► crop + preprocess ─► recognizer (ONNX) ─► "51G-123.45"
                                                                         ├─ CRNN-CTC (own, PyTorch → ONNX)
                                                                         └─ PP-OCR pretrained (baseline, via RapidOCR)
```
- Detector: Ultralytics **YOLO26n**, fine-tuned on Colab GPU. YOLO11n comparison only if time allows.
- Recognizer: own **CRNN + CTC** in PyTorch. **PP-OCR** (PaddleOCR models as ONNX through `rapidocr`)
  is the pretrained baseline that the CRNN must be compared against.
- Runtime (app/API) uses only `numpy`, `opencv-python-headless`, `onnxruntime`, `rapidocr`,
  `huggingface_hub`. **No torch at runtime.** Training code may use torch and ultralytics.

## Environment
- Local: Windows + PowerShell, `.venv` on Python 3.13 (3.11 is not installed); CI and the Space use 3.12. Training runs on **Google Colab Pro (T4 or L4)** through
  `notebooks/train_colab.ipynb`. The user runs the notebook, because Claude cannot drive Colab, so make the
  notebook runnable top to bottom with no edits except the secrets cell. CPU is fine for inference and tests.
- Secrets live only in environment variables or Colab secrets (`ROBOFLOW_API_KEY`, `HF_TOKEN`). Never print,
  log or commit them. The user enters tokens and logins (`gh auth login`, `hf auth login`) themselves.
- `data/`, `runs/`, `weights/*.onnx`, `*.pt` are git-ignored. Weights live in the HF model repo and are
  downloaded by the app at start-up.

## How to work: autonomy
Work **autonomously**. Do not ask for approval between steps or phases. At the end of each phase,
write a short summary (what was done, key numbers, anything the user should look at) and continue.

**Ask the user first only when a step:**
- touches the user's personal data or personal information;
- changes the user's computer outside this repo (system-wide installs, PATH or registry changes, deleting
  or moving files outside the repo);
- touches the user's accounts: creating a GitHub repo, HF Space or HF model repo, changing repo settings or
  secrets, making something public, using tokens. **Exception:** once the project's own repo, Space and model
  repo exist, routine `git push` to them and uploading weights to the model repo need no confirmation;
- costs money or Colab compute units beyond the planned training runs;
- feels risky or irreversible (force-push, history rewrite, deleting data or experiment results, dataset
  licences that look restrictive).

In every other case, pick a sensible default, write the choice down in the phase summary, and keep going.

## Working rules
- Write all code, comments, docs and commit messages in English. Talk to the user in the language they write in.
- Code comments are brief, like a real work project. Put longer teaching explanations in the chat.
- For every ML decision (model choice, loss, augmentation, metric, threshold), explain in the chat
  **what** it is, **why** it was chosen over alternatives, and **how** it works. Keep it tight to save
  time. Non-ML parts (packaging, CI, Docker) need only a short how-to.
- **Never invent or estimate metrics.** Every number in the docs must come from a file in `reports/`
  produced by a script in this repo. If a result is weak, say so and analyse it; do not hide it.
- The test split is frozen after Phase 1. Never tune on it.
- Make small commits per logical step (`feat:`, `fix:`, `docs:`, `data:`, `train:`).
- Prefer simple, readable code over clever code. The student must be able to explain every file.

## Known gotchas (found while prototyping)
- Ultralytics ONNX export of YOLO26n gave the raw head layout `(1, 4+nc, 8400)` in testing, not the
  NMS-free `(1, N, 6)` one. ONNX post-processing must handle both (NMS via `cv2.dnn.NMSBoxes` for the raw case).
- Motorbike / square plates have **two rows**. For the CRNN, split the crop at mid-height and place the
  rows side by side (one text line) when `w/h < 2.0`. Never use horizontal flip as augmentation for recognition.
- PP-OCR often splits one plate row into several pieces. To join them, group the pieces into rows
  (y-centres closer than half a line height), then sort each row by x. Sorting by `(y, x)` alone gives wrong order.
- Normalise text before comparing (upper-case, drop `-`, `.`, spaces). Plate regex on normalised text:
  `^\d{2}[A-Z]{1,2}\d?\d{4,5}$`. Display formatting must prefer a 5-digit tail (lazy `\d??`).
- CTC loss usually sits near ~3.0 for several epochs before it drops. Do not stop a CRNN run early because of that.
- HF Space: the root `README.md` needs the YAML front matter (`sdk: gradio`, `app_file: app.py`).
  Do **not** list `gradio` in `requirements.txt`, because the Space installs it from `sdk_version`.
- Free HF accounts can only host Gradio Spaces on **ZeroGPU** (Python 3.10 or 3.12, max 2). `@spaces.GPU` runs
  the function in a separate worker process, so create the ONNX sessions inside it, not at import time.
- The `rapidocr` wheel ships its ONNX models, so no download at runtime.
