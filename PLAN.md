# PLAN.md — VN License Plate Reader (5-day plan)

**Dec 15 → Dec 19, with Dec 20 as the hard deadline and buffer.** If a day finishes early, start the next
phase immediately. **[MUST]** is required for the grade and **[BONUS]** is extra credit. Finish all MUST
items first. Work autonomously by the rules in `CLAUDE.md`.

Steps marked 👤 need the user (accounts, logins, running Colab). Prepare everything around them so that
each user step takes only a few minutes.

---

## Day 1 (Dec 15) — Setup + data

### Phase 0 — Setup [MUST]
**Accounts: none exist yet.**
- 👤 The user installs or confirms the GitHub CLI and runs `gh auth login`, and runs `hf auth login`
  (from `huggingface_hub`) with a write token. The user types tokens; Claude never handles them.
- Ask the user once for confirmation (this touches the user's accounts), then create:
  1. GitHub repo `license-plate-reader` (public): `gh repo create license-plate-reader --public --source . --push`
  2. HF Space `license-plate-reader` (Gradio SDK, **ZeroGPU**, public). Free accounts can no longer create
     CPU basic Gradio Spaces; they can host 2 ZeroGPU ones. Fallback: HF PRO (paid, ask the user first).
  3. HF model repo `license-plate-reader-weights` (public)
  4. GitHub secret `HF_TOKEN` for the sync workflow (the user pastes the value: `gh secret set HF_TOKEN`)
  If the CLI route fails, give the user the exact web steps instead.
- Write the real links into the "Accounts & links" section of `CLAUDE.md` and into `README.md`.

**Code skeleton:**
```
app.py                 # Gradio entry point (HF Space)
api/main.py            # FastAPI (bonus)
src/
  charset.py           # charset, normalize(), plate regex, pretty()
  layout.py            # reading order: boxes with text -> one string
  preprocess.py        # crop, CLAHE, two-row stitch, resize/pad (shared by train + inference)
  pipeline.py          # ONNX detector + recognizers + PlateReader (torch-free)
  metrics.py           # plate accuracy, CER
  models/crnn.py
  data/  prepare_det.py, make_rec_set.py, rec_dataset.py
  train_det.py  train_rec.py  export_rec.py  evaluate.py
configs/  plate_det.yaml  det_train.yaml
notebooks/train_colab.ipynb
docs/  DATA.md  MODEL_CARD.md  REPORT.md
reports/               # metrics JSON + plots (committed)
tests/
requirements.txt       # runtime: numpy, opencv-python-headless, onnxruntime, rapidocr, huggingface_hub
requirements-train.txt # + torch, ultralytics, pandas, pyyaml, roboflow, matplotlib
.gitignore  README.md (with HF front matter)
.github/workflows/  ci.yml (ruff + pytest), sync_to_hf.yml (push to Space on main)
```
- `PlateReader` baseline mode: when no detector weights exist, PP-OCR reads all text lines, merges
  two-row plates, and flags plate-like strings. The app says honestly that it is a baseline.
- Unit tests with synthetic arrays only: `normalize`, `pretty`, `ctc_greedy_decode`, YOLO post-processing
  (both layouts), two-row merge, `chars_to_text`.
- Push, then check that the Space builds and runs in baseline mode.

### Phase 1 — Data [MUST]
- Pick from Roboflow Universe (search "vietnam license plate"):
  (a) a **plate-level** box set for the detector (1-row and 2-row plates);
  (b) a **character-level** set (class = character), for example "Viet Nam OCR plate" (~3.8k images). It is
  used to rebuild the plate text for the recognizer.
  Use Roboflow's API with the user's key (its pages refuse automated reads). The example name above is not
  confirmed to exist, so check each candidate for: raw version without augmentation (flips ruin text),
  licence, class list, and **full scenes vs. cropped plates** (this decides how Phase 5 gets its test set).
  Pick sensible sets on your own; ask only if a licence looks restrictive. Record the URL, version,
  licence and counts in `docs/DATA.md`.
- 👤 `ROBOFLOW_API_KEY`: the user puts it in an env var / Colab secret.
- `prepare_det.py`: merge → one class `license_plate` → drop broken labels → dHash dedupe (also across
  sources, against augmented-copy leakage) → 70/15/15 split with seed 42 → `data/det/` + `eda.json`.
- **One split for both tasks.** Dedupe and split the detector and recognizer sources together, so an image in
  any test split is in no training split. For the recognizer also group by plate text: the same vehicle in
  several photos must stay in one split (dHash alone does not catch this).
- Quick EDA in `reports/eda/`: split counts, box-size histogram, 1-row vs 2-row ratio, a sample grid.
- Zip `data/det` and `data/rec` so they are ready to upload to Google Drive for Colab.

**End of day 1:** links live, Space runs the baseline, data split frozen.

---

## Day 2 (Dec 16) — Feature engineering + detector

### Phase 2 — Feature engineering [MUST]
- Detection: `configs/det_train.yaml` with augmentations (HSV for day/night, scale for near/far, small
  rotation and perspective, mosaic + close_mosaic). Explain each value briefly in the chat.
- Recognition: `make_rec_set.py --chars` rebuilds the plate text (rows by y, then x) and makes padded
  crops → `data/rec/{train,val,test}.csv`. Validate against the plate regex, then fix or drop the bad rows
  and log the counts.
- `preprocess.py`: gray → CLAHE → two-row stitch → 32×192 with padding → [-1, 1]. Save a before/after grid.
- CRNN augmentation: small affine, brightness/contrast, blur, down-up scaling, no flips.
- If the recognizer has fewer than ~3k training crops or some letters are very rare, add rendered synthetic
  plates to the **training split only**.
- Write `train_rec.py` today too, so that one Colab session can train both models.

### Phase 3 — Detector [MUST]
- `notebooks/train_colab.ipynb`, runnable top to bottom:
  1. mount Drive
  2. clone the repo and install
  3. unzip data to `/content`
  4. train **YOLO26n** (COCO-pretrained, ~60 epochs, patience 15, imgsz 640) and save `runs/` to Drive
     (use `resume=True` if disconnected)
  5. evaluate on test
  6. export ONNX
  7. upload `plate_det.onnx` to the HF model repo
  The same notebook also has the CRNN section (Phase 4), so one Colab session can do both.
- 👤 The user runs the notebook on a T4 or L4 GPU.
- Results → `reports/det_metrics.json` (mAP50, mAP50-95, P, R, CPU latency of the ONNX model) + PR curve +
  a short error grid (misses and false positives with notes).
- Score the exported ONNX through `src/pipeline.py` as well, because that is the code the app runs.
- Pick the confidence threshold on **val** (best F1), then report test once.
- YOLO11n comparison: only if Day 2 ends early.

---

## Day 3 (Dec 17) — Recognizer

### Phase 4 — Recognizer [MUST]
- PP-OCR baseline on `data/rec/test.csv` → plate accuracy, CER, latency → `reports/rec_baseline.json`.
  Test it two ways for a fair comparison: full PP-OCR on the crop, and its recogniser alone on the same
  stitched one-line crop that the CRNN gets.
- CRNN-CTC (`train_rec.py`, AdamW + OneCycle, blank = 0): first a 200-sample overfit sanity check,
  then the full run on Colab. Save the curves to `reports/rec_curves.png`.
- Explain in the chat: CNN + BiLSTM, what CTC solves, greedy decoding, and height → 1 / width → timesteps.
- Compare CRNN vs PP-OCR on the same test set, split into 1-row and 2-row plates, and list the
  most-confused characters.
- Export the best CRNN to ONNX, check it matches PyTorch on 20 samples, and upload `plate_rec.onnx`.
- If PP-OCR wins, keep it as the default and report that honestly.

---

## Day 4 (Dec 18) — Scoring + deployment

### Phase 5 — End-to-end scoring [MUST]
- Build an e2e test set from the char-level **test** images (`image_path, plate_text`). If those are only
  cropped plates, take ~100 detector **test** images instead: pre-fill the text with PP-OCR and 👤 the user
  corrects the CSV (~15 min).
- `evaluate.py --e2e`: a plate counts as correct only if it is detected (IoU ≥ 0.5) and its text matches
  exactly. Report e2e accuracy, the detection-miss rate, the recognition-error rate, and CPU latency
  p50/p95. Write it all to `reports/metrics.json`, which is the only source for README numbers.

### Phase 6 — Deployment [BONUS, high priority]
- The app downloads the ONNX weights with `hf_hub_download` at start-up. Space v1 runs in trained mode,
  with a confidence slider and examples from the test split (only if the licence allows).
- If time allows: FastAPI `POST /predict`, `GET /health`, and a `Dockerfile` (python:3.11-slim).

---

## Day 5 (Dec 19) — Docs, polish, submit

### Phase 8 — Documentation [MUST]
- `README.md`: problem, links, architecture, how to install/train/evaluate/run, results table (from
  `reports/metrics.json`), limitations.
- `docs/MODEL_CARD.md`: both models (architecture, data, metrics, intended use, limitations such as night,
  glare and special-colour plates, plus a privacy note because plates are personal data). State that
  Ultralytics YOLO is AGPL-3.0, and add a matching `LICENSE` after the user confirms.
- `docs/DATA.md`: sources, licences, cleaning, split counts.
- `docs/REPORT.md`: walk through the teacher's diagram (dataset → feature engineering → data pipeline →
  detection + recognition → scoring → deployment → monitoring), experiments, lessons learned.
- A 5-image demo script for the presentation: easy, 2-row, night, small, failure case.

### Phase 7 — Monitoring [BONUS, only if time is left]
- Log each request as a JSON line (latency, number of plates, mean confidence, error flag), track the
  rolling error rate, and show a warning or call a webhook above a threshold. Add a small stats panel in the Space.

**End of day 5:** CI green, Space works in trained mode, docs complete, tag `v1.0`.
Dec 20 is buffer only.
