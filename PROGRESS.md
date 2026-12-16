# Progress note (2026-12-17)

## Done
- **Setup:** GitHub repo, HF Space (ZeroGPU) and weights repo are live.
- **Data:** downloaded, cleaned, split and checked. **The split is frozen.** Details: `docs/DATA.md`.
- **Training:** CRNN and YOLO26n trained on Colab, ONNX files in the weights repo.
- **Scoring:** `reports/eval_rec.json`, `eval_det.json`, `eval_e2e.json`. The app threshold (0.40) comes from validation.
- **Reproducible for free:** `src/run_all.py` and `notebooks/train_free.ipynb`.

## Next steps
1. Optional: YOLO11n comparison, trained by `notebooks/train_colab.ipynb`.
2. Update the Space to the trained models and check it.
3. Model card, report, demo script, tag `v1.0`. Monitoring if time allows.

`data/` is not in git. To rebuild it, run `python -m src.run_all` (the first three steps).
