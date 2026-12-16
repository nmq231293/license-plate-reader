# Progress note (2026-12-16)

## Done
- **Phase 0:** GitHub repo, HF Space (ZeroGPU, baseline mode) and weights repo are live.
- **Phase 1 + most of Phase 2:** data downloaded, cleaned, split and checked. **The split is frozen.**
  Numbers: `reports/data_det.json`, `reports/data_rec.json`, figures in `reports/eda/`.

Data details: `docs/DATA.md`.

## In progress
- Training code is written and tested on small samples. PP-OCR baseline scored: `reports/eval_rec.json`.
- Training runs on Colab through `notebooks/train_colab.ipynb`. It reads the dataset from the private HF repo
  `ReynoldJN/license-plate-reader-data` and uploads ONNX weights and reports to the weights repo.

## Next steps
1. User runs the notebook.
2. Download the weights into `weights/` and the reports into `reports/`.
3. Run `python -m src.evaluate det`, then `rec`, then `e2e`. Set the app threshold from `eval_det.json`.
4. Restart the Space in trained mode, then write the docs (Phase 8).

`data/` is not in git. It is on this PC; to rebuild it, set `ROBOFLOW_API_KEY` and run:
`python -m src.data.download`, `python -m src.data.prepare_det`, `python -m src.data.make_rec_set`,
`python -m src.data.eda`.
