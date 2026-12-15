# Progress note (2026-12-16)

## Done
- **Phase 0:** GitHub repo, HF Space (ZeroGPU, baseline mode) and weights repo are live.
- **Phase 1 + most of Phase 2:** data downloaded, cleaned, split and checked. **The split is frozen.**
  Numbers: `reports/data_det.json`, `reports/data_rec.json`, figures in `reports/eda/`.

## Data decisions (for docs/DATA.md, not written yet)
| Name | Roboflow Universe project / version | Licence | Use |
|---|---|---|---|
| parking | cuong-ta-ulxex/vietnamese-car-license-plate/1 | Public Domain | detector, plate crops, e2e test |
| city | bienso/phat-hien-bien-so-xe-0evvh/1 | CC BY 4.0 | detector |
| street | annguyen/vietnamese-license-plate-nugsi/8 | MIT | detector |
| chars | license-plate-reg/viet-nam-ocr-plate/1 | Public Domain | plate text |

- Dropped: generated copies in `parking`; `greenpack_*` / `carlong_*` in `city` (cropped copies of the parking
  photos); foreign plates in `chars` (`iwt*`, `PlateBaza*`).
- `chars` crops are named after the parking photo they come from, so full photos have verified text.
- Split by vehicle (plate text) for parking and by blocks of 20 neighbouring shots for city and street.
- Labels were compared with PP-OCR and every disagreement was checked by eye: `src/data/label_fixes.csv`
  (empty text = unreadable, dropped). The source has no class for the letter R; fixes and synthetic plates add it.
- 6,000 synthetic plates, training split only.
- Two-row stitch uses a 5% overlap (`ROW_OVERLAP`), chosen on the validation set with PP-OCR.

## Next steps
1. Finish the package install, which was interrupted. The PC has a GTX 1050 Ti (4 GB), so try a CUDA build of
   PyTorch that still supports Pascal GPUs (cu126 index) before falling back to CPU:
   `pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126`, then
   `pip install ultralytics pandas pyyaml onnx nbformat`.
2. Write `src/models/crnn.py`, `src/data/rec_dataset.py`, `src/train_rec.py`, `src/export_rec.py`,
   `src/train_det.py`, `src/evaluate.py`, `configs/` and `notebooks/train_colab.ipynb`.
   None of these exist yet.
3. CRNN: 200-sample overfit check, then the full run. Sample about 60% real and 40% synthetic plates.
4. Measure GPU speed, then train YOLO26n here or on Colab.
5. Write `docs/DATA.md`, then continue with Phase 4 (CRNN vs PP-OCR) in `PLAN.md`.

`data/` is not in git. It is on this PC; to rebuild it, set `ROBOFLOW_API_KEY` and run:
`python -m src.data.download`, `python -m src.data.prepare_det`, `python -m src.data.make_rec_set`,
`python -m src.data.eda`.
