# Model card

Two models work together. Both run as ONNX on a CPU. Numbers come from `reports/`.

## Plate detector: `plate_det.onnx`

| | |
|---|---|
| Architecture | YOLO26n (Ultralytics), one class, 2.5 million parameters, input 640×640 |
| Start | Weights pretrained on COCO |
| Training | 60 epochs on 5,038 photos, batch 32, settings in `configs/det_train.yaml` |
| Output | Plate boxes with a confidence score |
| Threshold | 0.40, the best F1 on the validation split |

| Test split, 1,114 photos with 1,123 plates | Precision | Recall |
|---|---|---|
| All | 97.4% | 98.1% |
| Parking lot | 99.5% | 99.0% |
| City | 96.8% | 98.0% |
| Street | 92.0% | 95.9% |

mAP50 is 98.9% and mAP50-95 is 79.0% (`det_yolo26n.json`, PyTorch model).

## Plate recogniser: `plate_rec.onnx`

| | |
|---|---|
| Architecture | Own CRNN: CNN, 2-layer bidirectional LSTM, CTC output. 1.3 million parameters |
| Input | Grey plate crop, 32×192. The two rows of a square plate are placed side by side first |
| Output | 48 time steps × 37 classes (`0-9`, `A-Z`, CTC blank) |
| Training | From scratch, 60 epochs on 1,968 real and 6,000 synthetic plates. Best epoch on validation: 43 |

| Test split, 407 plates | CRNN | PP-OCR, best setup |
|---|---|---|
| Whole plate correct | **93.9%** | 86.5% |
| Character error rate | **0.7%** | 1.8% |
| One-row plates | 97.4% | **98.2%** |
| Two-row plates | **92.5%** | 81.9% |

## Both together

On 324 full test photos, all from the parking lot source, 92.9% of plates were found and read completely right. All
errors were reading errors. One photo takes 78 ms (median) on a laptop CPU (Intel Core i7-7700HQ).

## Intended use

Course project and demonstration: reading Vietnamese plates in clear photos.

**Not intended** for law enforcement, access control without a human check, or tracking people. About 1 in 14 plates
is read wrongly even in the easier parking-lot photos.

## Limitations

- Weak on blurred, tilted or cut-off plates, and at night. Plates narrower than 20 pixels (photo resized to 640) are
  mostly missed: 3 of 12 were found in the test photos.
- The full pipeline is only scored on parking-lot photos, because only those have verified plate text. Expect lower
  accuracy on the street.
- Few blue, red and yellow plates in the recognition data, so reading them is hardly tested.
- Few examples of the letter **R** in real plates.
- Similar characters are sometimes confused, for example C and L, or 8 and B.

## Privacy

A licence plate can identify a vehicle owner, so it is personal data. The prepared dataset is not published, apart from
six sample photos, and the web page and API do not log plate texts. Anyone who uses the models on real traffic must follow the local data protection law.

## Licences

- The detector was trained with Ultralytics YOLO, which is licensed under AGPL-3.0. The code of this project uses the
  same licence.
- Training data: see [DATA.md](DATA.md).
- PP-OCR, used as the baseline, comes from PaddleOCR through `rapidocr` (both Apache-2.0).
