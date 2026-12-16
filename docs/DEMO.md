# Demo script (about 5 minutes)

Open the [demo](https://huggingface.co/spaces/ReynoldJN/license-plate-reader) and send one photo a few minutes before
the presentation, because the first request is slow. Backup without internet: `python app.py`, then
http://localhost:7860.

The photos are in `data/det/images/test/` on the author's computer. They all come from the **test split**, so the models
never saw them in training.

| # | Photo | Shows | Expected result | What to say |
|---|---|---|---|---|
| 1 | `parking_CarLongPlate356.jpg` | Easy one-row plate | 51F-220.29 | YOLO finds the box, the CRNN reads the crop |
| 2 | `parking_xemay146.jpg` | Two-row motorbike plate | 59H1-193.74 | Both rows are placed side by side, so the CRNN reads one line. This is where it beats PP-OCR most |
| 3 | `city_Tgmt_0642.jpg` | Night | 29C-735.87 | Contrast enhancement (CLAHE) and brightness augmentation help here |
| 4 | `street_annguyen3528_5809.jpg` | Small, distant plate | 51G-263.33 | The detector sees the plate only about 39 pixels wide |
| 5 | `parking_xemay1857.jpg` | Reading mistake | 59**L**2-118.94, correct is 59**C**2-118.94 | Found correctly, one letter wrong with a high score. Similar characters are the main source of errors |

Extra failure, if there is time: `street_annguyen3528_5274.jpg`, a blurred car at night. No plate is found at the
default confidence of 0.40.

## Likely questions

- **Why two models?** Finding and reading are different tasks. Each model can be small, trained on its own data and
  scored on its own.
- **Why CTC?** It learns from the plate text alone. Nobody has to mark where each character is.
- **Why not only use PP-OCR?** It was measured first as the baseline. It is a little better on one-row plates, but
  clearly worse on two-row ones.
- **Why no bigger model?** On the 324 full photos the detector misses no plate. The remaining errors are reading
  errors between similar characters, so more real training plates are the better next step.
- **How do you know the score is honest?** The test split was frozen before training, photos of the same labelled plate
  stay in one split, and the threshold was chosen on validation.
