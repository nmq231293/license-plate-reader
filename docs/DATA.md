# Data card

All numbers come from `reports/data_det.json`, `reports/data_rec.json` and `reports/eda/eda.json`.

## Sources

Downloaded from Roboflow Universe with `python -m src.data.download`.

| Name | Project and version | Licence | Content |
|---|---|---|---|
| parking | [cuong-ta-ulxex/vietnamese-car-license-plate](https://universe.roboflow.com/cuong-ta-ulxex/vietnamese-car-license-plate) v1 | Public Domain | Parking-lot cameras, cars and motorbikes |
| city | [bienso/phat-hien-bien-so-xe-0evvh](https://universe.roboflow.com/bienso/phat-hien-bien-so-xe-0evvh) v1 | CC BY 4.0 | Parked cars and city traffic |
| street | [annguyen/vietnamese-license-plate-nugsi](https://universe.roboflow.com/annguyen/vietnamese-license-plate-nugsi) v8 | MIT | Street photos, small and distant plates, some at night |
| chars | [license-plate-reg/viet-nam-ocr-plate](https://universe.roboflow.com/license-plate-reg/viet-nam-ocr-plate) v1 | Public Domain | Plate crops with one box per character |

The licences are the ones stated on the project pages.

## Cleaning

- **Generated copies removed.** `parking` contains 4,398 offline-augmented images (`CarLongPlateGen*`, `crop*`, `rotate*`, ...).
- **Hidden copies removed.** 2,736 images in `city` (`greenpack_*`, `carlong_*`) are cropped from the `parking` photos.
- **Near-duplicates removed.** 12 images, found with a 256-bit difference hash (distance of 10 bits or less).
- **Foreign plates removed.** Two file groups in `chars` (`iwt*`, `PlateBaza*`) contain no Vietnamese plates.
- **Photos without a visible plate are kept** as background examples for the detector.

## Plate text labels

Plate text is rebuilt from the character boxes: boxes are grouped into rows, and each row is read left to right.
Each motorbike and car crop in `chars` is named after the `parking` photo it was cut from. This gives verified text
for full photos, which the end-to-end test uses.

The labels were audited. All plates with an invalid format, and all plates where PP-OCR disagreed with the label,
were checked by eye. `src/data/label_fixes.csv` lists every change: 212 corrected texts and 28 unreadable plates that
were dropped. Errors that both the label and PP-OCR share would not be found this way.

The source has no class for the letter **R**. Real examples of it come only from the corrected labels.

## Split

70 / 15 / 15 with seed 42, shared by both tasks and frozen in `src/data/split.csv`, so a rebuilt dataset has the same
train, validation and test photos. Only the synthetic training plates differ. Whole groups are assigned to one split:

- `parking`: all photos with the same plate number
- `city`, `street`: blocks of 20 neighbouring shots, which often show the same vehicle

| | Train | Val | Test |
|---|---|---|---|
| Detection photos | 5,038 | 1,108 | 1,114 |
| Detection plates | 5,506 | 1,159 | 1,123 |
| Real plate crops | 1,968 | 445 | 407 |
| Synthetic plate crops | 6,000 | 0 | 0 |
| End-to-end photos | | | 324 |

Synthetic plates (`src/data/synth_plates.py`) add text variety and rare letters. They are drawn with a general font,
not the official plate font.

![Photos per split](../reports/eda/split_counts.png)
![Plate width](../reports/eda/plate_width.png)
![Letters](../reports/eda/letters.png)

## Known limits

- The sources contain shifted or zoomed copies of some photos that the clean-up did not catch. All copies of a labelled
  plate are in the same split. Parking photos without a text label (about 1,600 of 3,845) are grouped by the PP-OCR reading, so
  a misread copy could end up in another split. This can only affect the detector scores.
- The test sets have fewer distinct plates than photos: 237 in the 407 plate crops, 163 in the 324 full photos. The
  reports therefore also give the accuracy per distinct plate.
- About half of the photos come from the same parking lot, so scores on that source are easier to reach.
- `city` images were stretched to a square by the source, so plates there look slightly distorted.
- Few blue, red and yellow plates have text labels.
- A licence plate can identify a vehicle owner. The prepared dataset is therefore not published.
  Only six unchanged sample photos without people are in `assets/samples/`, for the demo.
