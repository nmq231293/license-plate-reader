# Project report: Vietnamese license plate reader

The goal is a complete pipeline that finds license plates in a photo and reads their text. Every number below comes
from a file in `reports/`, written by a script in this repository.

```
public data → cleaning + split → features → train detector ──┐
                                          → train recogniser ─┴→ ONNX → scoring → web app → monitoring
```

## 1. Dataset

Four public datasets from Roboflow: three with plate boxes, for detection, and one with a box per character, for
reading. [DATA.md](DATA.md) has sources, licences, cleaning and counts.

Two decisions matter most:

- **One frozen split for both tasks.** Photos of the same labelled plate stay together. Otherwise the model could
  remember a plate from training and the test score would be too good.
- **Label audit.** PP-OCR read every plate, and each disagreement with the label was checked by eye. This corrected
  212 labels and removed 28 unreadable plates.

## 2. Feature engineering

| Step | Why |
|---|---|
| Crop with a small margin | A tight box can cut off the first or last character |
| Grey image + CLAHE | Colour does not help reading. CLAHE raises local contrast in dark or glaring photos |
| Two rows placed side by side | CTC reads one line from left to right. Plates with width/height below 2 are cut in the middle. The rule is right for 99.6% of labelled photos |
| Resize to 32×192 with padding | Fixed input size without stretching the characters |
| Augmentation | Rotation, light, blur and low resolution, as in real photos. No flips when reading, because mirrored text is different text |
| 6,000 synthetic plates | More text variety and rare letters, in training only |

## 3. Detection: YOLO26n

**What:** a one-stage detector that predicts all boxes in one pass. **Why:** it is fast on a CPU, and COCO weights mean it
only has to learn what a plate is. **How:** 60 epochs at 640×640 on a Colab GPU.

| Test split | mAP50 | mAP50-95 | Precision | Recall | Parameters |
|---|---|---|---|---|---|
| **YOLO26n** | **98.9%** | **79.0%** | **99.0%** | 97.4% | 2.5 M |
| YOLO11n | 98.8% | 77.9% | 97.4% | **98.0%** | 2.6 M |

Both were trained once with the same data and settings. The difference is small, so it does not prove that one is better.
YOLO26n was the planned model and stayed.

The app runs the ONNX version. Its threshold of 0.40 gave the best F1 on validation. With it, the test precision is
97.4% and the recall 98.1%.

**Error analysis.** Plate size decides most of the result. The width is measured after the photo is resized to 640 pixels:

| Plate width | Plates | Found |
|---|---|---|
| Under 20 px | 12 | 25.0% |
| 20–40 px | 97 | 93.8% |
| 40–80 px | 236 | 99.6% |
| Over 80 px | 778 | 99.4% |

17 of the 1,114 test photos have at least one missed plate. Looking at them, most missed plates are tiny, blurred at
night, seen from the side or cut off by the photo edge.

![Precision and recall](../reports/det_yolo26n_pr_curve.png)

## 4. Recognition: CRNN with CTC

**What:** a CNN turns the plate into 48 columns, a bidirectional LSTM adds context from both sides, and a linear layer
gives one character distribution per column. **Why CTC:** it needs only the plate text. It adds up the probability of all
ways to place the characters on the columns, so nobody has to label positions. **How it is read:** take the best class per
column, merge repeats, then drop blanks.

A first test on 64 plates reached 100%, which shows that the model and loss work. The full training took 60 epochs. The
loss stayed near 3 for the first epochs and then fell quickly, which is normal for CTC. The best epoch on validation was
43, with 96.4% of plates correct. After that the training loss kept falling but validation did not improve.

![Training curves](../reports/rec_curves.png)

PP-OCR is the pretrained baseline. It was tested with its own text detection ("full"), and on the same one-line crop that
the CRNN gets ("line"), which is the fairer comparison.

| 407 test plates | CRNN | PP-OCR line | PP-OCR full |
|---|---|---|---|
| Whole plate correct | **93.9%** | 86.5% | 83.0% |
| Each distinct plate counted once | **93.2%** | 86.4% | 83.9% |
| Character error rate | **0.7%** | 1.8% | 10.0% |
| One-row plates | 97.4% | **98.2%** | 78.9% |
| Two-row plates | **92.5%** | 81.9% | 84.6% |
| Median time, CPU | **3.6 ms** | 27.5 ms | 643 ms |

The gain comes from two-row plates, which the CRNN saw in training. On one-row plates PP-OCR line is slightly better.
Letters that look alike cause many of the CRNN's mistakes.

## 5. End-to-end score

A plate counts only if it is found (IoU ≥ 0.5) and the whole text is right.

| 324 full test photos | CRNN | PP-OCR line | PP-OCR full |
|---|---|---|---|
| Correct | **92.9%** | 85.2% | 88.6% |
| Each distinct plate counted once | **91.9%** | 82.4% | 88.8% |
| Plate not found | 0% | 0% | 0% |
| Median time, CPU | **78 ms** | 108 ms | 707 ms |

All 23 errors with the CRNN are reading errors. These photos come from one parking-lot source, because only it has
verified text for full photos. Street photos are harder, so real use will give a lower score.

**Would a bigger model help?** It was not tested. The detector misses nothing here, and its misses elsewhere are mostly
very small or unclear plates. More real plates for the recogniser, and a larger input size for distant plates, look more
promising.

## 6. Deployment

The [demo](https://huggingface.co/spaces/ReynoldJN/license-plate-reader) is a Gradio web page on a free Hugging Face Space.
It downloads the ONNX files at start-up and does not need PyTorch. Visitors can try six sample photos, and each result is
drawn as a plate. The models run on the CPU. A request takes several seconds there instead of about 0.1 s on a laptop,
because the free ZeroGPU hardware has a queue and starts a new process. When a visitor has used up the small daily
ZeroGPU limit, the page reads the photo directly on the CPU of the Space.

**REST API.** `api/main.py` offers the same models to other programs with FastAPI: `POST /predict` takes a photo and returns
the plates as JSON, and `GET /health` reports the state. Files that are too large or not images are refused. It shares the
pipeline code with the web page, so both give the same readings.

**Docker.** The image holds Python, the API and the models, so it runs the same on every computer, without internet. It
leaves out PyTorch and PP-OCR to stay small, and it does not run as the root user.

Every push runs the linter and unit tests on GitHub Actions. It also builds the Docker image, starts it, sends a sample
photo and checks the plate text.

## 7. Monitoring

`src/monitor.py` writes one JSON line per request: time, number of plates, mean reading score and error type. The web
page shows the error rate, median time and share of photos without a plate over the last 100 requests. It warns when more
than 10% of at least 10 requests failed. Plate texts are never logged. The numbers start again when the Space restarts.

Wrong readings cannot be counted automatically, because the right answer is unknown. A falling mean score or more photos
without a plate would be the first sign that new photos differ from the training data.

## 8. Lessons learned

- **Check labels early.** Wrong labels would have limited both training and the score.
- **Fix library versions.** A new Ultralytics version changed its plot file names and stopped the first Colab run.
- **Store the split, not only the seed.** Rebuilding the data with a slightly improved preparation step moved 1,767 photos
  to another split. The split is now a file in the repository.
- **Measure a baseline first.** Without PP-OCR, 93.9% would be hard to judge.

## 9. Next steps

1. More real training plates, mainly two-row, coloured and street plates.
2. Verified text for street photos, to score the full pipeline there.
3. A larger detector input (for example 960 pixels) for distant plates.
4. Combining the readings of several video frames.
