"""Texts and HTML of the demo page. The look is in assets/style.css, the logic in app.py."""

from html import escape
from pathlib import Path

from src.pipeline import Plate

REPO = "https://github.com/nmq231293/license-plate-reader"
WEIGHTS = "https://huggingface.co/ReynoldJN/license-plate-reader-weights"

SAMPLES = [
    ("assets/samples/car.jpg", "Car"),
    ("assets/samples/motorbike.jpg", "Motorbike"),
    ("assets/samples/night.jpg", "At night"),
    ("assets/samples/taxi.jpg", "Yellow taxi plate"),
    ("assets/samples/two_cars.jpg", "Two cars at once"),
    ("assets/samples/distant.jpg", "Far away"),
]

# Narrow font for headings and plates (the text font is set in app.py), and our styles. They go into the page head,
# because Gradio changes style sheets passed with css_paths, and differently on Hugging Face than locally.
HEAD = (
    '<link rel="stylesheet" '
    'href="https://fonts.googleapis.com/css2?family=Barlow+Condensed:wght@600;700&display=swap">'
    f"<style>{Path('assets/style.css').read_text(encoding='utf-8')}</style>"
)

HERO = """
<header class="sign">
  <div>
    <h1>Vietnamese License Plate Reader</h1>
    <p>Give it a photo from the street or a car park. It finds the license plates and reads their numbers:
    cars and motorbikes, one row or two, by day or at night.</p>
  </div>
  <div class="plate plate-hero" aria-hidden="true"><span>59-X1</span><span>123.45</span></div>
</header>
"""

HOW_TO = """
<ol class="steps">
  <li><b>Choose a photo</b>Click a sample below, upload your own, or use your camera.</li>
  <li><b>Read the plates</b>Samples start at once. For your own photo, press the yellow button.</li>
  <li><b>Check the result</b>Each plate gets a box in the photo and a card with its number.</li>
</ol>
"""

BASELINE_NOTE = (
    "**Baseline mode:** the trained models are not loaded, so a general text reader (PP-OCR) is used instead."
)

TIPS = """
- **No plate found?** Move closer, or lower the minimum confidence. Very small plates are hard to find.
- **Wrong character?** Look-alikes such as C and L or 8 and B are the most common mistakes. Use a sharp photo, taken
  straight on.
- **Slow the first time?** This free server has to start up, which can take around 10 seconds.
"""

ABOUT = f"""
<section class="about">
  <h2>About the project</h2>
  <p class="lead">This is the capstone project of a Deep Learning course. It covers the whole path from raw data to a
  working product: collecting and checking photos, training two neural networks, measuring them honestly and putting
  them online.</p>

  <h3>What happens to your photo</h3>
  <ol class="road">
    <li><b>Find</b><span>YOLO26n, trained on 5,038 photos, draws a box around each plate.</span></li>
    <li><b>Prepare</b><span>The plate is cut out, its contrast is raised, and two rows are joined into one line.</span></li>
    <li><b>Read</b><span>Our own CRNN model turns the line into characters. It was trained from scratch.</span></li>
    <li><b>Check</b><span>The text is compared with the Vietnamese plate format and shown as a card.</span></li>
  </ol>

  <h3>How good is it?</h3>
  <dl class="scores">
    <div><dt>98.1%</dt><dd>of plates found in 1,114 test photos</dd></div>
    <div><dt>93.9%</dt><dd>of 407 cropped plates read without a single mistake. The pretrained PP-OCR gets 86.5%</dd></div>
    <div><dt>92.9%</dt><dd>of 324 full parking-lot photos found and read completely right</dd></div>
    <div><dt>78 ms</dt><dd>typical time per photo on a laptop, without a graphics card</dd></div>
  </dl>
  <p>The models never saw the test photos during training. Street photos are harder than parking-lot photos, so expect
  more mistakes there.</p>

  <h3>Privacy</h3>
  <p>A license plate can identify a person. Plate numbers are not logged here, and uploaded photos are only kept as
  temporary files on the server. Please upload only photos that you are allowed to use.</p>

  <nav class="links" aria-label="Project links">
    <a href="{REPO}/blob/main/docs/REPORT.md" target="_blank">Read the report</a>
    <a href="{REPO}" target="_blank">See the code</a>
    <a href="{WEIGHTS}" target="_blank">Get the models</a>
  </nav>
  <p class="credits">Sample photos come from public datasets on Roboflow Universe (Public Domain, CC BY 4.0 and MIT).
  <a href="{REPO}/blob/main/assets/samples/README.md" target="_blank">Sources and licences</a></p>
</section>
"""

WAITING = '<p class="empty">The plates will appear here. Click a sample photo to try it.</p>'
NOTHING_FOUND = '<p class="empty"><b>No plate found.</b> Try a closer or sharper photo, or lower the minimum confidence.</p>'


def plate_card(plate: Plate) -> str:
    """A plate drawn like the real one: two rows if the plate in the photo is nearly square."""
    x1, y1, x2, y2 = plate.box
    rows = [plate.display]
    if (x2 - x1) < 2 * (y2 - y1) and "-" in plate.display:
        rows = plate.display.split("-", 1)
    text = "".join(f"<span>{escape(row)}</span>" for row in rows)
    score = "over 99%" if plate.rec_score > 0.99 else f"{plate.rec_score:.0%}"
    details = f"Reading confidence {score}"
    if not plate.valid:
        details = "Unusual format, please check · " + details
    return f'<li><div class="plate">{text}</div><small>{details}</small></li>'


def plate_cards(plates: list[Plate]) -> str:
    if not plates:
        return NOTHING_FOUND
    return f'<ul class="cards">{"".join(plate_card(p) for p in plates)}</ul>'
