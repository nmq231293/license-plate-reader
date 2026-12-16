"""Download dataset versions from Roboflow in YOLO format into data/raw/<name>/.

Usage: python -m src.data.download [name ...]     (needs the ROBOFLOW_API_KEY environment variable)
"""

import json
import os
import sys
import time
import urllib.request
import zipfile
from pathlib import Path

RAW_DIR = Path("data/raw")

# name -> workspace/project/version
SOURCES = {
    "chars": "license-plate-reg/viet-nam-ocr-plate/1",
    "parking": "cuong-ta-ulxex/vietnamese-car-license-plate/1",
    "city": "bienso/phat-hien-bien-so-xe-0evvh/1",
    "street": "annguyen/vietnamese-license-plate-nugsi/8",
}


def get_json(path: str) -> dict:
    headers = {"Authorization": f"Bearer {os.environ['ROBOFLOW_API_KEY'].strip()}"}
    request = urllib.request.Request(f"https://api.roboflow.com/{path}", headers=headers)
    with urllib.request.urlopen(request, timeout=120) as response:
        return json.load(response)


def download(name: str) -> None:
    target = RAW_DIR / name
    if target.exists():
        print(f"{name}: already downloaded")
        return
    for _ in range(60):  # Roboflow may need some time to prepare the export
        info = get_json(f"{SOURCES[name]}/yolov8")
        if "export" in info:
            break
        time.sleep(5)
    else:
        raise TimeoutError(f"Roboflow did not prepare {SOURCES[name]}")

    archive = RAW_DIR / f"{name}.zip"
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    urllib.request.urlretrieve(info["export"]["link"], archive)
    with zipfile.ZipFile(archive) as z:
        z.extractall(RAW_DIR / f"{name}_partial")
    (RAW_DIR / f"{name}_partial").rename(target)  # only a complete download gets the final name
    archive.unlink()
    print(f"{name}: {sum(1 for _ in target.rglob('images/*'))} images")


if __name__ == "__main__":
    for source in sys.argv[1:] or SOURCES:
        download(source)
