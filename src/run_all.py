"""Run the whole project: download data, prepare it, train both models, export and score them.

Usage: python -m src.run_all                 (needs the ROBOFLOW_API_KEY environment variable)
       python -m src.run_all --quick         short test run to check the setup, the models will be bad
       python -m src.run_all --batch 4       if the GPU runs out of memory
       python -m src.run_all --from train-det
Works on a free cloud GPU, a local GPU or a CPU. After an interruption, run it again: it skips finished steps.
"""

import argparse
import os
import subprocess
import sys
from pathlib import Path

# step -> folder that remembers that the step is done.
# Steps without one are fast, or skip finished work themselves.
STEPS = {
    "download": "data/done",
    "det-data": "data/done",
    "rec-data": "data/done",
    "train-rec": "runs/done",
    "export-rec": None,
    "train-det": None,
    "score-rec": None,
    "score-det": None,
    "score-e2e": None,
}


def detector_batch() -> int:
    """Largest of 32 (our setting), 16 and 8 that should fit on this computer."""
    import torch

    if not torch.cuda.is_available():
        return 8
    memory_gb = torch.cuda.get_device_properties(0).total_memory / 1024**3
    return 32 if memory_gb > 12 else 16 if memory_gb > 7 else 8


def command(step: str, quick: bool, batch: int, workers: int) -> list[str]:
    epochs = ["--epochs", "1"] if quick else []
    det_run = ["--name", "quick", "--fraction", "0.01"] if quick else ["--name", "yolo26n", "--resume"]
    return {
        "download": ["src.data.download"],
        "det-data": ["src.data.prepare_det"],
        "rec-data": ["src.data.make_rec_set"],
        "train-rec": ["src.train_rec", "--workers", str(workers), *epochs],
        "export-rec": ["src.export_rec"],
        "train-det": ["src.train_det", "--batch", str(batch), "--workers", str(workers), *det_run, *epochs],
        "score-rec": ["src.evaluate", "rec"],
        "score-det": ["src.evaluate", "det"],
        "score-e2e": ["src.evaluate", "e2e"],
    }[step]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true", help="1 epoch, to check the setup")
    parser.add_argument("--batch", type=int, help="detector batch size (default: depends on GPU memory)")
    parser.add_argument("--workers", type=int, default=min(4, (os.cpu_count() or 2) // 2))
    parser.add_argument("--from", dest="start", choices=STEPS, help="run this step and all later ones again")
    args = parser.parse_args()

    names = list(STEPS)
    first = names.index(args.start) if args.start else 0
    batch = args.batch or detector_batch()
    for number, step in enumerate(names[first:], first + 1):
        marker = Path(STEPS[step], step) if STEPS[step] else None
        if marker and marker.exists() and not args.start:
            print(f"[{number}/{len(names)}] {step}: already done")
            continue
        print(f"[{number}/{len(names)}] {step}", flush=True)
        subprocess.run([sys.executable, "-m", *command(step, args.quick, batch, args.workers)], check=True)
        if marker and not (args.quick and step.startswith("train")):
            marker.parent.mkdir(parents=True, exist_ok=True)
            marker.touch()
    print("Done. Models: weights/, scores: reports/, demo: python app.py")


if __name__ == "__main__":
    main()
