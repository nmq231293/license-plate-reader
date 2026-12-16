"""Train the YOLO plate detector, score it on the test split and export it to ONNX.

Usage: python -m src.train_det [--model yolo26n.pt] [--name plate] [--resume]
Writes <project>/<name>/, reports/det_<name>.json and weights/plate_det.onnx.
"""

import argparse
import json
import shutil
from pathlib import Path

import torch
import yaml
from ultralytics import YOLO

from src.pipeline import DET_FILE


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="yolo26n.pt", help="COCO-pretrained starting weights")
    parser.add_argument("--name", default="plate")
    parser.add_argument("--project", default="runs/det", help="use a Google Drive folder on Colab")
    parser.add_argument("--epochs", type=int)
    parser.add_argument(
        "--fraction", type=float, default=1.0, help="share of the training data (for quick tests)"
    )
    parser.add_argument("--resume", action="store_true", help="continue after a disconnect")
    parser.add_argument(
        "--no-export", action="store_true", help="comparison run: do not replace the app model"
    )
    args = parser.parse_args()

    run_dir = Path(args.project).resolve() / args.name
    settings = yaml.safe_load(Path("configs/det_train.yaml").read_text())
    if args.epochs:
        settings["epochs"] = args.epochs

    last = run_dir / "weights" / "last.pt"
    if args.resume and last.exists():
        if torch.load(last, map_location="cpu", weights_only=False)["epoch"] >= 0:
            YOLO(last).train(resume=True)
        else:  # Ultralytics sets the epoch to -1 when a run is complete
            print("training already finished, only scoring and exporting")
    else:
        YOLO(args.model).train(
            **settings, fraction=args.fraction, project=str(run_dir.parent), name=args.name, exist_ok=True
        )

    best = YOLO(run_dir / "weights" / "best.pt")
    metrics = best.val(
        data=settings["data"],
        split="test",
        plots=True,
        project=str(run_dir.parent),
        name=f"{args.name}_test",
        exist_ok=True,
    )
    report = {
        "model": args.model,
        "split": "test",
        "mAP50": round(float(metrics.box.map50), 4),
        "mAP50_95": round(float(metrics.box.map), 4),
        "precision": round(float(metrics.box.mp), 4),
        "recall": round(float(metrics.box.mr), 4),
        "parameters": sum(p.numel() for p in best.model.parameters()),
    }
    Path(f"reports/det_{args.name}.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    for source, target in (
        (run_dir / "results.csv", f"reports/det_{args.name}_history.csv"),
        (Path(metrics.save_dir) / "BoxPR_curve.png", f"reports/det_{args.name}_pr_curve.png"),
    ):
        if source.exists():
            shutil.copy(source, target)

    if not args.no_export:
        onnx_path = best.export(format="onnx", imgsz=settings["imgsz"], dynamic=False, simplify=False)
        Path("weights").mkdir(exist_ok=True)
        shutil.copy(onnx_path, Path("weights") / DET_FILE)
        print(f"saved weights/{DET_FILE}")


if __name__ == "__main__":
    main()
