"""Train the CRNN plate recogniser.

Usage: python -m src.train_rec [--epochs 60]
       python -m src.train_rec --overfit 200     (sanity check: can it memorise 200 plates?)
Writes runs/rec/best.pt, reports/rec_history.json and reports/rec_curves.png.
"""

import argparse
import json
import time
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader

from src.charset import BLANK, ctc_greedy_decode
from src.data.rec_dataset import PlateDataset, collate
from src.metrics import cer, plate_accuracy
from src.models.crnn import CRNN
from src.plots import SERIES, plt

RUN_DIR = Path("runs/rec")


@torch.no_grad()
def validate(model: nn.Module, loader: DataLoader, device: str) -> tuple[float, float, float]:
    """Returns (CTC loss, plate accuracy, character error rate)."""
    model.eval()
    ctc, total_loss, predictions = nn.CTCLoss(blank=BLANK, zero_infinity=True), 0.0, []
    for images, labels, lengths in loader:
        logits = model(images.to(device)).float().cpu()
        steps = torch.full((len(images),), logits.shape[1])
        total_loss += ctc(logits.log_softmax(2).transpose(0, 1), labels, steps, lengths).item() * len(images)
        predictions += [ctc_greedy_decode(p)[0] for p in logits.softmax(2).numpy()]
    targets = [row["text"] for row in loader.dataset.rows]
    return total_loss / len(targets), plate_accuracy(predictions, targets), cer(predictions, targets)


def plot_history(history: list[dict]) -> None:
    epochs = [h["epoch"] for h in history]
    fig, (left, right) = plt.subplots(1, 2, figsize=(9, 3.4))
    left.plot(epochs, [h["train_loss"] for h in history], color=SERIES[0], lw=2, label="train (augmented)")
    left.plot(epochs, [h["val_loss"] for h in history], color=SERIES[1], lw=2, label="validation")
    left.set(title="CTC loss", xlabel="epoch", yscale="log")
    left.legend()
    right.plot(epochs, [h["val_accuracy"] for h in history], color=SERIES[1], lw=2)
    right.set(title="Validation plate accuracy", xlabel="epoch", ylim=(0, 1))
    fig.tight_layout()
    fig.savefig("reports/rec_curves.png")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument(
        "--overfit", type=int, help="train and validate on the same N plates, no augmentation"
    )
    args = parser.parse_args()

    torch.manual_seed(42)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if args.overfit:
        train_set = val_set = PlateDataset("train", limit=args.overfit)
        train_loader = DataLoader(train_set, args.batch, shuffle=True, collate_fn=collate)
    else:
        train_set, val_set = PlateDataset("train", train=True), PlateDataset("val")
        train_loader = DataLoader(
            train_set,
            args.batch,
            sampler=train_set.sampler(),
            collate_fn=collate,
            num_workers=args.workers,
            persistent_workers=args.workers > 0,
            drop_last=True,
        )
    val_loader = DataLoader(val_set, 128, collate_fn=collate)

    model = CRNN().to(device)
    print(f"{sum(p.numel() for p in model.parameters()):,} parameters, {len(train_set)} plates, {device}")
    optimizer = torch.optim.AdamW(model.parameters(), weight_decay=1e-2)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=args.lr, epochs=args.epochs, steps_per_epoch=len(train_loader)
    )
    ctc = nn.CTCLoss(blank=BLANK, zero_infinity=True)

    RUN_DIR.mkdir(parents=True, exist_ok=True)
    history, best = [], (-1.0, 0.0)
    for epoch in range(1, args.epochs + 1):
        start, running = time.time(), 0.0
        model.train()
        for images, labels, lengths in train_loader:
            log_probs = (
                model(images.to(device)).log_softmax(2).transpose(0, 1)
            )  # CTC wants (time, batch, class)
            steps = torch.full((len(images),), log_probs.shape[0])
            loss = ctc(log_probs, labels.to(device), steps, lengths)
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)  # LSTMs can have exploding gradients
            optimizer.step()
            scheduler.step()
            running += loss.item()
        val_loss, accuracy, error_rate = validate(model, val_loader, device)
        history.append(
            {
                "epoch": epoch,
                "train_loss": round(running / len(train_loader), 4),
                "val_loss": round(val_loss, 4),
                "val_accuracy": round(accuracy, 4),
                "val_cer": round(error_rate, 4),
            }
        )
        print(history[-1], f"{time.time() - start:.0f}s", flush=True)
        if not args.overfit and (accuracy, -error_rate) > best:
            best = (accuracy, -error_rate)
            torch.save({"model": model.state_dict(), **history[-1]}, RUN_DIR / "best.pt")

    if not args.overfit:
        Path("reports/rec_history.json").write_text(json.dumps(history, indent=1))
        plot_history(history)
        print(f"best validation plate accuracy: {best[0]:.4f}")


if __name__ == "__main__":
    main()
