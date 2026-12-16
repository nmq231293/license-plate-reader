"""PyTorch dataset of plate crops for the CRNN."""

import csv
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset, WeightedRandomSampler

from src.charset import encode
from src.preprocess import prepare_crop, to_tensor

REC_DIR = Path("data/rec")


def augment(crop: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Random changes that happen in real use. No flips: mirrored text is a different text."""
    h, w = crop.shape[:2]

    # Imperfect detector box: cut off up to 5% on each side
    top, bottom = (rng.uniform(0, 0.05, 2) * h).astype(int)
    left, right = (rng.uniform(0, 0.05, 2) * w).astype(int)
    crop = crop[top : h - bottom, left : w - right]
    h, w = crop.shape[:2]

    # Camera angle: small rotation and shear
    if rng.random() < 0.7:
        matrix = cv2.getRotationMatrix2D((w / 2, h / 2), rng.uniform(-5, 5), rng.uniform(0.92, 1.05))
        matrix[0, 1] += rng.uniform(-0.12, 0.12)
        crop = cv2.warpAffine(crop, matrix, (w, h), borderMode=cv2.BORDER_REPLICATE)

    # Day, night, glare: brightness and contrast
    if rng.random() < 0.7:
        crop = cv2.convertScaleAbs(crop, alpha=rng.uniform(0.6, 1.4), beta=rng.uniform(-30, 30))

    # Far away: lower resolution
    if rng.random() < 0.4:
        scale = rng.uniform(0.4, 0.9)
        small = cv2.resize(
            crop, (max(8, int(w * scale)), max(8, int(h * scale))), interpolation=cv2.INTER_AREA
        )
        crop = cv2.resize(small, (w, h))

    # Motion or focus blur, sensor noise
    if rng.random() < 0.3:
        crop = cv2.GaussianBlur(crop, (0, 0), rng.uniform(0.4, 1.2))
    if rng.random() < 0.3:
        crop = np.clip(crop + rng.normal(0, rng.uniform(2, 10), crop.shape), 0, 255).astype(np.uint8)
    return crop


class PlateDataset(Dataset):
    def __init__(self, split: str, train: bool = False, limit: int | None = None):
        with open(REC_DIR / f"{split}.csv", encoding="utf-8") as f:
            self.rows = list(csv.DictReader(f))[:limit]
        self.train = train
        self.crops = [cv2.imread(str(REC_DIR / "images" / r["file"])) for r in self.rows]

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, i: int) -> tuple[torch.Tensor, list[int]]:
        crop = self.crops[i]
        if self.train:
            crop = augment(crop, np.random.default_rng(torch.randint(2**31, (1,)).item()))
        return torch.from_numpy(to_tensor(prepare_crop(crop))), encode(self.rows[i]["text"])

    def sampler(self, real_share: float = 0.6) -> WeightedRandomSampler:
        """Draw real plates more often than synthetic ones, which are three times as many."""
        synthetic = torch.tensor([r["source"] == "synthetic" for r in self.rows])
        weights = torch.where(synthetic, (1 - real_share) / synthetic.sum(), real_share / (~synthetic).sum())
        return WeightedRandomSampler(weights.double(), num_samples=len(self))


def collate(batch: list) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Images, all label ids joined into one vector, and the length of each label (CTC input format)."""
    images, labels = zip(*batch, strict=True)
    lengths = torch.tensor([len(label) for label in labels])
    return torch.stack(images), torch.tensor([c for label in labels for c in label]), lengths
