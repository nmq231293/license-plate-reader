"""CRNN: a CNN reads the image into a sequence of columns, a BiLSTM adds context, a linear layer
gives one character distribution per column. Trained with CTC, so no character positions are needed."""

import torch
from torch import nn

from src.charset import NUM_CLASSES


def conv_block(c_in: int, c_out: int, pool: tuple[int, int]) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(c_in, c_out, 3, padding=1, bias=False),
        nn.BatchNorm2d(c_out),
        nn.ReLU(inplace=True),
        nn.MaxPool2d(pool),
    )


class CRNN(nn.Module):
    def __init__(self, hidden: int = 128, dropout: float = 0.2):
        super().__init__()
        # Input 1 x 32 x 192. Later pools halve only the height, so 48 columns (timesteps) remain.
        self.cnn = nn.Sequential(
            conv_block(1, 32, (2, 2)),  # 32 x 16 x 96
            conv_block(32, 64, (2, 2)),  # 64 x 8 x 48
            conv_block(64, 128, (2, 1)),  # 128 x 4 x 48
            conv_block(128, 256, (2, 1)),  # 256 x 2 x 48
            nn.Conv2d(256, 256, (2, 1), bias=False),  # 256 x 1 x 48
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
        )
        self.dropout = nn.Dropout(dropout)
        self.rnn = nn.LSTM(256, hidden, num_layers=2, bidirectional=True, batch_first=True, dropout=dropout)
        self.head = nn.Linear(2 * hidden, NUM_CLASSES)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        """(batch, 1, 32, 192) -> logits (batch, 48, NUM_CLASSES)."""
        columns = self.cnn(images).squeeze(2).transpose(1, 2)
        features, _ = self.rnn(self.dropout(columns))
        return self.head(self.dropout(features))
