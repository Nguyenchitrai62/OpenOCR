"""CTC Head for sequence text recognition."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class CTCHead(nn.Module):
    """Linear projection to vocabulary logits (eval mode applies softmax like PaddleOCR)."""

    def __init__(self, in_channels: int = 120, out_channels: int = 258) -> None:
        super().__init__()
        self.out_channels = out_channels
        self.fc = nn.Linear(in_channels, out_channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        logits = self.fc(x)
        if not self.training:
            return F.softmax(logits, dim=2)
        return logits
