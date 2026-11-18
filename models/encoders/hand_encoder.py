"""Hand (manual) stream encoder.

    x (B, T, D)
      -> frame MLP       (B, T, H)     per-frame embedding of normalized keypoints
      -> TemporalConv    (B, T/4, H)   local motion patterns + 4x downsampling
      -> BiLSTM          (B, T/4, H)   sentence-level context

Returns (encoder_out, out_lens). This is the interface the Week 3 translation
decoder and the Week 4 fusion module consume.
"""
from __future__ import annotations

import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence


class TemporalConv(nn.Module):
    """[Conv(k5) -> BN -> ReLU -> MaxPool(2)] x 2, as in CNN+BiLSTM CSLR baselines."""

    def __init__(self, dim: int, dropout: float):
        super().__init__()
        layers = []
        for _ in range(2):
            layers += [nn.Conv1d(dim, dim, kernel_size=5, padding=2),
                       nn.BatchNorm1d(dim), nn.ReLU(inplace=True),
                       nn.MaxPool1d(2, ceil_mode=True), nn.Dropout(dropout)]
        self.net = nn.Sequential(*layers)

    @staticmethod
    def out_lens(lens: torch.Tensor) -> torch.Tensor:
        for _ in range(2):
            lens = torch.div(lens + 1, 2, rounding_mode="floor")  # ceil(len/2)
        return lens

    def forward(self, x, lens):
        x = self.net(x.transpose(1, 2)).transpose(1, 2)
        return x, self.out_lens(lens)


class HandEncoder(nn.Module):
    def __init__(self, in_dim: int, hidden: int = 256, lstm_layers: int = 2, dropout: float = 0.3):
        super().__init__()
        self.frame_embed = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.LayerNorm(hidden), nn.ReLU(inplace=True), nn.Dropout(dropout),
            nn.Linear(hidden, hidden), nn.LayerNorm(hidden), nn.ReLU(inplace=True), nn.Dropout(dropout),
        )
        self.tconv = TemporalConv(hidden, dropout)
        self.lstm = nn.LSTM(hidden, hidden // 2, num_layers=lstm_layers, batch_first=True,
                            bidirectional=True, dropout=dropout if lstm_layers > 1 else 0.0)
        self.out_dim = hidden

    def forward(self, x: torch.Tensor, x_lens: torch.Tensor):
        h = self.frame_embed(x)
        h, lens = self.tconv(h, x_lens)
        lens = lens.clamp(min=1, max=h.shape[1])
        packed = pack_padded_sequence(h, lens.cpu(), batch_first=True, enforce_sorted=False)
        out, _ = self.lstm(packed)
        out, _ = pad_packed_sequence(out, batch_first=True, total_length=h.shape[1])
        return out, lens
