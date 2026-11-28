"""HandEncoder — copied unchanged from notebooks/week2/P3_week2_hand_ctc_baseline.ipynb (B1).

(B, T, 170) -> frame MLP -> TemporalConv (T/4) -> 2-layer BiLSTM -> (B, ceil(T/4), hidden), lengths.
Same parameter names as HandCTCModel.encoder, so a Week 2 CTC checkpoint (e.g. ctc_big_x4/best.pt)
can initialise it: load the keys that start with "encoder.".
"""
import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence


class TemporalConv(nn.Module):
    """2 x [Conv1d k=5 -> BN -> ReLU -> MaxPool 2]: local motion patterns, sequence 4x shorter."""

    def __init__(self, dim, dropout):
        super().__init__()
        layers = []
        for _ in range(2):
            layers += [nn.Conv1d(dim, dim, 5, padding=2), nn.BatchNorm1d(dim), nn.ReLU(inplace=True),
                       nn.MaxPool1d(2, ceil_mode=True), nn.Dropout(dropout)]
        self.net = nn.Sequential(*layers)

    @staticmethod
    def out_lens(lens):
        for _ in range(2):
            lens = torch.div(lens + 1, 2, rounding_mode="floor")   # ceil(len / 2)
        return lens

    def forward(self, x, lens):
        return self.net(x.transpose(1, 2)).transpose(1, 2), self.out_lens(lens)


class HandEncoder(nn.Module):
    """(B, T, D) -> frame MLP -> TemporalConv -> BiLSTM -> (B, T/4, hidden), lengths."""

    def __init__(self, in_dim, hidden=256, lstm_layers=2, dropout=0.3):
        super().__init__()
        self.frame_embed = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.LayerNorm(hidden), nn.ReLU(inplace=True), nn.Dropout(dropout),
            nn.Linear(hidden, hidden), nn.LayerNorm(hidden), nn.ReLU(inplace=True), nn.Dropout(dropout))
        self.tconv = TemporalConv(hidden, dropout)
        self.lstm = nn.LSTM(hidden, hidden // 2, num_layers=lstm_layers, batch_first=True,
                            bidirectional=True, dropout=dropout if lstm_layers > 1 else 0.0)
        self.out_dim = hidden

    def forward(self, x, x_lens):
        h, lens = self.tconv(self.frame_embed(x), x_lens)
        lens = lens.clamp(min=1, max=h.shape[1])
        packed = pack_padded_sequence(h, lens.cpu(), batch_first=True, enforce_sorted=False)
        out, _ = self.lstm(packed)
        out, _ = pad_packed_sequence(out, batch_first=True, total_length=h.shape[1])
        return out, lens
