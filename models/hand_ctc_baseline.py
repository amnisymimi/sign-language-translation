"""Week 2 hand-only baseline: HandEncoder -> Linear -> CTC over NIKL glosses."""
from __future__ import annotations

import torch.nn as nn
import torch.nn.functional as F

from models.encoders.hand_encoder import HandEncoder


class HandCTCModel(nn.Module):
    def __init__(self, in_dim: int, vocab_size: int, hidden: int = 256,
                 lstm_layers: int = 2, dropout: float = 0.3):
        super().__init__()
        self.encoder = HandEncoder(in_dim, hidden, lstm_layers, dropout)
        self.classifier = nn.Linear(self.encoder.out_dim, vocab_size)

    def forward(self, x, x_lens):
        enc, lens = self.encoder(x, x_lens)
        logits = self.classifier(enc)
        return logits, lens  # (B, T', V), (B,)

    @staticmethod
    def ctc_loss(logits, lens, y, y_lens, blank: int = 0):
        log_probs = F.log_softmax(logits, dim=-1).transpose(0, 1)  # (T', B, V)
        return F.ctc_loss(log_probs.float(), y, lens, y_lens, blank=blank,
                          reduction="mean", zero_infinity=True)
