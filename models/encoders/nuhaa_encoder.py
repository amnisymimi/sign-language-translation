"""Week 4 version 2 — Person 2's pipeline end to end:

    x (B, T, 173) = [hand 126 | face 29 | manual valid | facial valid | temporal encoding 16]
      -> Person 2's CrossAttentionFusion (her module, her defaults, her 16-D temporal encoding)  -> (B, T, 128)
      -> post="none":    straight to the Week 3 decoder (as in her prepare_decoder_input)
         post="encoder": one temporal encoder first (MLP -> TConv T/4 -> BiLSTM, same design as HandEncoder)

Everything runs at frame level on the aligned timeline; nothing is pretrained (no ctc_b8_x8: that
encoder expects the 170 hand features), so the fair hands-only baseline is w3_hand_noctc.
"""
from __future__ import annotations

import torch
from torch import nn

from features.nonmanual.nuhaa_inputs import FACIAL_DIM, MANUAL_DIM, NUHAA_INPUT_DIM, TEMPORAL_DIM
from models.encoders.hand_encoder import HandEncoder
from models.fusion.nuhaa_fusion import CrossAttentionFusion

POSTS = ("none", "encoder")


class NuhaaPipelineEncoder(nn.Module):
    def __init__(self, d_model=128, heads=4, dropout=0.1, post="none", hidden=256, lstm_layers=2,
                 encoder_dropout=0.3, use_face=True):
        super().__init__()
        if post not in POSTS:
            raise ValueError(f"post must be one of {POSTS}, got {post!r}")
        self.fusion = CrossAttentionFusion(MANUAL_DIM, FACIAL_DIM, d_model, heads, dropout, TEMPORAL_DIM)
        self.post = HandEncoder(d_model, hidden, lstm_layers, encoder_dropout) if post == "encoder" else None
        self.out_dim = hidden if post == "encoder" else d_model
        self.use_face = use_face
        self.hand = None                  # no separate (pretrainable) hand encoder
        self.last = {}

    def forward(self, x, x_lens):
        if x.shape[-1] != NUHAA_INPUT_DIM:
            raise ValueError(f"expected {NUHAA_INPUT_DIM} values per frame (Person 2's aligned inputs), got {x.shape[-1]}")
        a, b = MANUAL_DIM, MANUAL_DIM + FACIAL_DIM
        manual, facial = x[..., :a], x[..., a:b]
        T = x.shape[1]
        seq_valid = torch.arange(T, device=x.device)[None, :] < x_lens[:, None]
        manual_valid = (x[..., b] > 0.5) & seq_valid
        facial_valid = (x[..., b + 1] > 0.5) & seq_valid
        if not self.use_face:
            facial_valid = torch.zeros_like(facial_valid)
        temporal = x[..., b + 2:]
        fused, _, gate = self.fusion(manual, facial, manual_valid, facial_valid, temporal)
        self.last = {"gate": gate.detach(), "seq_valid": seq_valid, "face_valid": facial_valid & manual_valid}
        if self.post is None:
            return fused, x_lens.clamp(min=1)
        return self.post(fused, x_lens)
