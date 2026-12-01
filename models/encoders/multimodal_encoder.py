"""Week 4 (#12) — hand + face encoder with fusion, at two levels.

Input for both: x (B, T, hand_dim + 30) = [hand features (170) | face features (29) + face flag (1)]

fusion_level="mid" (fusion on ENCODED streams, default):
      hand part -> HandEncoder (Week 2, initialised from ctc_b8_x8)  -> (B, S, 256)  \
      face part -> FaceEncoder (same architecture, 128-d)            -> (B, S, 128)   } fusion -> (B, S, fusion_dim)
      face flag -> pooled exactly like the encoders' 4x downsampling -> face valid     /

fusion_level="early" (fusion on RAW frames, Person 2's original placement):
      hand (170) + face (30), frame by frame -> fusion -> (B, T, fusion_dim)
      -> one encoder (same design as HandEncoder: MLP -> TConv (T/4) -> BiLSTM) -> (B, S, hidden)
   Hands are the normalised 170 features (not the pixel-scale 126 of the aligned NPZs).
   Cannot start from ctc_b8_x8 (that encoder expects hand features, not fused ones), so compare it
   with the Week 3 hands-only model trained from scratch (w3_hand_noctc).

Temporal alignment:
  1. data: trim_face_to_hand.py makes face row t = hand row t (same original frame);
  2. loading: speed augmentation and the 400-frame limit pick the SAME frame indices for both;
  3. model (mid): both encoders use the same TemporalConv (2 x MaxPool 2), so step s of the face
     stream covers exactly the same 4 frames as step s of the hand stream.
Cross-attention then lets each position look at the other stream around it.

The encoder takes ONE input tensor (hands and face side by side), so SignTranslationModel, the training
loop, evaluation and beam search from Week 3 are used unchanged.
"""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from features.nonmanual.face_features import FACE_INPUT_DIM
from models.encoders.hand_encoder import HandEncoder
from models.fusion.cross_attention_fusion import FUSIONS

LEVELS = ("mid", "early")


def downsample_valid(valid, steps):
    """(B, T) bool frame flags -> (B, steps): a step is valid if any of its frames is (mirrors
    TemporalConv's 2 x MaxPool1d(2, ceil_mode=True))."""
    v = valid.float()[:, None]
    for _ in range(2):
        v = F.max_pool1d(v, 2, ceil_mode=True)
    v = v[:, 0] > 0.5
    if v.shape[1] != steps:
        raise RuntimeError(f"pooled face mask has {v.shape[1]} steps, encoders have {steps}")
    return v


class MultimodalEncoder(nn.Module):
    def __init__(self, hand_dim, hidden=256, face_hidden=128, lstm_layers=2, dropout=0.3,
                 fusion="cross_attention", fusion_dim=256, heads=4, fusion_dropout=0.1, use_face=True,
                 fusion_level="mid", hand_flag_cols=None, gate_bias=None):
        """hand_flag_cols: (start, end) columns of the 2 "hand usable" flags in the hand features
        (early fusion only: a frame with no usable hand is treated as hand-missing, gate -> face)."""
        super().__init__()
        if fusion not in FUSIONS:
            raise ValueError(f"fusion must be one of {list(FUSIONS)}, got {fusion!r}")
        if fusion_level not in LEVELS:
            raise ValueError(f"fusion_level must be one of {LEVELS}, got {fusion_level!r}")
        self.hand_dim, self.level, self.hand_flag_cols = hand_dim, fusion_level, hand_flag_cols
        kwargs = dict(d_model=fusion_dim, dropout=fusion_dropout)
        if fusion == "cross_attention":
            kwargs.update(heads=heads, gate_bias=gate_bias)
        if fusion_level == "mid":
            self.hand = HandEncoder(hand_dim, hidden, lstm_layers, dropout)
            self.face = HandEncoder(FACE_INPUT_DIM, face_hidden, lstm_layers, dropout)   # same downsampling
            self.fusion = FUSIONS[fusion](hidden, face_hidden, **kwargs)
            self.out_dim = fusion_dim
        else:
            self.hand = self.face = None
            self.fusion = FUSIONS[fusion](hand_dim, FACE_INPUT_DIM, **kwargs)
            self.post = HandEncoder(fusion_dim, hidden, lstm_layers, dropout)
            self.out_dim = hidden
        self.use_face = use_face          # False = same model, face masked out (control / ablation)
        self.last = {}                    # gate and masks of the last forward pass, for analysis

    def forward(self, x, x_lens):
        if x.shape[-1] != self.hand_dim + FACE_INPUT_DIM:
            raise ValueError(f"expected {self.hand_dim} hand + {FACE_INPUT_DIM} face values per frame, got {x.shape[-1]}")
        hand_x, face_x = x[..., :self.hand_dim], x[..., self.hand_dim:]
        face_frames = face_x[..., -1] > 0.5
        if self.level == "early":
            return self._early(hand_x, face_x, face_frames, x_lens)
        h, lens = self.hand(hand_x, x_lens)
        f, face_lens = self.face(face_x, x_lens)
        S = h.shape[1]
        if f.shape[1] != S or not torch.equal(face_lens, lens):
            raise RuntimeError("hand and face encoders are out of step")
        seq_valid = torch.arange(S, device=x.device)[None, :] < lens[:, None]
        face_valid = downsample_valid(face_frames, S) & seq_valid
        if not self.use_face:
            face_valid = torch.zeros_like(face_valid)
        fused, _, gate = self.fusion(h, f, seq_valid, face_valid)
        self._keep(gate, seq_valid, face_valid)
        return fused, lens

    def _early(self, hand_x, face_x, face_frames, x_lens):
        T = hand_x.shape[1]
        seq_valid = torch.arange(T, device=hand_x.device)[None, :] < x_lens[:, None]
        hand_valid = seq_valid
        if self.hand_flag_cols is not None:
            a, b = self.hand_flag_cols
            hand_valid = seq_valid & (hand_x[..., a:b] > 0.5).any(-1)
        face_valid = face_frames & seq_valid
        if not self.use_face:
            face_valid = torch.zeros_like(face_valid)
        fused, _, gate = self.fusion(hand_x, face_x, hand_valid, face_valid)
        self._keep(gate, seq_valid, face_valid & hand_valid)     # gate statistics where both are present
        return self.post(fused, x_lens)

    def _keep(self, gate, seq_valid, face_valid):
        self.last = {"gate": None if gate is None else gate.detach(), "seq_valid": seq_valid,
                     "face_valid": face_valid}
