"""Week 4 (#12) — fusion of the manual (hand) and non-manual (face) streams.

``CrossAttentionFusion`` is Person 2's module from
features/nonmanual/W4_P4_Cross_Attention_Feature_Fusion.ipynb (nuhaa-dev), with the same parts and
the same masking rules:
    projection + LayerNorm -> positions -> bidirectional cross-attention (safe for all-masked keys)
    -> residual + LayerNorm -> sigmoid gate  F = G*M + (1-G)*N  -> FFN
Changes for integration (behaviour on valid frames is unchanged):
  * it fuses ENCODED streams (hand encoder 256-d, face encoder 128-d, both at T/4), not raw
    126/29-d frames, so input sizes are arguments;
  * ``d_model`` defaults to 256 (Person 2 used 128) so the decoder gets the same width as the
    hands-only Week 3 model: a 128-d bottleneck would be a second difference besides the face;
  * the 16-d frame-index encoding is not used: after trimming and the 4x downsampling both
    streams share the same steps, so a sinusoidal position over the steps (Person 2's fallback)
    carries the same information.

``ConcatFusion`` is the simple alternative for research question 2 (does cross-attention beat
plain concatenation?).

Masks: True = valid (Person 2's convention). Both modules return (fused, output_valid, gate).
"""
from __future__ import annotations

import math

import torch
from torch import nn


class SinusoidalPositions(nn.Module):
    def __init__(self, dim, max_len=1024):
        super().__init__()
        pos = torch.arange(max_len).float()[:, None]
        div = torch.exp(torch.arange(0, dim, 2).float() * (-math.log(10000.0) / dim))
        pe = torch.zeros(max_len, dim)
        pe[:, 0::2], pe[:, 1::2] = torch.sin(pos * div), torch.cos(pos * div)
        self.register_buffer("pe", pe[None], persistent=False)

    def forward(self, x):
        if x.shape[1] > self.pe.shape[1]:
            raise ValueError(f"sequence of length {x.shape[1]} is longer than the positional table")
        return x + self.pe[:, :x.shape[1]]


class BidirectionalCrossAttention(nn.Module):
    """hand -> face and face -> hand attention (Person 2, unchanged)."""

    def __init__(self, d_model, heads, dropout):
        super().__init__()
        self.manual_to_facial = nn.MultiheadAttention(d_model, heads, dropout=dropout, batch_first=True)
        self.facial_to_manual = nn.MultiheadAttention(d_model, heads, dropout=dropout, batch_first=True)

    @staticmethod
    def safe_attention(query, key, value, query_valid, key_valid, attention):
        """A clip with no valid key would give softmax over nothing (NaN): one zero key is
        un-masked for it and its context is set to 0 afterwards. Invalid queries get 0."""
        key = key.masked_fill(~key_valid[..., None], 0.0)
        value = value.masked_fill(~key_valid[..., None], 0.0)
        has_key = key_valid.any(dim=1)
        pad = ~key_valid.clone()
        pad[~has_key, 0] = False
        out, _ = attention(query, key, value, key_padding_mask=pad, need_weights=False)
        return out * has_key[:, None, None] * query_valid[..., None]

    def forward(self, manual, facial, manual_valid, facial_valid):
        m_ctx = self.safe_attention(manual, facial, facial, manual_valid, facial_valid, self.manual_to_facial)
        f_ctx = self.safe_attention(facial, manual, manual, facial_valid, manual_valid, self.facial_to_manual)
        return m_ctx, f_ctx


class ResidualGatedFusion(nn.Module):
    """Person 2, unchanged: face missing -> gate 1 (hands only); hands missing -> gate 0."""

    def __init__(self, d_model, dropout, gate_bias=None):
        super().__init__()
        self.gate = nn.Sequential(nn.Linear(2 * d_model, d_model), nn.Sigmoid())
        if gate_bias is not None:              # Week 4 fix: e.g. 2.0 -> gate starts near 0.88 (mostly hands)
            nn.init.constant_(self.gate[0].bias, gate_bias)
        self.fusion_norm = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(nn.Linear(d_model, 4 * d_model), nn.GELU(), nn.Dropout(dropout),
                                 nn.Linear(4 * d_model, d_model), nn.Dropout(dropout))
        self.output_norm = nn.LayerNorm(d_model)

    def forward(self, manual, facial, m_ctx, f_ctx, manual_valid, facial_valid):
        mv, fv = manual_valid[..., None], facial_valid[..., None]
        m = self.fusion_norm(manual * mv + m_ctx) * mv
        f = self.fusion_norm(facial * fv + f_ctx) * fv
        gate = self.gate(torch.cat([m, f], dim=-1))
        gate = torch.where(~fv, torch.ones_like(gate), gate)
        gate = torch.where(~mv, torch.zeros_like(gate), gate)
        fused = gate * m + (1 - gate) * f
        fused = self.output_norm(fused + self.ffn(fused))
        valid = manual_valid | facial_valid
        return fused * valid[..., None], gate


class CrossAttentionFusion(nn.Module):
    """(B, S, manual_dim) + (B, S, facial_dim) -> fused (B, S, d_model), valid (B, S), gate (B, S, d_model)."""

    def __init__(self, manual_dim, facial_dim, d_model=256, heads=4, dropout=0.1, positions=True, gate_bias=None):
        super().__init__()
        if d_model % heads:
            raise ValueError("d_model must be divisible by heads")
        self.manual_proj = nn.Sequential(nn.Linear(manual_dim, d_model), nn.LayerNorm(d_model))
        self.facial_proj = nn.Sequential(nn.Linear(facial_dim, d_model), nn.LayerNorm(d_model))
        self.positions = SinusoidalPositions(d_model) if positions else None
        self.cross_attention = BidirectionalCrossAttention(d_model, heads, dropout)
        self.fusion = ResidualGatedFusion(d_model, dropout, gate_bias)
        self.out_dim = d_model

    def forward(self, manual, facial, manual_valid, facial_valid):
        if facial.shape[:2] != manual.shape[:2]:
            raise ValueError(f"streams are not aligned: manual {tuple(manual.shape)} vs facial {tuple(facial.shape)}")
        manual_valid, facial_valid = manual_valid.bool(), facial_valid.bool()
        m, f = self.manual_proj(manual), self.facial_proj(torch.nan_to_num(facial))
        if self.positions is not None:
            m, f = self.positions(m), self.positions(f)
        m_ctx, f_ctx = self.cross_attention(m, f, manual_valid, facial_valid)
        fused, gate = self.fusion(m, f, m_ctx, f_ctx, manual_valid, facial_valid)
        return fused, manual_valid | facial_valid, gate


class ConcatFusion(nn.Module):
    """Baseline: [hand ; face * valid] -> Linear -> LayerNorm. No attention, no gate."""

    def __init__(self, manual_dim, facial_dim, d_model=256, dropout=0.1):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(manual_dim + facial_dim, d_model), nn.LayerNorm(d_model),
                                 nn.GELU(), nn.Dropout(dropout))
        self.out_dim = d_model

    def forward(self, manual, facial, manual_valid, facial_valid):
        if facial.shape[:2] != manual.shape[:2]:
            raise ValueError(f"streams are not aligned: manual {tuple(manual.shape)} vs facial {tuple(facial.shape)}")
        manual_valid, facial_valid = manual_valid.bool(), facial_valid.bool()
        x = torch.cat([manual * manual_valid[..., None], facial * facial_valid[..., None]], dim=-1)
        valid = manual_valid | facial_valid
        return self.net(x) * valid[..., None], valid, None


FUSIONS = {"cross_attention": CrossAttentionFusion, "concat": ConcatFusion}
