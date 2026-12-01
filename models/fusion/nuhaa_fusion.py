"""Person 2's (Nuhaa's) Cross-Attention Feature Fusion module, copied as written from
features/nonmanual/W4_P4_Cross_Attention_Feature_Fusion.ipynb (nuhaa-dev), for Week 4 version 2.

Defaults are hers: manual 126-D (2 hands x 21 joints x [x, y, confidence]), facial 29-D, 16-D temporal
encoding from her temporal_alignment.py, d_model 128, 4 heads, dropout 0.1. Output (B, T, 128).

Only additions (marked "added"): no behaviour change on her inputs.
  * TemporalPositionalEncoding / temporal check use the configured sizes instead of the literal 16;
  * ``out_dim`` attribute so the training code knows the output width.
"""
from __future__ import annotations

import math

import torch
from torch import nn


class FeatureProjection(nn.Module):
    def __init__(self, manual_dim=126, facial_dim=29, d_model=128):
        super().__init__()
        # Project manual features: 126 -> 128
        self.manual_projection = nn.Linear(manual_dim, d_model)
        # Project facial features: 29 -> 128
        self.facial_projection = nn.Linear(facial_dim, d_model)
        # Normalize projected features
        self.manual_norm = nn.LayerNorm(d_model)
        self.facial_norm = nn.LayerNorm(d_model)

    def forward(self, manual_features, facial_features):
        manual = self.manual_projection(manual_features)
        facial = self.facial_projection(facial_features)
        manual = self.manual_norm(manual)
        facial = self.facial_norm(facial)
        return manual, facial


class TemporalPositionalEncoding(nn.Module):
    def __init__(self, d_model=128, max_len=1000):
        super().__init__()
        position = torch.arange(max_len).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))
        pe = torch.zeros(max_len, d_model)
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        # Shape: (1, max_len, d_model)
        pe = pe.unsqueeze(0)
        self.register_buffer("pe", pe)

    def forward(self, x):
        """x shape: (B, T, D)"""
        T = x.size(1)
        if T > self.pe.size(1):
            raise ValueError("Sequence length exceeds max_len")
        return x + self.pe[:, :T, :]


class BidirectionalCrossAttention(nn.Module):
    def __init__(self, d_model=128, num_heads=4, dropout=0.1):
        super().__init__()
        # Manual queries attend to facial keys and values
        self.manual_to_facial = nn.MultiheadAttention(embed_dim=d_model, num_heads=num_heads,
                                                      dropout=dropout, batch_first=True)
        # Facial queries attend to manual keys and values
        self.facial_to_manual = nn.MultiheadAttention(embed_dim=d_model, num_heads=num_heads,
                                                      dropout=dropout, batch_first=True)

    def safe_attention(self, query, key, value, query_valid, key_valid, attention):
        """Valid masks: True = valid frame, False = missing frame.
        PyTorch key_padding_mask: True = ignore this key, False = attend to this key."""
        key = key.masked_fill(~key_valid.unsqueeze(-1), 0.0)
        value = value.masked_fill(~key_valid.unsqueeze(-1), 0.0)
        has_valid_key = key_valid.any(dim=1)
        key_padding_mask = ~key_valid.clone()
        key_padding_mask[~has_valid_key, 0] = False
        output, _ = attention(query=query, key=key, value=value, key_padding_mask=key_padding_mask,
                              need_weights=False)
        output = output * has_valid_key[:, None, None]
        output = output * query_valid.unsqueeze(-1)
        return output

    def forward(self, manual, facial, manual_valid=None, facial_valid=None):
        B, T, _ = manual.shape
        if facial.shape[:2] != (B, T):
            raise ValueError("Manual and facial sequences must have matching B and T.")
        if manual_valid is None:
            manual_valid = torch.ones(B, T, dtype=torch.bool, device=manual.device)
        if facial_valid is None:
            facial_valid = torch.ones(B, T, dtype=torch.bool, device=facial.device)
        # Manual -> Facial
        manual_context = self.safe_attention(query=manual, key=facial, value=facial, query_valid=manual_valid,
                                             key_valid=facial_valid, attention=self.manual_to_facial)
        # Facial -> Manual
        facial_context = self.safe_attention(query=facial, key=manual, value=manual, query_valid=facial_valid,
                                             key_valid=manual_valid, attention=self.facial_to_manual)
        return manual_context, facial_context


class ResidualFusion(nn.Module):
    def __init__(self, d_model=128, dropout=0.1):
        super().__init__()
        self.gate = nn.Sequential(nn.Linear(d_model * 2, d_model), nn.Sigmoid())
        self.fusion_norm = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(nn.Linear(d_model, d_model * 4), nn.GELU(), nn.Dropout(dropout),
                                 nn.Linear(d_model * 4, d_model), nn.Dropout(dropout))
        self.output_norm = nn.LayerNorm(d_model)

    def forward(self, manual, facial, manual_context, facial_context, manual_valid, facial_valid):
        manual = manual * manual_valid.unsqueeze(-1)
        facial = facial * facial_valid.unsqueeze(-1)
        manual_enhanced = manual + manual_context
        facial_enhanced = facial + facial_context
        manual_enhanced = self.fusion_norm(manual_enhanced)
        facial_enhanced = self.fusion_norm(facial_enhanced)
        manual_enhanced = manual_enhanced * manual_valid.unsqueeze(-1)
        facial_enhanced = facial_enhanced * facial_valid.unsqueeze(-1)
        combined = torch.cat([manual_enhanced, facial_enhanced], dim=-1)
        gate = self.gate(combined)
        gate = torch.where(~facial_valid.unsqueeze(-1), torch.ones_like(gate), gate)
        gate = torch.where(~manual_valid.unsqueeze(-1), torch.zeros_like(gate), gate)
        fused = gate * manual_enhanced + (1 - gate) * facial_enhanced
        fused = self.output_norm(fused + self.ffn(fused))
        output_valid = manual_valid | facial_valid
        fused = fused * output_valid.unsqueeze(-1)
        return fused, gate


class CrossAttentionFusion(nn.Module):
    def __init__(self, manual_dim=126, facial_dim=29, d_model=128, num_heads=4, dropout=0.1, temporal_dim=16):
        super().__init__()
        # 1. Feature projection
        self.projection = FeatureProjection(manual_dim=manual_dim, facial_dim=facial_dim, d_model=d_model)
        # 2. Existing Week 3 temporal encoding: 16 -> 128
        self.temporal_projection = nn.Linear(temporal_dim, d_model)
        # Fallback positional encoding
        self.positional_encoding = TemporalPositionalEncoding(d_model=d_model, max_len=1000)
        # 3. Bidirectional cross-attention
        self.cross_attention = BidirectionalCrossAttention(d_model=d_model, num_heads=num_heads, dropout=dropout)
        # 4. Residual gated fusion
        self.fusion = ResidualFusion(d_model=d_model, dropout=dropout)
        self.d_model = d_model
        self.temporal_dim = temporal_dim          # added
        self.out_dim = d_model                    # added

    def forward(self, manual_features, facial_features, manual_valid=None, facial_valid=None, temporal_encoding=None):
        B, T, _ = manual_features.shape
        if facial_features.shape[:2] != (B, T):
            raise ValueError("Manual and facial sequence dimensions must match.")
        manual_features = torch.nan_to_num(manual_features, nan=0.0, posinf=0.0, neginf=0.0)
        facial_features = torch.nan_to_num(facial_features, nan=0.0, posinf=0.0, neginf=0.0)
        if manual_valid is None:
            manual_valid = torch.ones(B, T, dtype=torch.bool, device=manual_features.device)
        if facial_valid is None:
            facial_valid = torch.ones(B, T, dtype=torch.bool, device=facial_features.device)
        manual_valid = manual_valid.bool()
        facial_valid = facial_valid.bool()
        # 1. Project feature streams
        manual, facial = self.projection(manual_features, facial_features)
        # 2. Add temporal information
        if temporal_encoding is not None:
            if temporal_encoding.shape != (B, T, self.temporal_dim):
                raise ValueError(f"Expected temporal encoding {(B, T, self.temporal_dim)}, "
                                 f"got {tuple(temporal_encoding.shape)}")
            temporal = self.temporal_projection(temporal_encoding)
            manual = manual + temporal
            facial = facial + temporal
        else:
            manual = self.positional_encoding(manual)
            facial = self.positional_encoding(facial)
        # 3. Bidirectional cross-attention
        manual_context, facial_context = self.cross_attention(manual=manual, facial=facial,
                                                              manual_valid=manual_valid, facial_valid=facial_valid)
        # 4. Residual gated fusion
        fused, gate = self.fusion(manual=manual, facial=facial, manual_context=manual_context,
                                  facial_context=facial_context, manual_valid=manual_valid,
                                  facial_valid=facial_valid)
        output_valid = manual_valid | facial_valid
        return fused, output_valid, gate
