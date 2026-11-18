"""Hand keypoints -> per-frame model features (NumPy only).

Input = Person 1's NIKL hand NPZ arrays (features/manual/):
    coords: (T, 2, 21, 3)  hands = (left, right), 21 joints (joint 0 = wrist), (x, y, conf) in pixels
            -> `hand_model_input` from repair_hand_landmarks.py, or `hand_keypoints` from nikl_hand_pipeline.py
    valid:  (T, 2, 21) bool
            -> `hand_input_available` (observed OR interpolated), or `hand_valid`
The mask is used instead of the confidence channel, because interpolated joints have conf = 0.

Output: float32 (T, D) with D = feature_dim(use_velocity).
"""
from __future__ import annotations

import numpy as np

NUM_HANDS = 2
NUM_JOINTS = 21
WRIST = 0
MIDDLE_MCP = 9  # base of the middle finger; wrist->MCP distance is the hand-size scale


def normalize_hands(coords: np.ndarray, valid: np.ndarray | None = None
                    ) -> tuple[np.ndarray, np.ndarray]:
    """Centre each hand on its wrist and divide by its wrist->middle-MCP length.

    Returns:
        xy:   (T, 2, 21, 2) translation/scale-invariant coordinates (0 where invalid)
        hand: (T, 2) 1.0 where that hand is usable in that frame
    """
    coords = np.asarray(coords, dtype=np.float32)
    if coords.ndim != 4 or coords.shape[1:3] != (NUM_HANDS, NUM_JOINTS):
        raise ValueError(f"expected (T, 2, 21, C), got {coords.shape}")
    xy = np.nan_to_num(coords[..., :2])
    if valid is None:
        valid = (coords[..., 2] > 0) if coords.shape[-1] >= 3 else np.any(xy != 0, axis=-1)
    valid = np.asarray(valid, dtype=bool)

    hand = (valid[..., WRIST] & valid[..., MIDDLE_MCP]
            & (valid.sum(-1) >= NUM_JOINTS // 2))                          # (T, 2)
    xy = xy - xy[:, :, WRIST:WRIST + 1, :]
    scale = np.linalg.norm(xy[:, :, MIDDLE_MCP, :], axis=-1)               # (T, 2)
    scale = np.where(scale > 1e-6, scale, 1.0)[..., None, None]
    xy = xy / scale * (valid & hand[..., None])[..., None]
    return xy.astype(np.float32), hand.astype(np.float32)


def hand_features(coords: np.ndarray, valid: np.ndarray | None = None,
                  use_velocity: bool = True) -> np.ndarray:
    """(T, 2, 21, 3) -> (T, D).

    D = 84 positions (2 hands x 21 joints x xy) + 2 hand-present flags
      + 84 frame-to-frame velocities (if use_velocity)  = 170
    """
    xy, hand = normalize_hands(coords, valid)
    T = xy.shape[0]
    pos = xy.reshape(T, -1)
    feats = [pos, hand]
    if use_velocity:
        vel = np.zeros_like(pos)
        vel[1:] = pos[1:] - pos[:-1]
        present = np.repeat(hand, NUM_JOINTS * 2, axis=1)
        vel[1:] *= present[1:] * present[:-1]   # no fake jump when a hand appears/disappears
        feats.append(vel)
    return np.concatenate(feats, axis=1).astype(np.float32)


def feature_dim(use_velocity: bool = True) -> int:
    d = NUM_HANDS * NUM_JOINTS * 2 + NUM_HANDS
    return d + (NUM_HANDS * NUM_JOINTS * 2 if use_velocity else 0)


def temporal_subsample(feats: np.ndarray, max_len: int) -> np.ndarray:
    """Uniformly subsample very long clips so batches fit in memory."""
    T = feats.shape[0]
    if T <= max_len:
        return feats
    return feats[np.linspace(0, T - 1, max_len).round().astype(int)]
