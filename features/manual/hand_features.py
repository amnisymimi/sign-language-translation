"""Hand features from Person 1's repaired NPZs.

norm="video" / "frame" / "both": copied unchanged from
notebooks/week2/P3_week2_hand_ctc_baseline.ipynb (cells A1 and B3), so every model
(CTC, Week 3 decoder, Week 4 fusion) builds exactly the same (T, 170) input.

norm="frame_traj" (added in Week 3): the "frame" features (170) + 6 trajectory features
that put back, in a signer-independent form, what per-frame normalisation removes:
  - each wrist's movement through space (x, y velocity per hand)          4 values
  - the position of one wrist relative to the other (hand 1 - hand 0)     2 values
both divided by the clip's median hand size (wrist -> middle-finger base), so they don't
depend on where the signer stands or how big they appear. -> (T, 176)
"""
from __future__ import annotations

import numpy as np

NUM_HANDS, NUM_JOINTS = 2, 21
WRIST, MIDDLE_MCP = 0, 9    # wrist -> middle-finger base length = hand-size scale
NORM_MODES = ("video", "frame", "both", "frame_traj")
TRAJ_DIM = 6


def _usable_hands(valid):
    """(T, 2, 21) bool -> (T, 2) bool: wrist + middle MCP valid and at least half the joints."""
    return valid[..., WRIST] & valid[..., MIDDLE_MCP] & (valid.sum(-1) >= NUM_JOINTS // 2)


def _video_norm(xy, hand):
    """One centre and one scale for the whole clip: keeps where the hands are in signing space."""
    wrists = xy[:, :, WRIST][hand]                       # (N, 2) usable wrist positions
    centre = wrists.mean(0) if len(wrists) else np.zeros(2, np.float32)
    sizes = np.linalg.norm(xy[:, :, MIDDLE_MCP] - xy[:, :, WRIST], axis=-1)[hand]
    scale = float(np.median(sizes)) if sizes.size else 1.0
    scale = scale if scale > 1e-6 else 1.0
    return (xy - centre) / scale


def _frame_norm(xy):
    """Old ctc_hand_v1 behaviour: each hand centred on its wrist and scaled by its size, every frame."""
    xy = xy - xy[:, :, WRIST:WRIST + 1, :]
    scale = np.linalg.norm(xy[:, :, MIDDLE_MCP, :], axis=-1)
    return xy / np.where(scale > 1e-6, scale, 1.0)[..., None, None]


def normalize_hands(coords, valid=None, norm="frame", rot=0.0, zoom=1.0):
    """coords (T, 2, 21, 3) pixels, valid (T, 2, 21) bool
    -> pos (T, 84 or 168) normalised x, y (0 where invalid), hand (T, 2) usable flags.
    rot (radians) and zoom are the training augmentation, applied AFTER normalisation so they
    are not cancelled by it."""
    if norm not in NORM_MODES:
        raise ValueError(f"norm must be one of {NORM_MODES}, got {norm!r}")
    coords = np.asarray(coords, dtype=np.float32)
    if coords.ndim != 4 or coords.shape[1:3] != (NUM_HANDS, NUM_JOINTS):
        raise ValueError(f"expected (T, 2, 21, C), got {coords.shape}")
    xy = np.nan_to_num(coords[..., :2])
    valid = coords[..., 2] > 0 if valid is None else np.asarray(valid, dtype=bool)
    hand = _usable_hands(valid)
    keep = (valid & hand[..., None])[..., None]
    R = (zoom * np.array([[np.cos(rot), -np.sin(rot)], [np.sin(rot), np.cos(rot)]])).astype(np.float32)
    parts = []
    if norm in ("video", "both"):
        parts.append(_video_norm(xy, hand))
    if norm in ("frame", "both", "frame_traj"):
        parts.append(_frame_norm(xy))
    T = xy.shape[0]
    pos = np.concatenate([((p @ R.T) * keep).reshape(T, -1) for p in parts], axis=1)
    return pos.astype(np.float32), hand.astype(np.float32)


def trajectory_features(coords, valid=None, rot=0.0, zoom=1.0, clip=10.0):
    """(T, 2, 21, C) pixels -> (T, 6): wrist velocity of each hand (4) + hand-1-minus-hand-0 wrist
    position (2), in units of the clip's median hand size. 0 where a hand is not usable (velocity:
    needs the hand in both frames). The same rotation/zoom augmentation as the positions is applied
    (they are vectors). Values are clipped to +-clip hand sizes against tracking jumps."""
    coords = np.asarray(coords, dtype=np.float32)
    xy = np.nan_to_num(coords[..., :2])
    valid = coords[..., 2] > 0 if valid is None else np.asarray(valid, dtype=bool)
    hand = _usable_hands(valid)                                         # (T, 2)
    sizes = np.linalg.norm(xy[:, :, MIDDLE_MCP] - xy[:, :, WRIST], axis=-1)[hand]
    scale = float(np.median(sizes)) if sizes.size else 1.0
    scale = scale if scale > 1e-6 else 1.0
    wrist = xy[:, :, WRIST] / scale                                    # (T, 2, 2) in hand sizes
    vel = np.zeros_like(wrist)
    vel[1:] = wrist[1:] - wrist[:-1]
    vel[1:] *= (hand[1:] & hand[:-1])[..., None]
    rel = (wrist[:, 1] - wrist[:, 0]) * (hand[:, 0] & hand[:, 1])[:, None]   # (T, 2)
    R = (zoom * np.array([[np.cos(rot), -np.sin(rot)], [np.sin(rot), np.cos(rot)]])).astype(np.float32)
    out = np.concatenate([(vel @ R.T).reshape(len(xy), -1), rel @ R.T], axis=1)
    return np.clip(out, -clip, clip).astype(np.float32)


def hand_features(coords, valid=None, use_velocity=True, norm="frame", rot=0.0, zoom=1.0):
    """(T, 2, 21, 3) -> (T, feature_dim): positions + 2 hand flags (+ velocities)."""
    pos, hand = normalize_hands(coords, valid, norm, rot, zoom)
    feats = [pos, hand]
    if use_velocity:
        vel = np.zeros_like(pos)
        vel[1:] = pos[1:] - pos[:-1]
        blocks = pos.shape[1] // (NUM_HANDS * NUM_JOINTS * 2)       # 1, or 2 for norm="both"
        present = np.tile(np.repeat(hand, NUM_JOINTS * 2, axis=1), (1, blocks))
        vel[1:] *= present[1:] * present[:-1]      # no fake jump when a hand appears/disappears
        feats.append(vel)
    if norm == "frame_traj":
        feats.append(trajectory_features(coords, valid, rot, zoom))
    return np.concatenate(feats, axis=1).astype(np.float32)


def feature_dim(use_velocity=True, norm="frame"):
    n = NUM_HANDS * NUM_JOINTS * 2 * (2 if norm == "both" else 1)
    return n + NUM_HANDS + (n if use_velocity else 0) + (TRAJ_DIM if norm == "frame_traj" else 0)


def temporal_subsample(feats, max_len):
    T = feats.shape[0]
    return feats if T <= max_len else feats[np.linspace(0, T - 1, max_len).round().astype(int)]


def load_hands(npz_path):
    """Prefer Person 1's repaired arrays; fall back to the raw pipeline output."""
    with np.load(npz_path, allow_pickle=False) as z:
        if "hand_model_input" in z.files:
            return z["hand_model_input"].astype(np.float32), z["hand_input_available"].astype(bool)
        return z["hand_keypoints"].astype(np.float32), z["hand_valid"].astype(bool)


def augment(coords, valid, rng=np.random, return_index=False):
    """Random speed (±20%) on the frames, plus rotation (±0.15 rad) and scale (±10%) returned as
    parameters for hand_features. Rotation and scale are applied AFTER normalisation; before, the
    per-frame hand-size scaling cancelled the scale augmentation completely.
    return_index=True (Week 4) also returns the chosen frame indices, so the face stream can be
    resampled to exactly the same frames. Random draws are identical either way."""
    rot, zoom = rng.uniform(-0.15, 0.15), rng.uniform(0.9, 1.1)
    T = coords.shape[0]
    idx = np.linspace(0, T - 1, max(4, int(T * rng.uniform(0.8, 1.2)))).round().astype(int)
    if return_index:
        return coords[idx], valid[idx], rot, zoom, idx
    return coords[idx], valid[idx], rot, zoom
