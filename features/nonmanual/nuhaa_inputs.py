"""Week 4 version 2 inputs: Person 2's temporal alignment run on the trimmed hand + face NPZs.

Per clip:
    hand_trimmed/<id>.npz  -> load_manual_features   (Person 2)  \
                                                                  } align_by_frame_index (Person 2)
    face_trimmed/<id>.npz  -> load_facial_features   (Person 2)  /     union of frame indices, masks,
                                                                        16-D sinusoidal frame-index encoding
Per frame we keep (173 values):
    X_manual_hand        126  [x, y, confidence] x 2 hands x 21 joints; x / width, y / height as in Person 1's
                              normalize_hand_landmarks.py (confidence unchanged, unavailable joints 0)
    X_face_normalized     29  NaN / invalid features -> 0 (masks say what was missing)
    manual valid           1  Person 2's manual_frame_valid_mask
    facial valid           1  Person 2's face_mask (face detected on that frame)
    temporal_encoding     16  Person 2's sinusoidal encoding of the original frame index

Because face_trimmed was cut to the hand frames, the union timeline equals the hand frames, so the
clip set and frames are the same as in Week 3 and version 1.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from features.nonmanual.temporal_alignment import (align_by_frame_index, load_facial_features,
                                                   load_manual_features)

MANUAL_DIM, FACIAL_DIM, TEMPORAL_DIM = 126, 29, 16
NUHAA_INPUT_DIM = MANUAL_DIM + FACIAL_DIM + 2 + TEMPORAL_DIM          # 173
VIDEO_SIZE = (1920, 1080)                                           # NIKL default (Person 1's script)


def _video_size(path):
    with np.load(path, allow_pickle=False) as z:
        if "normalization_width" in z.files and "normalization_height" in z.files:
            return float(z["normalization_width"]), float(z["normalization_height"])
    return VIDEO_SIZE


def _no_face(manual):
    """Face stream with every frame missing (clip without a face file)."""
    T = len(manual["frame_indices"])
    return {"video_id": manual["video_id"], "frame_indices": manual["frame_indices"],
            "timestamps_ms": manual["timestamps_ms"], "X_face_normalized": np.full((T, FACIAL_DIM), np.nan, np.float32),
            "face_mask": np.zeros(T, bool), "head_rate_valid_mask": np.zeros(T, bool),
            "face_feature_mask": np.zeros((T, FACIAL_DIM), bool), "feature_names": np.array([""] * FACIAL_DIM)}


def nuhaa_clip(hand_path, face_path):
    """-> (T, 173) float32 for one clip, plus Person 2's full alignment result (for checks)."""
    manual = load_manual_features(hand_path)
    face = load_facial_features(face_path) if Path(face_path).is_file() else _no_face(manual)
    al = align_by_frame_index(manual, face)
    T = len(al["frame_indices"])

    hand = al["X_manual_hand"].reshape(T, 2, 21, 3).copy()
    w, h = _video_size(hand_path)
    hand[..., 0] /= w
    hand[..., 1] /= h
    hand = hand.reshape(T, MANUAL_DIM) * al["hand_feature_mask"]

    face_ok = al["face_feature_mask"] & al["face_mask"][:, None]
    rates = np.char.endswith(np.asarray(al["face_feature_names"]).astype(str), "_rate")
    face_ok[:, rates] &= al["head_rate_valid_mask"][:, None]
    facial = np.where(face_ok, np.nan_to_num(al["X_face_normalized"]), 0.0)

    x = np.concatenate([hand, facial,
                        al["manual_frame_valid_mask"][:, None], al["face_mask"][:, None],
                        al["temporal_encoding"]], axis=1).astype(np.float32)
    return x, al
