"""PyTorch dataset over Person 1's hand NPZs + padding collate."""
from __future__ import annotations

import json

import numpy as np
import torch
from torch.utils.data import Dataset

from models.encoders.hand_features import hand_features, temporal_subsample
from training.text import Vocab


def read_split(path: str) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def load_hands(npz_path: str) -> tuple[np.ndarray, np.ndarray]:
    """Prefer the repaired arrays (repair_hand_landmarks.py); fall back to raw pipeline output."""
    with np.load(npz_path, allow_pickle=False) as z:
        if "hand_model_input" in z.files:
            return z["hand_model_input"].astype(np.float32), z["hand_input_available"].astype(bool)
        return z["hand_keypoints"].astype(np.float32), z["hand_valid"].astype(bool)


def augment(coords: np.ndarray, valid: np.ndarray, rng=np.random):
    """Small rotation/scale on pixel xy + random speed change (applied before normalization)."""
    theta, s = rng.uniform(-0.15, 0.15), rng.uniform(0.9, 1.1)
    R = s * np.array([[np.cos(theta), -np.sin(theta)],
                      [np.sin(theta), np.cos(theta)]], dtype=np.float32)
    coords = coords.copy()
    coords[..., :2] = coords[..., :2] @ R.T
    T = coords.shape[0]
    idx = np.linspace(0, T - 1, max(4, int(T * rng.uniform(0.8, 1.2)))).round().astype(int)
    return coords[idx], valid[idx]


class HandGlossDataset(Dataset):
    def __init__(self, split_file: str, vocab: Vocab, target: str = "gloss",
                 max_frames: int = 400, use_velocity: bool = True, train: bool = False):
        self.rows = read_split(split_file)
        self.vocab, self.target = vocab, target
        self.max_frames, self.use_velocity, self.train = max_frames, use_velocity, train

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, i: int) -> dict:
        r = self.rows[i]
        coords, valid = load_hands(r["npz"])
        if self.train:
            coords, valid = augment(coords, valid)
        x = temporal_subsample(hand_features(coords, valid, self.use_velocity), self.max_frames)
        y = self.vocab.encode(r[self.target])
        return {"id": r["id"], "x": torch.from_numpy(x), "y": torch.tensor(y, dtype=torch.long)}


def collate(batch: list[dict]) -> dict:
    x_lens = torch.tensor([b["x"].shape[0] for b in batch], dtype=torch.long)
    y_lens = torch.tensor([b["y"].shape[0] for b in batch], dtype=torch.long)
    x = torch.zeros(len(batch), int(x_lens.max()), batch[0]["x"].shape[1])
    y = torch.zeros(len(batch), max(int(y_lens.max()), 1), dtype=torch.long)  # 0 = blank/pad
    for i, b in enumerate(batch):
        x[i, : len(b["x"])] = b["x"]
        y[i, : len(b["y"])] = b["y"]
    return {"ids": [b["id"] for b in batch], "x": x, "x_lens": x_lens, "y": y, "y_lens": y_lens}
