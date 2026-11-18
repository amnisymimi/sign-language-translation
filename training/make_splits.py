"""Scan a folder of Person 1's hand NPZs and write train/dev/test split lists.

Each NPZ already contains video_id, gloss, korean_text and signer_id, so no
separate label file is needed. Splitting is by signer by default, so no signer
appears in more than one split (otherwise test scores are optimistic).

    python -m training.make_splits data/nikl/hand_clean data/nikl/splits
    python -m training.make_splits data/nikl/hand_clean data/nikl/splits --by random

Output: <out>/{train,dev,test}.jsonl with one line per clip:
    {"id": ..., "npz": "<abs path>", "gloss": ..., "text": ..., "signer": ..., "frames": T}
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


def _s(z, key, default=""):
    return str(np.asarray(z[key]).item()) if key in z.files else default


def scan(npz_dir: Path) -> list[dict]:
    rows = []
    for p in sorted(npz_dir.glob("*.npz")):
        with np.load(p, allow_pickle=False) as z:
            gloss = _s(z, "gloss").strip()
            if not gloss:
                print(f"[SKIP] {p.name}: empty gloss")
                continue
            rows.append({"id": _s(z, "video_id", p.stem), "npz": str(p.resolve()),
                         "gloss": gloss, "text": _s(z, "korean_text"),
                         "signer": _s(z, "signer_id", "unknown"),
                         "frames": int(z["hand_keypoints"].shape[0])})
    return rows


def split(rows, by: str, ratios=(0.8, 0.1, 0.1), seed: int = 0):
    rng = np.random.default_rng(seed)
    if by == "signer":
        groups = defaultdict(list)
        for r in rows:
            groups[r["signer"]].append(r)
        if len(groups) < 3:
            print(f"[WARN] only {len(groups)} signer(s); falling back to random split")
            return split(rows, "random", ratios, seed)
        signers = sorted(groups)
        rng.shuffle(signers)
        n = len(signers)
        n_dev = max(1, round(n * ratios[1]))
        n_test = max(1, round(n * ratios[2]))
        parts = {"dev": signers[:n_dev], "test": signers[n_dev:n_dev + n_test],
                 "train": signers[n_dev + n_test:]}
        return {k: [r for s in v for r in groups[s]] for k, v in parts.items()}
    idx = rng.permutation(len(rows))
    a = int(len(rows) * ratios[0])
    b = a + int(len(rows) * ratios[1])
    return {"train": [rows[i] for i in idx[:a]], "dev": [rows[i] for i in idx[a:b]],
            "test": [rows[i] for i in idx[b:]]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("npz_dir", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--by", choices=["signer", "random"], default="signer")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    rows = scan(a.npz_dir)
    if not rows:
        ap.error(f"no usable NPZ files in {a.npz_dir}")
    parts = split(rows, a.by, seed=a.seed)
    a.out.mkdir(parents=True, exist_ok=True)
    for name, rs in parts.items():
        with (a.out / f"{name}.jsonl").open("w", encoding="utf-8") as f:
            for r in rs:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        signers = sorted({r["signer"] for r in rs})
        print(f"{name}: {len(rs)} clips, signers={signers}")


if __name__ == "__main__":
    main()
