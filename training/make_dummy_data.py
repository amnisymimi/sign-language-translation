"""Generate a small *learnable* synthetic dataset in Person 1's NPZ format.

Each gloss gets its own hand-shape + motion template; a clip is 2-5 glosses with
holds and noise, placed at a random position/size in a 1920x1080 frame, with
occasional missing-hand frames. If the pipeline is correct, dev WER drops well
below 100% within a few epochs; that's the sanity check before real features.

    python -m training.make_dummy_data data/dummy/hand
"""
import argparse
from pathlib import Path

import numpy as np

GLOSSES = ["나", "너", "학교", "가다", "오다", "먹다", "밥", "물", "좋다", "싫다",
           "친구", "집", "어디", "언제", "병원", "아프다", "고맙다", "괜찮다", "오늘", "내일"]


def make_templates(rng):
    base = rng.normal(0, 0.6, size=(21, 2))
    templates = {}
    for g in GLOSSES:
        T = rng.integers(10, 18)
        shape = base + rng.normal(0, 0.35, size=(2, 21, 2))
        shape[:, 0], shape[:, 9] = 0.0, [0.0, -1.0]          # wrist at 0, wrist->MCP length 1
        amp = rng.normal(0, 0.3, size=(2, 21, 2))
        t = np.linspace(0, 2 * np.pi * rng.uniform(0.5, 2.0), T)[:, None, None, None]
        traj = shape[None] + amp[None] * np.sin(t)
        traj[:, :, 0] = 0.0
        templates[g] = traj
    return templates


def render(glosses, templates, rng):
    rel = np.concatenate([np.concatenate([templates[g], np.repeat(templates[g][-1:], rng.integers(2, 5), 0)])
                          for g in glosses])
    rel = rel + rng.normal(0, 0.05, size=rel.shape)
    T = rel.shape[0]
    wrists = np.array([[800, 700], [1100, 700]]) + rng.normal(0, 40, size=(2, 2))
    drift = np.cumsum(rng.normal(0, 2, size=(T, 2, 1, 2)), axis=0)
    xy = rel * rng.uniform(30, 60) + wrists[None, :, None, :] + drift
    conf = rng.uniform(0.5, 1.0, size=(T, 2, 21, 1))
    if rng.random() < 0.3:                                   # left hand out of view briefly
        s = rng.integers(0, max(1, T - 5))
        xy[s:s + 5, 0], conf[s:s + 5, 0] = 0, 0
    kp = np.concatenate([xy, conf], -1).astype(np.float32)
    valid = kp[..., 2] >= 0.3
    return kp, valid


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    ap.add_argument("--n", type=int, default=800)
    ap.add_argument("--signers", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    rng = np.random.default_rng(a.seed)
    templates = make_templates(rng)
    a.out.mkdir(parents=True, exist_ok=True)
    for i in range(a.n):
        gl = list(rng.choice(GLOSSES, size=rng.integers(2, 6)))
        kp, valid = render(gl, templates, rng)
        vid = f"DUMMY{i:05d}"
        np.savez_compressed(
            a.out / f"{vid}.npz", video_id=vid, hand_keypoints=kp, hand_valid=valid,
            hand_detected=kp[..., 2] > 0, frame_indices=np.arange(len(kp), dtype=np.int32),
            fps=np.float32(30), gloss=" ".join(gl), korean_text=" ".join(gl),
            signer_id=f"S{i % a.signers:02d}")
    print(f"wrote {a.n} dummy clips to {a.out}")


if __name__ == "__main__":
    main()
