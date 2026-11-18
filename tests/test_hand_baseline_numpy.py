"""Torch-free tests: hand features, vocab, CTC decoding, WER, dummy data + splits.

Run from the repo root:  python -m pytest tests/   or   python tests/test_hand_baseline_numpy.py
"""
import json
import os
import subprocess
import sys
import tempfile

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from evaluation.metrics import edit_distance, wer  # noqa: E402
from models.encoders.hand_features import (feature_dim, hand_features,  # noqa: E402
                                           normalize_hands, temporal_subsample)
from training.text import Vocab, ctc_greedy_decode  # noqa: E402


def _hands(T=10):
    kp = np.random.default_rng(0).normal(0, 1, size=(T, 2, 21, 3)).astype(np.float32)
    kp[..., 2] = 1.0
    return kp


def test_normalization_invariant_to_translation_and_scale():
    kp = _hands()
    moved = kp.copy()
    moved[..., :2] = moved[..., :2] * 37.0 + np.array([500.0, 300.0])
    a, _ = normalize_hands(kp)
    b, _ = normalize_hands(moved)
    assert np.allclose(a, b, atol=1e-4)
    assert np.allclose(a[:, :, 0], 0)


def test_mask_overrides_confidence():
    # interpolated joints from repair_hand_landmarks.py have conf=0 but are available
    kp = _hands()
    kp[..., 2] = 0.0
    valid = np.ones((10, 2, 21), dtype=bool)
    valid[3:6, 0] = False
    xy, hand = normalize_hands(kp, valid)
    assert hand[:, 1].all() and hand[3:6, 0].sum() == 0
    assert np.all(xy[3:6, 0] == 0) and np.any(xy[0, 0] != 0)


def test_feature_shape():
    for vel in (True, False):
        f = hand_features(_hands(15), use_velocity=vel)
        assert f.shape == (15, feature_dim(vel)) and f.dtype == np.float32 and np.isfinite(f).all()
    assert temporal_subsample(np.zeros((1000, 5)), 400).shape == (400, 5)


def test_vocab_ctc_wer():
    v = Vocab.build(["나 학교 가다", "너 학교 오다"])
    ids = v.encode("나 학교 가다 모름")
    assert ids[-1] == v.unk and 0 not in ids and v.decode(ids[:3]) == ["나", "학교", "가다"]
    with tempfile.TemporaryDirectory() as d:
        v.save(os.path.join(d, "v.json"))
        assert Vocab.load(os.path.join(d, "v.json")).itos == v.itos
    assert ctc_greedy_decode([3, 3, 0, 3, 5, 5, 0, 0]) == [3, 3, 5]
    assert edit_distance("abc", "abd") == 1
    assert wer([["a", "b", "c", "d"]], [["a", "x", "c"]]) == 50.0


def test_dummy_npz_and_signer_split():
    with tempfile.TemporaryDirectory() as d:
        run = lambda *args: subprocess.check_call([sys.executable, "-m", *args], cwd=ROOT,  # noqa: E731
                                                  stdout=subprocess.DEVNULL)
        run("training.make_dummy_data", f"{d}/hand", "--n", "40", "--signers", "10")
        run("training.make_splits", f"{d}/hand", f"{d}/splits")
        parts = {s: [json.loads(l) for l in open(f"{d}/splits/{s}.jsonl", encoding="utf-8")]
                 for s in ("train", "dev", "test")}
        assert sum(map(len, parts.values())) == 40
        signers = {s: {r["signer"] for r in rs} for s, rs in parts.items()}
        assert not (signers["train"] & signers["dev"]) and not (signers["train"] & signers["test"])
        with np.load(parts["train"][0]["npz"]) as z:
            assert z["hand_keypoints"].shape[1:] == (2, 21, 3)
            assert np.isfinite(hand_features(z["hand_keypoints"], z["hand_valid"])).all()


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
