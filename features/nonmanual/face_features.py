"""Face features for the Week 4 fusion model, read from the trimmed face NPZs.

Input: ``face_trimmed/**/<video_id>.npz`` (any subfolder depth) from features/non-manual/trim_face_to_hand.py, so face row t is
the same original video frame as hand row t (the trimmed hand NPZ). Uses Person 2's
``X_face_normalized`` (29 values, fixed-scale: blendshapes 0..1, head angles / 90 deg,
head rates / 180 deg/s), which needs no statistics from other signers.

Output per frame (30 values): the 29 features (0 where not available) + 1 flag "face usable on this
frame". The flag lets the face encoder tell "face missing" apart from "feature really is 0", and the
fusion model uses it to mask missing frames.

A clip with no face file gets all zeros and flag 0, so every clip of the split is kept and the
model falls back to hands only (the fusion gate is forced to 1 there).
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np

FACE_FEATURES = 29
FACE_INPUT_DIM = FACE_FEATURES + 1


def _get(z, *names):
    for n in names:
        if n in z.files:
            return np.asarray(z[n])
    return None


def load_face(path, num_frames, norm="none"):
    """-> (num_frames, 30) float32. Missing file -> zeros (flag 0). Wrong length -> error (not aligned).

    norm="clip" (Week 4 fix): subtract, per feature, this clip's mean over its usable frames. Removes
    what stays constant in a clip (the signer's resting face, usual head angle, camera angle) and keeps
    what moves (brow raise, mouth opening, head tilt). The 3 head *_rate columns are already changes,
    so they are left as they are."""
    if norm not in ("none", "clip"):
        raise ValueError(f"face norm must be 'none' or 'clip', got {norm!r}")
    out = np.zeros((num_frames, FACE_INPUT_DIM), np.float32)
    path = Path(path)
    if not path.is_file():
        return out
    with np.load(path, allow_pickle=False) as z:
        x = _get(z, "X_face_normalized")
        if x is None:
            raise KeyError(f"{path.name}: no X_face_normalized")
        x = x.astype(np.float32)
        T = x.shape[0]
        if x.shape != (num_frames, FACE_FEATURES):
            raise ValueError(f"{path.name}: face {x.shape} but hand has {num_frames} frames; "
                             "run trim_face_to_hand.py on the same hand_trimmed folder")
        ones = np.ones(T, bool)
        face_mask = _get(z, "face_mask")
        present = _get(z, "face_frame_present", "face_frame_present_mask")
        rate_ok = _get(z, "head_rate_valid_mask")
        feat_mask = _get(z, "face_feature_mask")
        names = _get(z, "feature_names", "face_feature_names")
    frame_ok = (ones if face_mask is None else face_mask.astype(bool)) & \
               (ones if present is None else present.astype(bool))
    ok = np.isfinite(x) & frame_ok[:, None]
    if feat_mask is not None and feat_mask.shape == x.shape:
        ok &= feat_mask.astype(bool)
    if names is not None and rate_ok is not None:
        rate_cols = [i for i, n in enumerate(names.tolist()) if str(n).endswith("_rate")]
        ok[:, rate_cols] &= rate_ok.astype(bool)[:, None]
    frame_ok &= ok.any(axis=1)
    ok &= frame_ok[:, None]
    if norm == "clip":
        if names is not None:
            rate = np.array([str(n).endswith("_rate") for n in names.tolist()])
        else:                                   # Person 2's layout: the last 3 columns are the head rates
            rate = np.arange(FACE_FEATURES) >= FACE_FEATURES - 3
        x = np.where(ok, x, 0.0)
        count = ok.sum(axis=0)
        mean = np.where(count > 0, x.sum(axis=0) / np.maximum(count, 1), 0.0)
        x = x - np.where(rate, 0.0, mean)[None, :]
    out[:, :FACE_FEATURES] = np.where(ok, x, 0.0)
    out[:, FACE_FEATURES] = frame_ok
    return out


def shift_face(face, k, control=False):
    """Week 5 timing test. face: (T, 30) from load_face, row t = hand row t.
    k > 0: the face arrives k frames LATER than the hands (= hands early); k < 0: face earlier (= hands late).
    Frames with no face after the move get zeros + flag 0, exactly like frames with a missing face.
    control=True: no move, only hide the same |k| frames at the edge that the move would lose
    (separates "wrong timing" from "less face")."""
    k = int(k)
    T = len(face)
    out = np.zeros_like(face)
    if k == 0 or abs(k) >= T:
        return face.copy() if k == 0 else out
    if control:
        if k > 0:
            out[k:] = face[k:]
        else:
            out[:T + k] = face[:T + k]
        return out
    if k > 0:
        out[k:] = face[:T - k]
    else:
        out[:T + k] = face[-k:]
    return out


@lru_cache(maxsize=None)
def face_index(face_dir):
    """{video_id: path} for every NPZ under face_dir, subfolders included
    (e.g. face_trimmed/face_trimmed_sp3 ... face_trimmed_sp10). A video ID in two folders is an error."""
    index = {}
    for p in Path(face_dir).rglob("*.npz"):
        if p.stem in index:
            raise ValueError(f"face file for {p.stem} found twice: {index[p.stem]} and {p}")
        index[p.stem] = p
    return index


def face_path(face_dir, video_id):
    """Path of the face NPZ for a clip (a path that does not exist if there is none)."""
    return face_index(str(Path(face_dir).resolve())).get(video_id, Path(face_dir) / f"{video_id}.npz")


def face_coverage(face_dir, ids):
    """How many clips of a split have a trimmed face file."""
    index = face_index(str(Path(face_dir).resolve()))
    have = sum(i in index for i in ids)
    return {"clips": len(ids), "with_face_file": have, "missing_face_file": len(ids) - have}
