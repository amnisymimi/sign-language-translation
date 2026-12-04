"""Week 5 (#15) — How much do the features tell WHO is signing? (signer-identity probe, Person 3)

Week 4 explained why the face first hurt translation: with 5 training signers, the face features carry
the signer's identity, and the model learns "who" instead of "what". This module measures that directly.

A simple linear classifier (logistic regression) tries to name the signer of each clip (8 signers in
NIKL b8) from a clip summary. High accuracy = the features identify the signer.

Two levels:
1. Input features (no model): clip mean + SD over frames of
   * the raw face features (face_norm="none", Week 4 before the fix),
   * the face after per-clip normalisation (face_norm="clip", the Week 4 fix),
   * the hands as the model sees them (norm="frame" + velocity), for comparison.
2. What the trained encoders learned: mean over time of the face / hand encoder outputs of trained
   models (with and without the Week 4 fixes).

Cross-validation is grouped by SENTENCE: clips of the same Korean sentence are never in both the
training and the scoring fold, so the classifier can't name the signer from WHAT is signed.
Score: balanced accuracy (chance = 1 / number of signers).
"""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import numpy as np

from features.manual.hand_features import hand_features, load_hands
from features.nonmanual.face_features import FACE_FEATURES, face_path, load_face


# --------------------------------------------------------------------------------------------
# Clips and labels
# --------------------------------------------------------------------------------------------
def signer_lookup(split_files):
    """sample_id -> signer_id from splits/x8/*.jsonl (the model splits don't keep the signer)."""
    out = {}
    for p in split_files:
        for line in Path(p).read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                out[r.get("sample_id") or r.get("id")] = r["signer_id"]
    return out


def balanced_subset(rows, signer, per_signer=600, seed=0):
    """At most `per_signer` clips per signer (same clips for every probe)."""
    rng = np.random.default_rng(seed)
    by = {}
    for r in rows:
        if r["id"] in signer:
            by.setdefault(signer[r["id"]], []).append(r)
    out = []
    for s in sorted(by):
        rs = by[s]
        take = rng.choice(len(rs), size=min(per_signer, len(rs)), replace=False)
        out += [rs[i] for i in sorted(take)]
    return out


# --------------------------------------------------------------------------------------------
# Level 1: input features
# --------------------------------------------------------------------------------------------
def clip_summary(x, ok):
    """x (T, D), ok (T,) usable frames -> (2D,) mean and SD over usable frames (zeros if none)."""
    x = x[ok] if ok.any() else np.zeros((1, x.shape[1]), np.float32)
    return np.concatenate([x.mean(0), x.std(0)]).astype(np.float32)


def input_summaries(rows, face_dir, use_velocity=True, hand_norm="frame"):
    """-> dict name -> (N, D) clip summaries, for raw face, clip-normalised face and hands."""
    out = {"face (raw)": [], "face (per-clip normalised)": [], "hands (model input)": []}
    for r in rows:
        coords, valid = load_hands(r["npz"])
        T = len(coords)
        fp = face_path(face_dir, r["id"])
        for name, norm in (("face (raw)", "none"), ("face (per-clip normalised)", "clip")):
            f = load_face(fp, T, norm)
            out[name].append(clip_summary(f[:, :FACE_FEATURES], f[:, FACE_FEATURES] > 0.5))
        h = hand_features(coords, valid, use_velocity, hand_norm)
        hv = valid.reshape(T, -1).any(1) if valid.ndim > 1 else valid.astype(bool)
        out["hands (model input)"].append(clip_summary(h, hv))
    return {k: np.stack(v) for k, v in out.items()}


# --------------------------------------------------------------------------------------------
# Level 2: trained encoders
# --------------------------------------------------------------------------------------------
def encoder_embeddings(run_dir, rows, face_dir=None, device="auto"):
    """Mean over valid time steps of the hand and (if any) face encoder outputs of a trained run.
    -> dict "hand" / "face" -> (N, D)."""
    import torch
    from training.train_translation import load_run, make_loader
    model, config, tok, gv, ck, device = load_run(str(run_dir), device, None if face_dir is None else str(face_dir))
    enc = model.encoder
    if config.fusion != "none" and getattr(enc, "hand", None) is None:
        raise ValueError(f"{Path(run_dir).name}: early fusion has no separate face encoder")
    out = {"hand": [], "face": []}
    pool = lambda h, lens: torch.stack([h[i, :int(lens[i])].mean(0) for i in range(len(lens))])
    with torch.no_grad():
        for b in make_loader(rows, tok, gv, config):
            x, xl = b["x"].to(device), b["x_lens"].to(device)
            if config.fusion == "none":
                h, lens = enc(x, xl)
                out["hand"].append(pool(h, lens).cpu().numpy())
            else:
                hd = enc.hand_dim
                h, lens = enc.hand(x[..., :hd], xl)
                f, flens = enc.face(x[..., hd:], xl)
                out["hand"].append(pool(h, lens).cpu().numpy())
                out["face"].append(pool(f, flens).cpu().numpy())
    return {k: np.concatenate(v) for k, v in out.items() if v}


# --------------------------------------------------------------------------------------------
# Probe
# --------------------------------------------------------------------------------------------
def probe(X, signers, sentences, folds=5, C=1.0, seed=0):
    """Logistic regression, cross-validated with folds grouped by sentence.
    -> dict: balanced accuracy mean / SD over folds, chance, per-signer recall, confusion matrix."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import balanced_accuracy_score, confusion_matrix
    from sklearn.model_selection import GroupKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    X = np.nan_to_num(np.asarray(X, np.float64))
    labels = sorted(set(signers))
    y = np.array([labels.index(s) for s in signers])
    _, groups = np.unique(np.asarray(sentences), return_inverse=True)
    pred = np.zeros_like(y)
    accs = []
    for tr, te in GroupKFold(n_splits=folds).split(X, y, groups):
        clf = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=3000))
        clf.fit(X[tr], y[tr])
        pred[te] = clf.predict(X[te])
        accs.append(balanced_accuracy_score(y[te], pred[te]))
    cm = confusion_matrix(y, pred, labels=range(len(labels)))
    return {"balanced_accuracy": float(np.mean(accs)), "sd_over_folds": float(np.std(accs, ddof=1)),
            "chance": 1 / len(labels), "signers": labels, "clips": int(len(y)),
            "recall_per_signer": {labels[i]: float(cm[i, i] / max(cm[i].sum(), 1)) for i in range(len(labels))},
            "confusion": cm.tolist()}


def shared_sentences(rows, signer):
    """How many sentences are signed by more than one signer (grouping only matters if many are)."""
    by = {}
    for r in rows:
        by.setdefault(r["text"], set()).add(signer[r["id"]])
    c = Counter(len(v) for v in by.values())
    return {"sentences": len(by), "signed by 1 signer": c.get(1, 0),
            "signed by 2+ signers": sum(v for k, v in c.items() if k > 1)}
