"""
Week 3 Temporal Alignment Module for the KSL project.

Current supported interfaces:
- Repaired hand NPZ:
    video_id, frame_indices, timestamps_ms, fps,
    hand_model_input, hand_valid, hand_imputed,
    hand_input_available, frame_present
- Facial feature bundle NPZ:
    video_id, frame_index, timestamps_ms, X_face_normalized,
    face_mask, head_rate_valid_mask, feature_names,
    eyebrow_mask, mouth_mask, head_pose_mask,
    landmark_valid_mask (optional)

Primary synchronization key:
    (video_id, zero-based frame index)

Timestamps are checked, not used as the primary join key. This is intentional:
Nuhaa stores floor(frame * 1000 / fps) as integer milliseconds, while
Inkyung stores frame * 1000 / fps as floating-point milliseconds.

This version aligns the streams by their shared frame indices. It does not
interpolate between frames or fill missing facial feature values.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, Any

import numpy as np


def _scalar_string(value) -> str:
    return str(np.asarray(value).item())


def _scalar_float(value) -> float:
    return float(np.asarray(value).item())


def _check_1d(name: str, arr: np.ndarray, length: int | None = None):
    if arr.ndim != 1:
        raise ValueError(f"{name} must be 1-D; got {arr.shape}")
    if length is not None and len(arr) != length:
        raise ValueError(f"{name} length {len(arr)} != expected {length}")


def load_manual_features(path: str | Path) -> Dict[str, Any]:
    """Load Person 1's repaired hand NPZ and flatten 2x21x3 to 126-D/frame."""
    with np.load(path, allow_pickle=False) as z:
        required = [
            "video_id", "frame_indices", "timestamps_ms", "fps",
            "hand_model_input", "hand_valid", "hand_imputed",
            "hand_input_available", "frame_present",
        ]
        missing = [k for k in required if k not in z.files]
        if missing:
            raise KeyError(f"Manual NPZ is missing required keys: {missing}")

        data = {k: z[k] for k in z.files if k in required or k in [
            "hand_detected", "hand_keypoints", "source_frame_indices"
        ]}

    video_id = _scalar_string(data["video_id"])
    frames = np.asarray(data["frame_indices"], dtype=np.int64)
    timestamps = np.asarray(data["timestamps_ms"], dtype=np.float64)
    fps = _scalar_float(data["fps"])
    hand = np.asarray(data["hand_model_input"], dtype=np.float32)
    observed = np.asarray(data["hand_valid"], dtype=bool)
    imputed = np.asarray(data["hand_imputed"], dtype=bool)
    available = np.asarray(data["hand_input_available"], dtype=bool)
    frame_present = np.asarray(data["frame_present"], dtype=bool)

    _check_1d("manual frame_indices", frames)
    T = len(frames)
    for name, arr in [
        ("manual timestamps_ms", timestamps),
        ("manual frame_present", frame_present),
    ]:
        _check_1d(name, arr, T)

    if hand.shape != (T, 2, 21, 3):
        raise ValueError(f"Expected hand_model_input shape (T,2,21,3); got {hand.shape}")
    if observed.shape != (T, 2, 21):
        raise ValueError(f"Unexpected hand_valid shape: {observed.shape}")
    if imputed.shape != observed.shape or available.shape != observed.shape:
        raise ValueError("hand_imputed and hand_input_available must match hand_valid shape")
    if not np.array_equal(available, observed | imputed):
        raise ValueError("hand_input_available should equal hand_valid OR hand_imputed")
    if len(np.unique(frames)) != T:
        raise ValueError("Manual frame_indices contain duplicates")
    if np.any(np.diff(frames) <= 0):
        raise ValueError("Manual frame_indices must be strictly increasing")
    if fps <= 0:
        raise ValueError(f"Invalid manual FPS: {fps}")

    # Keep x, y, confidence channels. Flatten left/right hand and 21 joints.
    hand_flat = hand.reshape(T, 126)
    # A joint's availability applies to its x/y/confidence triplet.
    hand_feature_mask = np.repeat(available.reshape(T, 42), 3, axis=1)
    hand_observed_feature_mask = np.repeat(observed.reshape(T, 42), 3, axis=1)
    hand_imputed_feature_mask = np.repeat(imputed.reshape(T, 42), 3, axis=1)

    return {
        "video_id": video_id,
        "frame_indices": frames,
        "timestamps_ms": timestamps,
        "fps": fps,
        "X_manual_hand": hand_flat,
        "hand_joint_observed_mask": observed.reshape(T, 42),
        "hand_joint_imputed_mask": imputed.reshape(T, 42),
        "hand_joint_available_mask": available.reshape(T, 42),
        "hand_feature_mask": hand_feature_mask,
        "hand_observed_feature_mask": hand_observed_feature_mask,
        "hand_imputed_feature_mask": hand_imputed_feature_mask,
        "manual_frame_present": frame_present,
    }


def load_facial_features(path: str | Path) -> Dict[str, Any]:
    """Load Nuhaa's facial NPZ bundle using its actual exported key names.

    Accepted aliases:
      - frame_indices (preferred) or frame_index
      - face_detected (preferred) or face_mask

    The original NPZ is not modified. NaNs in X_face_normalized are retained;
    downstream model preprocessing should replace them while preserving masks.
    """
    with np.load(path, allow_pickle=False) as z:
        keys = set(z.files)

        required_common = [
            "video_id",
            "timestamps_ms",
            "X_face_normalized",
            "head_rate_valid_mask",
            "feature_names",
        ]
        missing = [k for k in required_common if k not in keys]
        if missing:
            raise KeyError(f"Facial NPZ is missing required keys: {missing}")

        frame_key = "frame_indices" if "frame_indices" in keys else (
            "frame_index" if "frame_index" in keys else None
        )
        face_key = "face_detected" if "face_detected" in keys else (
            "face_mask" if "face_mask" in keys else None
        )

        if frame_key is None:
            raise KeyError(
                "Facial NPZ must contain 'frame_indices' (or legacy 'frame_index')"
            )
        if face_key is None:
            raise KeyError(
                "Facial NPZ must contain 'face_detected' (or legacy 'face_mask')"
            )

        data = {k: z[k] for k in z.files}

    video_id = _scalar_string(data["video_id"])
    frames = np.asarray(data[frame_key], dtype=np.int64)
    timestamps = np.asarray(data["timestamps_ms"], dtype=np.float64)
    features = np.asarray(data["X_face_normalized"], dtype=np.float32)
    face_mask = np.asarray(data[face_key], dtype=bool)
    head_rate_mask = np.asarray(data["head_rate_valid_mask"], dtype=bool)
    feature_names = np.asarray(data["feature_names"]).astype(str)

    _check_1d("facial frame_indices", frames)
    T = len(frames)
    for name, arr in [
        ("facial timestamps_ms", timestamps),
        ("face detection mask", face_mask),
        ("head_rate_valid_mask", head_rate_mask),
    ]:
        _check_1d(name, arr, T)

    if features.shape != (T, 29):
        raise ValueError(
            f"Expected X_face_normalized shape (T,29); got {features.shape}"
        )
    if len(feature_names) != features.shape[1]:
        raise ValueError(
            "feature_names length does not match facial feature dimension"
        )
    if len(np.unique(frames)) != T:
        raise ValueError("Facial frame indices contain duplicates")
    if np.any(np.diff(frames) <= 0):
        raise ValueError("Facial frame indices must be strictly increasing")

    # Keep per-feature validity. In particular, the first-frame angular-rate
    # NaNs are marked invalid here and by head_rate_valid_mask.
    optional_masks = {}
    for key, expected_shape in [
        ("eyebrow_mask", (T,)),
        ("mouth_mask", (T,)),
        ("head_pose_mask", (T,)),
        ("landmark_valid_mask", (T, 478)),
    ]:
        if key in data:
            mask = np.asarray(data[key], dtype=bool)
            if mask.shape != expected_shape:
                raise ValueError(
                    f"Unexpected {key} shape: {mask.shape}; expected {expected_shape}"
                )
            optional_masks[key] = mask
        else:
            optional_masks[key] = None

    return {
        "video_id": video_id,
        "frame_indices": frames,
        "timestamps_ms": timestamps,
        "X_face_normalized": features,
        "face_mask": face_mask,
        "head_rate_valid_mask": head_rate_mask,
        "face_feature_mask": np.isfinite(features),
        "feature_names": feature_names,
        **optional_masks,
    }


def sinusoidal_temporal_encoding(frame_indices: np.ndarray, d_model: int = 16) -> np.ndarray:
    """
    Sinusoidal positional encoding using frame positions.
    Returns (T, d_model). Kept separate from feature values.
    """
    positions = np.asarray(frame_indices, dtype=np.float32).reshape(-1, 1)
    if d_model < 2:
        raise ValueError("d_model must be >= 2")

    encoding = np.zeros((len(positions), d_model), dtype=np.float32)
    even_dims = np.arange(0, d_model, 2, dtype=np.int32)
    div_term = np.exp(-np.log(10000.0) * even_dims / d_model)

    encoding[:, 0::2] = np.sin(positions * div_term)
    odd_count = encoding[:, 1::2].shape[1]
    if odd_count:
        encoding[:, 1::2] = np.cos(positions * div_term[:odd_count])
    return encoding


def align_by_frame_index(
    manual: Dict[str, Any],
    face: Dict[str, Any],
    timestamp_tolerance_ms: float = 1.0,
    require_complete_match: bool = False,
) -> Dict[str, Any]:
    """
    Align on the UNION of zero-based frame indices.

    A row missing from one stream is retained on the common timeline:
    - missing manual row -> zero-valued hand features + False masks
    - missing facial row -> NaN facial features + False masks

    This avoids silently dropping frames when sequence lengths differ.
    Timestamps are checked on shared frame indices, not used as the join key.
    """
    if manual["video_id"] != face["video_id"]:
        raise ValueError(
            f"Video ID mismatch: manual={manual['video_id']} vs face={face['video_id']}"
        )

    m_frames = manual["frame_indices"]
    f_frames = face["frame_indices"]
    common = np.union1d(m_frames, f_frames).astype(np.int64)

    shared = np.intersect1d(m_frames, f_frames, assume_unique=True)
    unmatched_manual = np.setdiff1d(m_frames, f_frames)
    unmatched_face = np.setdiff1d(f_frames, m_frames)
    if require_complete_match and (len(unmatched_manual) or len(unmatched_face)):
        raise ValueError(
            f"Frame mismatch: {len(unmatched_manual)} manual-only and "
            f"{len(unmatched_face)} face-only frames"
        )

    # Compare timestamps only where both streams have the same frame index.
    m_shared_idx = np.searchsorted(m_frames, shared)
    f_shared_idx = np.searchsorted(f_frames, shared)
    m_shared_ts = manual["timestamps_ms"][m_shared_idx]
    f_shared_ts = face["timestamps_ms"][f_shared_idx]
    timestamp_delta = np.abs(m_shared_ts - f_shared_ts)

    if np.any(timestamp_delta > timestamp_tolerance_ms):
        bad = np.flatnonzero(timestamp_delta > timestamp_tolerance_ms)[:10]
        details = [
            (int(shared[i]), float(m_shared_ts[i]), float(f_shared_ts[i]),
             float(timestamp_delta[i]))
            for i in bad
        ]
        raise ValueError(
            "Timestamp mismatch exceeds tolerance. "
            f"Sample (frame, manual_ms, face_ms, abs_delta_ms): {details}"
        )

    T = len(common)
    manual_pos = np.searchsorted(m_frames, common)
    face_pos = np.searchsorted(f_frames, common)
    manual_present = (manual_pos < len(m_frames))
    face_present = (face_pos < len(f_frames))
    manual_present &= m_frames[np.minimum(manual_pos, len(m_frames) - 1)] == common
    face_present &= f_frames[np.minimum(face_pos, len(f_frames) - 1)] == common

    # Allocate the union timeline. Absent manual rows are zeros with False masks.
    X_manual = np.zeros((T, 126), dtype=np.float32)
    hand_joint_observed = np.zeros((T, 42), dtype=bool)
    hand_joint_imputed = np.zeros((T, 42), dtype=bool)
    hand_joint_available = np.zeros((T, 42), dtype=bool)
    hand_feature_mask = np.zeros((T, 126), dtype=bool)
    manual_frame_present = np.zeros(T, dtype=bool)

    X_manual[manual_present] = manual["X_manual_hand"][manual_pos[manual_present]]
    hand_joint_observed[manual_present] = manual["hand_joint_observed_mask"][manual_pos[manual_present]]
    hand_joint_imputed[manual_present] = manual["hand_joint_imputed_mask"][manual_pos[manual_present]]
    hand_joint_available[manual_present] = manual["hand_joint_available_mask"][manual_pos[manual_present]]
    hand_feature_mask[manual_present] = manual["hand_feature_mask"][manual_pos[manual_present]]
    manual_frame_present[manual_present] = manual["manual_frame_present"][manual_pos[manual_present]]

    # Missing facial rows are NaN, while feature masks and face masks are False.
    X_face = np.full((T, 29), np.nan, dtype=np.float32)
    face_feature_mask = np.zeros((T, 29), dtype=bool)
    face_frame_valid = np.zeros(T, dtype=bool)
    head_rate_valid = np.zeros(T, dtype=bool)

    X_face[face_present] = face["X_face_normalized"][face_pos[face_present]]
    face_feature_mask[face_present] = face["face_feature_mask"][face_pos[face_present]]
    face_frame_valid[face_present] = face["face_mask"][face_pos[face_present]]
    head_rate_valid[face_present] = face["head_rate_valid_mask"][face_pos[face_present]]

    manual_frame_valid = manual_frame_present & hand_joint_available.any(axis=1)
    alignment_mask = manual_frame_valid & face_frame_valid

    # Keep feature streams separate; NaNs in facial features remain untouched.
    X_aligned = np.concatenate([X_manual, X_face], axis=1)

    # Canonical timeline timestamps from the shared frame index and video FPS.
    # For shared frames, original timestamps have already been checked above.
    common_timestamps_ms = common.astype(np.float64) * (1000.0 / manual["fps"])
    temporal_encoding = sinusoidal_temporal_encoding(common, d_model=16)

    return {
        "video_id": manual["video_id"],
        "frame_indices": common,
        "timestamps_ms": common_timestamps_ms,
        "X_manual_hand": X_manual,
        "X_face_normalized": X_face,
        "X_aligned": X_aligned,
        "hand_joint_observed_mask": hand_joint_observed,
        "hand_joint_imputed_mask": hand_joint_imputed,
        "hand_joint_available_mask": hand_joint_available,
        "hand_feature_mask": hand_feature_mask,
        "face_feature_mask": face_feature_mask,
        "face_mask": face_frame_valid,
        "manual_frame_present_mask": manual_frame_present,
        "face_frame_present_mask": face_present,
        "manual_frame_valid_mask": manual_frame_valid,
        "alignment_mask": alignment_mask,
        "head_rate_valid_mask": head_rate_valid,
        "temporal_encoding": temporal_encoding,
        "face_feature_names": face["feature_names"],
        "unmatched_manual_frame_indices": unmatched_manual,
        "unmatched_face_frame_indices": unmatched_face,
        "timestamp_max_abs_delta_ms": float(timestamp_delta.max()) if len(timestamp_delta) else 0.0,
        "timestamp_mean_abs_delta_ms": float(timestamp_delta.mean()) if len(timestamp_delta) else 0.0,
        "manual_fps": float(manual["fps"]),
    }

def validate_alignment(result: Dict[str, Any]) -> Dict[str, Any]:
    """Run structural checks and return a compact report."""
    T = len(result["frame_indices"])
    assert result["X_manual_hand"].shape == (T, 126)
    assert result["X_face_normalized"].shape == (T, 29)
    assert result["X_aligned"].shape == (T, 155)
    assert result["temporal_encoding"].shape == (T, 16)
    assert result["timestamps_ms"].shape == (T,)
    assert result["alignment_mask"].shape == (T,)
    assert result["manual_frame_present_mask"].shape == (T,)
    assert result["face_frame_present_mask"].shape == (T,)
    assert result["hand_joint_available_mask"].shape == (T, 42)
    assert result["face_feature_mask"].shape == (T, 29)
    assert np.all(np.diff(result["frame_indices"]) > 0)
    assert np.array_equal(
        result["alignment_mask"],
        result["manual_frame_valid_mask"] & result["face_mask"]
    )

    return {
        "video_id": result["video_id"],
        "aligned_frames": int(T),
        "manual_hand_feature_shape": list(result["X_manual_hand"].shape),
        "facial_feature_shape": list(result["X_face_normalized"].shape),
        "combined_feature_shape": list(result["X_aligned"].shape),
        "temporal_encoding_shape": list(result["temporal_encoding"].shape),
        "first_frame_index": int(result["frame_indices"][0]),
        "last_frame_index": int(result["frame_indices"][-1]),
        "manual_only_frames": int(len(result["unmatched_manual_frame_indices"])),
        "face_only_frames": int(len(result["unmatched_face_frame_indices"])),
        "jointly_valid_frames": int(result["alignment_mask"].sum()),
        "jointly_valid_ratio": float(result["alignment_mask"].mean()),
        "face_valid_frames": int(result["face_mask"].sum()),
        "head_rate_valid_frames": int(result["head_rate_valid_mask"].sum()),
        "hand_observed_joint_count": int(result["hand_joint_observed_mask"].sum()),
        "hand_imputed_joint_count": int(result["hand_joint_imputed_mask"].sum()),
        "hand_available_joint_count": int(result["hand_joint_available_mask"].sum()),
        "face_missing_feature_values": int((~result["face_feature_mask"]).sum()),
        "timestamp_max_abs_delta_ms": result["timestamp_max_abs_delta_ms"],
        "timestamp_mean_abs_delta_ms": result["timestamp_mean_abs_delta_ms"],
        "fps": result["manual_fps"],
        "synchronization_method": "exact zero-based frame-index join; timestamp verification",
    }


def save_aligned_output(result: Dict[str, Any], output_dir: str | Path):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    np.savez_compressed(
        output_dir / "aligned_features.npz",
        video_id=np.asarray(result["video_id"]),
        frame_indices=result["frame_indices"],
        timestamps_ms=result["timestamps_ms"],
        X_manual_hand=result["X_manual_hand"],
        X_face_normalized=result["X_face_normalized"],
        X_aligned=result["X_aligned"],
        hand_joint_observed_mask=result["hand_joint_observed_mask"],
        hand_joint_imputed_mask=result["hand_joint_imputed_mask"],
        hand_joint_available_mask=result["hand_joint_available_mask"],
        hand_feature_mask=result["hand_feature_mask"],
        face_feature_mask=result["face_feature_mask"],
        face_mask=result["face_mask"],
        manual_frame_present_mask=result["manual_frame_present_mask"],
        face_frame_present_mask=result["face_frame_present_mask"],
        manual_frame_valid_mask=result["manual_frame_valid_mask"],
        alignment_mask=result["alignment_mask"],
        head_rate_valid_mask=result["head_rate_valid_mask"],
        temporal_encoding=result["temporal_encoding"],
        face_feature_names=result["face_feature_names"],
        unmatched_manual_frame_indices=result["unmatched_manual_frame_indices"],
        unmatched_face_frame_indices=result["unmatched_face_frame_indices"],
    )

    report = validate_alignment(result)
    with (output_dir / "alignment_validation_report.json").open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    return report


def run_alignment(
    manual_npz: str | Path,
    facial_npz: str | Path,
    output_dir: str | Path,
    timestamp_tolerance_ms: float = 1.0,
    require_complete_match: bool = False,
):
    manual = load_manual_features(manual_npz)
    face = load_facial_features(facial_npz)
    result = align_by_frame_index(
        manual,
        face,
        timestamp_tolerance_ms=timestamp_tolerance_ms,
        require_complete_match=require_complete_match,
    )
    report = save_aligned_output(result, output_dir)
    return result, report


def main():
    parser = argparse.ArgumentParser(description="Align NIKL manual-hand and facial feature streams")
    parser.add_argument("--manual", required=True, help="Person 1 repaired hand NPZ")
    parser.add_argument("--face", required=True, help="Person 2 person2_feature_bundle.npz")
    parser.add_argument("--out", default="week3_aligned_output", help="Output directory")
    parser.add_argument("--timestamp-tolerance-ms", type=float, default=1.0)
    parser.add_argument("--require-complete-match", action="store_true")
    args = parser.parse_args()

    _, report = run_alignment(
        args.manual,
        args.face,
        args.out,
        timestamp_tolerance_ms=args.timestamp_tolerance_ms,
        require_complete_match=args.require_complete_match,
    )
    print("TEMPORAL ALIGNMENT VALIDATION REPORT")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    print(f"\nSaved output to: {args.out}")


if __name__ == "__main__":
    main()
