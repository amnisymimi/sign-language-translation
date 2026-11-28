#!/usr/bin/env python3
"""Read verified Week 4 aligned NPZs and collate variable-length multimodal batches.

Requires the available_integrated_manifest.jsonl created by validate_week4_integrated.py.
Keeps original NPZ files unchanged. NumPy-only; torch users can convert arrays.

Default is strict: pixel-scale hands are rejected until a verified normalized
hand NPZ is provided via --normalized-hand-root (the SAME video and frames).
--allow-pixel-hand exists for *structural smoke tests only*, not final training.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

EXPECTED_DIM = 155
HAND_DIM = 126
FACE_DIM = 29
TEMPORAL_DIM = 16


def read_manifest(path: str | Path, split: str = 'all') -> list[dict[str, Any]]:
    """Load a verified manifest, preserving the fixed team split assignment."""
    path = Path(path)
    records = []
    seen = set()
    with path.open('r', encoding='utf-8-sig') as f:
        for line_no, line in enumerate(f, 1):
            if not line.strip():
                continue
            rec = json.loads(line)
            if not isinstance(rec, dict):
                raise ValueError(f'{path}:{line_no}: expected an object')
            for k in ('sample_id', 'split', 'text', 'aligned_npz'):
                if not isinstance(rec.get(k), str) or not rec[k].strip():
                    raise ValueError(f'{path}:{line_no}: missing {k!r}')
            if rec['split'] not in ('train', 'val', 'test'):
                raise ValueError(f'{path}:{line_no}: unknown split {rec["split"]!r}')
            sid = rec['sample_id']
            if sid in seen:
                raise ValueError(f'{path}:{line_no}: duplicated video ID {sid}')
            seen.add(sid)
            if split == 'all' or rec['split'] == split:
                records.append(rec)
    if not records:
        raise ValueError(f'No samples in manifest {path} for split={split}')
    return records


def index_normalized_hands(roots: list[str | Path] | None) -> dict[str, Path]:
    """Index Person 1 normalized NPZs; catches ambiguous IDs across folders."""
    index: dict[str, Path] = {}
    for root in roots or []:
        root = Path(root)
        if not root.exists():
            raise FileNotFoundError(f'Normalized hand root not found: {root}')
        paths = [root] if root.is_file() else root.rglob('*.npz')
        for p in paths:
            if p.stem in index:
                raise ValueError(f'Duplicate normalized hand ID: {p.stem} ({index[p.stem]} and {p})')
            index[p.stem] = p
    return index


def _expect_shape(name: str, array: np.ndarray, shape: tuple[int, ...]):
    if array.shape != shape:
        raise ValueError(f'{name}: expected {shape}, got {array.shape}')


def _load_normalized_hand(path: Path, sample_id: str, target_frames: np.ndarray,
                          manual_row_mask: np.ndarray,
                          aligned_available: np.ndarray | None) -> np.ndarray:
    """Select ORIGINAL frame IDs, not the first T rows of a source video.

    The normalized NPZ can contain full untrimmed frames while aligned NPZ may
    contain only signing frames (e.g. 26..58). Only manual-present rows match.
    """
    with np.load(path, allow_pickle=False) as z:
        required = ('video_id', 'frame_indices', 'hand_model_input_normalized',
                    'hand_input_available')
        absent = [k for k in required if k not in z.files]
        if absent:
            raise ValueError(f'{path.name}: missing normalized source keys {absent}')
        video_id = str(np.asarray(z['video_id']).item())
        frames = np.asarray(z['frame_indices'], dtype=np.int64)
        hand = np.asarray(z['hand_model_input_normalized'], dtype=np.float32)
        available = np.asarray(z['hand_input_available'], dtype=bool)
    if video_id != sample_id:
        raise ValueError(f'{path.name}: normalized source video ID {video_id} != {sample_id}')
    n = len(frames)
    _expect_shape('normalized hand', hand, (n, 2, 21, 3))
    _expect_shape('normalized availability', available, (n, 2, 21))
    if n == 0 or np.any(np.diff(frames) <= 0):
        raise ValueError(f'{path.name}: source frames are empty or not increasing')
    if not np.isfinite(hand).all():
        raise ValueError(f'{path.name}: normalized source has nonfinite values')

    output = np.zeros((len(target_frames), HAND_DIM), dtype=np.float32)
    desired = target_frames[manual_row_mask]
    if desired.size:
        pos = np.searchsorted(frames, desired)
        if (pos >= n).any() or not np.array_equal(frames[np.minimum(pos, n - 1)], desired):
            raise ValueError(f'{sample_id}: normalized source missing trimmed original frame indices')
        if aligned_available is not None:
            expected_avail = available[pos].reshape(-1, 42)
            if not np.array_equal(expected_avail, aligned_available[manual_row_mask]):
                raise ValueError(f'{sample_id}: normalized source landmark mask differs from aligned NPZ')
        output[manual_row_mask] = hand[pos].reshape(-1, HAND_DIM)
    return output


def _pixel_like(hand: np.ndarray, hand_mask: np.ndarray) -> bool:
    """Conservative scale guard: high 99th-percentile absolute xy is pixel-like."""
    T = len(hand)
    joint_xy = hand.reshape(T, 42, 3)[..., :2]
    joint_valid = hand_mask.reshape(T, 42, 3).any(axis=-1)
    values = np.abs(joint_xy[joint_valid])
    return bool(values.size and np.percentile(values, 99) > 5.0)


def load_integrated_sample(record: dict[str, Any], *,
                           normalized_hands: dict[str, Path] | None = None,
                           allow_pixel_hand: bool = False) -> dict[str, Any]:
    """Validate and load ONE labeled 155-D video. Never modifies the NPZ.

    Output features are finite: invalid/missing values are zeroed for the model,
    *while the separate masks preserve exactly what was available*.
    """
    sid = record['sample_id']
    path = Path(record['aligned_npz'])
    if not path.is_file():
        raise FileNotFoundError(f'{sid}: aligned NPZ not found: {path}')
    with np.load(path, allow_pickle=False) as z:
        required = (
            'video_id', 'frame_indices', 'timestamps_ms', 'X_manual_hand',
            'X_face_normalized', 'X_aligned', 'hand_feature_mask',
            'face_feature_mask', 'face_mask', 'alignment_mask',
            'manual_frame_valid_mask', 'manual_frame_present_mask',
            'face_frame_present_mask', 'hand_joint_available_mask',
        )
        missing = [k for k in required if k not in z.files]
        if missing:
            raise ValueError(f'{sid}: missing NPZ keys: {missing}')
        vid = str(np.asarray(z['video_id']).item())
        frames = np.asarray(z['frame_indices'], dtype=np.int64)
        ts = np.asarray(z['timestamps_ms'], dtype=np.float64)
        raw_hand = np.asarray(z['X_manual_hand'], dtype=np.float32)
        face = np.asarray(z['X_face_normalized'], dtype=np.float32)
        original = np.asarray(z['X_aligned'], dtype=np.float32)
        hand_mask = np.asarray(z['hand_feature_mask'], dtype=bool)
        face_feature_mask = np.asarray(z['face_feature_mask'], dtype=bool)
        face_detected = np.asarray(z['face_mask'], dtype=bool)
        align_mask = np.asarray(z['alignment_mask'], dtype=bool)
        manual_frame_valid = np.asarray(z['manual_frame_valid_mask'], dtype=bool)
        manual_frame_present = np.asarray(z['manual_frame_present_mask'], dtype=bool)
        face_frame_present = np.asarray(z['face_frame_present_mask'], dtype=bool)
        hand_joint_available = np.asarray(z['hand_joint_available_mask'], dtype=bool)
        head_rate_valid = (np.asarray(z['head_rate_valid_mask'], dtype=bool)
                           if 'head_rate_valid_mask' in z.files else None)
        feature_names = (np.asarray(z['face_feature_names']).astype(str)
                         if 'face_feature_names' in z.files else None)
        temporal_encoding = (np.asarray(z['temporal_encoding'], dtype=np.float32)
                             if 'temporal_encoding' in z.files else np.zeros((len(frames), TEMPORAL_DIM), dtype=np.float32))
        joint_imputed = (np.asarray(z['hand_joint_imputed_mask'], dtype=bool)
                         if 'hand_joint_imputed_mask' in z.files else None)
        joint_observed = (np.asarray(z['hand_joint_observed_mask'], dtype=bool)
                          if 'hand_joint_observed_mask' in z.files else None)

    if vid != sid:
        raise ValueError(f'{sid}: NPZ video ID mismatch: {vid}')
    T = len(frames)
    if T < 1 or np.any(np.diff(frames) <= 0):
        raise ValueError(f'{sid}: empty or non-increasing original frame indices')
    for name, arr, shape in (
        ('timestamps_ms', ts, (T,)), ('X_manual_hand', raw_hand, (T, HAND_DIM)),
        ('X_face_normalized', face, (T, FACE_DIM)), ('X_aligned', original, (T, EXPECTED_DIM)),
        ('hand_feature_mask', hand_mask, (T, HAND_DIM)),
        ('face_feature_mask', face_feature_mask, (T, FACE_DIM)),
        ('face_mask', face_detected, (T,)), ('alignment_mask', align_mask, (T,)),
        ('manual_frame_valid_mask', manual_frame_valid, (T,)),
        ('manual_frame_present_mask', manual_frame_present, (T,)),
        ('face_frame_present_mask', face_frame_present, (T,)),
        ('hand_joint_available_mask', hand_joint_available, (T, 42)),
        ('temporal_encoding', temporal_encoding, (T, TEMPORAL_DIM))):
        _expect_shape(f'{sid}/{name}', arr, shape)
    if head_rate_valid is not None:
        _expect_shape(f'{sid}/head_rate_valid_mask', head_rate_valid, (T,))
    if feature_names is not None:
        _expect_shape(f'{sid}/face_feature_names', feature_names, (FACE_DIM,))
    if not np.all(np.isfinite(ts)) or np.any(np.diff(ts) <= 0):
        raise ValueError(f'{sid}: invalid timestamps')
    if not np.isfinite(temporal_encoding).all():
        raise ValueError(f'{sid}: temporal encoding has NaN/Inf')
    if not np.isfinite(raw_hand).all() or np.isinf(face).any() or np.isinf(original).any():
        raise ValueError(f'{sid}: unexpected nonfinite raw feature(s)')
    if not np.allclose(original[:, :HAND_DIM], raw_hand, rtol=0, atol=1e-5, equal_nan=True):
        raise ValueError(f'{sid}: X_aligned hand section mismatches source')
    if not np.allclose(original[:, HAND_DIM:], face, rtol=0, atol=1e-5, equal_nan=True):
        raise ValueError(f'{sid}: X_aligned face section mismatches source')
    if np.any(face_feature_mask & ~np.isfinite(face)):
        raise ValueError(f'{sid}: face NaN marked valid')
    if np.any(hand_mask & ~np.isfinite(raw_hand)):
        raise ValueError(f'{sid}: hand NaN marked valid')
    if not np.array_equal(align_mask, manual_frame_valid & face_detected):
        raise ValueError(f'{sid}: alignment_mask inconsistent with frame validity')
    if np.any(manual_frame_valid & ~manual_frame_present):
        raise ValueError(f'{sid}: hand marked valid where manual frame is absent')
    if np.any(face_detected & ~face_frame_present):
        raise ValueError(f'{sid}: face detected where frame is absent')
    if not np.array_equal(hand_mask.reshape(T, 42, 3).all(axis=-1), hand_joint_available):
        raise ValueError(f'{sid}: hand_feature_mask inconsistent with landmark availability')
    if joint_observed is not None and joint_imputed is not None:
        _expect_shape(f'{sid}/hand_joint_observed_mask', joint_observed, (T, 42))
        _expect_shape(f'{sid}/hand_joint_imputed_mask', joint_imputed, (T, 42))
        if not np.array_equal(joint_observed | joint_imputed, hand_joint_available):
            raise ValueError(f'{sid}: available mask != observed OR imputed')

    # The aligned file may be based on repaired (pixel) hands. Replace only by
    # authentic precomputed normalized inputs from Person 1 with matching frames.
    hand = raw_hand
    used_normalized_source = False
    if normalized_hands is not None and sid in normalized_hands:
        hand = _load_normalized_hand(normalized_hands[sid], sid, frames,
                                     manual_frame_present, hand_joint_available)
        used_normalized_source = True

    pixel_like = _pixel_like(hand, hand_mask)
    if pixel_like and not allow_pixel_hand:
        raise ValueError(f'{sid}: pixel-scale hand coordinates detected. '
                         'Provide --normalized-hand-root with matching normalized NPZs; '
                         '--allow-pixel-hand is for structural testing ONLY.')

    # Frame detection and per-feature availability are different masks.
    # Explicitly gate facial features when the face was not detected.
    valid_face = face_feature_mask & np.isfinite(face) & face_detected[:, None]
    if feature_names is not None and head_rate_valid is not None:
        rate_cols = [i for i, name in enumerate(feature_names) if name.endswith('_rate')]
        if rate_cols:
            valid_face[:, rate_cols] &= head_rate_valid[:, None]
    valid_hand = hand_mask & np.isfinite(hand) & manual_frame_present[:, None]

    # Make model input finite but NEVER treat zeros as valid measurements.
    hand_clean = np.where(valid_hand, hand, 0.0).astype(np.float32)
    face_clean = np.where(valid_face, face, 0.0).astype(np.float32)
    features = np.concatenate([hand_clean, face_clean], axis=1)
    feature_mask = np.concatenate([valid_hand, valid_face], axis=1)
    if not np.isfinite(features).all():
        raise AssertionError(f'{sid}: model input is not finite after masking')

    return {
        'video_id': sid,
        'text': record['text'],
        'split': record['split'],
        'part': record.get('part', ''),
        'signer_id': record.get('signer_id', ''),
        'features': features,
        'feature_mask': feature_mask,
        'hand_feature_mask': valid_hand,
        'face_feature_mask': valid_face,
        'face_mask': face_detected,
        'alignment_mask': align_mask,
        'manual_frame_present_mask': manual_frame_present,
        'face_frame_present_mask': face_frame_present,
        'hand_joint_available_mask': hand_joint_available,
        'frame_indices': frames,
        'timestamps_ms': ts,
        'temporal_encoding': temporal_encoding,
        'source_pixel_like': _pixel_like(raw_hand, hand_mask),
        'input_pixel_like': pixel_like,
        'used_normalized_source': used_normalized_source,
        'raw_face_masked_nan_count': int(np.isnan(face).sum()),
        'available_feature_count': int(feature_mask.sum()),
    }


def collate_integrated_batch(samples: list[dict[str, Any]]) -> dict[str, Any]:
    """Padding mask True means *only artificially padded frames*."""
    if not samples:
        raise ValueError('Cannot collate an empty batch')
    B = len(samples)
    lengths = np.asarray([len(s['frame_indices']) for s in samples], dtype=np.int32)
    if np.any(lengths < 1):
        raise ValueError('Empty video in batch')
    M = int(lengths.max())
    features = np.zeros((B, M, EXPECTED_DIM), dtype=np.float32)
    feature_mask = np.zeros((B, M, EXPECTED_DIM), dtype=bool)
    hand_mask = np.zeros((B, M, HAND_DIM), dtype=bool)
    face_mask = np.zeros((B, M, FACE_DIM), dtype=bool)
    frame_face_mask = np.zeros((B, M), dtype=bool)
    alignment_mask = np.zeros((B, M), dtype=bool)
    manual_frame_present_mask = np.zeros((B, M), dtype=bool)
    face_frame_present_mask = np.zeros((B, M), dtype=bool)
    temporal_encoding = np.zeros((B, M, TEMPORAL_DIM), dtype=np.float32)
    frame_indices = np.full((B, M), -1, dtype=np.int64)
    timestamps_ms = np.full((B, M), -1.0, dtype=np.float64)
    padding_mask = np.ones((B, M), dtype=bool)
    for i, s in enumerate(samples):
        T = int(lengths[i])
        features[i, :T] = s['features']
        feature_mask[i, :T] = s['feature_mask']
        hand_mask[i, :T] = s['hand_feature_mask']
        face_mask[i, :T] = s['face_feature_mask']
        frame_face_mask[i, :T] = s['face_mask']
        alignment_mask[i, :T] = s['alignment_mask']
        manual_frame_present_mask[i, :T] = s['manual_frame_present_mask']
        face_frame_present_mask[i, :T] = s['face_frame_present_mask']
        frame_indices[i, :T] = s['frame_indices']
        timestamps_ms[i, :T] = s['timestamps_ms']
        temporal_encoding[i, :T] = s['temporal_encoding']
        padding_mask[i, :T] = False
    sequence_mask = ~padding_mask
    assert np.array_equal(feature_mask, np.concatenate([hand_mask, face_mask], axis=-1))
    assert np.all(features[padding_mask] == 0)
    assert not np.any(feature_mask[padding_mask])
    assert not np.any(alignment_mask[padding_mask])
    assert np.all(frame_indices[padding_mask] == -1)
    assert int(sequence_mask.sum()) == int(lengths.sum())
    return {
        'features': features,
        'feature_mask': feature_mask,
        'hand_feature_mask': hand_mask,
        'face_feature_mask': face_mask,
        'face_mask': frame_face_mask,
        'alignment_mask': alignment_mask,
        'manual_frame_present_mask': manual_frame_present_mask,
        'face_frame_present_mask': face_frame_present_mask,
        'frame_indices': frame_indices,
        'timestamps_ms': timestamps_ms,
        'temporal_encoding': temporal_encoding,
        'padding_mask': padding_mask,
        'sequence_mask': sequence_mask,
        'lengths': lengths,
        'video_ids': [s['video_id'] for s in samples],
        'texts': [s['text'] for s in samples],
        'splits': [s['split'] for s in samples],
        'signer_ids': [s['signer_id'] for s in samples],
    }


def batched_samples(records: list[dict[str, Any]], *, batch_size: int,
                    normalized_hands: dict[str, Path] | None = None,
                    allow_pixel_hand: bool = False):
    if batch_size < 1:
        raise ValueError('batch_size must be positive')
    for start in range(0, len(records), batch_size):
        samples = [load_integrated_sample(r, normalized_hands=normalized_hands,
                                          allow_pixel_hand=allow_pixel_hand)
                   for r in records[start:start + batch_size]]
        yield collate_integrated_batch(samples)


def add_common_cli_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument('--manifest', type=Path, required=True,
                        help='available_integrated_manifest.jsonl produced by validator')
    parser.add_argument('--split', choices=['all', 'train', 'val', 'test'], default='all')
    parser.add_argument('--batch-size', type=int, default=16)
    parser.add_argument('--limit', type=int, default=None)
    parser.add_argument('--normalized-hand-root', action='append', type=Path, default=[],
                        help='Optional directory of Person 1 normalized hand NPZs; repeatable')
    parser.add_argument('--allow-pixel-hand', action='store_true',
                        help='Smoke-test only: do NOT use pixel-scale features for final training')


def parse_and_prepare(args):
    if args.batch_size < 1 or (args.limit is not None and args.limit < 1):
        raise ValueError('batch-size and limit must be positive')
    records = read_manifest(args.manifest, args.split)
    if args.limit is not None:
        records = records[:args.limit]
    normal_index = index_normalized_hands(args.normalized_hand_root)
    return records, normal_index


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common_cli_args(p)
    args = p.parse_args()
    try:
        records, normalized = parse_and_prepare(args)
        total = batches = padded = pixel = replaced = 0
        lengths = []
        for batch in batched_samples(records, batch_size=args.batch_size,
                                     normalized_hands=normalized,
                                     allow_pixel_hand=args.allow_pixel_hand):
            if batches == 0:
                print('First batch features:', batch['features'].shape)
                print('First batch padding_mask:', batch['padding_mask'].shape)
                print('First batch frame indices:', batch['frame_indices'][0, :min(6, batch['lengths'][0])].tolist())
                print('First batch labels:', batch['texts'][:2])
            total += len(batch['video_ids'])
            batches += 1
            padded += int(batch['padding_mask'].sum())
            lengths.extend(batch['lengths'].tolist())
            replaced += sum(vid in normalized for vid in batch['video_ids'])
        if args.allow_pixel_hand:
            print('WARNING: allow-pixel-hand enabled. THIS IS NOT FINAL NORMALIZED TRAINING INPUT.')
        print(f'PASS: {total} videos, {batches} batches; lengths {min(lengths)}..{max(lengths)}; padded {padded} frames')
        print(f'Normalized hand sources matched: {replaced}/{total}')
        print('Original NPZ files were not modified.')
        return 0
    except (ValueError, OSError, KeyError, AssertionError) as e:
        print(f'FAIL: {e}')
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
