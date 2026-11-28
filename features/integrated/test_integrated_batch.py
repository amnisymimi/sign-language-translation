#!/usr/bin/env python3
"""Week 4 tests: real aligned NPZ loading and variable-length batch padding.

Unit tests use *synthetic* NumPy samples for the boundary cases. If supplied,
--manifest additionally tests genuine integrated samples. A one-file manifest
cannot prove real multi-video padding; the synthetic test covers that case.
"""
from __future__ import annotations

import argparse
import copy
from pathlib import Path

import numpy as np

from integrated_dataset_loader import (
    collate_integrated_batch, read_manifest, index_normalized_hands,
    load_integrated_sample, batched_samples,
)


def make_fake_sample(video_id: str, T: int, start_frame: int):
    """All numbers and labels here are test fixtures, NOT real NIKL data."""
    features = np.full((T, 155), 0.25, dtype=np.float32)
    hm = np.ones((T, 126), dtype=bool)
    fm = np.ones((T, 29), dtype=bool)
    fm[0, -3:] = False
    features[0, 126 + 26:] = 0
    return {
        'video_id': video_id, 'text': f'fixture {video_id}',
        'split': 'train', 'signer_id': 'fixture',
        'features': features,
        'feature_mask': np.concatenate([hm, fm], axis=-1),
        'hand_feature_mask': hm, 'face_feature_mask': fm,
        'face_mask': np.ones(T, dtype=bool),
        'alignment_mask': np.ones(T, dtype=bool),
        'manual_frame_present_mask': np.ones(T, dtype=bool),
        'face_frame_present_mask': np.ones(T, dtype=bool),
        'frame_indices': np.arange(start_frame, start_frame + T, dtype=np.int64),
        'timestamps_ms': (np.arange(start_frame, start_frame + T) * 1000/30).astype(np.float64),
        'temporal_encoding': np.zeros((T, 16), dtype=np.float32),
    }


def test_padding():
    a = make_fake_sample('fixture_A', 7, 26)
    b = make_fake_sample('fixture_B', 3, 100)
    batch = collate_integrated_batch([a, b])
    assert batch['features'].shape == (2, 7, 155)
    assert batch['feature_mask'].shape == (2, 7, 155)
    assert batch['padding_mask'].shape == (2, 7)
    assert batch['lengths'].tolist() == [7, 3]
    assert not batch['padding_mask'][0].any()
    assert not batch['padding_mask'][1, :3].any()
    assert batch['padding_mask'][1, 3:].all()
    assert batch['features'][1, 3:].sum() == 0
    assert not batch['feature_mask'][1, 3:].any()
    assert batch['frame_indices'][1, :3].tolist() == [100, 101, 102]
    assert (batch['frame_indices'][1, 3:] == -1).all()
    assert batch['texts'] == ['fixture fixture_A', 'fixture fixture_B']
    assert not batch['face_feature_mask'][0, 0, -3:].any()
    assert np.array_equal(batch['sequence_mask'], ~batch['padding_mask'])
    assert batch['alignment_mask'][1, :3].all()
    assert not batch['alignment_mask'][1, 3:].any()
    print('PASS: synthetic variable-length padding (T=7,3), masks, original frame indices, labels')


def test_real(manifest: Path, normalized_roots: list[Path], limit: int | None,
              batch_size: int, allow_pixel_hand: bool):
    recs = read_manifest(manifest)
    if limit is not None:
        recs = recs[:limit]
    normalized = index_normalized_hands(normalized_roots)
    sample = load_integrated_sample(recs[0], normalized_hands=normalized,
                                    allow_pixel_hand=allow_pixel_hand)
    assert sample['features'].shape[1] == 155
    assert np.isfinite(sample['features']).all()
    assert len(sample['frame_indices']) == len(sample['features'])
    print(f"PASS: real NPZ {sample['video_id']}, frames={len(sample['features'])}, "
          f"shape={sample['features'].shape}, label={sample['text'][:35]!r}")
    batch_count = sample_count = padding = 0
    length_set = set()
    for batch in batched_samples(recs, batch_size=batch_size,
                                 normalized_hands=normalized, allow_pixel_hand=allow_pixel_hand):
        batch_count += 1
        sample_count += len(batch['video_ids'])
        padding += int(batch['padding_mask'].sum())
        length_set.update(batch['lengths'].tolist())
        assert batch['features'].shape[2] == 155
        assert np.isfinite(batch['features']).all()
        assert not batch['feature_mask'][batch['padding_mask']].any()
        assert not batch['alignment_mask'][batch['padding_mask']].any()
        assert int((~batch['padding_mask']).sum()) == int(batch['lengths'].sum())
    print(f'PASS: {sample_count} REAL videos in {batch_count} batch(es), '
          f'length varieties={len(length_set)}, padded frames={padding}')
    if len(length_set) == 1:
        print('NOTE: Real variable-length padding not demonstrated by available files; synthetic test passed.')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest', type=Path, default=None)
    p.add_argument('--normalized-hand-root', type=Path, action='append', default=[])
    p.add_argument('--allow-pixel-hand', action='store_true', help='Test only; not model training')
    p.add_argument('--batch-size', type=int, default=16)
    p.add_argument('--limit', type=int, default=None)
    args = p.parse_args()
    try:
        if args.batch_size < 1 or (args.limit is not None and args.limit < 1):
            p.error('batch-size and limit must be positive')
        test_padding()
        if args.manifest is not None:
            test_real(args.manifest, args.normalized_hand_root, args.limit,
                      args.batch_size, args.allow_pixel_hand)
        print('ALL TESTS PASS')
        return 0
    except (ValueError, OSError, AssertionError, KeyError) as e:
        print('TEST FAIL:', e)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
