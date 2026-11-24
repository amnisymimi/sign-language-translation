"""Load variable-length normalized hand NPZ files and pad them by mini-batch.

Input:  files produced by normalize_hand_landmarks.py.
Usage:
  python hand_batch_loader.py "C:/path/to/Hand_Normalized" --limit 3 --batch-size 3
  python hand_batch_loader.py "C:/path/to/Hand_Normalized" --batch-size 16

This script validates and exercises the NumPy batch loader. It does not
save or alter any NPZ files. Import `load_hand_sample` and `collate_hand_batch`
from this file in a training data loader.

Mask meanings:
  padding_mask: True ONLY for artificial padded time steps.
  sequence_mask: True for all positions in the original NPZ sequence.
  frame_present: True where original annotation supplied a frame.
  landmark_available: True for observed valid OR interpolated landmarks.
  landmark_imputed: True for linearly interpolated landmarks.
"""

import argparse
from pathlib import Path

import numpy as np


def load_hand_sample(path: Path) -> dict:
    with np.load(path, allow_pickle=False) as z:
        required = (
            'hand_model_input_normalized', 'hand_input_available',
            'hand_imputed', 'frame_present', 'frame_indices'
        )
        missing = [key for key in required if key not in z.files]
        if missing:
            raise ValueError(f'{path.name}: missing keys: {missing}')

        hand = np.asarray(z['hand_model_input_normalized'], dtype=np.float32)
        available = np.asarray(z['hand_input_available'], dtype=bool)
        imputed = np.asarray(z['hand_imputed'], dtype=bool)
        frame_present = np.asarray(z['frame_present'], dtype=bool)
        frame_indices = np.asarray(z['frame_indices'], dtype=np.int64)
        video_id = str(z['video_id'].item()) if 'video_id' in z.files else path.stem
        korean_text = str(z['korean_text'].item()) if 'korean_text' in z.files else ''

    if hand.ndim != 4 or hand.shape[1:] != (2, 21, 3) or hand.shape[0] < 1:
        raise ValueError(f'{path.name}: unexpected hand shape {hand.shape}')
    T = hand.shape[0]
    if available.shape != (T, 2, 21) or imputed.shape != (T, 2, 21):
        raise ValueError(f'{path.name}: inconsistent landmark mask shapes')
    if frame_present.shape != (T,) or frame_indices.shape != (T,):
        raise ValueError(f'{path.name}: inconsistent frame shapes')
    if not np.array_equal(frame_indices, np.arange(T)):
        raise ValueError(f'{path.name}: expected 0-based continuous frame_indices')
    if not np.isfinite(hand).all():
        raise ValueError(f'{path.name}: non-finite normalized coordinates')
    if np.any(imputed & ~available):
        raise ValueError(f'{path.name}: imputed landmarks must be available')
    if np.any(hand[~available] != 0):
        raise ValueError(f'{path.name}: unavailable landmarks must be zero')

    return {
        'video_id': video_id,
        'korean_text': korean_text,
        'hand': hand,
        'available': available,
        'imputed': imputed,
        'frame_present': frame_present,
    }


def collate_hand_batch(samples: list[dict]) -> dict:
    """Pad to the longest sample in THIS batch; does not edit input files."""
    if not samples:
        raise ValueError('empty batch')

    B = len(samples)
    lengths = np.asarray([sample['hand'].shape[0] for sample in samples], dtype=np.int32)
    max_T = int(lengths.max())

    # Last dimension 126 = two hands * 21 landmarks * (x, y, confidence)
    features = np.zeros((B, max_T, 126), dtype=np.float32)
    padding_mask = np.ones((B, max_T), dtype=bool)  # True = padding
    sequence_mask = np.zeros((B, max_T), dtype=bool)  # True = original NPZ timeslot
    frame_present = np.zeros((B, max_T), dtype=bool)
    landmark_available = np.zeros((B, max_T, 2, 21), dtype=bool)
    landmark_imputed = np.zeros((B, max_T, 2, 21), dtype=bool)

    for i, sample in enumerate(samples):
        T = int(lengths[i])
        features[i, :T] = sample['hand'].reshape(T, 126)
        padding_mask[i, :T] = False
        sequence_mask[i, :T] = True
        frame_present[i, :T] = sample['frame_present']
        landmark_available[i, :T] = sample['available']
        landmark_imputed[i, :T] = sample['imputed']

    assert not np.any(sequence_mask & padding_mask)
    assert np.array_equal(sequence_mask, ~padding_mask)
    assert int(sequence_mask.sum()) == int(lengths.sum())
    assert not np.any(landmark_available[padding_mask])

    return {
        'features': features,
        'lengths': lengths,
        'padding_mask': padding_mask,
        'sequence_mask': sequence_mask,
        'frame_present': frame_present,
        'landmark_available': landmark_available,
        'landmark_imputed': landmark_imputed,
        'video_ids': [s['video_id'] for s in samples],
        'korean_texts': [s['korean_text'] for s in samples],
    }


def main():
    p = argparse.ArgumentParser(description='Validate and batch variable-length NIKL hand NPZ samples')
    p.add_argument('folder', type=Path, help='Hand_Normalized directory')
    p.add_argument('--limit', type=int, default=None, help='test only first N files')
    p.add_argument('--batch-size', type=int, default=8, help='mini-batch size, default 8')
    args = p.parse_args()

    if args.batch_size < 1 or (args.limit is not None and args.limit < 1):
        p.error('--batch-size and --limit must be positive')
    if not args.folder.is_dir():
        p.error(f'directory not found: {args.folder}')
    paths = sorted(args.folder.glob('*.npz'))
    if args.limit is not None:
        paths = paths[:args.limit]
    if not paths:
        p.error('no NPZ files found')

    all_lengths = []
    batch_count = 0
    max_padding = 0
    for offset in range(0, len(paths), args.batch_size):
        chunk = paths[offset:offset + args.batch_size]
        samples = [load_hand_sample(path) for path in chunk]
        batch = collate_hand_batch(samples)
        all_lengths.extend(batch['lengths'].tolist())
        batch_count += 1
        max_padding = max(max_padding, int(batch['padding_mask'].sum()))
        if batch_count == 1:
            print('첫 배치 영상 ID:', ', '.join(batch['video_ids']))
            print('각 영상 길이:', batch['lengths'].tolist())
            print('손 특징 shape:', batch['features'].shape)
            print('Padding mask shape:', batch['padding_mask'].shape)
            print('랜드마크 mask shape:', batch['landmark_available'].shape)
            print('첫 배치의 padding 프레임 수:', int(batch['padding_mask'].sum()))

    print('-------------------------------------------')
    print(f'완료: 영상 {len(paths)}개, 배치 {batch_count}개, 오류 0개')
    print(f'프레임 길이: 최소 {min(all_lengths)}, 최대 {max(all_lengths)}, 서로 다른 길이 {len(set(all_lengths))}종')
    print(f'가장 패딩이 많은 배치: {max_padding}개 프레임')
    print('입력 NPZ는 변경하지 않았어.')


if __name__ == '__main__':
    main()
