"""Audit final Hand_Normalized NPZ files (NIKL 2022 hand pipeline).

Run from PowerShell:
  python validate_hand_npz.py "C:\\path\\to\\Hand_Normalized" --limit 3
  python validate_hand_npz.py "C:\\path\\to\\Hand_Normalized" --expected-count 2905

Checks file/array shapes, video IDs, 0-based frame indices, timestamp/FPS
consistency, landmark masks and x/width,y/height normalization. It never
modifies NPZ files. It does NOT independently verify frame count against MP4.
"""

import argparse
import csv
from pathlib import Path

import numpy as np


REQUIRED = (
    'video_id', 'fps', 'frame_indices', 'source_frame_indices',
    'timestamps_ms', 'hand_keypoints', 'hand_valid', 'hand_detected',
    'hand_model_input', 'hand_model_input_normalized',
    'hand_input_available', 'hand_imputed', 'frame_present',
    'normalization_width', 'normalization_height',
)


def audit_file(path: Path) -> dict:
    """Return report row, raising ValueError for a structural inconsistency."""
    with np.load(path, allow_pickle=False) as z:
        missing = [key for key in REQUIRED if key not in z.files]
        if missing:
            raise ValueError(f'필수 필드 누락: {missing}')

        def array(key):
            return z[key]

        video_id = str(array('video_id').item())
        if video_id != path.stem:
            raise ValueError(f'파일명과 video_id가 다름: {path.stem} vs {video_id}')

        fps = float(array('fps').item())
        width = int(array('normalization_width').item())
        height = int(array('normalization_height').item())
        if not np.isfinite(fps) or fps <= 0:
            raise ValueError(f'잘못된 FPS: {fps}')
        if width <= 0 or height <= 0:
            raise ValueError(f'잘못된 영상 크기: {width}x{height}')

        hand = array('hand_model_input_normalized')
        original = array('hand_model_input')
        raw = array('hand_keypoints')
        available = array('hand_input_available')
        imputed = array('hand_imputed')
        valid = array('hand_valid')
        detected = array('hand_detected')
        frame_present = array('frame_present')
        frames = array('frame_indices')
        source_frames = array('source_frame_indices')
        timestamps = array('timestamps_ms')

        if hand.ndim != 4 or hand.shape[1:] != (2, 21, 3) or hand.shape[0] == 0:
            raise ValueError(f'손 특징 shape 오류: {hand.shape}')
        T = hand.shape[0]
        if any(a.shape != hand.shape for a in (original, raw)):
            raise ValueError('hand_model_input / hand_keypoints의 shape가 일치하지 않음')
        if any(a.shape != (T, 2, 21) for a in (available, imputed, valid, detected)):
            raise ValueError('관절 마스크 shape가 (T,2,21)이 아님')
        if any(a.shape != (T,) for a in (frame_present, frames, source_frames, timestamps)):
            raise ValueError('프레임 / 타임스탬프 배열 shape가 (T,)가 아님')
        if not all(np.isfinite(a).all() for a in (hand, original, raw, timestamps)):
            raise ValueError('NaN 또는 Inf 발견')

        if not np.array_equal(frames, np.arange(T)):
            raise ValueError('frame_indices가 연속된 0-based 프레임이 아님')
        if not np.array_equal(source_frames, frames + 1):
            raise ValueError('source_frame_indices가 1-based 프레임과 불일치')

        expected_ms = np.arange(T, dtype=np.float64) * (1000.0 / fps)
        max_time_error_ms = float(np.max(np.abs(timestamps - expected_ms)))
        if not np.allclose(timestamps, expected_ms, atol=0.05, rtol=1e-6):
            raise ValueError(f'FPS/프레임 대비 타임스탬프 불일치 (최대 {max_time_error_ms:.4f} ms)')

        if np.any(valid & ~detected):
            raise ValueError('hand_valid=True인데 hand_detected=False인 관절이 있음')
        if np.any(imputed & valid):
            raise ValueError('보간된 관절이 동시에 원본 유효 관절로 표시됨')
        if not np.array_equal(available, valid | imputed):
            raise ValueError('hand_input_available != (hand_valid | hand_imputed)')
        if np.any(valid & ~frame_present[:, None, None]):
            raise ValueError('원본에 없는 프레임이 관측된 유효 관절로 표시됨')
        if np.any(hand[~available] != 0):
            raise ValueError('사용 불가능한 손 관절이 0으로 처리되지 않음')

        # Only X/Y are divided by width/height; confidence remains unchanged.
        expected_xy = original[..., :2] / np.array([width, height], dtype=np.float32)
        if not np.allclose(hand[..., :2], expected_xy, rtol=1e-5, atol=2e-6):
            raise ValueError('정규화 좌표가 x/width, y/height 규칙과 불일치')
        if not np.allclose(hand[..., 2], original[..., 2], rtol=1e-6, atol=1e-6):
            raise ValueError('정규화 과정에서 신뢰도 값이 변경됨')

        outside = available & (
            (hand[..., 0] < 0) | (hand[..., 0] > 1) |
            (hand[..., 1] < 0) | (hand[..., 1] > 1)
        )
        return {
            'file': path.name,
            'status': 'OK',
            'video_id': video_id,
            'frames': T,
            'fps': fps,
            'width': width,
            'height': height,
            'missing_source_frames': int((~frame_present).sum()),
            'available_joints': int(available.sum()),
            'imputed_joints': int(imputed.sum()),
            'unavailable_joints': int((~available).sum()),
            'out_of_image_joints': int(outside.sum()),
            'max_timestamp_error_ms': round(max_time_error_ms, 6),
            'error': '',
        }


def main():
    parser = argparse.ArgumentParser(description='최종 Hand_Normalized NPZ 자동 검증')
    parser.add_argument('folder', type=Path, help='Hand_Normalized 폴더')
    parser.add_argument('--limit', type=int, default=None, help='처음 N개만 테스트')
    parser.add_argument('--expected-count', type=int, default=None, help='기대 NPZ 개수 (예: 2905)')
    parser.add_argument('--report', type=Path, default=Path('hand_validation_report.csv'),
                        help='저장할 CSV 경로 (기본: 현재 폴더의 hand_validation_report.csv)')
    args = parser.parse_args()
    if not args.folder.is_dir():
        parser.error(f'폴더를 찾을 수 없어: {args.folder}')
    if args.limit is not None and args.limit < 1:
        parser.error('--limit는 1 이상이어야 해')
    paths = sorted(args.folder.glob('*.npz'))
    if not paths:
        parser.error('NPZ 파일이 없어')
    count_mismatch = (args.expected_count is not None and len(paths) != args.expected_count)
    if count_mismatch:
        print(f'[주의] NPZ 개수 {len(paths)}개, 기대 {args.expected_count}개')
    if args.limit is not None:
        paths = paths[:args.limit]

    results = []
    failed = 0
    seen_ids = set()
    for i, path in enumerate(paths, 1):
        try:
            row = audit_file(path)
            if row['video_id'] in seen_ids:
                raise ValueError('중복 video_id 발견')
            seen_ids.add(row['video_id'])
        except (ValueError, KeyError, OSError, TypeError, IndexError) as exc:
            failed += 1
            row = {key: '' for key in (
                'file', 'status', 'video_id', 'frames', 'fps', 'width', 'height',
                'missing_source_frames', 'available_joints', 'imputed_joints',
                'unavailable_joints', 'out_of_image_joints',
                'max_timestamp_error_ms', 'error'
            )}
            row.update(file=path.name, status='FAIL', error=str(exc))
            print(f'[FAIL] {path.name}: {exc}')
        results.append(row)
        if i % 100 == 0 or i == len(paths):
            print(f'검사 진행: {i}/{len(paths)}')

    args.report.parent.mkdir(parents=True, exist_ok=True)
    with args.report.open('w', newline='', encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)
    print('----------------------------------------')
    print(f'완료: 성공 {len(paths) - failed}, 실패 {failed}, 검사 파일 {len(paths)}')
    print(f'CSV 보고서: {args.report}')
    print('참고: MP4의 실제 전체 프레임 수와 비교한 검사는 별도로 필요해.')
    if failed or count_mismatch:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
