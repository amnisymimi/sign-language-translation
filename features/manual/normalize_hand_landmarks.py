"""Normalize repaired NIKL hand keypoints while keeping original arrays intact.

The NIKL hand input is [x_pixels, y_pixels, confidence], NOT [x, y, z].
Only x/y are divided by video width/height. Missing coordinates stay 0.

Usage:
  python normalize_hand_landmarks.py Hand_Clean Hand_Normalized --limit 3
  python normalize_hand_landmarks.py Hand_Clean Hand_Normalized
  python normalize_hand_landmarks.py Hand_Clean Hand_Normalized --metadata-zip "...sp_10.zip"

Default dimensions (1920x1080) match the examined NIKL sample. To be certain
for a larger or mixed dataset, supply --metadata-zip; it uses actual width
and height from each video's original JSON, rejecting missing dimensions.
"""

import argparse
import csv
import json
import zipfile
from pathlib import Path

import numpy as np


def get_dimensions_from_zip(zip_path: Path, needed_ids):
    """Build video_id -> (width, height) using JSON metadata, not MP4 contents."""
    sizes = {}
    with zipfile.ZipFile(zip_path) as archive:
        for member in archive.namelist():
            if not member.lower().endswith('.json'):
                continue
            # The archive may contain nested directories; names are not used as IDs.
            with archive.open(member) as fh:
                data = json.load(fh)
            vid = str(data.get('id', ''))
            if vid not in needed_ids:
                continue
            meta = data.get('potogrf') or {}
            width = int(meta.get('width', 0))
            height = int(meta.get('height', 0))
            if width <= 0 or height <= 0:
                raise ValueError(f'영상 {vid}: potogrf.width/height가 없어')
            if vid in sizes and sizes[vid] != (width, height):
                raise ValueError(f'영상 {vid}: 서로 다른 영상 크기가 기록돼 있어')
            sizes[vid] = (width, height)
            if len(sizes) == len(needed_ids):
                break
    return sizes


def normalize_one(source: Path, outdir: Path, width: int, height: int):
    with np.load(source, allow_pickle=False) as npz:
        data = {name: npz[name] for name in npz.files}

    if 'hand_model_input' not in data or 'hand_input_available' not in data:
        raise ValueError('repair_hand_landmarks.py의 결과 NPZ가 아니야')

    raw = np.asarray(data['hand_model_input'], dtype=np.float32)
    available = np.asarray(data['hand_input_available'], dtype=bool)
    if raw.ndim != 4 or raw.shape[1:] != (2, 21, 3):
        raise ValueError(f'잘못된 손 좌표 shape: {raw.shape}')
    if available.shape != raw.shape[:3]:
        raise ValueError(f'잘못된 관절 마스크 shape: {available.shape}')
    if not np.isfinite(raw).all():
        raise ValueError('원본 배열에 NaN/Inf가 있어. 먼저 확인해')
    if width <= 0 or height <= 0:
        raise ValueError('영상 너비와 높이는 양수여야 해')

    # Copy so the original input remains untouched.
    normalized = raw.copy()
    normalized[..., 0] /= width
    normalized[..., 1] /= height
    # Important: confidence at [..., 2] is NOT divided.
    # Keep missing landmarks exactly zero, including interpolated input masks.
    normalized[~available] = 0.0

    # Coordinates outside the image can occur with an estimator; audit them,
    # but do not silently clip or alter availability masks.
    outside = available & (
        (normalized[..., 0] < 0.0) | (normalized[..., 0] > 1.0) |
        (normalized[..., 1] < 0.0) | (normalized[..., 1] > 1.0)
    )

    data['hand_model_input_normalized'] = normalized
    data['normalization_width'] = np.int32(width)
    data['normalization_height'] = np.int32(height)
    data['normalization_method'] = np.asarray('image_size_xy_only')

    outdir.mkdir(parents=True, exist_ok=True)
    target = outdir / source.name
    if target.resolve() == source.resolve():
        raise ValueError('입력 NPZ를 덮어쓰면 안 돼: 출력 폴더를 변경해')
    np.savez_compressed(target, **data)
    return {
        'video_id': str(np.asarray(data.get('video_id', source.stem)).item()),
        'frames': raw.shape[0],
        'width': width,
        'height': height,
        'available_joints': int(available.sum()),
        'missing_joints': int((~available).sum()),
        'outside_image_joints': int(outside.sum()),
    }


def main():
    p = argparse.ArgumentParser(description='NIKL 손 좌표 정규화 (x/W, y/H), 기존 배열 보존')
    p.add_argument('source', type=Path, help='Hand_Clean 폴더 또는 보정된 NPZ 하나')
    p.add_argument('outdir', type=Path, help='Hand_Normalized 출력 폴더')
    p.add_argument('--width', type=int, default=1920, help='기본 영상 너비, 기본값 1920')
    p.add_argument('--height', type=int, default=1080, help='기본 영상 높이, 기본값 1080')
    p.add_argument('--metadata-zip', type=Path, default=None,
                   help='원본 JSON ZIP에서 각 영상의 실제 width/height를 읽음 (권장)')
    p.add_argument('--limit', type=int, default=None, help='처음 N개만 시범 처리')
    args = p.parse_args()

    if args.source.is_file() and args.source.suffix.lower() == '.npz':
        files = [args.source]
    elif args.source.is_dir():
        files = sorted(args.source.glob('*.npz'))
    else:
        p.error('보정된 NPZ 파일 또는 NPZ 폴더가 필요해')
    if not files:
        p.error('NPZ 파일을 찾지 못했어')
    if args.limit is not None:
        if args.limit < 1:
            p.error('--limit는 1 이상이어야 해')
        files = files[:args.limit]
    if args.width <= 0 or args.height <= 0:
        p.error('width/height는 양수여야 해')
    if args.source.is_dir() and args.source.resolve() == args.outdir.resolve():
        p.error('입력 폴더와 출력 폴더는 달라야 해')

    video_ids = set(files_i.stem for files_i in files)
    dims = None
    if args.metadata_zip is not None:
        if not args.metadata_zip.is_file():
            p.error('--metadata-zip 경로에서 ZIP 파일을 찾을 수 없어')
        print('원본 JSON ZIP에서 영상별 해상도를 확인하고 있어...')
        dims = get_dimensions_from_zip(args.metadata_zip, video_ids)
        if len(dims) != len(video_ids):
            missing = sorted(video_ids - dims.keys())
            p.error(f'원본 ZIP에서 영상 ID {len(missing)}개를 찾지 못했어. 예: {missing[:3]}')
    else:
        print(f'[주의] 모든 영상이 {args.width}x{args.height}라고 가정해. '
              '다른 크기가 섞였다면 --metadata-zip을 사용해.')

    rows, failures = [], []
    for source in files:
        try:
            w, h = dims[source.stem] if dims is not None else (args.width, args.height)
            info = normalize_one(source, args.outdir, w, h)
            rows.append(info)
            print(f"[OK] {info['video_id']}: {info['frames']} frames; "
                  f"out-of-image joints {info['outside_image_joints']}")
        except (ValueError, KeyError, OSError, TypeError) as e:
            failures.append((str(source), str(e)))
            print(f'[SKIP] {source}: {e}')

    args.outdir.mkdir(parents=True, exist_ok=True)
    if rows:
        with (args.outdir / 'normalization_report.csv').open('w', newline='', encoding='utf-8-sig') as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    if failures:
        with (args.outdir / 'normalization_errors.csv').open('w', newline='', encoding='utf-8-sig') as f:
            writer = csv.writer(f)
            writer.writerow(['source', 'error'])
            writer.writerows(failures)
    print(f'완료: 성공 {len(rows)}개, 실패 {len(failures)}개, 결과: {args.outdir}')


if __name__ == '__main__':
    main()
