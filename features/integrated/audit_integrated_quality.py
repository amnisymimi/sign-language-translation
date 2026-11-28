#!/usr/bin/env python3
"""Week 4 quality audit for the verified aligned-manifest samples.

Writes per-video CSV and a compact JSON report. Uses the same validation and
normalization policy as integrated_dataset_loader.py. Reads files, never edits.
"""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import json
from pathlib import Path

import numpy as np

from integrated_dataset_loader import (read_manifest, index_normalized_hands,
                                       load_integrated_sample)


def audit(records, normalized_index, allow_pixel_hand=False, require_matched_frames=False):
    rows, failures = [], []
    for i, rec in enumerate(records, 1):
        sid = rec['sample_id']
        try:
            s = load_integrated_sample(rec, normalized_hands=normalized_index,
                                       allow_pixel_hand=allow_pixel_hand)
            T = len(s['frame_indices'])
            frame_mismatch = int(np.count_nonzero(
                s['manual_frame_present_mask'] != s['face_frame_present_mask']))
            if require_matched_frames and frame_mismatch:
                raise ValueError(f'{sid}: {frame_mismatch} hand/face frame-coverage mismatches')
            rows.append({
                'video_id': sid, 'split': s['split'], 'part': s['part'],
                'frames': T,
                'first_frame': int(s['frame_indices'][0]),
                'last_frame': int(s['frame_indices'][-1]),
                'jointly_valid_frames': int(s['alignment_mask'].sum()),
                'manual_present_frames': int(s['manual_frame_present_mask'].sum()),
                'face_present_frames': int(s['face_frame_present_mask'].sum()),
                'face_detected_frames': int(s['face_mask'].sum()),
                'frame_coverage_mismatch': frame_mismatch,
                'available_hand_feature_values': int(s['hand_feature_mask'].sum()),
                'available_face_feature_values': int(s['face_feature_mask'].sum()),
                'missing_hand_feature_values': int((~s['hand_feature_mask']).sum()),
                'missing_face_feature_values': int((~s['face_feature_mask']).sum()),
                'raw_face_masked_nan_count': s['raw_face_masked_nan_count'],
                'source_pixel_like_hands': bool(s['source_pixel_like']),
                'input_pixel_like_hands': bool(s['input_pixel_like']),
                'used_normalized_hand_source': bool(s['used_normalized_source']),
                'status': 'PASS',
            })
        except (OSError, ValueError, KeyError, AssertionError, TypeError) as e:
            failures.append({'video_id': sid, 'path': rec.get('aligned_npz', ''), 'error': str(e)})
        if i % 200 == 0:
            print(f'Audited {i}/{len(records)}...', flush=True)

    count = len(rows)
    summary = {
        'status': 'PASS' if not failures else 'FAIL',
        'audited_manifest_rows': len(records),
        'valid': count,
        'invalid': len(failures),
        'valid_by_split': dict(Counter(r['split'] for r in rows)),
        'valid_by_part': dict(Counter(r['part'] for r in rows)),
        'input_pixel_like_hand_files': sum(r['input_pixel_like_hands'] for r in rows),
        'frame_coverage_mismatch_files': sum(r['frame_coverage_mismatch'] > 0 for r in rows),
        'frame_coverage_mismatched_rows': sum(r['frame_coverage_mismatch'] for r in rows),
        'replaced_by_normalized_source': sum(r['used_normalized_hand_source'] for r in rows),
        'face_masked_nan_values': sum(r['raw_face_masked_nan_count'] for r in rows),
        'jointly_valid_frames': sum(r['jointly_valid_frames'] for r in rows),
        'all_frames': sum(r['frames'] for r in rows),
        'unavailable_hand_feature_values': sum(r['missing_hand_feature_values'] for r in rows),
        'unavailable_face_feature_values': sum(r['missing_face_feature_values'] for r in rows),
        'warning': ('Pixel-scale hands were explicitly allowed for smoke testing; '
                    'not suitable for final model training.' if allow_pixel_hand else ''),
        'failures': failures[:100],
    }
    return rows, failures, summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest', required=True, type=Path)
    p.add_argument('--split', choices=['all', 'train', 'val', 'test'], default='all')
    p.add_argument('--normalized-hand-root', type=Path, action='append', default=[])
    p.add_argument('--allow-pixel-hand', action='store_true', help='Only for structural smoke tests')
    p.add_argument('--require-matched-frames', action='store_true',
                   help='Fail if manual/face streams do not cover exactly the same frame indices')
    p.add_argument('--limit', type=int, default=None)
    p.add_argument('--out', type=Path, default=Path('week4_quality_audit'))
    args = p.parse_args()
    try:
        if args.limit is not None and args.limit < 1:
            p.error('--limit must be positive')
        recs = read_manifest(args.manifest, args.split)
        if args.limit is not None:
            recs = recs[:args.limit]
        normalized = index_normalized_hands(args.normalized_hand_root)
        rows, failures, report = audit(recs, normalized, args.allow_pixel_hand, args.require_matched_frames)
        args.out.mkdir(parents=True, exist_ok=True)
        if rows:
            with (args.out / 'integrated_quality.csv').open('w', encoding='utf-8-sig', newline='') as f:
                writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
                writer.writeheader()
                writer.writerows(rows)
        with (args.out / 'quality_failures.json').open('w', encoding='utf-8') as f:
            json.dump(failures, f, indent=2, ensure_ascii=False)
        with (args.out / 'quality_summary.json').open('w', encoding='utf-8') as f:
            json.dump(report, f, indent=2, ensure_ascii=False)
        print(f"{report['status']}: valid {report['valid']}/{report['audited_manifest_rows']}, "
              f"invalid {report['invalid']}, pixel-like inputs {report['input_pixel_like_hand_files']}")
        print('Report:', args.out / 'quality_summary.json')
        for fail in failures[:3]:
            print('ERROR:', fail)
        return 0 if not failures else 1
    except (OSError, ValueError, KeyError) as e:
        print('FAIL:', e)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
