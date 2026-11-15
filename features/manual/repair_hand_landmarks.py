"""Handle missing/low-confidence hand landmarks without overwriting original data.

Made for .npz output from nikl_hand_pipeline.py (NIKL 2022 corpus).

Commands:
    python repair_hand_landmarks.py output output_clean
    python repair_hand_landmarks.py output output_clean --max-gap 3
    python repair_hand_landmarks.py output/SXPAKOKS220760950.npz output_clean

Data policy:
- hand_keypoints and hand_valid remain *original* observations (with empty
  all-zero rows added only where frame indices are missing).
- hand_model_input: low-confidence/missing coords set to zero, except for
  linearly interpolated SHORT internal gaps (x/y only). The third value is
  the original confidence for observed landmarks, or zero for filled ones.
- hand_imputed: True exactly where coordinates were estimated.
- hand_input_available: True if observed valid OR successfully imputed.
- frame_present: False where the entire frame was absent in source NPZ.
- Consecutive gaps at the beginning/end or longer than --max-gap stay missing.
"""

import argparse
import csv
from pathlib import Path

import numpy as np


def repair_one(source_file: Path, out_dir: Path, max_gap: int) -> dict:
    with np.load(source_file, allow_pickle=False) as z:
        original = {key: z[key] for key in z.files}

    required = ("frame_indices", "hand_keypoints", "hand_valid", "hand_detected")
    missing_keys = [key for key in required if key not in original]
    if missing_keys:
        raise ValueError(f"NPZ 필수 배열 없음: {', '.join(missing_keys)}")

    frames = np.asarray(original["frame_indices"], dtype=np.int64)
    coords = np.asarray(original["hand_keypoints"], dtype=np.float32)
    valid = np.asarray(original["hand_valid"], dtype=bool)
    detected = np.asarray(original["hand_detected"], dtype=bool)

    if frames.ndim != 1 or frames.size == 0:
        raise ValueError("frame_indices는 비어 있지 않은 1차원 배열이어야 해")
    if coords.shape != (len(frames), 2, 21, 3):
        raise ValueError(f"hand_keypoints shape 오류: {coords.shape}")
    if valid.shape != (len(frames), 2, 21) or detected.shape != valid.shape:
        raise ValueError("hand_valid/hand_detected shape 오류")
    if (frames < 0).any() or len(np.unique(frames)) != len(frames):
        raise ValueError("프레임 번호에 음수 또는 중복이 있어")

    # Make one row per VIDEO frame, starting with frame 0. This is necessary
    # for alignment with the face extractor's MP4 frame indices.
    # Trailing missing frames beyond the last annotated index cannot be inferred
    # from NPZ alone; compare with MP4 total frames during integration.
    total_frames = int(frames.max()) + 1
    if total_frames > 1_000_000:
        raise ValueError("프레임 번호가 비정상적으로 커. JSON/NPZ 구조를 확인해")
    frame_index = np.arange(total_frames, dtype=np.int32)
    frame_present = np.zeros(total_frames, dtype=bool)
    frame_present[frames] = True

    raw = np.zeros((total_frames, 2, 21, 3), dtype=np.float32)
    observed_valid = np.zeros((total_frames, 2, 21), dtype=bool)
    original_detected = np.zeros((total_frames, 2, 21), dtype=bool)
    raw[frames] = np.nan_to_num(coords, nan=0.0, posinf=0.0, neginf=0.0)
    observed_valid[frames] = valid
    original_detected[frames] = detected

    # Never interpret low-confidence coordinates as measured points for training.
    # Clipping confidence here is for the model-ready copy only; original stays.
    model_input = np.zeros_like(raw)
    model_input[..., :2] = np.where(observed_valid[..., None], raw[..., :2], 0)
    model_input[..., 2] = np.where(
        observed_valid, np.clip(raw[..., 2], 0, 1), 0
    )

    imputed = np.zeros_like(observed_valid)
    for side in range(2):
        for joint in range(21):
            good_frames = np.flatnonzero(observed_valid[:, side, joint])
            for start, end in zip(good_frames[:-1], good_frames[1:]):
                gap = int(end - start - 1)
                if not (1 <= gap <= max_gap):
                    continue
                # Only internal gaps have two trustworthy anchor observations.
                # Leave confidence=0 and set imputed mask for interpolated x/y.
                for t in range(start + 1, end):
                    alpha = (t - start) / (end - start)
                    model_input[t, side, joint, :2] = (
                        (1 - alpha) * raw[start, side, joint, :2]
                        + alpha * raw[end, side, joint, :2]
                    )
                    imputed[t, side, joint] = True

    input_available = observed_valid | imputed
    original.update({
        "frame_indices": frame_index,
        "source_frame_indices": frame_index + 1,
        "hand_keypoints": raw,
        "hand_valid": observed_valid,
        "hand_detected": original_detected,
        "hand_model_input": model_input,
        "hand_imputed": imputed,
        "hand_input_available": input_available,
        "frame_present": frame_present,
        "max_interpolated_gap_frames": np.int32(max_gap),
    })
    if "fps" in original:
        fps = float(np.asarray(original["fps"]).item())
        if fps > 0:
            original["timestamps_ms"] = frame_index.astype(np.float64) * (1000.0 / fps)

    out_dir.mkdir(parents=True, exist_ok=True)
    target = out_dir / source_file.name
    if source_file.resolve() == target.resolve():
        raise ValueError("원본을 덮어쓰지 않도록 출력 폴더를 다르게 지정해")
    np.savez_compressed(target, **original)

    total_joints = int(observed_valid.size)
    low_confidence = int((original_detected & ~observed_valid).sum())
    undetected = int((~original_detected).sum())
    interpolated = int(imputed.sum())
    unresolved = int((~input_available).sum())
    video_id = str(np.asarray(original.get("video_id", source_file.stem)).item())

    return {
        "video_id": video_id,
        "frames": total_frames,
        "entire_missing_frames": int((~frame_present).sum()),
        "total_joints": total_joints,
        "observed_valid_joints": int(observed_valid.sum()),
        "undetected_joints": undetected,
        "low_confidence_joints": low_confidence,
        "interpolated_joints": interpolated,
        "still_missing_joints": unresolved,
        "still_missing_percent": round(unresolved / total_joints * 100, 2),
        "review_needed": "YES" if unresolved / total_joints > 0.3 else "NO",
    }


def main():
    p = argparse.ArgumentParser(description="NIKL 손 관절 누락 처리: 마스크 + 짧은 구간 보간")
    p.add_argument("source", type=Path, help="원본 NPZ 파일 또는 원본 NPZ 폴더")
    p.add_argument("outdir", type=Path, help="새 출력 폴더 (원본과 달라야 함)")
    p.add_argument("--max-gap", type=int, default=3,
                   help="보간할 최대 연속 누락 프레임 수. 기본 3; 0이면 보간하지 않음")
    args = p.parse_args()
    if args.max_gap < 0:
        p.error("--max-gap은 0 이상이어야 해")
    if args.source.is_file() and args.source.suffix.lower() == ".npz":
        files = [args.source]
    elif args.source.is_dir():
        files = sorted(args.source.glob("*.npz"))
    else:
        p.error("입력 경로에 NPZ 파일 또는 NPZ 폴더가 있어야 해")
    if not files:
        p.error("NPZ 파일을 찾지 못했어")
    if args.source.is_dir() and args.source.resolve() == args.outdir.resolve():
        p.error("출력 폴더가 입력 폴더와 같아. 원본 보존을 위해 다르게 지정해")
    reports = []
    failures = []
    for file in files:
        try:
            report = repair_one(file, args.outdir, args.max_gap)
            reports.append(report)
            print(f"[OK] {report['video_id']}: repaired {report['interpolated_joints']}, "
                  f"still missing {report['still_missing_joints']}, "
                  f"missing frames {report['entire_missing_frames']}")
        except (OSError, ValueError, KeyError, TypeError) as e:
            failures.append((str(file), str(e)))
            print(f"[SKIP] {file}: {e}")
    args.outdir.mkdir(parents=True, exist_ok=True)
    if reports:
        with (args.outdir / "quality_report.csv").open("w", newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(f, fieldnames=list(reports[0].keys()))
            writer.writeheader()
            writer.writerows(reports)
    if failures:
        with (args.outdir / "repair_errors.csv").open("w", newline="", encoding="utf-8-sig") as f:
            writer = csv.writer(f)
            writer.writerow(["source", "error"])
            writer.writerows(failures)
    print(f"완료: 성공 {len(reports)}개, 실패 {len(failures)}개, 결과: {args.outdir}")


if __name__ == "__main__":
    main()
