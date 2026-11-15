"""NIKL 2022 Korean-KSL parallel corpus: reusable hand keypoint extractor.

Usage examples (Python 3.9+, numpy):
    python nikl_hand_pipeline.py SXPAKOKS220760950.json hand_output
    python nikl_hand_pipeline.py path/to/json_folder hand_output --limit 3
    python nikl_hand_pipeline.py path/to/dataset.zip hand_output --limit 3

The NIKL 2022 sample layout is 23 pose + 68 face + 21 left hand
+ 21 right hand = 133 keypoints, stored as (x,y,confidence) triples.
This schema is checked on every frame; incompatible input is reported, not guessed.
"""

import argparse
import csv
import json
import zipfile
from pathlib import Path

import numpy as np

POINTS_TOTAL = 133
LEFT_SLICE = slice(91, 112)
RIGHT_SLICE = slice(112, 133)


def load_candidates(source: Path):
    """Yield (filename, parsed JSON) one at a time; don't decompress an entire ZIP."""
    if source.is_dir():
        paths = sorted(source.rglob("*.json"))
        for path in paths:
            with path.open("r", encoding="utf-8-sig") as f:
                yield str(path), json.load(f)
    elif source.is_file() and source.suffix.lower() == ".zip":
        with zipfile.ZipFile(source) as archive:
            names = sorted(name for name in archive.namelist() if name.lower().endswith(".json"))
            for name in names:
                with archive.open(name) as f:
                    yield name, json.load(f)
    elif source.is_file() and source.suffix.lower() == ".json":
        with source.open("r", encoding="utf-8-sig") as f:
            yield str(source), json.load(f)
    else:
        raise ValueError("입력은 JSON 파일, JSON 폴더 또는 ZIP 파일이어야 해.")


def convert(item, min_confidence: float):
    video_id = item.get("id")
    meta = item.get("potogrf", {})
    fps = float(meta.get("fps", 0))
    if not video_id or fps <= 0:
        raise ValueError("영상 ID(id) 또는 potogrf.fps가 없어.")
    if not isinstance(item.get("landmarks"), list) or not item["landmarks"]:
        raise ValueError("landmarks 프레임 데이터가 없어.")

    raw_frames = sorted(item["landmarks"], key=lambda e: int(e["frame"]))
    indices = np.asarray([int(e["frame"]) for e in raw_frames], dtype=np.int32)
    if len(set(indices.tolist())) != len(indices):
        raise ValueError("프레임 번호가 중복돼.")
    if np.any(indices < 1):
        raise ValueError("1부터 시작하는 프레임 번호를 예상했지만 0 또는 음수가 있어. 먼저 확인이 필요해.")

    T = len(raw_frames)
    hands = np.zeros((T, 2, 21, 3), dtype=np.float32)
    valid = np.zeros((T, 2, 21), dtype=bool)
    detected = np.zeros((T, 2, 21), dtype=bool)
    empty_frames = 0

    for t, frame in enumerate(raw_frames):
        preds = frame.get("predictions") or []
        if not preds:
            empty_frames += 1
            continue  # Keep frame position; don't silently remove time steps.
        raw = preds[0].get("keypoints", [])
        if len(raw) != POINTS_TOTAL * 3:
            raise ValueError(
                f"frame={frame['frame']}: 예상 길이 399개, 실제 {len(raw)}개. 스키마 확인 필요"
            )
        coords = np.asarray(raw, dtype=np.float32).reshape(POINTS_TOTAL, 3)
        hands[t, 0] = coords[LEFT_SLICE]
        hands[t, 1] = coords[RIGHT_SLICE]
        finite = np.isfinite(hands[t]).all(axis=-1)
        xy_present = (hands[t, :, :, 0] != 0) | (hands[t, :, :, 1] != 0)
        detected[t] = finite & xy_present & (hands[t, :, :, 2] > 0)
        valid[t] = detected[t] & (hands[t, :, :, 2] >= min_confidence)
        # Convert nonfinite numbers to zeros so model input is safe; mask remains False.
        hands[t] = np.nan_to_num(hands[t], nan=0.0, posinf=0.0, neginf=0.0)

    frame_0based = indices - 1
    timestamps_ms = frame_0based.astype(np.float64) * (1000.0 / fps)
    label = item.get("krlgg_sntenc", {}).get("koreanText", "")
    gloss = item.get("sign_lang_sntenc", "")
    signer = meta.get("sl_speaker_id", "")
    video_file = str(item.get("vido_file_nm", video_id)) + ".mp4"

    arrays = {
        "video_id": video_id,
        "source_frame_indices": indices,
        "frame_indices": frame_0based,  # OpenCV / Person 2 convention: 0, 1, 2, ...
        "timestamps_ms": timestamps_ms,
        "fps": np.asarray(fps, dtype=np.float32),
        "hand_keypoints": hands,
        "hand_detected": detected,
        "hand_valid": valid,
        "korean_text": label,
        "gloss": gloss,
        "signer_id": signer,
    }
    manifest = {
        "video_id": video_id,
        "video_file": video_file,
        "korean_text": label,
        "gloss": gloss,
        "signer_id": signer,
        "fps": fps,
        "frames": T,
        "first_frame": int(indices[0]),
        "last_frame": int(indices[-1]),
        "empty_prediction_frames": empty_frames,
        "undetected_joints": int((~detected).sum()),
        "invalid_joints_at_threshold": int((~valid).sum()),
        "min_confidence": min_confidence,
    }
    extra_labels = {
        "video_id": video_id,
        "video_file": video_file,
        "korean_text": label,
        "gloss": gloss,
        "nms_script": item.get("nms_script", {}),
        "sign_script": item.get("sign_script", {}),
    }
    return arrays, manifest, extra_labels


def main():
    parser = argparse.ArgumentParser(description="NIKL 2022 JSON -> hand NPZ (batch, aligned frames)")
    parser.add_argument("source", type=Path, help="JSON 파일, 폴더, ZIP")
    parser.add_argument("outdir", type=Path, help="출력 폴더")
    parser.add_argument("--limit", type=int, default=None, help="시험할 JSON 파일 개수. 생략 시 전체 처리")
    parser.add_argument("--min-confidence", type=float, default=0.3,
                        help="hand_valid 신뢰도 기준(기본 0.3, 임시 설정)")
    args = parser.parse_args()
    if not 0 <= args.min_confidence <= 1:
        parser.error("--min-confidence는 0에서 1 사이여야 해")
    if args.limit is not None and args.limit < 1:
        parser.error("--limit는 1 이상이어야 해")

    args.outdir.mkdir(parents=True, exist_ok=True)
    (args.outdir / "labels").mkdir(exist_ok=True)
    rows = []
    errors = []
    examined = 0
    for name, item in load_candidates(args.source):
        if args.limit is not None and examined >= args.limit:
            break
        examined += 1
        try:
            arrays, row, labels = convert(item, args.min_confidence)
            file_id = str(row["video_id"])
            if "/" in file_id or "\\" in file_id:
                raise ValueError("video_id에 경로 구분자가 포함되어 있어")
            np.savez_compressed(args.outdir / f"{file_id}.npz", **arrays)
            with (args.outdir / "labels" / f"{file_id}.json").open("w", encoding="utf-8") as f:
                json.dump(labels, f, ensure_ascii=False, indent=2)
            rows.append(row)
            print(f"[OK] {file_id}: {row['frames']} frames, "
                  f"invalid joints {row['invalid_joints_at_threshold']}")
        except (ValueError, KeyError, TypeError, IndexError) as ex:
            errors.append({"source": name, "error": str(ex)})
            print(f"[SKIP] {name}: {ex}")
    if rows:
        with (args.outdir / "manifest.csv").open("w", newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    if errors:
        with (args.outdir / "errors.csv").open("w", newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(f, fieldnames=["source", "error"])
            writer.writeheader()
            writer.writerows(errors)
    print(f"완료: 성공 {len(rows)}, 실패 {len(errors)}. 출력 위치: {args.outdir}")


if __name__ == "__main__":
    main()
