#!/usr/bin/env python3
"""Validate NIKL Big Split JSONLs and optionally match aligned multimodal NPZs.

The JSONL input is the team's fixed x4 split. This script NEVER changes
split assignments or input NPZ files. It builds a portable label manifest
and an optional manifest of *verified* aligned NPZ paths.

Examples:
    python validate_week4_integrated.py --train train_x4.jsonl --val val.jsonl \
        --test test.jsonl --out week4_validation
    python validate_week4_integrated.py --train train_x4.jsonl --val val.jsonl \
        --test test.jsonl --aligned-root aligned_sp8 --out week4_validation

Note: `--aligned-root` can be an individual NPZ file or a folder. Use multiple
`--aligned-root` flags for separate sp_7/sp_8/sp_9/sp_10 folders.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import re
import sys

import numpy as np

NEEDED = ("sample_id", "slot", "part", "signer_id", "text", "split")
ALLOWED_SIGNERS = {
    "train": {"J", "JHJ", "LSH", "PHS", "YJ"},
    "val": {"MK", "MY"},
    "test": {"SJ"},
}
PART_SUFFIX = {"sp_7": "20", "sp_8": "30", "sp_9": "40", "sp_10": "50"}


def normalize_text(value: str) -> str:
    return " ".join(value.split())


def load_jsonl(path: Path, split: str, errors: list[str]) -> list[dict]:
    records: list[dict] = []
    seen = set()
    with path.open("r", encoding="utf-8-sig") as fh:
        for line_no, line in enumerate(fh, 1):
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError as e:
                errors.append(f"{path}:{line_no}: invalid JSON: {e}")
                continue
            if not isinstance(rec, dict):
                errors.append(f"{path}:{line_no}: expected JSON object")
                continue
            missing = [k for k in NEEDED if not isinstance(rec.get(k), str) or not rec[k].strip()]
            if missing:
                errors.append(f"{path}:{line_no}: missing/empty string fields: {missing}")
                continue
            sid = rec["sample_id"]
            if sid in seen:
                errors.append(f"{path}:{line_no}: duplicate sample_id within {split}: {sid}")
            seen.add(sid)
            if rec["split"] != split:
                errors.append(f"{path}:{line_no}: split field {rec['split']!r} != {split!r}")
            if rec["signer_id"] not in ALLOWED_SIGNERS[split]:
                errors.append(f"{path}:{line_no}: unexpected {split} signer: {rec['signer_id']!r}")
            if rec["part"] not in PART_SUFFIX:
                errors.append(f"{path}:{line_no}: invalid part {rec['part']!r}")
            elif not sid.endswith(PART_SUFFIX[rec["part"]]):
                errors.append(f"{path}:{line_no}: video ID suffix does not match {rec['part']}")
            if sid[:-2] != rec["slot"]:
                errors.append(f"{path}:{line_no}: slot does not match sample_id[:-2]")
            records.append({k: rec[k] for k in NEEDED})
    return records


def check_cross_split(records: dict[str, list[dict]], errors: list[str]) -> dict:
    overlap_counts = {}
    for field in ("sample_id", "slot", "signer_id", "text"):
        sets = {}
        for split, items in records.items():
            sets[split] = {
                normalize_text(r[field]) if field == "text" else r[field]
                for r in items
            }
        for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
            both = sets[a] & sets[b]
            overlap_counts[f"{field}_{a}_{b}"] = len(both)
            if both:
                errors.append(f"{field} overlap {a}/{b}: {len(both)} (e.g. {sorted(both)[:3]})")
    return overlap_counts


def _scalar(z, key: str) -> str:
    arr = np.asarray(z[key])
    if arr.ndim != 0:
        raise ValueError(f"{key} must be a scalar; got {arr.shape}")
    return str(arr.item())


def inspect_aligned_npz(path: Path, sample_id: str) -> dict:
    """Checks aligned structure; does not mutate or normalize feature values."""
    with np.load(path, allow_pickle=False) as z:
        keys = set(z.files)
        required = {"video_id", "frame_indices", "timestamps_ms", "X_manual_hand",
                    "X_face_normalized", "X_aligned", "alignment_mask"}
        if not required <= keys:
            raise ValueError(f"missing keys: {sorted(required - keys)}")
        vid = _scalar(z, "video_id")
        if vid != sample_id:
            raise ValueError(f"NPZ video_id {vid!r} != filename/label {sample_id!r}")
        frames = np.asarray(z["frame_indices"])
        ts = np.asarray(z["timestamps_ms"])
        T = len(frames)
        if T < 1 or frames.shape != (T,) or ts.shape != (T,):
            raise ValueError("invalid frame_indices/timestamps_ms shape")
        if not np.issubdtype(frames.dtype, np.integer) or np.any(np.diff(frames) <= 0):
            raise ValueError("frame indices are not strictly increasing integers")
        if not np.all(np.isfinite(ts)) or np.any(np.diff(ts) <= 0):
            raise ValueError("timestamps are not finite and strictly increasing")
        hand = np.asarray(z["X_manual_hand"])
        face = np.asarray(z["X_face_normalized"])
        fused = np.asarray(z["X_aligned"])
        mask = np.asarray(z["alignment_mask"])
        if (hand.shape, face.shape, fused.shape, mask.shape) != (
            (T, 126), (T, 29), (T, 155), (T,)):
            raise ValueError(f"bad shapes: hand={hand.shape}, face={face.shape}, "
                             f"aligned={fused.shape}, mask={mask.shape}")
        if mask.dtype != np.dtype(bool):
            raise ValueError("alignment_mask is not bool")
        if not np.allclose(fused[:, :126], hand, rtol=0, atol=1e-5, equal_nan=True):
            raise ValueError("X_aligned first 126 columns differ from X_manual_hand")
        if not np.allclose(fused[:, 126:], face, rtol=0, atol=1e-5, equal_nan=True):
            raise ValueError("X_aligned last 29 columns differ from X_face_normalized")
        if "manual_frame_valid_mask" in keys and "face_mask" in keys:
            expected = np.asarray(z["manual_frame_valid_mask"], dtype=bool) & np.asarray(z["face_mask"], dtype=bool)
            if not np.array_equal(mask, expected):
                raise ValueError("alignment_mask does not match manual & face validity")
        if "hand_feature_mask" in keys and np.asarray(z["hand_feature_mask"]).shape != (T, 126):
            raise ValueError("hand_feature_mask has unexpected shape")
        if "face_feature_mask" in keys and np.asarray(z["face_feature_mask"]).shape != (T, 29):
            raise ValueError("face_feature_mask has unexpected shape")
        if not np.isfinite(hand).all():
            raise ValueError("X_manual_hand contains NaN or Inf")
        # Person 2 deliberately retains NaNs for unavailable facial values.
        # Only reject non-finite face values when their validity mask says True.
        face_feature_mask = np.asarray(z["face_feature_mask"], dtype=bool) if "face_feature_mask" in keys else None
        if np.isinf(face).any():
            raise ValueError("X_face_normalized contains Inf")
        if np.isnan(face).any():
            if face_feature_mask is None:
                raise ValueError("X_face_normalized has NaNs without a face_feature_mask")
            if np.any(np.isnan(face) & face_feature_mask):
                raise ValueError("X_face_normalized has NaNs marked valid by face_feature_mask")
        # X_aligned must exactly contain the same values, including masked NaNs.
        if np.isinf(fused).any():
            raise ValueError("X_aligned contains Inf")
        # Treat a large coordinate as a warning, since different normalization
        # methods may be used in the final model. DO NOT silently normalize.
        xy = hand.reshape(T, 2, 21, 3)[..., :2]
        hand_pixel_like = bool(np.any(np.abs(xy) > 2.0))
        return {
            "frames": T,
            "first_frame": int(frames[0]),
            "last_frame": int(frames[-1]),
            "hand_pixel_like": hand_pixel_like,
            "face_masked_nan_count": int(np.isnan(face).sum()),
            "aligned_shape": [T, 155],
        }


def discover_aligned(roots: list[Path], labels_by_id: dict[str, dict], errors: list[str]):
    found: dict[str, Path] = {}
    unrelated = 0
    for root in roots:
        if not root.exists():
            errors.append(f"Aligned root does not exist: {root}")
            continue
        paths = [root] if root.is_file() else sorted(root.rglob("*.npz"))
        for p in paths:
            sid = p.stem
            if sid not in labels_by_id:
                unrelated += 1
                continue
            if sid in found:
                errors.append(f"Duplicate aligned NPZ for {sid}: {found[sid]} and {p}")
            else:
                found[sid] = p.resolve()
    return found, unrelated


def write_jsonl(path: Path, records: list[dict]):
    with path.open("w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--train", required=True, type=Path, help="Big Split x4 train_x4.jsonl")
    parser.add_argument("--val", required=True, type=Path, help="Big Split val.jsonl")
    parser.add_argument("--test", required=True, type=Path, help="Big Split test.jsonl")
    parser.add_argument("--aligned-root", action="append", default=[], type=Path,
                        help="Aligned NPZ directory or single NPZ (repeatable)")
    parser.add_argument("--require-all-aligned", action="store_true",
                        help="Fail if any JSONL sample has no aligned NPZ; useful for final QA")
    parser.add_argument("--out", default=Path("week4_validation"), type=Path, help="Output directory")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    errors: list[str] = []
    records = {}
    for name, p in (("train", args.train), ("val", args.val), ("test", args.test)):
        try:
            records[name] = load_jsonl(p, name, errors)
        except (OSError, UnicodeError) as e:
            errors.append(f"Cannot read {name} file {p}: {e}")
            records[name] = []
    overlaps = check_cross_split(records, errors)
    all_rows = [r for name in ("train", "val", "test") for r in records[name]]
    by_id = {}
    for r in all_rows:
        if r["sample_id"] in by_id:
            errors.append(f"Global duplicate sample_id: {r['sample_id']}")
        by_id[r["sample_id"]] = r
    write_jsonl(args.out / "split_label_manifest.jsonl", all_rows)
    found, unrelated = discover_aligned(args.aligned_root, by_id, errors)
    verified = []
    bad_aligned = []
    pixel_like = []
    frame_counts = []
    masked_face_nans = 0
    for sid, p in sorted(found.items()):
        try:
            detail = inspect_aligned_npz(p, sid)
        except (Exception,) as e:
            bad_aligned.append({"sample_id": sid, "path": str(p), "error": str(e)})
            continue
        record = dict(by_id[sid])
        record.update({"aligned_npz": str(p), "frames": detail["frames"]})
        verified.append(record)
        frame_counts.append(detail["frames"])
        masked_face_nans += detail["face_masked_nan_count"]
        if detail["hand_pixel_like"]:
            pixel_like.append(sid)
    write_jsonl(args.out / "available_integrated_manifest.jsonl", verified)
    if bad_aligned:
        errors.append(f"Invalid aligned NPZ files: {len(bad_aligned)} (see report)")
    if args.require_all_aligned and len(verified) != len(all_rows):
        errors.append(f"Only {len(verified)}/{len(all_rows)} aligned NPZs verified (require-all-aligned)")
    report = {
        "status": "PASS" if not errors else "FAIL",
        "split_counts": {name: len(records[name]) for name in ("train", "val", "test")},
        "total_rows": len(all_rows),
        "unique_video_ids": len(by_id),
        "unique_conversation_slots": len({r["slot"] for r in all_rows}),
        "signers": {s: dict(Counter(r["signer_id"] for r in rows)) for s, rows in records.items()},
        "parts": {s: dict(Counter(r["part"] for r in rows)) for s, rows in records.items()},
        "cross_split_overlaps": overlaps,
        "aligned_npz_found": len(found),
        "aligned_npz_verified": len(verified),
        "aligned_npz_invalid": bad_aligned[:30],
        "aligned_npz_unrelated_files": unrelated,
        "aligned_npz_missing": len(by_id) - len(found),
        "aligned_npz_with_pixel_scale_hands": len(pixel_like),
        "face_nan_values_correctly_masked": masked_face_nans,
        "pixel_scale_example_ids": pixel_like[:5],
        "normalization_notice": "Pixel-scale hands are a warning, not an automatic conversion. Apply agreed normalization before training.",
        "errors": errors[:100],
        "error_count": len(errors),
        "outputs": ["split_label_manifest.jsonl", "available_integrated_manifest.jsonl"],
    }
    with (args.out / "validation_report.json").open("w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2, ensure_ascii=False)
    print("WEEK 4 SPLIT + LABEL VALIDATION")
    print("-" * 44)
    print("Splits:", report["split_counts"], "total:", report["total_rows"])
    print("Cross-split overlap counts:", report["cross_split_overlaps"])
    print(f"Aligned NPZ: found {len(found)}, verified {len(verified)}, invalid {len(bad_aligned)}")
    if pixel_like:
        print(f"WARNING: {len(pixel_like)} verified aligned NPZ(s) contain pixel-scale hand coordinates")
    print("Result:", report["status"], "| Errors:", len(errors))
    for e in errors[:8]:
        print("ERROR:", e)
    print("Report:", args.out / "validation_report.json")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
