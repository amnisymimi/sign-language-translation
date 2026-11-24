"""Trim repaired hand NPZs to the signing window (drop rest / idle frames).

Works on the output of Person 1's repair_hand_landmarks.py. The signing
window comes from the NIKL gloss timestamps (sign_script): from the first
gloss start minus a margin to the last gloss end plus a margin. The margin
keeps the hand movement into the first sign and out of the last one.

If a clip has no usable gloss timestamps, it falls back to the first and last
frame where any hand is available (hand_input_available). The report says
which source was used for every clip.

Original files are never overwritten.

Commands:
    python trim_to_signing.py output_clean output/labels output_trimmed
    python trim_to_signing.py output_clean output/labels output_trimmed --margin 0.3
    python trim_to_signing.py output_clean "D:/NIKL/sp_10" output_trimmed   # raw NIKL JSONs also work

Arguments:
    npz_dir     repaired NPZs (one per video)
    label_dir   folder with <video_id>.json: either nikl_hand_pipeline.py's
                labels/ folder or the raw NIKL JSON folder (both have sign_script)
    out_dir     where trimmed NPZs and trim_report.csv are written

Important for fusion with the face stream:
    frame_indices keeps the ORIGINAL video frame numbers after trimming, and
    trim_start_frame / trim_end_frame are saved. Trim Person 2's face features
    with the same frame range (or select them by frame_indices) so the two
    streams stay aligned.
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

# Saved values that are per clip, not per frame, so they are never sliced.
NOT_PER_FRAME = {"video_id", "fps", "korean_text", "gloss", "signer_id",
                 "max_interpolated_gap_frames"}


def gloss_spans(sign_script) -> list:
    """Collect every (start, end) in seconds from a NIKL sign_script.

    Walks the whole structure, so it handles both strong- and weak-hand
    tracks, and a weak track that is null or partial.
    """
    spans = []

    def walk(node):
        if isinstance(node, dict):
            s, e = node.get("start"), node.get("end")
            if isinstance(s, (int, float)) and isinstance(e, (int, float)) and e > s >= 0:
                spans.append((float(s), float(e)))
            for v in node.values():
                if isinstance(v, (dict, list)):
                    walk(v)
        elif isinstance(node, list):
            for v in node:
                walk(v)

    walk(sign_script)
    return spans


_LABEL_INDEX = {}


def index_labels(label_dir: Path) -> dict:
    """Find every <video_id>.json under label_dir once (subfolders included)."""
    key = str(label_dir.resolve())
    if key not in _LABEL_INDEX:
        _LABEL_INDEX[key] = {p.stem: p for p in label_dir.rglob("*.json")}
        print(f"found {len(_LABEL_INDEX[key])} label JSONs under {label_dir}", flush=True)
    return _LABEL_INDEX[key]


def load_sign_script(label_dir: Path, video_id: str):
    path = index_labels(label_dir).get(video_id)
    if path is None:
        return None
    with path.open("r", encoding="utf-8-sig") as f:
        obj = json.load(f)
    return obj.get("sign_script", obj)


def signing_window(sign_script, available: np.ndarray, fps: float, margin_s: float):
    """Return (start_frame, end_frame_exclusive, source)."""
    T = len(available)
    spans = gloss_spans(sign_script) if sign_script is not None else []
    if spans:
        t0 = min(s for s, _ in spans) - margin_s
        t1 = max(e for _, e in spans) + margin_s
        start = int(np.floor(t0 * fps))
        end = int(np.ceil(t1 * fps)) + 1
        source = "gloss_timestamps"
    else:
        any_hand = np.flatnonzero(available.reshape(T, -1).any(axis=1))
        if any_hand.size == 0:
            return 0, T, "no_trim_no_hands"
        pad = int(round(margin_s * fps))
        start, end = int(any_hand[0]) - pad, int(any_hand[-1]) + 1 + pad
        source = "hand_available_fallback"
    start, end = max(0, start), min(T, end)
    if end - start < 2:          # broken timestamps: keep the full clip
        return 0, T, "no_trim_bad_window"
    return start, end, source


def trim_one(npz_path: Path, label_dir: Path, out_dir: Path, margin_s: float) -> dict:
    with np.load(npz_path, allow_pickle=False) as z:
        data = {k: z[k] for k in z.files}

    for key in ("hand_model_input", "hand_input_available", "frame_indices", "fps"):
        if key not in data:
            raise ValueError(f"missing '{key}': run repair_hand_landmarks.py first")

    T = len(data["frame_indices"])
    fps = float(np.asarray(data["fps"]).item())
    video_id = str(np.asarray(data.get("video_id", npz_path.stem)).item())

    script = load_sign_script(label_dir, video_id)
    start, end, source = signing_window(script, data["hand_input_available"], fps, margin_s)

    out = {}
    for k, v in data.items():
        if k not in NOT_PER_FRAME and v.ndim >= 1 and v.shape[0] == T:
            out[k] = v[start:end]
        else:
            out[k] = v
    out["trim_start_frame"] = np.int32(start)
    out["trim_end_frame"] = np.int32(end)          # exclusive
    out["trim_margin_s"] = np.float32(margin_s)
    out["trim_source"] = np.asarray(source)

    out_dir.mkdir(parents=True, exist_ok=True)
    target = out_dir / npz_path.name
    if target.resolve() == npz_path.resolve():
        raise ValueError("output folder must differ from input folder")
    np.savez_compressed(target, **out)

    avail = data["hand_input_available"].reshape(T, -1).any(axis=1)
    return {
        "video_id": video_id,
        "source": source,
        "frames_before": T,
        "frames_after": end - start,
        "removed_start": start,
        "removed_end": T - end,
        "kept_pct": round(100.0 * (end - start) / T, 1),
        "hand_frames_pct_before": round(100.0 * avail.mean(), 1),
        "hand_frames_pct_after": round(100.0 * avail[start:end].mean(), 1),
    }


def main():
    p = argparse.ArgumentParser(description="Trim repaired hand NPZs to the signing window")
    p.add_argument("npz_dir", type=Path)
    p.add_argument("label_dir", type=Path)
    p.add_argument("out_dir", type=Path)
    p.add_argument("--margin", type=float, default=0.25,
                   help="seconds kept before the first and after the last gloss (default 0.25)")
    args = p.parse_args()

    files = sorted(args.npz_dir.glob("*.npz")) if args.npz_dir.is_dir() else [args.npz_dir]
    rows, failures = [], []
    print(f"{len(files)} NPZ files to trim", flush=True)
    for n, f in enumerate(files, 1):
        if n % 200 == 0:
            print(f"  {n}/{len(files)}", flush=True)
        try:
            rows.append(trim_one(f, args.label_dir, args.out_dir, args.margin))
        except Exception as e:  # keep going; list failures at the end
            failures.append((f.name, str(e)))

    if rows:
        args.out_dir.mkdir(parents=True, exist_ok=True)
        with (args.out_dir / "trim_report.csv").open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        before = sum(r["frames_before"] for r in rows)
        after = sum(r["frames_after"] for r in rows)
        by_src = {}
        for r in rows:
            by_src[r["source"]] = by_src.get(r["source"], 0) + 1
        print(f"trimmed {len(rows)} clips: {before} -> {after} frames "
              f"({100 * after / before:.1f}% kept)")
        print("window source:", by_src)
    for name, err in failures:
        print(f"FAILED {name}: {err}")


if __name__ == "__main__":
    main()
