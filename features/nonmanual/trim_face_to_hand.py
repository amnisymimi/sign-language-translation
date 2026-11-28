"""Cut Person 2's full-clip face NPZs to the frames of the trimmed hand NPZs.

The face extraction is NOT re-run: this only selects rows from the existing
face NPZs, so hand and face end up with exactly the same frames.

For every trimmed hand NPZ (trim_to_signing.py output) it:
  * loads the face NPZ with the same video ID,
  * keeps the face rows whose frame_indices are in the hand file, in the
    hand file's order, so face row t == hand row t;
  * if a hand frame has no face row, inserts a NaN row and sets
    face_frame_present = False for it (nothing is dropped or invented);
  * drops the large MediaPipe arrays (landmarks: T x 478 x 3, and
    landmark_valid_mask) unless --keep-landmarks is given;
  * keeps X_face_normalized, X_face (raw, so you can re-normalise with
    training-signer statistics later), feature_names and every per-frame mask.

Original face and hand files are never changed. Finished clips are skipped,
so an interrupted run can be resumed.

Commands:
    python trim_face_to_hand.py hand_trimmed Face_Clean face_trimmed
    python trim_face_to_hand.py hand_trimmed Face_Clean face_trimmed --keep-landmarks

Output: <out_dir>/<video_id>.npz per clip, plus face_trim_report.csv.
"""

import argparse
import csv
from pathlib import Path

import numpy as np

BIG_KEYS = {"landmarks", "landmark_valid_mask"}            # MediaPipe 478-point arrays
PER_CLIP = {"video_id", "fps", "feature_names"}             # never sliced
STATUS_OK, STATUS_GAPS = "ok", "ok_with_missing_face_frames"


def frame_key(z):
    for k in ("frame_indices", "frame_index"):
        if k in z:
            return k
    raise ValueError("no frame_indices / frame_index array")


def trim_one(hand_path: Path, face_dir: Path, out_dir: Path, keep_landmarks: bool,
             overwrite: bool) -> dict:
    vid = hand_path.stem
    target = out_dir / f"{vid}.npz"
    if target.exists() and not overwrite:
        return {"video_id": vid, "status": "skipped_existing"}
    face_path = face_dir / f"{vid}.npz"
    if not face_path.exists():
        return {"video_id": vid, "status": "no_face_file"}

    with np.load(hand_path, allow_pickle=False) as h:
        hand_frames = h["frame_indices"].astype(np.int64)
        trim_start = int(h["trim_start_frame"]) if "trim_start_frame" in h.files else int(hand_frames[0])
        trim_end = int(h["trim_end_frame"]) if "trim_end_frame" in h.files else int(hand_frames[-1]) + 1
    with np.load(face_path, allow_pickle=False) as z:
        face = {k: z[k] for k in z.files}

    fk = frame_key(face)
    face_frames = face[fk].astype(np.int64)
    if len(np.unique(face_frames)) != len(face_frames):
        raise ValueError("duplicate face frame indices")
    T_face, T = len(face_frames), len(hand_frames)

    # position of each hand frame in the face file (-1 = face has no row for it)
    lookup = {f: i for i, f in enumerate(face_frames.tolist())}
    pos = np.array([lookup.get(f, -1) for f in hand_frames.tolist()], dtype=np.int64)
    present = pos >= 0
    safe = np.where(present, pos, 0)

    out = {}
    for k, v in face.items():
        if k in BIG_KEYS and not keep_landmarks:
            continue
        if k == fk or k in PER_CLIP or v.ndim == 0 or v.shape[0] != T_face:
            out[k] = v
            continue
        rows = v[safe].copy()
        if not present.all():
            if rows.dtype == bool:
                rows[~present] = False                  # masks: missing frame = not valid
            elif np.issubdtype(rows.dtype, np.floating):
                rows[~present] = np.nan                 # features: missing = NaN, as in Person 2's module
            else:
                rows[~present] = 0
        out[k] = rows
    out[fk] = hand_frames.astype(face[fk].dtype)        # same frame numbers as the hand file
    out["face_frame_present"] = present
    out["trim_start_frame"] = np.int32(trim_start)
    out["trim_end_frame"] = np.int32(trim_end)
    out["video_id"] = np.asarray(vid)

    out_dir.mkdir(parents=True, exist_ok=True)
    if target.resolve() in (face_path.resolve(), hand_path.resolve()):
        raise ValueError("output folder must differ from the input folders")
    part = out_dir / f"{vid}.npz.part"
    with open(part, "wb") as f:
        np.savez_compressed(f, **out)
    part.replace(target)

    n_missing = int((~present).sum())
    return {"video_id": vid, "status": STATUS_GAPS if n_missing else STATUS_OK,
            "hand_frames": T, "face_frames_full_clip": T_face,
            "face_frames_kept": int(present.sum()), "face_frames_missing": n_missing,
            "trim_start_frame": trim_start, "trim_end_frame": trim_end,
            "MB_before": round(face_path.stat().st_size / 1e6, 3),
            "MB_after": round(target.stat().st_size / 1e6, 3)}


def main():
    p = argparse.ArgumentParser(description="Cut full-clip face NPZs to the trimmed hand frames")
    p.add_argument("hand_dir", type=Path, help="trimmed hand NPZs (trim_to_signing.py output)")
    p.add_argument("face_dir", type=Path, help="Person 2's face NPZs (full clips)")
    p.add_argument("out_dir", type=Path)
    p.add_argument("--keep-landmarks", action="store_true", help="also keep the 478-point MediaPipe arrays")
    p.add_argument("--overwrite", action="store_true")
    args = p.parse_args()

    hands = sorted(args.hand_dir.glob("*.npz"))
    print(f"{len(hands)} trimmed hand NPZs | face folder: {args.face_dir}", flush=True)
    rows = []
    for n, h in enumerate(hands, 1):
        try:
            rows.append(trim_one(h, args.face_dir, args.out_dir, args.keep_landmarks, args.overwrite))
        except Exception as e:
            rows.append({"video_id": h.stem, "status": "error", "error": f"{type(e).__name__}: {e}"})
        if n % 200 == 0:
            print(f"  {n}/{len(hands)}", flush=True)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    fields = sorted({k for r in rows for k in r}, key=lambda k: (k != "video_id", k != "status", k))
    report = args.out_dir / "face_trim_report.csv"
    old = {}
    if report.exists():                                  # keep rows from earlier (resumed) runs
        with report.open(encoding="utf-8-sig") as f:
            old = {r["video_id"]: r for r in csv.DictReader(f)}
    for r in rows:
        if r["status"] != "skipped_existing":
            old[r["video_id"]] = r
    fields = sorted({k for r in old.values() for k in r} | set(fields),
                    key=lambda k: (k != "video_id", k != "status", k))
    with report.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(old.values())

    counts = {}
    for r in rows:
        counts[r["status"]] = counts.get(r["status"], 0) + 1
    print("status:", counts)
    done = [r for r in rows if r["status"] in (STATUS_OK, STATUS_GAPS)]
    if done:
        before = sum(r["MB_before"] for r in done)
        after = sum(r["MB_after"] for r in done)
        print(f"face data this run: {before:.1f} MB -> {after:.1f} MB")
    if counts.get("no_face_file"):
        print(f"NOTE: {counts['no_face_file']} clips have no face NPZ yet (face extraction not run on them)")
    for r in rows:
        if r["status"] == "error":
            print("ERROR", r["video_id"], r["error"])
    print("report:", report)


if __name__ == "__main__":
    main()
