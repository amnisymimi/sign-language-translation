# Manual Feature Pipeline — NIKL KSL 2022

This directory contains the **manual (hand) feature preprocessing pipeline** for our Korean Sign Language (KSL) video-to-Korean-sentence translation project.

## 1. Dataset and current status

- **Dataset:** NIKL Korean–Korean Sign Language Parallel Corpus 2022, `sp_10` subset.
- **Scope:** 2,905 video–sentence pairs from 8 signers.
- **Hand extraction:** 2,905 NPZ files generated; 0 processing failures reported.
- **Landmark repair:** 2,905 NPZ files generated; 0 processing failures reported.
- **Normalization:** 2,905 NPZ files generated; 0 processing failures reported.
- **Variable-length batching:** all 2,905 files processed in 182 batches (batch size 16), with 0 loader errors; sequence lengths ranged from 72 to 541 frames.
- **Validation:** `validate_hand_npz.py` performs a structural and timestamp consistency audit; save and inspect its CSV report to confirm per-file results.

**Important:** Successful preprocessing means the files were processed, not that every landmark was confidently detected. Invalid or interpolated landmarks are identified through masks.

## 2. Pipeline overview

```text
NIKL annotation JSON / ZIP
    |
    v
nikl_hand_pipeline.py        -> Hand/             (extracted NPZ)
    |
    v
repair_hand_landmarks.py     -> Hand_Clean/       (repaired NPZ)
    |
    v
normalize_hand_landmarks.py  -> Hand_Normalized/  (final hand NPZ)
    |                              |
    +------------------------------+--> validate_hand_npz.py (audit CSV)
                                   |
                                   +--> hand_batch_loader.py (on-the-fly batches)
```

The extractor reads JSON directly from a ZIP; **MP4 extraction is not required for the hand pipeline**. Facial feature extraction and MP4/frame synchronization are separate integration tasks.

## 3. Input schema and preprocessing rules

The supported NIKL JSON format contains **133 landmarks per frame**, with three values per landmark: **`(x_pixels, y_pixels, confidence)`**. The third value is **not a z-coordinate**.

| Landmark category | Indices in the 133-landmark array | Number |
|---|---|---:|
| Pose | 0–22 | 23 |
| Face | 23–90 | 68 |
| Left hand | 91–111 | 21 |
| Right hand | 112–132 | 21 |

Only the two hands are exported as `hand_keypoints` with shape **`(T, 2, 21, 3)`**. `T` varies across videos.

- **Detection:** a landmark has finite coordinates, a nonzero x/y position, and confidence above zero.
- **Validity:** a detected landmark also meets the default confidence threshold **0.3** (`hand_valid`). This threshold is a configurable preprocessing choice, not a validated optimum.
- **Repair:** internal gaps of at most **3 consecutive frames** are linearly interpolated from valid observations on both sides. Longer gaps and leading/trailing gaps remain unavailable. Interpolated x/y values retain **confidence 0** and are marked with `hand_imputed=True`.
- **Normalization:** divide only x by the video's width and y by its height. Confidence is unchanged. Dimensions are read from each JSON when `--metadata-zip` is supplied; this option is recommended. Out-of-image coordinates are reported rather than silently clipped.
- **Frame indexing:** the final NPZ uses zero-based, continuous `frame_indices`; missing frame positions may have been inserted during repair. `frame_present` indicates whether a frame existed in the original annotations.

## 4. Final NPZ interface

Use files in **`Hand_Normalized/`** as the final manual-feature source. All shapes below refer to one video.

| NPZ key | Shape | Meaning |
|---|---|---|
| `hand_model_input_normalized` | `(T, 2, 21, 3)` | **Recommended hand input:** normalized x/y and unchanged confidence; unavailable landmarks are zero |
| `hand_input_available` | `(T, 2, 21)` | `True` when a landmark is valid **or** interpolated |
| `hand_imputed` | `(T, 2, 21)` | `True` when a landmark was filled by interpolation |
| `hand_valid` | `(T, 2, 21)` | `True` for an originally observed, sufficiently confident landmark |
| `hand_detected` | `(T, 2, 21)` | `True` for an originally detected landmark, even if confidence is low |
| `hand_model_input` | `(T, 2, 21, 3)` | Repaired model input in **pixel coordinates** |
| `hand_keypoints` | `(T, 2, 21, 3)` | Original observed coordinates, with empty rows inserted for entirely absent frames |
| `frame_indices` | `(T,)` | Continuous zero-based frame positions |
| `source_frame_indices` | `(T,)` | One-based frame positions corresponding to the repaired timeline |
| `timestamps_ms` | `(T,)` | Time in milliseconds, calculated from frame indices and FPS |
| `frame_present` | `(T,)` | `True` if the source annotations contained that frame |
| `fps` | scalar | Video frame rate |
| `video_id` | scalar string | Video identifier, used to match face features and labels |
| `korean_text` | scalar string | Target Korean sentence |
| `signer_id` | scalar string | Signer identifier for split validation |
| `gloss` | scalar string | Sign-language gloss annotation |
| `normalization_width`, `normalization_height` | scalar integers | Image dimensions used for normalization |

**Mask distinction:** `hand_input_available` describes **landmarks**, `frame_present` describes **source frames**, and the batch loader's `padding_mask` describes **artificially added time steps**. These masks are not interchangeable. A frame can exist in the repaired timeline while `frame_present=False`.

## 5. Reading one video

```python
import numpy as np

path = "Hand_Normalized/SXPAKOKS220760950.npz"
with np.load(path, allow_pickle=False) as data:
    hands = data["hand_model_input_normalized"].astype(np.float32)
    available = data["hand_input_available"].astype(bool)
    imputed = data["hand_imputed"].astype(bool)
    frame_indices = data["frame_indices"]
    video_id = str(data["video_id"].item())
    target = str(data["korean_text"].item())

T = hands.shape[0]
X_hand = hands.reshape(T, 126)   # 2 hands * 21 landmarks * 3 values
print(video_id, X_hand.shape, available.shape, target)
```

The hand representation contains **126 values/frame**, with **x, y, confidence** for each landmark. It is not a 3D hand-position representation.

## 6. Loading variable-length mini-batches

From the repository root:

```python
from pathlib import Path
from features.manual.hand_batch_loader import load_hand_sample, collate_hand_batch

files = sorted(Path("Hand_Normalized").glob("*.npz"))[:3]
samples = [load_hand_sample(path) for path in files]
batch = collate_hand_batch(samples)

print(batch["features"].shape)           # (B, max_T, 126)
print(batch["padding_mask"].shape)       # (B, max_T)
print(batch["landmark_available"].shape) # (B, max_T, 2, 21)
print(batch["lengths"])                  # original sequence lengths
```

Batch outputs:

| Batch key | Shape | Meaning |
|---|---|---|
| `features` | `(B, max_T, 126)` | Zero-padded hand input |
| `lengths` | `(B,)` | Unpadded sequence lengths |
| `padding_mask` | `(B, max_T)` | **`True` = artificial padding**; exclude these steps from model attention |
| `sequence_mask` | `(B, max_T)` | **`True` = position within the NPZ timeline** (`~padding_mask`) |
| `frame_present` | `(B, max_T)` | Original annotation frame availability |
| `landmark_available` | `(B, max_T, 2, 21)` | Per-landmark usable-value mask |
| `landmark_imputed` | `(B, max_T, 2, 21)` | Per-landmark interpolation mask |
| `video_ids`, `korean_texts` | length-`B` lists | Identifiers and target sentences |

**The loader does not modify or create NPZ files.** It pads each mini-batch to its own longest sequence. The downstream translation model is responsible for consuming the masks correctly.

## 7. Reproducing the pipeline (PowerShell)

Requires **Python 3.9+ and NumPy** (`python -m pip install numpy`). Run these commands **from the Git repository root**. Adjust the paths if the data is stored elsewhere.

```powershell
$data = "C:\Users\poano\Desktop\메추라기"
$zip = Join-Path $data "NIKL_Sign Language Parallel Corpus 2022_sp_10.zip"
$raw = Join-Path $data "Hand"
$clean = Join-Path $data "Hand_Clean"
$final = Join-Path $data "Hand_Normalized"

python features/manual/nikl_hand_pipeline.py $zip $raw
python features/manual/repair_hand_landmarks.py $raw $clean --max-gap 3
python features/manual/normalize_hand_landmarks.py $clean $final --metadata-zip $zip
python features/manual/validate_hand_npz.py $final --expected-count 2905 --report (Join-Path $data "hand_validation_report.csv")
python features/manual/hand_batch_loader.py $final --batch-size 16
```

For a small trial, add `--limit 3` to the appropriate script. Keep intermediate folders separate to preserve the original data.

Reports generated by the scripts include `manifest.csv`, `quality_report.csv`, `normalization_report.csv`, and `hand_validation_report.csv`.

## 8. Dataset split and team integration

The **`sp_10`** signer-independent split is provided in `split_manifest.csv` (one row per video, with a `split` column):

| Split | Videos | Signers |
|---|---:|---|
| Train | 2,058 | YJ, J, MK, LSH |
| Validation | 476 | SJ, MY |
| Test | 371 | PHS, JHJ |

Join features to splits using **`video_id`**, not file ordering. The batch loader itself **does not** apply this split; the training data loader must filter video IDs using the CSV.

For multimodal integration, join manual and facial features using **matching `video_id` and frame indices/timestamps**. Do not assume equal array lengths mean perfect synchronization. The current manual loader **does not perform facial extraction, cross-modal alignment, or translation training**.

## 9. Limitations and remaining integration decisions

- This is a NIKL-2022-specific **133-landmark JSON** parser, not a parser for every sign-language dataset.
- Coordinates are image-size normalized, not centered on the body or transformed into a signer-invariant coordinate system.
- The confidence threshold (0.3) and maximum interpolation gap (3 frames) are configurable defaults.
- Sequence/NPZ consistency checks do **not independently verify the full MP4 frame count**; that check belongs to multimodal integration.
- Adding **body/pose features** is optional and must be agreed with the model team if needed.
- New ZIP subsets require rechecking video IDs, signer distribution, and the train/validation/test split; do not extend the fixed `sp_10` split blindly.
- Share dataset-derived NPZ files only through storage and access methods permitted by the corpus license; keep large datasets outside Git.

**Main hand interface for Person 3:** `hand_model_input_normalized`, `hand_input_available`, `hand_imputed`, `frame_indices`, `video_id`, `korean_text`, plus the shared `split_manifest.csv`.
