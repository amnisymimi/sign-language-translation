# Week 4 — Integrated KSL Dataset and Loader

## Goal and scope

This folder validates and loads **aligned manual hand (126-D) + facial (29-D) features** for the NIKL Korean Sign Language translation project. The combined pre-attention input is **155 dimensions per frame**. This folder does not train a translation or cross-attention model, and it does not modify source NPZ files.

The official team **Big Split x4** contains 11,213 labeled clips from NIKL `sp_7`–`sp_10`:

| Split | Clips | Signers |
|---|---:|---|
| Train | 8,993 | J, JHJ, LSH, PHS, YJ |
| Validation / dev | 1,004 | MK, MY |
| Test | 1,216 | SJ |

The split was designed to isolate **signers, conversations (slots), and sentences**. Do not reassign samples. Only compare model results evaluated on the **same** split. Fit vocabularies and statistics on the training split only, and reserve the test set for final evaluation.

## Files

| File | Purpose |
|---|---|
| `validate_week4_integrated.py` | Check Big Split JSONLs, leakage, label matching, and individual aligned-NPZ structure; write verified manifests |
| `audit_integrated_quality.py` | Full per-NPZ audit of finite features, masks, frame coverage and coordinate scales; write CSV and JSON reports |
| `integrated_dataset_loader.py` | Load a verified NPZ and its Korean label; optionally source normalized hands by original frame ID; create padded NumPy batches |
| `test_integrated_batch.py` | Check different-length batching and padding (synthetic test) and optionally load all provided genuine NPZs |
| `README.md` | This interface and instructions |

**Dependencies:** Python 3.10+ and NumPy (`pip install numpy`). No PyTorch is required to validate data or batch it with NumPy.

## Data flow

```text
Person 1 hand extraction → repair → trim-to-signing → normalize hand coordinates
Person 2 facial feature extraction ───────────────→ trim face to matching ORIGINAL frame indices
                                                    ↓
             aligned <video_id>.npz (hand/face + frame/masks)
                                                    +
                    team Big Split x4 train/val/test JSONL files
                                                    ↓
                validate_week4_integrated.py → verified manifest
                                                    ↓
                   audit_integrated_quality.py
                                                    ↓
                   integrated_dataset_loader.py
                                                    ↓
                 padded batches for Person 3's model
```

**Important:** Person 3's `trim_face_to_hand.py` was described as *planned* when this interface was written. Do not claim the complete multi-part pipeline is validated until trimmed face NPZs and final aligned NPZs are available.

## Aligned NPZ interface

For a video with `T` frames, the reference Person 2 aligned NPZ includes:

| NPZ key | Shape | Meaning |
|---|---|---|
| `video_id` | scalar | Matches JSONL `sample_id` |
| `frame_indices` | `(T,)` | **Original zero-based frame numbers**, not reset after trimming |
| `timestamps_ms` | `(T,)` | Frame times in milliseconds |
| `X_manual_hand` | `(T, 126)` | Two hands × 21 joints × `(x, y, confidence)`; may still be **pixel scale** in legacy aligned NPZs |
| `X_face_normalized` | `(T, 29)` | Facial features; missing values may contain NaN with false masks |
| `X_aligned` | `(T, 155)` | Concatenation of hand + face before attention |
| `hand_feature_mask` | `(T, 126)` | Hand-feature availability |
| `face_feature_mask` | `(T, 29)` | Per-face-feature availability |
| `face_mask` | `(T,)` | Face detected on this frame |
| `alignment_mask` | `(T,)` | Both hand and face valid on the original frame |
| `manual_frame_present_mask` | `(T,)` | Manual stream has the original frame |
| `face_frame_present_mask` | `(T,)` | Face stream has the original frame |
| `manual_frame_valid_mask` | `(T,)` | Valid manual frame |
| `hand_joint_available_mask` | `(T, 42)` | Per-hand-landmark availability |
| `temporal_encoding` | `(T, 16)` | Optional 16-D temporal encoding |
| `head_rate_valid_mask` | `(T,)` | Optional validity for head-rotation-rate features |
| `face_feature_names` | `(29,)` | Optional names; identify `_rate` feature columns |

The loader preserves original frame indices. It does **not** require the first frame to be zero or consecutive indices after trimming. An earlier temporal alignment script uses a **union** of hand/face indices; this could restore frames removed by hand trimming if the face stream was not correspondingly trimmed. Use `--require-matched-frames` in the quality audit to enforce equivalent stream coverage for final trimmed samples.

## Loader output

`load_integrated_sample(record)` returns one video containing:

- `features`: `(T, 155)` float32; model-ready **finite** numbers. Unavailable face values are converted to zero **only in memory** while retaining feature masks. Invalid hand values are also zeroed.
- `feature_mask`: `(T, 155)` boolean; combines hand availability and face feature availability, gated by `face_mask`; head `_rate` features are gated by `head_rate_valid_mask` if available.
- `hand_feature_mask`: `(T, 126)` boolean.
- `face_feature_mask`: `(T, 29)` boolean.
- `alignment_mask`: `(T,)` boolean; **not** a padding mask.
- `frame_indices`: `(T,)` original zero-based indices.
- `timestamps_ms`: `(T,)` float64.
- `temporal_encoding`: `(T, 16)` float32.
- `video_id`, `text` (Korean translation target), `split`, `signer_id`.

`collate_integrated_batch(samples)` returns:

| Key | Shape | Semantics |
|---|---|---|
| `features` | `(B, max_T, 155)` | Zero padded after original sequence length |
| `feature_mask` | `(B, max_T, 155)` | False on invalid features **and padded frames** |
| `hand_feature_mask` | `(B, max_T, 126)` | Hand feature validity |
| `face_feature_mask` | `(B, max_T, 29)` | Facial feature validity |
| `padding_mask` | `(B, max_T)` | **True only for artificial padding** |
| `sequence_mask` | `(B, max_T)` | Logical negation of `padding_mask` |
| `alignment_mask` | `(B, max_T)` | Jointly valid hand + face, false in padding |
| `frame_indices` | `(B, max_T)` | Original indices; **-1** on padding |
| `timestamps_ms` | `(B, max_T)` | Original times; **-1** on padding |
| `temporal_encoding` | `(B, max_T, 16)` | Zero on padding |
| `lengths` | `(B,)` | Non-padded video lengths |
| `texts`, `video_ids`, `splits`, `signer_ids` | lists of length `B` | Label and metadata |

**Never confuse** `padding_mask=True` (made up by the batch loader) with an unavailable hand joint, absent face, or unaligned source frame.

## Coordinate normalization rule

Person 1's normalized hand NPZ contains `hand_model_input_normalized` with `x/width`, `y/height`, and **unchanged confidence**, shape `(T_original,2,21,3)`. Original aligned NPZs may still store unnormalized pixel coordinates in `X_manual_hand`.

The integrated loader uses the following safety policy:

1. **Default strict mode** refuses pixel-scale hand inputs rather than silently mixing coordinate scales.
2. Supply `--normalized-hand-root <path>` (repeat this flag for parts) to replace hand coordinates from actual Person 1 normalized NPZs of the same video ID. Matching uses **original `frame_indices`**, so a 33-frame trimmed aligned clip can draw exactly those 33 frames from a longer untrimmed normalized source. Availability masks must agree or the loader fails.
3. `--allow-pixel-hand` is **only for structural smoke tests**, not final training. It does not normalize anything. To use final model inputs, normalize the relevant NIKL parts first or regenerate aligned NPZs with normalized hands.

The scale check is heuristic; authentic normalization provenance and matching NPZ metadata remain the preferred verification. Never assume fixed video dimensions across all parts without confirming JSON metadata.

## Workflow: Windows PowerShell

Place these five small files in `features/integrated/`. Keep dataset NPZ files **out of Git**.

Set variables (edit the locations if different):

```powershell
$repo = "C:\Users\poano\Desktop\행복한 조별과제\sign-language-translation"
$data = "C:\Users\poano\Desktop\메추라기"
$py = "$repo\features\integrated"
```

**1. Fixed-split/label validation** (all 11,213 metadata rows). Point `--aligned-root` at every currently available aligned directory, e.g. Person 2's `align_sp8`. Multiple `--aligned-root` flags are supported.

```powershell
python "$py\validate_week4_integrated.py" --train "$data\BigSplit\train_x4.jsonl" --val "$data\BigSplit\val.jsonl" --test "$data\BigSplit\test.jsonl" --aligned-root "$data\align_sp8" --out "$data\Week4_Validation"
```

Output: `validation_report.json`, `split_label_manifest.jsonl`, `available_integrated_manifest.jsonl`. The **available** manifest only includes NPZs that exist and pass basic structural checks. A PASS does **not** imply that all 11,213 NPZs are available; inspect `aligned_npz_verified` and `aligned_npz_missing`. Once all expected NPZs exist, add `--require-all-aligned` for a coverage gate.

**2. Quality audit**. For the **one legacy pixel-scale sample**, only use this smoke command:

```powershell
python "$py\audit_integrated_quality.py" --manifest "$data\Week4_Validation\available_integrated_manifest.jsonl" --limit 1 --allow-pixel-hand --out "$data\Week4_Quality"
```

Output: `integrated_quality.csv`, `quality_summary.json`, `quality_failures.json`. With actual normalized-hand NPZs for all matching parts, remove `--allow-pixel-hand` and specify their locations; use `--require-matched-frames` when the trimmed face data is ready:

```powershell
python "$py\audit_integrated_quality.py" --manifest "$data\Week4_Validation\available_integrated_manifest.jsonl" --normalized-hand-root "$data\Hand_Normalized" --require-matched-frames --out "$data\Week4_Quality"
```

The example `Hand_Normalized` currently holds only `sp_10` in Person 1's earlier workflow. For `sp_7`–`sp_9`, obtain the correctly normalized hand files or regenerate aligned files with normalized hands. A strict audit of legacy sp_8 pixel data without normalized source **is expected to fail**; that is deliberate.

**3. Loader and batched training interface**:

```powershell
python "$py\integrated_dataset_loader.py" --manifest "$data\Week4_Validation\available_integrated_manifest.jsonl" --batch-size 16 --limit 3 --allow-pixel-hand
```

For actual training, remove `--allow-pixel-hand` and supply matching normalized-hand roots if needed.

**4. Batch/padding tests** (first test uses synthetic variable-length fixtures):

```powershell
python "$py\test_integrated_batch.py"
python "$py\test_integrated_batch.py" --manifest "$data\Week4_Validation\available_integrated_manifest.jsonl" --batch-size 16 --allow-pixel-hand
```

When multiple genuine different-length NPZs are available, the second command also tests *real* multi-video padding. Synthetic tests verify the padding implementation but do not establish that the complete corpus is correct.

## Python use

```python
from integrated_dataset_loader import (
    read_manifest, index_normalized_hands, batched_samples,
)

records = read_manifest(".../available_integrated_manifest.jsonl", split="train")
normalized = index_normalized_hands([".../Hand_Normalized"])
for batch in batched_samples(records, batch_size=16, normalized_hands=normalized):
    x = batch["features"]           # float32, (B, max_T, 155)
    pad = batch["padding_mask"]      # bool, True means padding
    valid = batch["feature_mask"]    # bool, per-feature validity
    labels = batch["texts"]          # Korean target strings
    # Feed to the model/tokenizer in Person 3's training pipeline.
```

No tokenizer, decoder vocabulary, or trained cross-attention module is supplied here. Person 2's reported 128-D fusion output was from an **untrained** module and is not the same as this 155-D source feature input.

## Validation and current coverage

Local inspection used the supplied `SXPAKOKS220760930.npz` sample from `sp_8`:

- 33 original frames, indices 26–58, `(33,126)` hand + `(33,29)` face → `(33,155)` aligned input.
- A matching Big Split x4 train label exists: `그래요 알겠어요`.
- Frame/mask structural checks and the new NumPy loader passed in **smoke-test mode**.
- The aligned sample **still contains pixel-scale hand coordinates**, so it is **not** cleared as final normalized model input.
- Synthetic fixture tests passed variable-length padding with lengths 7 and 3. Only **one genuine aligned sample** was locally available for this verification; full-dataset availability, final coordinate normalization, and real multi-video batching **remain to be verified**.

## Outstanding integration dependency

Person 3's planned `trim_face_to_hand.py` must bring the face stream to the exact original frames retained by hand trimming. Person 2's aligned output for every intended clip must then be rechecked with the fixed split, normalized hand coordinates, quality audit, and batch loader. **Do not commit NPZs, raw dataset ZIPs, or private absolute-path manifests to GitHub.**
