# Week 3 Report — Temporal Alignment of Manual and Non-Manual Features

## 1. Overview

The objective of Week 3 was to implement and validate temporal alignment between the manual hand features and non-manual facial features extracted from the Korean Sign Language (KSL) videos.

The two feature streams are extracted separately and may not always contain exactly the same frame records. Before they can be combined for downstream multimodal modelling, their features must be placed on a shared timeline. The alignment process uses frame indices as the primary matching key and timestamps as a synchronization check.

This week focused on:

- Reviewing the temporal-alignment implementation.
- Checking that the facial-feature loader matches the actual facial NPZ file schema.
- Testing alignment with synthetic data.
- Running alignment on a real video.
- Validating the resulting aligned feature file, masks, and timestamps.
- Documenting preprocessing considerations for the downstream fusion model.

**Current status:** The alignment implementation passed the synthetic test and the first real-video validation. The real-data result documented in this report is for one sample video only. Dataset-wide alignment across all 2,905 videos has not yet been established.

## 2. Alignment Objective

The manual and non-manual streams must correspond to the same sequence of video frames so that the model can learn relationships between hand movements and facial/head movements over time.

For each video, the alignment procedure creates a shared sequence of frame indices. At each aligned time step, it combines:

- **Manual hand features:** 126 dimensions
- **Facial/non-manual features:** 29 dimensions
- **Combined feature vector:** 155 dimensions
- **Temporal encoding:** 16 dimensions, stored separately from the combined feature vector

The combined feature vector is formed by concatenating the manual and facial feature vectors:

\[
X_{\text{aligned}} = [X_{\text{manual}} \; || \; X_{\text{face}}]
\]

where `||` denotes feature-wise concatenation along the feature dimension.

The temporal encoding is retained as a separate array. It is not included in the 155-dimensional `X_aligned` matrix in the validated sample.

## 3. Input Data and Feature Representation

### 3.1 Manual Feature Stream

The manual stream contains 126 hand-feature dimensions per frame. The alignment output also stores masks that distinguish observed, imputed, and available hand joints.

| Array | Shape | Purpose |
|---|---|---|
| `X_manual_hand` | `(195, 126)` | Manual hand features on the aligned timeline |
| `hand_joint_observed_mask` | `(195, 42)` | Indicates joints with observed values |
| `hand_joint_imputed_mask` | `(195, 42)` | Indicates joints with imputed values |
| `hand_joint_available_mask` | `(195, 42)` | Indicates joints available after observed/imputed handling |
| `hand_feature_mask` | `(195, 126)` | Feature-level validity information for manual features |
| `manual_frame_present_mask` | `(195,)` | Indicates whether a manual-stream frame is present |
| `manual_frame_valid_mask` | `(195,)` | Indicates whether the manual frame is valid |

The validation checked that the available-joint mask was consistent with the observed and imputed masks:

`hand_joint_available_mask == hand_joint_observed_mask OR hand_joint_imputed_mask`

### 3.2 Facial/Non-Manual Feature Stream

The facial feature representation contains 29 dimensions per frame:

| Feature Group | Number of Dimensions | Description |
|---|---:|---|
| Blendshape scores | 18 | Scores representing facial movements such as eyebrow, eye, and mouth movements |
| Geometric features | 5 | Selected geometric measurements around the eyebrows and mouth |
| Head-pose angles | 3 | Head orientation represented by pitch, yaw, and roll |
| Angular-rate features | 3 | Frame-to-frame changes in pitch, yaw, and roll |
| **Total** | **29** | |

The facial arrays used or preserved by the alignment output include:

- `X_face_normalized`
- `face_feature_mask`
- `face_mask`
- `face_frame_present_mask`
- `head_rate_valid_mask`
- `face_feature_names`

The facial feature-level mask is important because a frame can contain a detected face while a particular feature is unavailable. These are different kinds of validity information and should not be treated as interchangeable.

### 3.3 Facial NPZ Schema Compatibility

During the first real-data attempt, the alignment loader reported that the facial NPZ file was missing the keys `frame_index` and `face_mask`.

Inspection of the actual facial extraction output showed that the corresponding keys were named:

- `frame_indices` rather than `frame_index`
- `face_detected` rather than `face_mask`

The loader was therefore updated to accept the actual extraction schema while retaining compatibility with the earlier names. The corrected loader uses `frame_indices` and `face_detected` when those keys are present and maps them to the internal alignment representation.

This was a schema-compatibility correction. It did not require changing the facial feature extraction output itself.

## 4. Alignment Method

### 4.1 Frame-Index Matching

The alignment procedure uses an exact, zero-based frame-index join as its primary synchronization method.

For each video:

1. Load the manual feature sequence and its frame indices.
2. Load the facial feature sequence and its frame indices.
3. Construct the shared frame timeline.
4. Match manual and facial records using their frame indices.
5. Preserve the corresponding features and validity masks on the shared timeline.
6. Record frames that are present in only one stream, if any.
7. Verify synchronization using timestamps.

Using frame indices as the primary key avoids relying on floating-point timestamp equality for matching. Timestamps are still checked to detect possible synchronization inconsistencies.

### 4.2 Missing Frames and Masks

The alignment process preserves the shared timeline and records whether each stream is present at each frame. It also retains validity information at different levels:

- Stream/frame presence
- Manual-frame validity
- Face detection validity
- Hand-joint observed, imputed, and available status
- Facial feature-level validity

This distinction matters because a frame may be present in both streams while an individual feature is unavailable. The masks allow downstream modelling to distinguish missing or invalid values from valid measurements.

### 4.3 Timestamp Verification

For matched frames, the timestamps from the two streams are compared. The maximum and mean absolute timestamp differences are recorded in the validation report.

The timestamp comparison acts as a verification step; frame indices remain the primary matching key.

## 5. Tests Performed

### 5.1 Synthetic Alignment Test

A synthetic test was used to check the alignment behaviour when the two streams did not contain exactly the same frame indices.

The test used:

- Manual frame indices: `[0, 1, 2, 3, 4]`
- Facial frame indices: `[0, 1, 3, 4]`

The expected shared timeline was:

`[0, 1, 2, 3, 4]`

The test passed. The frame missing from the facial stream remained represented on the shared timeline, and the corresponding missing-stream information was handled through the masks rather than silently removing the time step.

The synthetic output had a combined feature shape of `(5, 155)`. This confirmed the basic timeline and concatenation behaviour for the test case.

### 5.2 Real-Video Alignment Test

After correcting the facial NPZ key compatibility, the alignment process was run on the sample video:

`SXPAKOKS220760950`

The validation report and `aligned_features.npz` were inspected independently.

#### Real-Video Validation Summary

| Item | Result |
|---|---:|
| Video ID | `SXPAKOKS220760950` |
| FPS | 30.0 |
| Aligned frames | 195 |
| First frame index | 0 |
| Last frame index | 194 |
| Manual feature shape | `(195, 126)` |
| Facial feature shape | `(195, 29)` |
| Combined feature shape | `(195, 155)` |
| Temporal encoding shape | `(195, 16)` |
| Manual-only frames | 0 |
| Face-only frames | 0 |
| Jointly valid frames | 195 |
| Jointly valid ratio | 1.0 (100%) |
| Face-valid frames | 195 |
| Head-rate-valid frames | 194 |
| Observed hand-joint count | 7,584 |
| Imputed hand-joint count | 225 |
| Available hand-joint count | 7,809 |
| Missing facial feature values | 3 |
| Maximum absolute timestamp difference | 0.667 ms (approximately) |
| Mean absolute timestamp difference | 0.333 ms (approximately) |
| Synchronization method | Exact zero-based frame-index join; timestamp verification |

The output contained the following principal arrays:

| Array | Shape |
|---|---:|
| `frame_indices` | `(195,)` |
| `timestamps_ms` | `(195,)` |
| `X_manual_hand` | `(195, 126)` |
| `X_face_normalized` | `(195, 29)` |
| `X_aligned` | `(195, 155)` |
| `temporal_encoding` | `(195, 16)` |
| `hand_joint_observed_mask` | `(195, 42)` |
| `hand_joint_imputed_mask` | `(195, 42)` |
| `hand_joint_available_mask` | `(195, 42)` |
| `hand_feature_mask` | `(195, 126)` |
| `face_feature_mask` | `(195, 29)` |
| `face_mask` | `(195,)` |
| `manual_frame_present_mask` | `(195,)` |
| `face_frame_present_mask` | `(195,)` |
| `manual_frame_valid_mask` | `(195,)` |
| `alignment_mask` | `(195,)` |
| `head_rate_valid_mask` | `(195,)` |

The output also preserved `face_feature_names`, `unmatched_manual_frame_indices`, and `unmatched_face_frame_indices`.

### 5.3 Multi-Video Synchronization Validation

To further evaluate the temporal alignment pipeline, validation was performed on five sample videos containing a total of 780 aligned frames.

The validation covered 11 checks per video, including required NPZ keys, feature dimensions, frame-index union, stream-presence masks, alignment masks, missing-frame handling, preservation of original hand and facial feature values, temporal encoding, and timestamp consistency.

All five videos passed all validation checks, resulting in 55 successful checks out of 55 (100%). Each video produced a 155-dimensional combined feature representation consisting of 126 manual hand features and 29 facial features. The 16-dimensional temporal encoding was stored separately.

No unmatched manual or facial frames were found in the five tested videos. All 780 frames were jointly valid, and the maximum timestamp difference between the two streams was approximately 0.667 ms, within the configured 1 ms tolerance.

Each video contained three expected NaN values in the first-frame head angular-rate features because no preceding frame was available for calculating angular velocity. These values were correctly preserved and represented through the corresponding validity masks.

These results demonstrate that the temporal alignment pipeline successfully synchronized the two feature streams for the five tested videos. Full-dataset validation across all 2,905 videos remains as a subsequent step.

## 6. Validation Checks and Results

The following checks were performed on the real-video alignment output.

| Validation Check | Result |
|---|---|
| Frame indices cover the expected sequence from 0 to 194 | Passed |
| Frame indices are consecutive | Passed |
| Manual feature matrix contains only finite values | Passed |
| Facial non-finite values are limited to the expected first-frame angular-rate entries | Passed |
| Facial feature mask matches the finite-value pattern | Passed |
| Combined features equal the concatenation of manual and facial features | Passed |
| All 195 manual frames are present | Passed |
| All 195 facial frames are present | Passed |
| Face is detected for all 195 frames | Passed |
| Alignment mask is consistent with manual-frame validity and face validity | Passed |
| Available hand-joint mask equals observed OR imputed mask | Passed |
| Head-rate validity mask marks the first frame invalid and the remaining 194 frames valid | Passed |
| Unmatched manual and facial frame-index arrays are empty | Passed |
| Timestamps are monotonic and have an approximately 30 FPS interval | Passed |

### 6.1 Expected First-Frame NaN Values

Three non-finite values were found in the facial feature matrix:

- `[0, 26]`
- `[0, 27]`
- `[0, 28]`

These correspond to the first-frame angular-rate features:

- `head_pitch_rate`
- `head_yaw_rate`
- `head_roll_rate`

The first frame has no preceding frame from which to calculate an angular rate. Therefore, these three NaN values are expected and do not by themselves indicate an extraction or alignment failure.

The `head_rate_valid_mask` correctly marks the first frame as invalid for angular-rate features and the remaining 194 frames as valid.

The original NaN values were preserved in the aligned output. This is intentional: the alignment stage retains the extracted values and their validity information rather than silently replacing missing values.

### 6.2 Frame-Level Validity Versus Feature-Level Validity

The validation report records 195 jointly valid frames and a jointly valid ratio of 1.0. This is a frame-level result: both streams are present and the frame-level validity conditions are satisfied for all 195 time steps.

It does **not** mean that every individual feature is available at every frame. In particular, the three first-frame angular-rate values are unavailable. The `face_feature_mask` and `head_rate_valid_mask` preserve this feature-specific information.

## 7. Output Files and Data Structure

The real-data alignment produced:

1. `aligned_features.npz` — aligned feature arrays, frame indices, timestamps, masks, feature names, temporal encoding, and unmatched-frame indices.
2. `alignment_validation_report.json` — a summary of the alignment dimensions, frame counts, validity statistics, timestamp differences, and synchronization method.

The aligned NPZ file contains the following keys:

```text
video_id
frame_indices
timestamps_ms
X_manual_hand
X_face_normalized
X_aligned
hand_joint_observed_mask
hand_joint_imputed_mask
hand_joint_available_mask
hand_feature_mask
face_feature_mask
face_mask
manual_frame_present_mask
face_frame_present_mask
manual_frame_valid_mask
alignment_mask
head_rate_valid_mask
temporal_encoding
face_feature_names
unmatched_manual_frame_indices
unmatched_face_frame_indices
```

Keeping the masks and feature names with the aligned data makes the output easier to validate and safer to use in downstream modelling.

## 8. Considerations for Downstream Modelling

The validated `X_aligned` matrix has shape `(195, 155)`, but it contains the three expected NaN values in the first frame's head angular-rate dimensions. It should therefore not be passed directly into a model that requires finite input values.

For downstream model preprocessing, the recommended handling is:

1. Replace non-finite feature values with zero in a model-input copy of the feature matrix.
2. Preserve the original feature-level masks, especially `face_feature_mask` and `head_rate_valid_mask`.
3. Use the masks to distinguish a zero used as a missing-value placeholder from a genuine zero-valued measurement.
4. Keep the original aligned NPZ values unchanged for traceability and validation.
5. Decide how the 16-dimensional `temporal_encoding` should be incorporated into the model. It is stored separately and is not part of the 155-dimensional `X_aligned` matrix.

The model-input preprocessing should be performed downstream, rather than modifying the original extraction or alignment data. This keeps the aligned output faithful to the extracted features and allows different modelling approaches to apply their own preprocessing.

## 9. Limitations and Current Scope

The results in this report establish that the alignment pipeline works for the synthetic test and the first inspected real video. They do not yet establish that all videos in the dataset have been aligned successfully.

The following work remains:

- Validate the alignment process on additional videos with different lengths and data conditions.
- Run the alignment process over the full dataset once sample validation is satisfactory.
- Aggregate the per-video validation reports.
- Check for failed videos, unmatched frames, unexpected missing values, and timestamp inconsistencies.
- Confirm that output dimensions and feature names are consistent across the dataset.
- Coordinate the downstream NaN handling, masks, and temporal-encoding usage with the modelling stage.

The current report should therefore be read as a **sample-level implementation and validation report**, not a full-dataset completion report.

## 10. Conclusion

## Conclusion

Week 3 successfully established and tested the temporal-alignment pipeline for integrating the manual hand stream and non-manual facial stream. Following the correction of the facial NPZ key-name mismatch, the alignment process successfully handled both synthetic data and real-video samples.

Multi-video validation was conducted on five videos, covering a total of 780 frames. All 55 validation checks passed, with no unmatched frames between the manual and facial streams. The maximum absolute timestamp difference was approximately 0.667 ms, within the 1 ms tolerance. The aligned outputs consistently contained 126 manual features, 29 facial features, and a 155-dimensional concatenated feature vector, while the 16-dimensional temporal encoding was stored separately.

The three NaN values in the first frame's angular-rate features were expected because calculating movement rates requires a preceding frame. These values were retained with validity masks to support explicit handling during downstream preprocessing.

Overall, the alignment implementation passed all validation checks performed on the five sample videos. However, this result does not yet establish that the entire dataset is ready for model training. The next step is to run the validation pipeline across the full dataset, investigate any potential inconsistencies, and confirm that all aligned outputs are reliable for large-scale model development.
