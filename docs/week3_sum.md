# Week 3: Temporal Alignment of Manual and Non-Manual Features

## 1. Overview

This week focuses on implementing a temporal alignment module to synchronize manual features (hand landmarks) and non-manual features (facial landmarks and head movements) extracted from Korean Sign Language (KSL) videos.

Since the two feature streams may have different sequence lengths or missing frames, a consistent synchronization strategy is required before they can be combined for downstream model training.

The objective is to produce synchronized feature sequences while preserving temporal information and tracking missing or invalid observations through alignment masks.

## 2. Objectives

The main objectives for Week 3 are:

- Study temporal alignment between manual and non-manual features.
- Define a synchronization strategy.
- Implement temporal feature encoding.
- Handle different sequence lengths.
- Implement alignment masks.
- Test temporal alignment using sample sequences.
- Validate synchronized feature outputs.

## 3. Temporal Synchronization Strategy

### 3.1 Frame-Based Alignment

The module uses frame indices as the primary reference for synchronization.

Each manual and non-manual feature sequence contains frame-level information. Features with matching frame indices are aligned into the same temporal position.

The alignment process follows these steps:

1. Load the manual and non-manual feature files.
2. Retrieve their corresponding frame indices.
3. Match features using frame indices.
4. Check timestamps for temporal consistency when available.
5. Combine the aligned features into a unified sequence.

Frame indices are preferred over timestamps because they provide a direct reference to the original video frames.

### 3.2 Handling Different Sequence Lengths

Manual and non-manual feature sequences may contain different numbers of frames due to missing detections or differences during feature extraction.

To handle this, the module uses the union of frame indices from both streams.

This ensures that frames available in either stream are preserved during alignment.

For missing observations:

- Missing manual features are filled with zeros.
- Missing facial features are filled with NaN values.
- Corresponding masks indicate whether the features are available.

No facial feature interpolation is performed in this stage to avoid introducing artificial facial movements.

## 4. Feature Representation

After alignment, the features are represented as frame-level vectors.

| Feature Stream | Original Representation | Flattened Dimension |
|---|---|---:|
| Manual features | `(T, 2, 21, 3)` | 126 |
| Facial features | `(T, 29)` | 29 |
| Combined features | Manual + Facial | 155 |

The manual features contain two hands, each represented by 21 landmarks with three coordinates (x, y, z).

The facial features contain 29 extracted facial measurements.

The combined feature representation is therefore:

`X_combined = [X_manual, X_face]`

Resulting in a feature dimension of 155 per frame.

## 5. Temporal Feature Encoding

To preserve temporal information, sinusoidal positional encoding is implemented separately from the combined feature representation.

The positional encoding provides information about the position of each frame in the sequence.

The encoding dimension is 16:

`temporal_encoding.shape = (T, 16)`

Keeping positional encoding separate allows the model to use temporal information without mixing it directly into the original extracted features.

## 6. Alignment Masks

Alignment masks are implemented to identify valid, missing, and imputed observations.

The module includes the following masks:

| Mask | Description |
|---|---|
| `hand_joint_observed_mask` | Identifies observed hand joints. |
| `hand_joint_imputed_mask` | Identifies imputed hand joints. |
| `hand_joint_available_mask` | Identifies available hand joints. |
| `hand_feature_mask` | Identifies valid manual feature values. |
| `face_feature_mask` | Identifies valid facial feature values. |
| `face_mask` | Indicates whether a face was detected. |
| `head_rate_valid_mask` | Indicates valid head movement rate observations. |
| `manual_frame_present_mask` | Indicates whether a manual feature frame exists. |
| `face_frame_present_mask` | Indicates whether a facial feature frame exists. |
| `manual_frame_valid_mask` | Indicates whether the manual frame is valid. |
| `alignment_mask` | Indicates whether the aligned frame contains valid observations. |

These masks allow downstream models to distinguish between actual observations and missing data.

## 7. Implementation

The temporal alignment module is implemented in:

`src/temporal_alignment.py`

The module is responsible for:

1. Loading manual and non-manual NPZ feature files.
2. Checking video IDs and frame indices.
3. Aligning feature sequences using frame indices.
4. Handling missing frames.
5. Flattening manual landmark features.
6. Combining manual and facial features.
7. Generating temporal positional encodings.
8. Creating alignment masks.
9. Validating the output structure.
10. Saving aligned feature files and validation reports.

## 8. Synthetic Testing

A synthetic test is used to verify the temporal alignment logic before integrating the actual extracted dataset.

The test checks whether:

- Manual and facial sequences can be aligned.
- Different sequence lengths are handled.
- Missing frames are represented correctly.
- Feature dimensions are consistent.
- Alignment masks are generated.
- The output sequence maintains the expected frame ordering.

The synthetic test passed, indicating that the basic alignment logic works as expected.

However, synthetic testing does not replace validation using the actual NIKL dataset features.

## 9. Output Files

The module is designed to generate the following outputs:

| Output File | Description |
|---|---|
| `aligned_features.npz` | Contains synchronized manual and facial feature sequences, temporal encoding, frame indices, and alignment masks. |
| `alignment_validation_report.json` | Contains structural validation results and information about the aligned sequences. |

These outputs will be used in the next stages of the project.

## 10. Validation Scope and Limitations

The current implementation has been checked using synthetic feature sequences.

Real-data integration still needs to be completed using the matching manual and non-manual NPZ files from the same video.

The following checks remain necessary:

- Confirm that both NPZ files correspond to the same video.
- Verify that their feature structures match the expected input format.
- Check frame-index consistency.
- Confirm that the combined feature dimensions are correct.
- Inspect missing-frame and alignment-mask statistics.
- Validate the saved output using actual extracted features.

Therefore, the module's basic alignment logic has been tested, but full validation on the actual dataset remains pending.

## 11. Week 3 Deliverables

| Deliverable | Status |
|---|---|
| Temporal alignment Python module | Implemented |
| Synchronization strategy | Defined |
| Different sequence length handling | Implemented |
| Alignment masks | Implemented |
| Temporal positional encoding | Implemented |
| Synthetic testing | Passed |
| Real-data integration | Pending |
| Actual aligned feature validation | Pending |

## 12. Summary

During Week 3, a temporal alignment module was developed to synchronize manual and non-manual features for KSL translation.

The module uses frame-based alignment, handles different sequence lengths, preserves missing-frame information through alignment masks, and generates separate sinusoidal positional encodings.

Synthetic testing confirmed that the basic alignment logic works as expected. The next step is to integrate the module with the actual manual and facial NPZ files from the NIKL dataset and validate the synchronized outputs.

This module establishes the foundation for combining manual and non-manual feature streams in the subsequent model development stage.
