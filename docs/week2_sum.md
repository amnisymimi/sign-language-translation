# Week 2: Facial Feature Extraction

## 1. Objective

This week, we focused on implementing the facial feature extraction pipeline for the non-manual feature branch of our Korean Sign Language (KSL) translation project.

The objective was to extract facial expressions and head movements from signing videos and convert them into structured numerical features that can be integrated with manual features in the future.

## 2. Implementation

We developed the facial feature extraction pipeline using **OpenCV, MediaPipe Face Landmarker, NumPy, and Pandas**.

The implementation includes the following components:

| Component | Implementation |
|---|---|
| Facial landmarks | Extracted 478 facial landmarks with x, y, and z coordinates |
| Eyebrows | Extracted eyebrow movements using blendshape scores and geometric features |
| Eyes | Extracted blinking, widening, and squinting information |
| Mouth | Extracted mouth opening, width, and related blendshape features |
| Head movement | Estimated pitch, yaw, and roll angles |
| Temporal movement | Calculated frame-to-frame head angular changes and movement rates |

A total of **29 facial features per frame** are generated, consisting of:

- 18 selected facial blendshape features
- 5 geometric eyebrow and mouth features
- 3 head-pose angles (pitch, yaw, roll)
- 3 head angular rates

## 3. Facial Feature Extraction Pipeline

The implemented pipeline consists of the following stages:

1. **Video Input:** Load KSL signing videos and extract frames using OpenCV.
2. **Facial Landmark Detection:** Use MediaPipe Face Landmarker to detect 478 facial landmarks per frame.
3. **Blendshape Extraction:** Extract selected eyebrow, eye, and mouth blendshape scores.
4. **Geometric Feature Extraction:** Calculate normalized eyebrow and mouth measurements.
5. **Head Pose Estimation:** Extract pitch, yaw, and roll from facial transformation matrices.
6. **Temporal Feature Extraction:** Calculate head movement rates across consecutive frames.
7. **Normalization:** Apply fixed feature scales to prepare numerical features for model input.
8. **Missing-Value Handling:** Generate masks to identify missing or invalid facial and landmark information.
9. **Feature Export:** Save the extracted features in NumPy, CSV, and JSON formats.

## 4. Output Files

The pipeline generates the following files:

| Output File | Description |
|---|---|
| `X_face.npy` | Raw 29-dimensional facial feature sequence |
| `X_face_normalized.npy` | Normalized facial feature sequence |
| `landmarks.npy` | Extracted facial landmark coordinates |
| `face_mask.npy` | Indicates whether a face was detected in each frame |
| `landmark_valid_mask.npy` | Identifies valid facial landmarks |
| `head_pose_mask.npy` | Indicates valid head-pose information |
| `complete_facial_features.csv` | Complete facial feature data |
| `person2_frame_level_features.csv` | Frame-level features prepared for integration |
| `person2_feature_bundle.npz` | Feature bundle for the multimodal pipeline |
| `metadata.json` | Video and extraction metadata |
| `week2_validation_report.json` | Summary of pipeline validation results |

## 5. Validation and Testing

The pipeline includes validation checks to ensure that the extracted features are consistent and suitable for future integration.

The validation process checks:

- Whether the number of extracted frames matches the video.
- Whether frame indices and timestamps are correctly aligned.
- Whether the facial feature matrix has the expected 29 dimensions.
- Whether missing or invalid values are properly identified.
- Whether facial landmarks and head-pose information have valid masks.
- Whether the exported feature files have the expected shapes and formats.

The first sample execution confirmed that the pipeline could extract facial landmarks and generate the expected feature representation. The first frame has undefined head angular rates because there is no previous frame for comparison. This is identified using a validity mask rather than treating the missing values as actual measurements.

## 6. Current Implementation Status

| Task | Status |
|---|---|
| Implement facial landmark extraction | Completed |
| Extract eyebrow features | Completed |
| Extract eye features | Completed |
| Extract mouth features | Completed |
| Extract head-pose information | Completed |
| Calculate temporal head movement | Completed |
| Preserve frame indices and timestamps | Implemented |
| Normalize facial features | Implemented |
| Handle missing or invalid landmarks | Implemented |
| Generate facial feature sequences | Implemented |
| Export integration files | Implemented |
| Validate the latest notebook execution | Final execution check pending |

## 7. Future Work

The next steps are:

1. Run and verify the latest facial feature extraction notebook.
2. Test the pipeline on additional KSL signing videos.
3. Review facial landmark detection under different head positions and possible occlusions.
4. Align facial features with Person 1's manual feature sequences using frame indices and timestamps.
5. Integrate manual and non-manual features for multimodal sign language translation.

## 8. Expected Contribution

This week's work establishes the non-manual feature extraction pipeline for our KSL translation project.

By converting facial expressions, eyebrow movements, eye expressions, mouth shapes, and head movements into structured numerical sequences, the pipeline provides additional information beyond hand and body movements.

These extracted facial features will serve as the non-manual input branch of our proposed multimodal KSL translation framework.
