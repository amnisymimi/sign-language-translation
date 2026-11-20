# Week 2 Progress Report
**Role:** Person 1 – Dataset Preparation and Hand Feature Extraction

## 1. Dataset Preparation

During Week 2, we switched our dataset to the **NIKL Korean Sign Language Parallel Corpus 2022**, which provides Korean Sign Language video data with corresponding Korean sentence annotations.

We downloaded a subset of the dataset and analyzed its JSON annotation files. Instead of processing all the raw videos, we extracted metadata directly from the JSON files to reduce unnecessary storage and processing costs.

From the selected dataset subset, we identified **2,905 video samples and 8 unique signers**. We also extracted video IDs, signer IDs, Korean sentence labels, and frame rate information.

## 2. Hand Feature Extraction Pipeline

We developed a Python preprocessing pipeline named `nikl_hand_pipeline.py`.

This program automatically reads JSON annotation files and extracts hand landmark data. Each frame contains 21 landmarks for the left hand and 21 landmarks for the right hand.

The extracted features are stored as NumPy arrays with the following shape:

`(T, 2, 21, 3)`

Here, T represents the number of frames, 2 represents both hands, 21 represents the number of landmarks per hand, and 3 represents the x-coordinate, y-coordinate, and confidence score.

The pipeline also preserves frame indices, timestamps, and validity masks. The processed data is saved in compressed `.npz` files.

We successfully tested the pipeline on **three different JSON samples** to verify that the same code could process multiple videos.

## 3. Handling Missing and Undetected Landmarks

We implemented an additional preprocessing program named `repair_hand_landmarks.py` to handle missing or low-confidence landmarks.

First, the program identifies unreliable landmarks using detection and confidence masks.

For short missing segments of up to three consecutive frames, it applies **linear interpolation** using the surrounding valid landmark coordinates.

For longer missing segments, the program preserves the missing information through masks rather than generating unreliable coordinates.

The original landmark data is preserved separately, and the program generates quality reports to summarize the preprocessing results.

## 4. Train, Validation, and Test Split

We also investigated how to divide the dataset for model training and evaluation.

To reduce data leakage between training and evaluation, we used a **signer-independent splitting strategy**, ensuring that the same signer does not appear in multiple subsets.

The 2,905 samples were divided as follows:

| Dataset | Number of Samples | Percentage |
|---|---:|---:|
| Training | 2,058 | 70.8% |
| Validation | 476 | 16.4% |
| Test | 371 | 12.8% |
| **Total** | **2,905** | **100%** |

The split information was saved in CSV files so that all team members could use the same dataset partition.

## 5. Results and Next Steps

By the end of Week 2, we had implemented the main hand-feature preprocessing components, including landmark extraction, validity masking, missing landmark handling, and dataset splitting.

The Python scripts were uploaded to our team's GitHub repository under the `ink-dev` branch.

The preprocessing pipeline has been validated on three sample videos. Our next steps are to expand preprocessing to a larger dataset subset, verify data quality, and coordinate with the facial feature extraction pipeline for multimodal model training.