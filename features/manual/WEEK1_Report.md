# Week 1 Progress Report
**Role:** Person 1 – Dataset Investigation and Selection

## 1. Project Goal and Dataset Requirements

During Week 1, our main task was to investigate suitable datasets for our Korean Sign Language (KSL) translation project.

Our project aims to translate Korean Sign Language videos into natural Korean sentences using both manual features, such as hand movements, and non-manual features, such as facial expressions.

To achieve this goal, we needed a dataset that provides:

- Korean Sign Language videos with corresponding Korean sentence labels.
- Hand landmark information for extracting manual features.
- Facial or non-manual information for multimodal learning.
- Frame-level or timestamp information for temporal alignment.
- A consistent data structure suitable for automated preprocessing.

We mainly investigated two datasets: the **AI Hub Sign Language Video Dataset** and the **NIKL Korean–Korean Sign Language Parallel Corpus 2022**.

## 2. Investigation of the AI Hub Dataset

We initially explored the AI Hub Sign Language Video Dataset.

The dataset provides sign language videos, keypoint annotations, and linguistic annotations. It contains useful information for recognizing hand movements, body poses, and facial features.

We downloaded and inspected sample annotation files to understand their structure.

In the samples we examined, hand landmarks were stored in frame-level JSON files, while linguistic annotations were provided separately as morpheme-level JSON files.

We successfully identified hand landmark coordinates and developed a basic extraction procedure.

However, we encountered several practical difficulties.

First, the downloaded data was distributed across multiple compressed files, which required additional file preparation.

Second, the annotation files used different structures for keypoints and linguistic information, making preprocessing more complicated.

Most importantly, the files we initially examined did not provide an immediately accessible, clearly matched full Korean sentence label for each video. Additional annotation matching would have been required for our sentence-level translation task.

These limitations did not mean that the AI Hub dataset was unsuitable for sign language research. However, they made it less convenient for our specific preprocessing workflow.

## 3. Investigation of the NIKL Dataset

We also examined the **NIKL Korean–Korean Sign Language Parallel Corpus 2022**, published by the National Institute of Korean Language.

According to its documentation, the corpus contains approximately **120,295 Korean Sign Language video–annotation pairs**, with a total dataset size of approximately **585 GB**.

The dataset covers four major topics: medical services, civil administration, shopping, and tourism.

One important advantage is its annotation structure. Each video has a corresponding JSON annotation file containing multiple types of information.

For example, the JSON includes:

- `krlgg_sntenc.koreanText`: the corresponding Korean sentence.
- `sign_lang_sntenc`: the sign language gloss sequence.
- `sign_script`: sign gesture annotations and timestamps.
- `nms_script`: non-manual signal annotations.
- `landmarks`: frame-level keypoint data.
- `potogrf`: video metadata, including frame rate and signer information.

This structure provides several types of information required for our project within a single annotation file.

In particular, the explicit Korean sentence label makes it easier to construct training pairs for sentence-level translation.

## 4. Reasons for Selecting the NIKL Dataset

After comparing the available data structures and considering our project objectives, our team decided to use the NIKL dataset for subsequent preprocessing and model development.

The main reasons were as follows.

**1. Direct access to Korean sentence labels**

Our final model is expected to generate natural Korean sentences rather than only recognize individual signs.

The NIKL dataset provides explicit Korean sentence annotations, making it convenient to create video-to-text training pairs.

**2. Integrated manual and non-manual annotations**

Our project uses both hand movements and facial expressions.

The NIKL dataset includes hand-related keypoints and non-manual annotations, which are useful for developing and analyzing a multimodal translation system.

**3. Consistent annotation structure**

The dataset stores video IDs, frame information, linguistic annotations, and keypoints in a consistent JSON structure.

This makes it easier to build a reusable preprocessing pipeline instead of manually matching multiple annotation formats.

**4. Large-scale sentence-level data**

The corpus contains more than 120,000 sentence-level video–annotation pairs.

Although processing the complete dataset is not feasible within our initial project schedule, we can begin with a smaller subset and gradually expand the dataset.

### Dataset Comparison Summary

| Criterion | AI Hub Sign Language Dataset | NIKL Parallel Corpus 2022 |
|---|---|---|
| Sign language videos | Available | Available |
| Hand keypoints | Available | Available |
| Linguistic annotations | Available | Available |
| Korean sentence labels | Additional matching was needed in our inspected files | Explicitly provided in the JSON |
| Non-manual information | Available | Available |
| Annotation organization | Separate keypoint and morpheme files in our inspected samples | Integrated per-video JSON |
| Suitability for our initial workflow | Requires additional preprocessing | More convenient for sentence-level preprocessing |

The comparison focuses on our project requirements and the data files we examined, rather than the overall quality of either dataset.

## 5. Conclusion and Next Steps

During Week 1, we investigated sign language datasets, examined annotation structures, and identified the requirements for our preprocessing pipeline.

Our initial experiments with the AI Hub dataset helped us understand how hand keypoints and linguistic annotations are represented.

Based on this investigation and subsequent team discussions, we selected the NIKL Korean–Korean Sign Language Parallel Corpus 2022 as our primary dataset.

The decision was mainly motivated by its explicit Korean sentence labels, integrated annotation structure, and support for manual and non-manual feature analysis.

One limitation is that the NIKL corpus consists of Korean sentences translated into recorded sign language performances. Therefore, additional evaluation would be necessary to determine how well a trained model generalizes to spontaneous, real-world signing.

In Week 2, our next tasks were to prepare a subset of the selected dataset, develop the hand feature extraction pipeline, handle missing landmarks, and organize the data for training, validation, and testing.

## References

- AI Hub. *Sign Language Video Dataset – Technical Report (2020).*
- National Institute of Korean Language. *Korean–Korean Sign Language Parallel Corpus 2022 (Version 1.0).*
