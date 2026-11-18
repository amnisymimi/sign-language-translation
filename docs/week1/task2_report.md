# Week 1 — Literature Review & Baseline Design (KSL Translation)
**Task 2: Review multimodal sign language translation architectures.**

### What Can Be Applied to Our Project?

Our project aims to investigate how manual information and non-manual facial signals contribute to Korean Sign Language translation, particularly their temporal relationship. At this Week 1 stage, the following are possible design choices, not completed implementations.

#### 1. Extract Hand and Face Information Separately

STMC extracts distinct representations for hands, face, pose, and the full frame.

We could adopt the principle of keeping hand and facial information separate initially. This would allow us to evaluate each source before combining them.

Possible representations include:

| Input | Candidate representation |
|---|---|
| Hands | Hand landmark coordinates or CNN features from hand crops |
| Face | Selected facial landmarks, derived measurements, or CNN features from face crops |
| Optional upper body | Shoulder, elbow, wrist, and head-position information |

These alternatives require evaluation. STMC’s face appearance features are not the same as explicitly measured eyebrow movements or mouth shapes.

#### 2. Learn Individual Temporal Patterns Before Fusion

STMC uses an intra-cue path to model each cue separately and an inter-cue path to model combined information.

A possible adaptation is:

**Hand features → hand temporal encoder**

**Facial features → face temporal encoder**

**Both encoded sequences → fusion → Korean sentence decoder**

The hand encoder could learn movement patterns, while the face encoder could learn changes in facial signals. The fusion stage would combine their contextual representations.

This follows STMC’s general principle, but the Korean sentence decoder is an addition: the original paper predicts gloss sequences.

#### 3. Compare Simple Fusion with Separate Temporal Branches

We could design the following experiments:

| Model | Purpose |
|---|---|
| Hand-only baseline | Establish translation performance using manual information |
| Hand + face early fusion | Test whether adding facial information helps with simple concatenation |
| Separate hand/face temporal encoders followed by fusion | Test whether preserving cue-specific temporal information helps |
| Separate streams with cross-attention | Investigate flexible relationships between temporal positions |

STMC motivates separate and combined temporal modelling. The cross-attention alternative comes from the other reviewed architectures, rather than STMC itself.

Use the same dataset splits, tokenization, and evaluation procedure. Consider differences in model size when interpreting improvements.

#### 4. Preserve Timing Information

STMC uses temporal convolution and pooling. Temporal convolution captures local movement patterns, but pooling reduces the sequence’s time resolution.

Because our project focuses on hand–face timing, we should:

- Preserve original frame indices or timestamps.
- Apply consistent sampling to streams from the same video.
- Track the temporal stride introduced by the encoder.
- Avoid excessive pooling that could remove brief facial signals.
- Handle missing detections with validity masks.

Matching timestamps preserves the observed timing of the video. It does not assume that related hand and facial events must occur at exactly the same moment.

#### 5. Evaluate Whether Relative Timing Matters

A possible extension is to compare:

1. Hand-only input.
2. Hand and face inputs with their original timing.
3. Hand input with the facial sequence shifted earlier or later.

If adding face information improves translation, this suggests that the facial representation is useful.

If shifting the facial sequence reduces performance, this provides evidence that the model benefits from its relative timing. However, it does not by itself prove understanding of facial grammar.

We should control padding, boundaries, and missing detections so the experiment measures timing sensitivity rather than preprocessing artifacts.

This controlled timing experiment is our proposed extension, not an experiment reported in STMC.

#### 6. Consider Auxiliary Supervision When Labels Permit

STMC applies auxiliary CTC losses to individual cue branches so they learn useful recognition features.

If our chosen KSL dataset provides gloss sequences, we could investigate auxiliary recognition heads during translation training.

However:

- CTC requires appropriate gloss labels.
- Facial information alone may not identify every gloss.
- Strong auxiliary losses could distract from the translation objective.

Therefore, auxiliary supervision should be an optional experiment after establishing a basic translation model.

#### 7. Add a Decoder for Sentence Translation

STMC performs continuous sign recognition:

**Video → gloss sequence**

Our project requires sentence translation:

**Hand and facial representations → temporal modelling and fusion → Korean text decoder → Korean sentence**

The decoder must learn target-language sentence structure and word order. Recognition alone does not complete this task.

#### Main Application

The most useful idea from STMC is to preserve individual visual cues while also learning their combined temporal information.

We could apply this principle to a hand-and-face translation baseline, then use controlled ablations and temporal shifts to investigate whether facial information and its timing improve KSL translation.

---
## Paper 01 — Multi-channel Transformers for Multi-articulatory Sign Language Translation

- **Paper page:** https://arxiv.org/abs/2009.00299
- **Reference for the version reviewed:** Camgoz, N. C., Koller, O., Hadfield, S., & Bowden, R. (2020). *Multi-channel Transformers for Multi-articulatory Sign Language Translation*. arXiv:2009.00299v1.

### 1. Purpose and Research Problem

Sign languages communicate through multiple articulators, including hands, mouth movements, and body pose. These streams can overlap without expressing related information at exactly the same moment.

A hand-focused system may miss complementary non-manual information. Simply concatenating channels may also be insufficient to model their temporal relationships while preserving information specific to each channel.

The paper proposes a multi-channel Transformer that models both:

- **Intra-channel relationships:** Temporal context within one stream, such as hand movements across frames.
- **Inter-channel relationships:** Connections between different streams, such as hand and mouthing representations.

The authors also investigate translation without requiring sign-gloss annotations for the translation dataset, using features and predictions from pretrained channel-specific models.

### 2. Figure 1 — Overall Architecture

![Figure 1: Multi-channel Transformer with hand, mouthing, and pose channels.](<assets/Multi-channel Transformers(1).png>)

*Figure 1 from the supplied paper, p. 2. Source: the paper linked above.*

**Pipeline:** Hand / mouthing / pose features → separate channel embeddings → channel-wise self-attention → multi-channel encoder attention → multi-channel decoder → written sentence.

| Component | Purpose | How it works |
|---|---|---|
| Hand channel | Represent manual appearance | Uses pretrained hand-shape CNN features |
| Mouthing channel | Represent mouth-related appearance | Uses pretrained mouthing CNN features |
| Pose channel | Represent body configuration | Uses skeletal joint positions derived from pose estimation |
| Channel embedding | Adapt each feature type | Uses channel-specific learned projections to create suitable embeddings, with positional information |
| Channel-wise self-attention | Learn within-stream temporal context | Each position attends to other positions in its own stream |
| Multi-channel encoder attention | Exchange information across streams | Each channel attends to representations from the other channels |
| Multi-channel decoder attention | Generate text using multiple streams | The decoder attends to each encoded channel and combines the resulting information |
| Anchoring losses | Preserve channel-specific information | Encourage encoded hand and mouthing representations to retain predictions from pretrained channel classifiers |

The experiments use 1,024-dimensional CNN features for each of the hand and mouthing channels. The pose representation is obtained by extracting 2D pose with OpenPose and lifting it to 3D positions for 50 upper-body joints.

**Scope distinction:** Mouthing features are not equivalent to a complete facial grammar representation. This paper does not explicitly establish separate modelling of eyebrows, gaze, head motion, and all other facial signals.

### 3. Figure 2 — Attention Modules

![Figure 2: Channel-wise self-attention, multi-channel encoder attention, and multi-channel decoder attention.](<assets/Multi-channel Transformers(2).png>)

*Figure 2 from the supplied paper, p. 6. Source: the paper linked above.*

#### Left: Channel-wise Self-Attention

Each channel first learns its own temporal context. Queries, keys, and values are formed from that same channel’s embeddings.

For example, a hand representation at one time step can use information from hand representations at other time steps. A feed-forward network, residual connections, and layer normalization further transform the result.

#### Middle: Multi-channel Encoder Attention

The model then exchanges information between channels:

1. Take queries from one channel.
2. Concatenate keys and values from the other channels.
3. Calculate attention scores between the query and those keys.
4. Use the scores to combine the other channels’ values.
5. Update the channel representation through residual, normalization, and feed-forward operations.

For example, hand queries can attend to mouthing and pose information. The model maintains a representation for each channel rather than immediately collapsing all streams into one.

Attention can connect different time positions and can operate on source channels with different token counts. This supports asynchronous context modelling; it does not provide a guaranteed linguistic alignment or eliminate the need to track video timing and masks correctly.

#### Right: Multi-channel Decoder Attention

The decoder first uses masked self-attention over previously generated words. Its queries then attend separately to each encoded source channel, using channel-specific key and value projections.

The resulting channel outputs are averaged before further processing. The decoder generates one target token at a time until an end-of-sentence token is produced.

**Important distinction:** The decoder is not shown learning an arbitrary scalar importance weight for each complete channel. In the proposed module, the individual channel-attention outputs are averaged.

### 4. Training Objectives and Anchoring Loss

Translation loss trains the decoder to predict the reference written sentence. Channel anchoring losses help preserve information associated with the original channel tasks.

For example:

- A pretrained hand-shape classifier supplies predictions for hand anchoring.
- A pretrained mouthing classifier supplies predictions for mouthing anchoring.
- No pose anchoring loss is applied in these experiments because there is no corresponding prior subunit classifier.

These classifier predictions provide auxiliary targets; they are not manually annotated sign-gloss sequences.

**Conceptual objective:** Total loss = weighted translation loss + weighted available channel anchoring losses.

This encourages channel representations to remain informative about their original visual tasks while learning translation and cross-channel context. The authors also interpret anchoring as regularization against overfitting.

**Annotation caveat:** Avoiding translation-dataset gloss annotations does not mean training everything without supervision. The approach relies on pretrained feature extractors/classifiers and paired sentence translations.

### 5. Fusion Approaches Compared

| Approach | Where channels interact | Main characteristic |
|---|---|---|
| Single channel | No cross-channel fusion | Establishes what each stream can provide alone |
| Early fusion | Concatenate frame features before the sequence model | Simple shared input representation |
| Late fusion | Concatenate outputs of separate translation decoders before the output projection | Channels interact late in prediction |
| Proposed multi-channel Transformer | Cross-channel encoder attention and multi-channel decoder attention | Models relationships while maintaining separate channel representations |

Here, the paper’s late fusion is specifically decoder-output concatenation, not simply majority voting over final sentences.

### 6. Selected Results

The table below uses selected configurations from Table 3. H = hand, M = mouthing, P = pose. Model sizes are copied from the paper as hidden-size × feed-forward-size per channel.

| Channels | Anchoring | Size | Test BLEU-4, dev-selected run | Test BLEU-4, mean ± std |
|---|---|---|---:|---:|
| H + M | No | 2 × (128 × 256) | 17.72 | 17.19 ± 0.73 |
| H + M | Yes | 2 × (128 × 256) | 17.93 | 17.76 ± 0.49 |
| H + M + P | No | 3 × (256 × 512) | 16.02 | 15.17 ± 0.81 |
| H + M + P | Yes | 3 × (256 × 512) | 18.51 | 18.31 ± 0.57 |
| H + M | Yes | 2 × (256 × 512) | 19.21 | 17.71 ± 0.72 |

The single-run test column refers to a run selected using development BLEU; it is not the average of runs. The authors repeat experiments and report variability, so both columns matter.

**Findings:** Anchoring improves the listed matched configurations, particularly the larger three-channel model. More channels or larger models do not automatically improve every result. The anchored hand-and-mouthing model has a higher listed single-run test score than the larger three-channel model, whereas the latter has the higher mean test score.

BLEU-4 measures overlap with reference translations; these scores are not accuracy percentages. The paper reports competitive performance without gloss-based translation supervision, not universal superiority over all gloss-supervised models.

### 7. What Can Be Applied to Our KSL Project?

#### A. Represent Hands and Face as Separate Streams

A candidate design is to extract hand and facial information separately, then give each stream its own learned projection and positional information.

This would let us compare simple fusion with explicit cross-channel interaction. Feature detectors, dimensions, and facial measurements remain design decisions at this stage.

#### B. Establish Simple Baselines Before Cross-Attention

| Proposed experiment | Purpose |
|---|---|
| Hand-only translation | Establish performance using manual information |
| Face-only translation | Measure the signal available from the selected facial representation |
| Hand + face early fusion | Test a simple multimodal baseline |
| Separate hand/face streams with cross-attention | Test whether explicit interaction improves on simple fusion |

Keep data splits, tokenization, evaluation, and training settings comparable. Model capacity should be considered when attributing gains to fusion design.

#### C. Investigate Relative Timing

The paper motivates our interest in asynchronous articulators. We could compare correctly timed hand-and-face inputs against controlled shifts of the facial sequence.

If performance decreases after shifting, that provides evidence that the model uses their relative timing. It does not by itself prove understanding of non-manual grammar. Preserve timestamps, handle masks and boundaries consistently, and control for artifacts introduced by shifting.

#### D. Treat Anchoring as an Optional Extension

Anchoring could be useful if we have a relevant pretrained classifier with meaningful predictions for our chosen channel. Without such a classifier, this part cannot simply be copied.

A practical first baseline can use sentence-translation loss alone. We could investigate anchoring later, rather than making it a prerequisite for implementation.

#### E. Adapt the Representation Carefully

The paper’s hand and mouthing CNN appearance features differ from hand coordinates and derived facial measurements. Replacing them with landmarks would be our adaptation and would require evaluation.

For a project focused on eyebrows, head motion, and mouth behaviour, we should explicitly choose representations that retain those signals rather than assuming a mouthing channel covers all facial information.

**Candidate architecture:** Video → hand and facial feature extraction → separate projections and temporal modelling → cross-channel attention → Korean text decoder.

This is a proposed design, not a completed pipeline or an exact reproduction of the paper.

### 8. Limitations and Research Gap

- The evaluation uses German Sign Language weather data, so applicability to KSL requires experiments.
- The studied non-manual appearance channel focuses on mouthing; broader facial grammar is not comprehensively isolated.
- Pretrained extractors and classifiers introduce dependencies on other supervised tasks.
- Attention provides flexible contextual interaction, not ground-truth timing labels or causal proof of grammatical reasoning.
- The paper already models asynchronous manual and non-manual channels. Therefore, merely combining hands and face with cross-attention should not be claimed as a new research contribution.

A more specific project question could examine which KSL non-manual features help translation and how sensitive the model is to controlled hand–face timing changes. Its novelty would require a broader literature review.

### 9. Literature Review Summary

Camgoz et al. (2020) proposed a multi-channel Transformer for sign language translation using hand, mouthing, and pose information. Channel-wise self-attention models within-stream context, while multi-channel encoder and decoder attention integrate information across streams. Auxiliary anchoring losses preserve channel-specific information and improve selected configurations without requiring translation-dataset gloss annotations. This paper provides a close architectural precedent for our planned study of manual and non-manual information and their temporal interaction.

---

## Paper 02 — Two-Stream Network for Sign Language Recognition and Translation

- **Paper page:** https://arxiv.org/abs/2211.01367
- **Reference:** Chen, Y., Zuo, R., Wei, F., Wu, Y., Liu, S., & Mak, B. (2022). *Two-Stream Network for Sign Language Recognition and Translation*. Advances in Neural Information Processing Systems (NeurIPS).

### 1. Purpose and Research Problem

RGB video contains useful appearance information but also substantial redundancy, such as backgrounds. Human landmarks emphasize relevant geometry, including hand shape, mouth configuration, and body movement, but may be noisy or incomplete.

The authors combine both representations in a dual visual encoder. TwoStream-SLR recognizes gloss sequences; the translation extension, TwoStream-SLT, generates written sentences.

**Key distinction from Paper 01:** These two streams are **RGB video and keypoint heatmaps**, not separate hand and face streams. The keypoint stream includes several articulators together.

### 2. Figure 1 — Recognition and Translation Overview

![Figure 1: Recognition versus translation and the TwoStream framework.](<assets/Two-Stream Network(1).png>)

*Figure 1 from the supplied paper, p. 2. Source: the paper linked above.*

- **Left:** Recognition predicts ordered gloss labels, while translation generates a natural-language sentence whose word order can differ.
- **Right:** A keypoint estimator converts video into landmarks. RGB video and landmark-derived heatmaps enter the two-stream recognition network. A translation network can be added on top.
- The training diagram distinguishes gloss supervision for recognition from sentence supervision for translation.

### 3. Figure 2 — TwoStream-SLR Architecture

![Figure 2: Dual S3D encoders, lateral connections, sign pyramids, CTC heads, and self-distillation.](<assets/Two-Stream Network(2).png>)

*Figure 2 from the supplied paper, p. 4. Source: the paper linked above.*

| Component | Function | How it works |
|---|---|---|
| RGB encoder | Extract appearance and movement information | Uses an S3D spatio-temporal convolutional backbone |
| Keypoint encoder | Extract geometric movement information | Uses another S3D backbone on landmark heatmap sequences |
| Bidirectional lateral connections | Exchange intermediate features | Transfer information between the two encoders at multiple depths |
| Sign pyramid networks | Provide multi-scale feature supervision | Fuse representations from deeper and shallower backbone levels |
| Video head | Predict glosses from the RGB stream | Produces frame-level gloss probabilities supervised by CTC |
| Keypoint head | Predict glosses from the landmark stream | Produces frame-level gloss probabilities supervised by CTC |
| Joint head | Predict glosses from combined features | Uses concatenated pooled features from both streams |
| Frame-level self-distillation | Encourage consistent, informative predictions | Uses an average of the three heads’ probabilities as a stopped-gradient soft target |

**S3D** is a separable spatio-temporal convolutional architecture. It processes video-like tensors, unlike a basic 2D CNN applied independently to each frame.

**Bidirectional lateral connections** refer to information flowing in both directions between encoders. They do not mean forward/backward recurrent processing as in a BLSTM.

#### How Are Keypoints Represented?

The authors use HRNet pretrained on COCO-WholeBody. Their selected input contains:

| Landmark group | Count |
|---|---:|
| Hands | 42 |
| Mouth | 10 |
| Other selected facial landmarks | 16 |
| Upper body | 11 |
| **Total** | **79** |

Each landmark is converted to a Gaussian heatmap centered at its estimated location. Stacking these maps across landmarks and time creates a heatmap sequence for the keypoint encoder.

This is different from flattening coordinates into a vector. A heatmap represents spatial location over a grid; it does not repair an incorrectly estimated landmark automatically.

#### How Does Self-Distillation Work?

1. The video, keypoint, and joint heads predict frame-level gloss probabilities.
2. Their probabilities are averaged to construct a soft target.
3. Each head is trained to match that target using KL divergence.
4. The target is detached from gradient computation, as indicated by “Stop Gradient” in the figure.

This is self-distillation within the recognition model, not an independent external teacher and not a direct hand–face timing loss.

### 4. Figure 3 — Sign Pyramid and Translation Extension

![Figure 3: Sign pyramid network and TwoStream-SLT extension.](<assets/Two-Stream Network(3).png>)

*Figure 3 from the supplied paper, p. 5. Source: the paper linked above.*

#### Left: Sign Pyramid Network

Features C2, C3, and C4 are fused using a top-down pathway. Transposed convolution matches temporal and spatial resolutions before element-wise addition. Auxiliary recognition heads on P2 and P3 receive CTC supervision.

Each visual stream has its own pyramid. This encourages useful recognition features at multiple scales; it is not simply concatenation of all backbone outputs.

#### Right: TwoStream-SLT

**RGB and keypoint inputs → two-stream recognition representations → MLP adapter → translation network → written sentence.**

The paper uses mBART, a pretrained multilingual encoder–decoder model, as its translation network. The MLP adapts the visual head representations for the translation network.

The full system adds an MLP and a translation network for each of the three recognition heads. The simplified figure shows the general extension rather than all three branches.

The translation network receives continuous visual/gloss representations; it does not have to consume a hard, decoded gloss sequence first in the Sign2Text setting.

### 5. Training Objectives and Required Annotations

The recognition objective includes:

- CTC losses for video, keypoint, and joint heads.
- Weighted auxiliary CTC losses from both sign pyramids.
- Frame-level self-distillation loss.

The translation extension adds sequence-to-sequence cross-entropy losses:

**Total SLT objective = recognition objective + translation objective.**

The described joint system requires gloss sequences for recognition supervision and sentence translations for translation supervision. It does not require manual frame-level sign boundaries.

**Important terminology:** A system evaluated under “Sign2Text” is not necessarily gloss-free during training. This paper uses gloss-supervised visual learning even when translation directly accesses continuous video representations.

### 6. Selected Results

#### Recognition

| Dataset | Development WER ↓ | Test WER ↓ |
|---|---:|---:|
| Phoenix-2014 | 18.4 | 18.8 |
| Phoenix-2014T | 17.7 | 19.3 |
| CSL-Daily | 25.4 | 25.3 |

These are the rounded TwoStream-SLR values in Table 1. Lower WER is better; WER is not sentence accuracy.

#### Translation

| Dataset / protocol | Development BLEU-4 ↑ | Test BLEU-4 ↑ |
|---|---:|---:|
| Phoenix-2014T, Sign2Text | 28.66 | 28.95 |
| Phoenix-2014T, Sign2Gloss2Text | 26.47 | 26.71 |
| CSL-Daily, Sign2Text | 25.76 | 25.79 |

These values are from Table 2. Different protocols should remain clearly labelled. BLEU is not an accuracy percentage, and raw scores across different datasets are not directly comparable.

#### Contribution of Facial Landmarks

Table 5a evaluates different landmark groups using the **single keypoint-stream recognition model** on Phoenix-2014T:

| Landmark input | Count | Test WER ↓ |
|---|---:|---:|
| Upper body | 11 | 48.46 |
| Upper body + hands | 53 | 36.88 |
| Upper body + hands + mouth | 63 | 28.20 |
| Upper body + hands + mouth + other face | 79 | 27.19 |

Adding mouth and other facial landmarks improves recognition in these experiments. This is useful evidence for including non-manual information, but it does not isolate eyebrow grammar, demonstrate a translation gain by itself, or test relative hand–face timing.

### 7. What Can Be Applied to Our KSL Project?

No implementation is assumed completed. These are candidate ideas to evaluate.

#### A. Compare Appearance and Landmark Representations

RGB features can retain appearance details, while landmarks emphasize geometry. We could compare a landmark-only baseline with an RGB-plus-landmark extension if resources permit.

This differs from comparing hand-only and hand-plus-face inputs. The former changes representation type; the latter changes which articulators are included. Experiments should identify which factor is being tested.

#### B. Include Relevant Facial Regions

The landmark ablation motivates testing mouth and additional facial landmarks. Candidate experiments are hand/upper-body input, then adding mouth information, then adding other selected facial signals.

This remains a design proposal. We should choose landmarks based on our KSL research question and check detector quality rather than copying all 79 points without evaluation.

#### C. Evaluate Heatmaps as an Alternative to Coordinate Vectors

| Representation | Possible benefit | Cost or limitation |
|---|---|---|
| Coordinate vectors | Compact inputs for recurrent or Transformer encoders | Sensitive to coordinate preprocessing and missing detections |
| Landmark heatmaps | Preserve spatial layout for convolutional modelling | Greater memory and computation; depend on resolution and Gaussian scale |
| RGB + heatmaps | Combine appearance with geometry | Requires two visual inputs and a more complex model |

A simple coordinate-based baseline can come first. Heatmap and dual-stream systems are extensions, not prerequisites.

#### D. Adapt Visual Features to a Text Decoder

The MLP-to-mBART design illustrates how learned visual representations can be connected to a pretrained language model. We could investigate a visual adapter and a decoder appropriate for Korean text.

We would need to verify tokenizer support, training requirements, compute, and dataset size. The paper does not guarantee that substituting our future hand/facial features will reproduce its results.

#### E. Preserve Our Specific Timing Question

This paper fuses RGB and keypoint representations from the same video. It does not explicitly separate hands and face into asynchronous attention streams as Paper 01 does.

For our proposed hand–face timing study, we could retain separate hand and face sequences and compare correct alignment with controlled temporal shifts. This would be our additional experiment, not a direct reproduction of TwoStream-SLT.

#### F. Add Complex Training Components Gradually

Lateral connections, sign pyramids, and self-distillation could be investigated after a working baseline. Add one component at a time to determine whether its benefit justifies additional complexity.

CTC-based auxiliary heads require gloss annotations. If our selected dataset lacks them, the full recognition-supervised method cannot be adopted unchanged.

### 8. Limitations and Relation to Paper 01

| Aspect | Paper 01: Multi-channel Transformers | Paper 02: TwoStream |
|---|---|---|
| Streams | Hand, mouthing, pose | RGB video and keypoint heatmaps |
| Main fusion | Channel-wise and cross-channel attention | Intermediate lateral connections and joint prediction head |
| Extra training signal | Channel classifier anchoring | Gloss CTC supervision and self-distillation |
| Translation-dataset gloss requirement | Avoided in the proposed channel-based approach | Required for the described recognition-supervised system |
| Face-related evidence | Mouthing stream | Mouth and other facial landmark ablations for recognition |
| Explicit controlled hand–face timing test | Not reported | Not reported |

Both provide relevant precedents, but they do not establish that our planned KSL timing experiment is novel. A broader review is needed before making that claim.

The two-stream system also depends on a pretrained landmark detector; inaccurate detections can reduce performance. Its German and Chinese benchmark results require validation before applying the conclusions to KSL.

### 9. Literature Review Summary

Chen et al. (2022) proposed a dual visual encoder combining RGB video and keypoint heatmaps for sign language recognition and translation. Bidirectional lateral connections exchange features, sign pyramids provide multi-scale CTC supervision, and frame-level self-distillation transfers ensemble predictions into individual recognition heads. An MLP and mBART translation extension generate sentences under joint recognition and translation supervision. The work supports combining appearance and geometry and provides recognition evidence for facial landmarks, while leaving explicit hand–face temporal analysis as a separate research question.

---

## Paper 03 — Cross-Attention Based Influence Model for Manual and Nonmanual Sign Language Analysis

- **Paper page:** https://arxiv.org/abs/2409.08162
- **Reference for the version reviewed:** Chaudhary, L., Xu, F., & Nwogu, I. (2024). *Cross-Attention Based Influence Model for Manual and Nonmanual Sign Language Analysis*. arXiv:2409.08162v1.

### 1. Purpose and Research Problem

The paper investigates how facial information contributes to sign-language translation alongside body and hand movements.

When input streams are fused early, it becomes difficult to inspect their separate relationships with generated words. The authors keep manual and non-manual streams separate through encoding, then attend to them in parallel during decoding.

**Main idea:** A generated word can attend separately to body/hand features and facial features. The resulting attention maps can be inspected to study which temporal regions the model attends to in each stream.

This is a close precedent for our planned hand-and-face project. Separate manual/non-manual streams and parallel decoder cross-attention already exist in the literature.

### 2. Figure 1 — Dual Encoders and Parallel Cross-Attention Decoder

![Figure 1: Separate body and face encoders and a parallel cross-attention decoder.](<assets/Cross-Attention Influence Model(1).png>)

*Figure 1 from the supplied paper. Source: the paper linked above.*

**Pipeline:** Video → manual and facial motion features → separate Transformer encoders → parallel decoder cross-attention → concatenation and linear projection → output sentence.

| Component | Purpose | How it works |
|---|---|---|
| Manual input stream | Represent body and hand motion | Uses upper-body and hand landmarks / motion representations |
| Non-manual input stream | Represent facial information | Uses facial landmarks / motion representations |
| Separate Transformer encoders | Preserve stream-specific context | Each encoder uses embeddings, positional information, self-attention, and feed-forward layers |
| Masked decoder self-attention | Represent the output prefix | Processes previously available target tokens without seeing future tokens |
| Body cross-attention | Connect output tokens to manual input | Uses decoder queries and body-encoder keys/values |
| Face cross-attention | Connect output tokens to facial input | Uses the same decoder-query source and face-encoder keys/values |
| Concatenation + linear projection | Fuse attended representations | Combines the two attention outputs into the decoder representation |
| Output projection + softmax | Predict the next token | Produces probabilities over the target vocabulary |

**Important distinction:** The cross-attention is between the decoder and each input stream. It is not direct hand-to-face encoder cross-attention.

### 3. How Parallel Cross-Attention Works

1. Encode manual and facial inputs separately, producing body representations `Z_body` and face representations `Z_face`.
2. Process the previous output tokens with masked decoder self-attention to produce a query representation `Q`.
3. Attend independently to each encoded stream:

   `A_body = softmax(Q K_body^T / sqrt(d_k)) V_body`

   `A_face = softmax(Q K_face^T / sqrt(d_k)) V_face`

4. Concatenate and project the outputs:

   `A_final = Linear(concat(A_body, A_face))`

5. Apply the remaining decoder operations and predict the next token.
6. Repeat until an end-of-sequence token is generated.

The two cross-attention maps relate output-token positions to input temporal positions in each stream. They can highlight different source windows for the same generated token.

The paper’s fusion is concatenation followed by a learned linear transformation. It should not be described as averaging channel outputs, which was used in Paper 01’s multi-channel decoder module.

### 4. Figure 4 — Two-Stage Feature Extraction

![Figure 4: 3D feature extraction followed by temporal and spatial graph convolutions.](<assets/Cross-Attention Influence Model(2).png>)

*Figure 4 from the supplied paper. Both attached images are relevant: the first shows the translation architecture and the second its feature-extraction pipeline.*

#### Stage A: Extract and Select 3D Landmarks

The authors extract 3D body and facial landmarks and separate the relevant groups:

| Group | Selected landmarks |
|---|---:|
| Upper body including hands | 48 |
| Face | 72 |
| **Total selected** | **120** |

The figure shows an initial `M × 137 × 3` representation before selection. This should not be confused with the final 120 selected landmarks described in the text.

#### Stage B: Learn Motion Features with STGCN

A spatial-temporal graph convolutional network processes the selected landmarks using temporal gated convolutions and spatial graph convolutions.

- **Spatial graph convolution:** Models relationships between connected joints or landmarks.
- **Temporal convolution:** Models movement across neighbouring time steps.
- **Output representation:** A 1,024-dimensional embedding per temporal window, for each modality.

The STGCN feature extractor is pretrained separately for manual and non-manual input using WLASL word-level sign recognition. The authors also investigate 3D rotation-matrix features, called `rotmat9d`.

This pipeline does more than flatten raw coordinates. Its pretrained graph-based feature extractor is an additional design and computational dependency.

### 5. What Does “Influence” Mean Here?

The authors inspect the normalized cross-attention weights for the body and face branches and use them to analyze the contribution of each input stream during translation.

**Interpretation limit:** Attention maps show where a particular attention operation distributes weight. They are not, by themselves, a causal measure of how much facial information changes the final prediction.

In particular, each branch’s softmax is normalized separately over its source positions. The total attention mass of one branch therefore cannot simply be compared with the other as a percentage contribution. Downstream value vectors, learned projections, and residual processing also affect the final output.

For our project, attention plots can support exploratory analysis, but claims about modality importance should also use controlled ablations, masking, or temporal perturbations.

### 6. Selected Results

The following PHOENIX14T values are reported in Table 1. They are selected configurations, not a complete reproduction of the table.

| Input / feature configuration | Reported BLEU-4 ↑ |
|---|---:|
| Manual only, 3D keypoints | 9.82 |
| Non-manual only, 3D keypoints | 6.25 |
| Manual + non-manual, 3D keypoints | 9.87 |
| Manual + non-manual, 3D keypoints + rotmat9d | 11.27 |

The paper also reports **12.30 BLEU-4** for its manual-plus-non-manual rotmat9d configuration in the ASLing transfer experiment (Table 2).

**Findings and cautions:**

- Facial information alone supports some translation performance in the reported setting.
- Adding facial inputs to the 3D-keypoint configuration yields a small reported BLEU-4 difference: 9.82 to 9.87. This alone is not strong evidence of a reliable gain without uncertainty estimates.
- The 11.27 result changes the feature configuration as well as using both streams; it cannot be attributed solely to adding face information.
- The authors note noisy facial inputs in ASLing, including poor lighting and pose conditions.
- BLEU is not an accuracy percentage. Scores should not be directly compared across datasets or treated as controlled comparisons with the other reviewed papers’ complete systems.

### 7. What Can Be Applied to Our KSL Project?

No implementation is assumed completed. The following are possible directions to assess.

#### A. Keep Manual and Facial Streams Separate

We could design a hand/body encoder and a face encoder rather than immediately concatenating all measurements. This would preserve access to each stream for experiments and visualization.

An initial version could use compact projected features. Reproducing the paper’s STGCN pretraining is a more involved extension, not a prerequisite for a first baseline.

#### B. Compare Fusion Locations

| Candidate model | Purpose |
|---|---|
| Manual-only translation | Establish the manual-information baseline |
| Manual + face early fusion | Establish a simple multimodal baseline |
| Separate encoders + parallel decoder cross-attention | Test output-conditioned access to each stream |
| Encoder cross-channel interaction | Compare a design closer to Paper 01 |

Parameter count, training budget, data splits, and preprocessing should be considered when attributing improvements to fusion architecture.

#### C. Visualize Output-to-Input Attention

For a generated Korean token, we could plot body and face attention over the source timeline. This may identify windows worth examining manually.

We should record which decoder layer and head are shown, how heads are aggregated, and whether the map uses ground-truth prefixes or generated text. Attention visualization is diagnostic evidence, not proof of linguistic understanding.

#### D. Test Timing with Controlled Perturbations

A more focused experiment would compare aligned facial input against face sequences shifted earlier or later, while keeping the manual stream fixed.

Evaluate translation changes across several shifts and random seeds. Control padding, sequence boundaries, missing detections, and duration so degradation is not merely a preprocessing artifact.

This tests sensitivity to relative timing. Additional linguistically labelled examples would be needed to connect that sensitivity to particular KSL grammatical markers.

#### E. Select Facial Signals Deliberately

Possible future signals include mouth shape, eyebrow movement, and head orientation. Their usefulness and extraction reliability must be evaluated; we should not assume every facial landmark conveys grammar.

The paper’s use of facial landmarks is a precedent, but the exact feature selection for KSL remains open.

### 8. Relation to the Other Reviewed Architectures

| Aspect | Paper 01: Multi-channel Transformers | Paper 02: TwoStream | Paper 03: Influence Model |
|---|---|---|---|
| Input organization | Hand, mouthing, pose channels | RGB and keypoint heatmaps | Manual body/hands and face streams |
| Main interaction | Encoder cross-channel attention and multi-channel decoder attention | Lateral visual feature exchange | Parallel decoder cross-attention |
| Decoder combination | Average channel attention outputs | mBART translation from visual-head representations | Concatenate branch attention outputs, then project |
| Most relevant lesson | Asynchronous articulator context | Complementary appearance and geometry | Separate output-conditioned manual/face analysis |

### 9. Limitations and Implications for Our Research Question

- The paper already studies manual/non-manual translation with separate encoders and parallel cross-attention. That architecture alone should not be claimed as our novelty.
- Its attention-based influence analysis does not substitute for controlled causal or perturbation experiments.
- PHOENIX14T and ASLing results do not establish transfer to KSL.
- Graph-based motion pretraining and 3D feature extraction introduce dependencies and possible error sources.
- The reviewed experiments do not establish a systematic controlled hand–face time-shift study as described in our proposed plan.

A possible project focus is therefore **controlled evaluation of KSL hand–face timing and specific non-manual signals**, rather than simply proposing two encoders. Whether that focus is novel still requires a wider literature review.

### 10. Literature Review Summary

Chaudhary et al. (2024) proposed separate manual and non-manual Transformer encoders with a parallel cross-attention decoder for sign language translation and influence analysis. Graph-based motion embeddings provide input representations, and independently computed body and face attention outputs are concatenated and projected during decoding. This is a close precedent for our planned multimodal design. Its attention analysis motivates visualization, while controlled ablations and temporal perturbations would strengthen our assessment of facial information and relative timing.

---

## Paper 04 — Spatial-Temporal Multi-Cue Network for Continuous Sign Language Recognition

- **Paper page:** https://arxiv.org/abs/2002.03187
- **Reference:** Zhou, H., Zhou, W., Zhou, Y., & Li, H. (2020). *Spatial-Temporal Multi-Cue Network for Continuous Sign Language Recognition*. AAAI.

### 1. Purpose and Research Problem

A visual model may focus on the strongest cue, such as hands, while overlooking useful facial and body information. Simple concatenation does not ensure that weaker cues learn useful representations.

STMC explicitly represents several visual cues and models both their individual temporal patterns and their combined information. Auxiliary recognition objectives encourage the individual cues to remain useful during training.

**Scope:** This paper performs recognition, not full written-sentence translation. Its predicted sequence consists of gloss labels. Even if an illustrative output resembles a written sentence, it should not be described as a general target-language decoder.

### 2. Figure 1 — Overall STMC Architecture

![Figure 1: Spatial multi-cue representation, temporal multi-cue modelling, and BLSTM–CTC recognition.](<assets/Spatial-Temporal Multi-Cue Network(1).png>)

*Figure 1 from the supplied paper. Source: the paper linked above.*

**Pipeline:** Video → spatial multi-cue (SMC) module → temporal multi-cue (TMC) module → BLSTM encoders → CTC recognition.

| Stage | Purpose | How it works |
|---|---|---|
| SMC module | Extract distinct visual cues | Produces full-frame, hand, face, and pose representations |
| Intra-cue temporal path | Preserve each cue’s temporal information | Applies temporal transformations separately to cue features |
| Inter-cue temporal path | Learn combined temporal context | Models fused information and receives information from intra-cue features |
| Temporal pooling | Aggregate information over time | Reduces sequence length between temporal blocks |
| BLSTM encoders | Model broader temporal context | Process temporal features in forward and backward directions |
| CTC objectives | Train gloss sequence recognition | Use ordered gloss labels without exact sign boundaries |
| Joint optimization | Support useful individual and fused features | Combines main and auxiliary CTC losses with pose regression loss |

The TMC module produces one inter-cue sequence plus N intra-cue sequences. The individual branches support training; final recognition uses the inter-cue sequence and its BLSTM encoder.

### 3. Figure 2 — Spatial Multi-Cue Module

![Figure 2: Shared CNN backbone, pose estimation, hand/face feature cropping, and cue representations.](<assets/Spatial-Temporal Multi-Cue Network(2).png>)

*Figure 2 from the supplied paper. Both attached figures are relevant: the first shows the complete system and the second explains its spatial representation stage.*

The module uses a VGG-11 backbone and derives multiple cues while sharing early visual computation.

#### Step 1: Estimate Upper-Body Keypoints

A pose branch with deconvolution layers predicts heatmaps for seven landmarks: nose, two shoulders, two elbows, and two wrists. Soft-argmax converts each heatmap into a differentiable coordinate estimate.

These are sparse upper-body landmarks, not dense hand or facial landmarks.

#### Step 2: Crop Relevant Feature Regions

Estimated nose and wrist positions guide face and hand crops from an intermediate CNN feature map. The crops are taken from feature maps, not by rerunning a separate full backbone on every raw-image region.

Both hand branches share convolutional weights, and their outputs are concatenated.

#### Step 3: Form Cue Vectors

| Cue | Output dimension in the diagram | Representation |
|---|---:|---|
| Face | 256 | Pooled face-crop CNN features |
| Hands | 512 | Concatenated left- and right-hand appearance features |
| Full frame | 512 | Global CNN appearance features |
| Pose | 256 | Flattened landmark coordinates projected through fully connected layers |

The face cue is an appearance feature vector. It is not an explicit measurement of eyebrow grammar or mouth shape, although it may encode relevant facial patterns.

### 4. Temporal Modelling: Intra-Cue and Inter-Cue Paths

**Intra-cue path:** Learns temporal patterns within each cue. For example, the face branch can model changes in face representations over a local temporal window without immediately mixing them with hand features.

**Inter-cue path:** Learns temporal transformations of fused information and incorporates intra-cue features. Stacked temporal blocks and pooling allow information to be represented at different time scales.

This is a convolution-based fusion design. It should not be described as Transformer cross-attention or a learned, explicit frame-to-frame hand–face alignment matrix.

### 5. Training and Supervision

The conceptual joint objective is:

**Main inter-cue CTC loss + weighted intra-cue CTC losses + weighted pose regression loss.**

- **Main CTC loss:** Trains the final fused representation for gloss recognition.
- **Auxiliary CTC losses:** Encourage each cue to learn informative temporal features.
- **Pose regression:** Trains the integrated pose branch with a smooth-L1 objective.

To obtain pose targets, the authors use an external HRNet tool to estimate seven upper-body keypoints. Thus, integrated pose prediction during inference does not mean the complete training pipeline has no external pose-estimation dependency.

The approach requires ordered gloss annotations, but not manually labelled sign start/end times. The pose targets are estimated keypoints, not manual sign-boundary annotations.

### 6. Selected Results

#### Module Ablation on PHOENIX-2014

| Configuration | Development WER ↓ | Test WER ↓ |
|---|---:|---:|
| VGG + 1D-CNN baseline | 25.1 | 25.5 |
| SMC + 1D-CNN | 22.7 | 22.4 |
| SMC + TMC without joint loss | 22.1 | 21.9 |
| SMC + TMC with joint loss (STMC) | 21.1 | 20.7 |

Values are from Table 1. The full model reduces test WER by **4.8 percentage points** relative to the listed baseline. The progression supports the benefits of spatial cue decomposition, temporal modelling, and joint supervision in these configurations.

#### Recognition Across Benchmarks

| Dataset / split | Development WER ↓ | Test WER ↓ |
|---|---:|---:|
| PHOENIX-2014 | 21.1 | 20.7 |
| PHOENIX-2014-T | 19.6 | 21.0 |
| CSL Split I | — | 2.1 |
| CSL Split II | — | 28.6 |

The CSL values are the split-specific WERs in Table 5. They use different evaluation conditions and should not be collapsed into one result or directly compared with German dataset scores.

WER measures gloss substitutions, deletions, and insertions relative to the reference gloss count. Lower is better. These are not BLEU scores or natural-language translation accuracy percentages.

### 7. What Can Be Applied to Our KSL Project?

No feature extraction or implementation is assumed completed. These are candidate design ideas.

#### A. Preserve Cue-Specific Representations

We could keep hand and face representations separate initially, rather than immediately concatenating everything. This would support individual-cue baselines and help diagnose whether the model uses facial information.

The paper shows that a shared image backbone can also supply different regional features, offering an alternative to separate complete CNNs for every crop.

#### B. Compare Separate and Fused Temporal Modelling

| Proposed baseline | Question |
|---|---|
| Hand-only temporal encoder | What can manual information achieve? |
| Early hand–face concatenation | Does simple facial fusion improve performance? |
| Separate temporal branches followed by fusion | Does preserving cue-specific motion information help? |
| Cross-attention alternative | Does flexible cross-position interaction add value? |

These are proposed comparisons. The paper itself uses temporal convolutions and BLSTM, not the cross-attention alternative.

#### C. Use Auxiliary Objectives Only When Appropriate

If the selected KSL dataset has gloss sequences, auxiliary CTC heads could encourage useful temporal features in separate branches.

However, faces may not express every gloss independently. A face-only branch should not automatically be expected to recognize the whole sentence as well as a hand branch. Loss weights and effects on the main objective would need testing.

If gloss annotations are unavailable, the paper’s full CTC-based training cannot be copied unchanged. Any alternative auxiliary task would require its own justification and supervision.

#### D. Protect Timing Information

Temporal convolutions can capture local coordination, but pooling reduces time resolution. For a future hand–face timing experiment, we should record the temporal stride and map encoded positions back to the original timeline.

Compare aligned inputs with controlled facial time shifts and account for boundaries, masks, and the encoder’s receptive field. STMC’s temporal fusion is a useful precedent, not proof that the exact relative timing of KSL non-manual markers has already been tested.

#### E. Add a Translation Decoder for Our Actual Task

A candidate adaptation is:

**Hand/face features → cue-specific temporal modelling → fused representation → attention-based Korean text decoder.**

This adds sentence generation beyond the recognition system evaluated here. A gloss recognizer alone does not solve KSL-to-Korean grammatical reordering.

### 8. Relation to the Other Papers

| Architecture | Main fusion idea | Most useful lesson for our planning |
|---|---|---|
| Multi-channel Transformers | Cross-channel encoder attention and multi-channel decoding | Model asynchronous context across articulators |
| TwoStream | RGB–keypoint feature exchange | Combine appearance with geometry |
| Cross-Attention Influence Model | Separate body/face decoder attention | Inspect output-conditioned attention to each stream |
| STMC | Separate and fused temporal convolution paths | Preserve individual cues while learning combined temporal representations |

STMC is primarily a recognition architecture, while the other reviewed systems include sentence translation. Their numerical metrics should remain separated by task and evaluation protocol.

### 9. Limitations and Research Implications

- The paper already combines hand, face, full-frame, and pose cues. Merely including these cues is not a new contribution.
- It does not isolate specific facial grammatical markers or conduct a controlled hand–face time-shift experiment.
- Sparse pose-based crop locations can be inaccurate, and appearance features do not guarantee recovery of facial grammar.
- The proposed model relies on gloss supervision and has no natural-language translation decoder.
- German and Chinese recognition results require validation before applying them to KSL translation.

A possible project contribution would be a carefully controlled KSL study of selected facial signals and timing, using established fusion baselines. Its novelty would still need checking against a wider literature review.

### 10. Literature Review Summary

Zhou et al. (2020) proposed STMC for continuous sign language recognition using full-frame, hand, face, and pose cues. A spatial module extracts cue-specific features, while temporal intra-cue and inter-cue paths preserve individual information and learn combined representations. Main and auxiliary CTC objectives support joint training, and BLSTM encoders predict gloss sequences. The architecture offers useful ideas for multimodal baseline design, but requires a translation extension and dedicated timing experiments to address our planned KSL research question.
