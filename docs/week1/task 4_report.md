# Week 1 — Literature Review & Baseline Design (KSL Translation)
**Task 4: Design a hand-only baseline model.**

## What Can Be Applied to Our Project?

Our project investigates whether facial information and its timing relative to hand movements improve Korean Sign Language translation. A hand-only baseline provides the reference needed to evaluate those additions.

At this Week 1 stage, the following is a proposed implementation plan.

### 1. Start with a Simple Hand-to-Text Model

A suitable initial candidate is:

**Video → hand landmark extraction → normalization → feature projection → GRU encoder → Bahdanau attention → GRU decoder → Korean sentence**

| Component | Application |
|---|---|
| Hand landmark extraction | Represent both hands without explicitly including facial information |
| Normalization | Reduce irrelevant coordinate variation while preserving meaningful movement |
| Feature projection | Adapt numerical hand features to the encoder’s input representation |
| GRU encoder | Learn how hand configurations change over time |
| Attention | Connect encoded input positions with each generated token |
| GRU decoder | Generate the Korean sentence sequentially |

This combines ideas from the reviewed papers. It is our proposed adaptation, not an exact reproduction of one paper.

### 2. Use Each Paper for a Specific Design Choice

| Paper | Idea we can apply |
|---|---|
| Camgoz et al. (2018) | Treat the task as sentence translation rather than individual-sign classification |
| Ko et al. (2019) | Use structured landmark sequences as translation inputs |
| Kim et al. (2022) | Train without gloss labels and investigate normalization and temporal sampling |
| Camgoz et al. (2020) | Consider a Transformer comparison and distinguish translation-only training from gloss-supervised joint training |

The papers motivate these choices, but do not establish that our exact hand-only configuration will be optimal.

### 3. Define a Fair Manual Baseline

The translator should receive only the agreed hand features and detection-validity information.

Avoid passing facial landmarks, head orientation, or full-frame appearance features into a model described as strictly hand-only.

At the same time, preserve useful manual information:

- Both hands’ configurations.
- Wrist trajectories.
- Relative hand positions.
- Movement order and timing.
- Missing-detection indicators.

Independently centering every hand in every frame could remove important motion and spatial relationships, so normalization must be chosen carefully.

### 4. Keep the Baseline Compatible with Later Facial Inputs

Store video identifiers, frame indices or timestamps, and validity masks alongside the extracted hand features.

When facial features are introduced later, they should refer to the same source videos and timeline.

This allows us to change the input representation while keeping dataset splits, target sentences, and evaluation procedures consistent.

### 5. Compare Models in Stages

| Stage | Model | Question |
|---|---|---|
| A | Hand-only translation | What can the chosen manual representation achieve? |
| B | Hand + face with simple fusion | Does adding the selected facial information help? |
| C | Hand + face with separate streams | Does structured temporal interaction help beyond simple fusion? |
| D | Hand + temporally shifted face | Is performance sensitive to relative timing? |

Adding a Transformer is a separate architecture comparison. It should not be confused with testing the effect of facial information.

We should account for model size and training-budget differences when interpreting improvements.

### 6. Match Supervision to Available Annotations

If the dataset provides videos paired with Korean sentences, we can train the proposed model using sentence-level translation loss without gloss labels.

If gloss annotations are also available, auxiliary CTC recognition could be investigated later.

CTC is optional for this baseline. It should not be added simply because another paper uses it.

### 7. Evaluate More Than One Score

Use a documented Korean tokenization and evaluation pipeline, then inspect generated examples as well as automatic metrics.

For the later multimodal comparison, ask:

- Does the model preserve the main actions and entities?
- Does facial input improve particular examples consistently?
- Are differences caused by extraction failures or model capacity?
- Does the reference text actually express the non-manual distinction being studied?

A higher BLEU score alone would not prove understanding of facial grammar.

### 8. Interpret the Baseline Carefully

A weak hand-only result could reflect poor extraction, unsuitable normalization, limited data, or training problems—not necessarily insufficient manual information.

Likewise, a strong result on a small repeated sentence inventory would not establish unrestricted KSL translation ability.

Before drawing conclusions, verify that the baseline learns the training task, generates sentences without reference-token assistance at evaluation, and generalizes under the intended data split.

### Main Application

The hand-only model establishes a controlled starting point. We can then investigate whether selected facial features and their original timing provide measurable benefits, while keeping the rest of the translation pipeline as comparable as possible.
---


## 1. Baseline Goal

Design a model that translates a KSL video into a Korean sentence using **only hand observations**, providing a reference for later hand-plus-face experiments.

**Proposed baseline:** Hand landmarks → preprocessing → linear projection → GRU encoder → Bahdanau attention → GRU decoder → Korean text.

The output must be a sentence, not merely a sign class or gloss sequence. A gloss-free translation objective keeps the initial design usable when videos have paired sentences but no gloss labels.

**Research role:** Establish how much the chosen manual representation can support translation before adding facial signals or cross-stream interaction. This is a comparison baseline, not a claim that hands contain every relevant linguistic signal.

## 2. Papers Used and Their Roles

### [P1] Neural Sign Language Translation

- **Source:** https://openaccess.thecvf.com/content_cvpr_2018/html/Camgoz_Neural_Sign_Language_CVPR_2018_paper.html
- **Contribution to our design:** Formulate translation as a video-to-text sequence problem and use attention-based recurrent encoding and decoding.
- **Adaptation:** Replace raw-frame CNN appearance features with hand-landmark features. This is our proposed adaptation, not a hand-only experiment reproduced from the paper.

### [P2] Neural Sign Language Translation based on Human Keypoint Estimation

- **Source:** https://arxiv.org/abs/1811.11436
- **Contribution to our design:** Translate structured landmark sequences; consider coordinate normalization, frame sampling, and a GRU-based attention model.
- **Qualification:** The paper uses face, hands, and body keypoints, not our proposed hand-only input. Its experiments also compare a Transformer.

### [P3] Keypoint based Sign Language Translation without Glosses

- **Source:** https://arxiv.org/abs/2204.10511
- **Contribution to our design:** Use keypoint sequences with a GRU–Bahdanau-attention translator without requiring gloss supervision; treat normalization and frame selection as substantive design choices.
- **Qualification:** The paper proposes body-part-specific normalization and stochastic augmentation/skip sampling. We will start with a simpler documented pipeline and test such extensions separately. The paper’s KETI split is randomly constructed, so its scores are not a signer-independent performance target for our project.

### [P4] Sign Language Transformers: Joint End-to-end Sign Language Recognition and Translation

- **Source:** https://arxiv.org/abs/2003.13830
- **Contribution to our design:** Provides a Transformer alternative and the distinction between translation-only learning and joint CTC gloss recognition/translation.
- **Qualification:** The joint approach needs gloss supervision. Our initial baseline does not include a CTC head. A hand-landmark Transformer would be an adaptation of its visual input stage.

## 3. Design Decisions and Evidence

| Decision | Proposed choice | Motivation |
|---|---|---|
| Prediction task | KSL video → Korean sentence | P1 distinguishes translation from gloss recognition |
| Visual representation | Two hands’ landmark coordinates and validity indicators | P2/P3 support keypoint-based translation; hand-only restriction is our experimental choice |
| Initial temporal model | One-layer GRU encoder | P2/P3 motivate a recurrent keypoint baseline |
| Alignment | Bahdanau decoder attention | P1/P3 motivate learned input-to-output attention |
| Training supervision | Paired Korean sentences | P3 supports translation without gloss labels |
| Normalization | Fixed-video geometric normalization, evaluated carefully | P2/P3 motivate preprocessing; exact proposal below is ours |
| Transformer | Optional second baseline | P4 motivates the architecture comparison |
| Auxiliary CTC | Excluded initially | P4 requires gloss annotations for joint recognition training |

These papers motivate the components; none proves that this exact combined hand-only design is optimal for our KSL data.

## 4. Define “Hand-Only” Precisely

The translation model receives:

- Left and right hand landmarks.
- Their positions over time.
- Hand/joint detection validity indicators.

It does not receive facial coordinates, mouth features, head orientation, torso landmarks, full-frame CNN features, or RGB appearance vectors.

An off-the-shelf detector may internally process full video frames to locate hands. Document that dependency, but pass only the specified hand observations to the translator. Explicit face/body features must not enter through normalization or an undocumented feature vector.

**Known representation limit:** Hand coordinates in image space do not explicitly describe the hand’s location relative to the forehead, mouth, or torso. Hand-to-body relationships can be linguistically important. This limitation must be acknowledged when interpreting the baseline.

## 5. Dataset and Split Requirements

Before implementation, confirm that the selected KSL dataset supplies:

1. Video or recoverable hand observations.
2. A matching Korean sentence for each sample.
3. Stable video identifiers.
4. Signer/session identifiers where available.
5. Valid access and permitted research use.

Use official splits when suitable. Otherwise, define train/validation/test partitions before augmentation, grouping related recordings and signer/session identities to match the intended evaluation.

For a signer-independent claim, ensure test signers are absent from training and validation. A random video split is not sufficient to establish that claim.

Keep alternate views, repeated recordings, and augmented variants of the same source out of different partitions. Inspect repeated target sentences as well: a restricted inventory tests a narrower problem than open-ended translation.

## 6. Proposed Feature Format

A compact first baseline can use 2D coordinates. This avoids assuming that estimated depth is metrically reliable or consistent between detector outputs.

| Array | Shape for one video | Meaning |
|---|---|---|
| Hand coordinates | `(T, 2, 21, 2)` | T frames, two hand slots, 21 landmarks, x/y |
| Validity mask | `(T, 2, 21)` | Whether each landmark observation is usable |
| Frame indices or timestamps | `(T,)` | Original timeline reference |
| Flattened coordinates | `(T, 84)` | `2 × 21 × 2` values |
| Coordinates plus joint masks | `(T, 126)` | 84 coordinates + 42 validity indicators |

These are **proposed dimensions**, not completed outputs or requirements copied from the papers. If the detector provides only hand-level validity, broadcast it explicitly rather than presenting it as independently measured joint confidence.

Use fixed left/right slots and inspect handedness consistency. Detector switches can create artificial movement.

A later 3D variant must document coordinate units, depth reliability, and how left/right observations share a coordinate frame.

## 7. Preprocessing

### 7.1. Extract and Validate

- Extract landmarks using one documented detector/version.
- Store source frame indices and validity indicators.
- Inspect detection failures, occlusion, and left/right switches.
- Define video exclusion criteria using training/validation analysis, then apply them consistently.

Missing detections are not the same as a hand being absent from the utterance.

### 7.2. Preserve Global Hand Motion

For a first geometric normalization, convert coordinates to aspect-preserving image coordinates, for example by dividing both x and y by the same image dimension such as the larger frame dimension.

If centering/scaling is used, derive one stable transform per video from valid hand observations and keep it fixed across frames. Avoid independently centering and scaling each hand in every frame: that would remove wrist trajectories, inter-hand distance, and size changes useful for signing.

Check whether the dataset’s framing makes this transform appropriate. Do not use facial or shoulder coordinates as anchors in a strict hand-only baseline.

Any additional dataset-level normalization statistics must be fitted on training data only. Compute geometric transforms from valid observations before filling missing values.

### 7.3. Missing Observations

For short internal gaps, consider interpolation with a documented maximum gap duration. Do not extrapolate arbitrarily across long gaps. Track imputed samples separately if interpolation is used.

After normalization, fill unresolved missing coordinates with a neutral value and append validity indicators. A coordinate value of zero alone must not mean both a valid position and missing data.

### 7.4. Temporal Sampling and Padding

Start with a deterministic sampling rule that preserves sequence order and covers the utterance. Choose a stride and maximum sequence length from training length statistics and validation performance.

Do not copy a fixed 50-frame choice blindly: short gestures and later timing comparisons may require finer resolution.

Batch videos by similar lengths where practical. Pad to the batch maximum and use sequence lengths plus attention masks so padded steps are not treated as observations.

Frame-level hand detection masks differ from sequence-padding masks. Both are needed.

For a later face comparison, retain exactly the same timeline and sampling rule across streams.

## 8. Model Architecture

### 8.1. Candidate Configuration

| Component | Starting specification |
|---|---|
| Frame input | 126 values: normalized 2D coordinates plus joint validity indicators |
| Input adapter | Linear projection from 126 to 128, followed by ReLU |
| Encoder | One-layer unidirectional GRU, hidden size 256 |
| Target embedding | 128 dimensions |
| Attention | Bahdanau additive attention over encoder outputs, with padding mask |
| Decoder | One-layer GRU, hidden size 256 |
| Output head | Learned projection to target-token vocabulary and softmax |
| Dropout | Start at 0.2 on suitable embeddings/representations |

These settings are a manageable initial design, not reproduced paper hyperparameters. A one-layer PyTorch GRU does not apply its built-in inter-layer dropout; explicit dropout layers would be needed where intended.

### 8.2. How It Works

1. Project each frame vector into an embedding.
2. Process embeddings in order with the GRU encoder.
3. Initialize the decoder from the encoder’s final valid hidden state.
4. Begin decoding with a beginning-of-sentence token.
5. Use attention to form a weighted context from the encoder outputs for each decoding step.
6. Combine the previous target-token embedding and attention context in the decoder.
7. Predict the next token and continue until an end token or maximum output length.

The projection mixes numerical input features. The GRU models changes over time. Attention connects encoded source positions with output-token generation. The decoder learns Korean output structure.

There is no explicit intermediate gloss sequence in this initial design.

## 9. Korean Text and Training Objective

Normalize reference text consistently and use one documented Korean-compatible tokenizer. A small subword vocabulary learned on training text is a candidate; verify the vocabulary size against corpus size rather than setting a large default.

Reserve beginning, end, padding, and unknown tokens where applicable. Do not fit a tokenizer on validation or test references.

**Loss:** Token cross-entropy against the reference sentence, excluding target padding positions.

Use teacher forcing during training: previous reference tokens are supplied as decoder inputs. At evaluation, generate using the model’s own predictions. Evaluation must not silently use reference prefixes and report those predictions as free generation.

If a video has several references, define the training policy explicitly, such as sampling one reference per epoch. Keep all views and references associated with that video in the same partition. Use all valid references consistently for evaluation where supported.

## 10. Initial Training Plan

| Choice | Starting proposal |
|---|---|
| Optimizer | Adam |
| Learning rate | 0.001, tune using validation only |
| Batch size | Start at 16; adjust for lengths and memory |
| Gradient clipping | Global norm 1.0 |
| Maximum epochs | 50 as a ceiling, with early stopping |
| Checkpoint selection | Validation generated-text BLEU-4 using a fixed tokenization/evaluation pipeline |
| Early stopping | Example patience of 5 validation evaluations |
| Decoding | Greedy decoding for the first reproducible baseline |
| Repetition | Prefer three random seeds where feasible; report variability |

These are proposals. Final choices depend on corpus size, hardware, and pilot results. Inspect validation loss and generated examples in addition to one metric, especially for small corpora where BLEU can be unstable.

Before full training, verify on a tiny training subset that the model can fit the paired examples. This diagnoses wiring and supervision problems; it is not a generalization result.

## 11. Augmentation Strategy

Begin without complex augmentation to make the baseline interpretable. P2 and P3 motivate temporal sampling/augmentation experiments later.

Potential extensions include mild temporal resampling and small coordinate perturbations after checking their linguistic plausibility.

Avoid automatically flipping left/right geometry or strongly warping timing. Such transformations can change meaningful spatial relations or remove the phenomenon we intend to study.

Apply augmentation only to training examples. Validation and test preprocessing must be deterministic. Sampled frames must preserve chronological order.

## 12. Evaluation

Report generated-text BLEU-4 and ROUGE-L using a fixed, documented Korean text processing pipeline. Record library/version and tokenization settings so scores remain reproducible.

Also include selected qualitative examples covering:

- Correct lexical content and sentence structure.
- Missing or substituted content.
- Repeated tokens and early termination.
- Detection failures and unusual sequence lengths.

Do not report gloss WER unless a separate gloss prediction task and references exist. A percentage-looking BLEU score is not sentence accuracy.

If evaluating repeated target sentences or a restricted sentence inventory, explain that scope. For signer-independent evaluation, report the split rule and signer counts.

Keep the test set for final evaluation; do not repeatedly choose model variants based on test scores.

## 13. Optional Transformer Comparison

P4 motivates an additional hand-only Transformer baseline after the recurrent pipeline works:

**The same hand features → linear projection + positional encoding → Transformer encoder–decoder → Korean text.**

Use the same data, tokenizer, and evaluation. Report capacity and training-budget differences. This comparison tests a sequence-model choice, not the effect of adding facial information.

The original paper uses CNN visual embeddings; replacing these with hand features is our adaptation. Do not import the joint CTC objective unless suitable gloss sequences are available and an explicit recognition experiment is intended.

## 14. Prepare for a Fair Hand-and-Face Experiment

Once the hand baseline is established, a possible progression is:

| Experiment | What changes | Main question |
|---|---|---|
| H | Hand input only | Baseline manual representation |
| H + F, early fusion | Add aligned facial features | Does the selected facial representation help? |
| H + F, separate streams | Add separate encoders/fusion | Does structured interaction improve on simple fusion? |
| H + shifted F | Perturb only the face timing | Is the model sensitive to relative timing? |

Keep hand extraction, split, target processing, and metrics consistent. Account for parameter-count differences and preserve comparable temporal resolution.

For temporal shifts, control padding, boundaries, missingness, and the encoder’s receptive field. Attention plots alone do not demonstrate causal influence or grammatical understanding.

This experiment series is our proposed project plan, not a single procedure reproduced from the four papers.

## 15. Expected Limitations and Interpretation

- Hand landmarks omit appearance details, facial grammar, gaze, head motion, and explicit hand-to-body geometry.
- Detector errors can limit performance independently of the translation architecture.
- Small or repetitive datasets can encourage sentence memorization.
- Missing facial input may matter for some distinctions but not every reference sentence.
- Text-only references may not encode the prosodic distinctions central to a later non-manual analysis.
- The reviewed papers use different datasets and annotations; their published scores are not expected targets for this baseline.

A weak baseline score would not automatically prove that manual information is insufficient. First check extraction, preprocessing, model fitting, data volume, and evaluation. Likewise, a strong score on a narrow sentence inventory would not establish general KSL translation ability.

## 16. Implementation Milestones

1. **Data audit:** Confirm video-to-text pairing, annotations, and evaluation scope.
2. **Split specification:** Finalize official or grouped partitions before augmentation.
3. **Feature prototype:** Extract a small hand sample and inspect geometry, validity, and handedness.
4. **Preprocessing:** Implement normalization, masks, and deterministic timeline handling.
5. **Translation prototype:** Implement projection, encoder, attention, decoder, and padding-aware loss.
6. **Sanity check:** Fit a tiny training subset and inspect free-generated outputs.
7. **Baseline training:** Select settings using validation only.
8. **Final report:** Evaluate the held-out set, document seeds/settings, and analyse errors.
9. **Controlled extension:** Add face features only after the hand-only pipeline is stable.

## 17. Final Baseline Design Statement

We propose a gloss-free hand-landmark-to-Korean translation baseline using a GRU encoder, Bahdanau attention, and a GRU decoder. Camgoz et al. (2018) motivate the sequence-to-sequence translation formulation; Ko et al. (2019) and Kim et al. (2022) motivate keypoint inputs and careful normalization/sampling; Camgoz et al. (2020) motivate a later Transformer comparison and clarify the requirements of auxiliary gloss supervision. The hand-only restriction, feature format, and starting settings are project choices to validate, not an exact reproduction or claimed optimal model.
