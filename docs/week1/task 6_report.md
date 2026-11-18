# Week 1 — Literature Review & Baseline Design (KSL Translation)
**Task 6: Define the initial training and evaluation strategy.**

## What Can Be Applied to Our Project?

Our project investigates whether facial information and its timing relative to hand movements improve Korean Sign Language translation. The reviewed papers inform a staged training and evaluation strategy, beginning with a hand-only reference model.

At this Week 1 stage, the following is a proposed plan. No data preparation, feature extraction, implementation, or training is assumed complete.

### 1. Give Each Paper a Specific Role

| Paper | Principle we can apply |
|---|---|
| Ko et al. — Human Keypoint Estimation | Translate structured visual sequences into Korean text; document normalization, sampling, and tokenization |
| Camgoz et al. — Sign Language Transformers | Separate recognition from translation objectives and use validation to guide model and decoding choices |
| Kim et al. — Keypoint Translation without Glosses | Establish sentence-supervised training and test preprocessing through controlled ablations |
| Zhou et al. — GFSLT-VLP | Consider visual–language pretraining as a later experiment and account for augmentation interactions |
| Chen et al. — Multi-Modality Transfer Learning | Document component initialization, freezing, supervision, and learning rates when transferring pretrained models |

These principles motivate our design. They do not establish that our exact configuration will be optimal.

### 2. Audit the Dataset Before Training

First confirm:

- Which KSL dataset and subset we will use.
- Whether every selected video has a corresponding Korean sentence.
- Whether gloss sequences and signer/session identifiers are available.
- Whether both hands and relevant facial regions are visible.
- Whether repeated recordings or alternate camera views can be identified.

Create a manifest linking each video to its references, available metadata, and assigned split.

The sentence references must also be checked for our research question. If they do not express a particular non-manual distinction, ordinary translation metrics may not measure whether that distinction is preserved.

### 3. Freeze the Data Split

Use suitable official splits where available. Otherwise, choose a grouped split that matches the intended generalization claim.

For example, evaluating unseen signers requires holding out signer identities rather than randomly dividing videos.

Keep related recordings, alternate views, and augmented copies within the same partition. Fit dataset-dependent preprocessing and tokenizers using training data only.

| Partition | Purpose |
|---|---|
| Training | Learn model parameters and perform project-specific pretraining |
| Validation | Select hyperparameters, checkpoints, and decoding settings |
| Test | Evaluate the finalized experimental configurations |

Do not claim signer-independent evaluation if signer identities cannot be verified.

### 4. Establish a Compact Hand-Only Baseline

A proposed starting architecture is:

**Video → hand landmark extraction → normalization → feature projection → GRU encoder → Bahdanau attention → GRU decoder → Korean sentence**

Train the translator directly from video–sentence pairs using target-token cross-entropy, excluding padding.

This combines ideas from the reviewed papers. It is our adaptation rather than an exact reproduction of one system.

The translator should receive the agreed hand features and validity information. Preserve useful wrist trajectories and relative hand positions when choosing normalization.

### 5. Use a Small, Explicit Starting Configuration

| Item | Proposed initial choice |
|---|---|
| Optimizer | Adam |
| Initial learning rate | 0.001 |
| Batch size | Start at 16; adjust for sequence lengths and memory |
| Hidden dimension | 256 |
| Dropout | Start at 0.2 on appropriate representations |
| Gradient clipping | Global norm 1.0 |
| Maximum training duration | Up to 50 epochs |
| Checkpoint selection | Validation corpus BLEU-4 from freely generated sentences |
| Initial decoding | Greedy decoding |
| Repeated training | Prefer three seeds when feasible |

These are project starting choices, not validated settings.

Use one coherent learning-rate and stopping policy. For example, a validation-driven learning-rate reduction must occur early enough to allow further training before early stopping.

If using a single-layer GRU, apply explicit dropout where intended; built-in inter-layer dropout does not provide regularization between nonexistent recurrent layers.

### 6. Verify the Pipeline Before Full Training

Before interpreting model performance:

1. Manually check several video–reference pairs.
2. Inspect extracted features, timestamps, and missing detections.
3. Verify input lengths, padding masks, and attention masks.
4. Confirm that target padding is excluded from the loss.
5. Check beginning-of-sentence and end-of-sentence handling.
6. Attempt to fit a tiny training subset.
7. Inspect freely generated outputs.

During training, shifted reference tokens may be used as decoder inputs. During evaluation, the decoder must generate from its own previous predictions.

Successful tiny-subset fitting is a debugging check, not evidence of generalization.

### 7. Treat Preprocessing as an Experimental Factor

Begin with deterministic, order-preserving sampling and a documented normalization method.

Then test changes separately:

| Experiment | Main factor changed |
|---|---|
| Normalization comparison | Coordinate transformation |
| Sampling comparison | Temporal resolution |
| Augmentation comparison | Training-time variation |
| Architecture comparison | Temporal encoder |

Keep validation and test processing deterministic initially.

Save original frame indices or timestamps and distinguish missing detections from sequence padding. Later hand and face streams should use the same source timeline.

### 8. Add Facial Information Under Matched Conditions

Once the hand-only pipeline is reliable, compare:

| Condition | Purpose |
|---|---|
| Hand-only | Establish the manual reference |
| Hand + face with simple fusion | Test whether selected facial information helps |
| Separate hand/face encoders with fusion | Test whether a more structured interaction helps |
| Hand + temporally shifted face | Examine sensitivity to relative timing |

Keep splits, references, scoring, and training procedures comparable. Report differences in parameter counts and training budgets.

For a timing perturbation experiment, keep the trained model fixed and shift the facial sequence at evaluation. Control sequence boundaries, padding, and missing detections.

A performance decrease indicates sensitivity to the perturbation. It does not by itself prove understanding of facial grammar.

### 9. Reserve Transfer Learning for a Separate Extension

The pretraining papers suggest possible later improvements:

- Pretrain paired visual and textual representations.
- Adapt a suitable pretrained language model.
- Use a learned mapper between incompatible representations.
- Freeze selected pretrained components to reduce training cost.
- Apply smaller learning rates to pretrained parameters than to new layers.

These options should follow a working supervised baseline.

Check Korean language support, tokenizer compatibility, memory requirements, and input interfaces before choosing a pretrained model.

Record external weights, training sources, additional optimization steps, and frozen layers. Do not introduce pretraining and facial input simultaneously if the aim is to isolate the facial contribution.

### 10. Match Supervision to Available Labels

| Available annotations | Suitable initial objective |
|---|---|
| Korean sentence pairs | Translation cross-entropy |
| Sentence pairs plus usable gloss sequences | Translation loss; optional auxiliary CTC |
| Paired videos and sentences for pretraining | Optional contrastive or reconstruction objectives |

MMTLB uses gloss supervision, whereas GFSLT-VLP is gloss-free. These methods therefore have different annotation requirements.

Gloss supervision is not a prerequisite for our proposed first baseline. If CTC is added, verify that target sequences are compatible with the encoder’s temporal output lengths.

### 11. Use a Fixed Korean Evaluation Procedure

Report corpus BLEU-4 and chrF for generated Korean sentences. Optional ROUGE-L can support comparison with reviewed studies.

Document:

- Text reconstruction from model tokens.
- Korean evaluation tokenization.
- Unicode, punctuation, and spacing policies.
- Scorer versions and exact configurations.
- Reference counts and video-to-reference mappings.
- Decoding settings and maximum generation length.

Use gloss WER only if the model produces gloss sequences with corresponding references.

BLEU and chrF are reference-overlap scores, not accuracy percentages.

### 12. Combine Scores with Error Analysis

Inspect translations for:

- Missing or incorrect actions and entities.
- Negation and quantity errors.
- Repetition and incomplete generation.
- Failures associated with poor feature extraction.
- Differences involving independently identified non-manual cues.

Where feasible, use qualified KSL assistance to assess a small annotated subset relevant to facial meaning.

Attention maps may support inspection, but they cannot replace controlled comparisons or linguistic assessment.

### 13. Save Enough Information to Reproduce Results

For every run, retain:

- Dataset manifest and split definitions.
- Extraction, normalization, and sampling settings.
- Tokenizer artifacts.
- Model and optimizer configuration.
- Random seed and checkpoint-selection rule.
- Selected checkpoint.
- Generated translations and reference mappings.
- Metric settings and scores.
- Training time and external pretraining information.

Keep empty or failed predictions in evaluation rather than silently removing them.

### Proposed Experiment Record

| Experiment | Input | Additional pretraining | BLEU-4 ↑ | chrF ↑ | Notes |
|---|---|---|---|---|---|
| Initial baseline | Hands | None beyond the documented extractor | Not run | Not run | Verify basic translation |
| Multimodal baseline | Hands + face | Matched to manual baseline | Not run | Not run | Test facial contribution |
| Timing perturbation | Hands + shifted face | Same fixed multimodal checkpoint | Not run | Not run | Test timing sensitivity |
| Optional transfer experiment | Fixed input condition | Explicitly documented | Not run | Not run | Test pretraining separately |

### Main Application

The reviewed papers support beginning with a reproducible sentence-supervised baseline, validating the data and generation pipeline, and introducing additional factors through controlled experiments. This gives us a clearer basis for investigating whether facial information and its relative timing improve KSL translation.

---
## Paper 01 — Neural Sign Language Translation based on Human Keypoint Estimation

- **Paper page:** https://arxiv.org/abs/1811.11436
- **Reference for the version reviewed:** Ko, S.-K., Kim, C. J., Jung, H., & Cho, C. (2019). *Neural Sign Language Translation based on Human Keypoint Estimation*. arXiv:1811.11436v2.

### 1. Purpose and Approach

The paper translates sign videos using normalized facial, hand, and body keypoints. It compares recurrent sequence-to-sequence models, attention-based variants, and a Transformer.

**General pipeline:** Video → OpenPose landmarks → coordinate normalization → sampled frames → translation model → Korean text.

Its relevance to our project is the practical strategy for learning sentence translation from structured visual features. The paper’s input is not hand-only, so adopting its ideas for our manual baseline is an adaptation.

### 2. Dataset and Split Strategy in the Paper

KETI contains 14,672 videos of 419 word items and 105 emergency-related sentence items, recorded from front and side views by fourteen signers.

- Training and validation use ten signers.
- Testing uses four different signers.
- Sentence items have five Korean reference sentences.
- Gloss annotations are also available.

The held-out signers support a signer-generalization evaluation. The restricted sentence inventory remains an important qualification: unseen signers do not imply unseen sentence meanings or unrestricted translation.

### 3. Training Settings Reported by the Authors

| Item | Paper-reported setting |
|---|---|
| Framework | PyTorch |
| Optimizer | Adam |
| Training duration | 50 epochs |
| Initial learning rate | 0.001 |
| Learning-rate decay | Factor 0.5 every 20 epochs |
| Dropout probability | 0.8 |
| Gradient-clipping threshold | 5 |
| Recurrent hidden size | 256 |
| Transformer input/output dimension | 256 |
| Batch size | 128 |
| Frame count | 50 by default |
| Augmentation factor | 100 by default |
| Keypoint normalization | Object 2D normalization |
| Korean tokenization | Kkma POS tagger in KoNLPy |

The Transformer uses its own scheduled Adam configuration as described in the paper; do not assume every recurrent training setting applies unchanged to it.

The high dropout is justified by the authors in relation to limited data. It is not automatically a suitable value for our future model. Likewise, batch size, frame count, and augmentation factor are paper settings, not mandatory project settings.

### 4. Preprocessing and Augmentation Lessons

The paper reports using 124 selected 2D landmarks, equivalent to 248 coordinates per frame. It standardizes x and y coordinates separately using their means and standard deviations within the frame’s landmark vector.

It also samples frames across videos and uses randomized frame selection for augmentation. The main transferable principle is to account for sequence length and data variation explicitly.

For a hand-only model, the coordinate set and normalization geometry differ. We should not copy a whole-body normalization method without checking which movement or inter-hand information it removes.

### 5. Evaluation in the Paper

The authors report BLEU, ROUGE-L, METEOR, and CIDEr, as well as a restricted accuracy comparison between sentence-level and gloss-level annotations.

The Table 3 attention-model comparison includes these test BLEU values:

| Model | Reported test BLEU |
|---|---:|
| Vanilla seq2seq | 50.80 |
| Bahdanau attention | 63.38 |
| Luong attention | 65.26 |
| Transformer | 66.58 |

These are reported BLEU values, not accuracy percentages, and are not numerical targets for our dataset. The table labels the measure BLEU; exact implementation/order settings should be verified before claiming equivalence with a newly configured BLEU-4 scorer.

Multiple Korean references and morphological tokenization affect interpretation. Our evaluation must document its own reference mapping and tokenization rather than assume scores are directly comparable.

## 6. Initial Project Strategy

The plan below is proposed for our project. It is not a reproduction of the complete paper configuration.

### Phase A — Audit the Data Before Modelling

Confirm:

1. Which KSL dataset and permitted subset will be used.
2. Whether each video has a Korean sentence reference.
3. Whether gloss annotations exist, without assuming they are required for the first baseline.
4. Whether signer, session, repeated-recording, and camera-view identities can be recovered.
5. Whether hands and relevant facial regions are sufficiently visible.
6. Whether references preserve distinctions relevant to our eventual non-manual analysis.

Create a manifest containing video ID, path, references, signer/session where available, split, and quality notes. Do not invent unavailable signer identifiers or claim signer independence without evidence.

### Phase B — Freeze the Data Split

Use appropriate official splits where available. Otherwise group related recordings before partitioning. For a signer-independent objective, hold out signers rather than randomly splitting videos.

Keep alternate views, repeated recordings, and augmented variants of a source sample in the same partition. Fit dataset-dependent statistics and tokenizers on training data only.

Use validation for model and decoding choices. Reserve test data for evaluation after those choices are fixed.

### Phase C — Build a Small Feature Prototype

Start with a small training-only sample:

- Extract both hands consistently.
- Inspect left/right assignment and missing detections.
- Save original frame indices or timestamps.
- Choose normalization that preserves trajectories and inter-hand geometry.
- Retain validity masks rather than relying on zero coordinates alone.

A hand-only representation should not accidentally include face or body features. Document any full-frame processing internal to the detector separately from translator inputs.

### Phase D — Establish the Hand-Only Translator

**Candidate pipeline:** Hand features → learned projection → GRU encoder → Bahdanau attention → GRU decoder → Korean sentence.

This is a manageable first sequence-to-sequence baseline motivated by the reviewed keypoint work. No intermediate gloss prediction is required for sentence-supervised training.

A Transformer comparison can follow once data loading, masking, generation, and evaluation are reliable. Do not vary the input modality and temporal architecture simultaneously when trying to isolate facial benefit.

## 7. Proposed Initial Training Configuration

| Item | Project starting choice | Relation to the paper |
|---|---|---|
| Objective | Target-token cross-entropy, excluding padding | Translation objective; exact implementation is ours |
| Optimizer | Adam |
| Learning rate | 0.001 initially | Paper-inspired starting point, validate locally |
| Batch size | Start at 16; adjust to sequence lengths and memory | Smaller than the paper; practical proposal |
| Encoder/decoder hidden size | 256 | Paper-inspired starting size |
| Dropout | Start at 0.2 on appropriate representations | Deliberately not copying the paper’s high 0.8 |
| Gradient clipping | Global norm 1.0 | Project choice; paper reports threshold 5 |
| Maximum duration | Up to 50 epochs with early stopping | Ceiling, not a guarantee that 50 epochs are needed |
| Checkpoint criterion | Validation corpus BLEU-4 under a fixed scorer |
| Early stopping | Initial patience of 5 validation evaluations |
| Decoding | Greedy decoding initially |
| Repeated runs | Prefer three seeds when feasible |

These settings are candidate defaults, not validated outcomes. Adjust using training and validation evidence, then record final values.

For a single-layer GRU, built-in inter-layer dropout does not provide the intended regularization; explicit dropout on selected embeddings/outputs would be needed. Padding masks and sequence lengths must be handled independently of dropout.

### 7.1. Teacher Forcing and Generation

During training, provide shifted reference tokens as decoder inputs. Compute loss against the next reference token, ignoring padding.

During validation/test translation generation, use the model’s own previous predictions. Do not report teacher-forced token predictions as freely generated sentence quality.

For multiple references, define a training policy such as sampling one reference per video per epoch. Avoid duplicating a video across splits through its alternative references.

### 7.2. Learning-Rate Policy

The paper uses stepwise decay for its recurrent models. For our initial run, a fixed documented step schedule is an option, but validate it against observed learning behaviour before adopting it.

Do not change schedules repeatedly based on test performance. If using validation-driven reduction, specify the monitored quantity, direction, patience, and interaction with early stopping.

## 8. Sampling and Augmentation Strategy

Begin with deterministic, order-preserving frame sampling and no complex augmentation. Choose temporal resolution from training length statistics and validation evidence rather than automatically adopting 50 frames.

Once the baseline works, test modest temporal resampling separately. Avoid large timing distortions or automatic mirroring without checking linguistic consequences.

- Augment training samples only.
- Keep validation and test preprocessing deterministic.
- Preserve sampling indices.
- For later face inputs, maintain a shared source timeline.
- Distinguish sequence padding from genuine detection failures.

An augmentation factor of 100 from the paper is not a requirement or a substitute for diverse independent samples.

## 9. Sanity Checks Before Full Training

1. Verify video-to-reference pairing manually on a few examples.
2. Inspect feature plots and check coordinate/mask shapes.
3. Confirm padded time steps are excluded from relevant encoder/attention operations.
4. Confirm target padding is excluded from loss.
5. Fit a tiny training subset to check that the model can learn the mapping.
6. Check beginning/end token handling and free generation.
7. Run the scoring procedure on known identical and clearly different text pairs.

Tiny-subset fitting is a diagnostic, not evidence of generalization. If it fails, fix the pipeline before interpreting full-run performance as a linguistic limitation.

## 10. Evaluation Strategy

### 10.1. Primary Translation Metrics

Report **corpus BLEU-4 and character-only chrF** for generated Korean sentences. Optional ROUGE-L can aid literature comparison.

BLEU and chrF are not accuracy percentages. chrF is a project choice from the broader metric review, not a metric evaluated in this paper.

Record:

- Scorer names, versions, and configuration signatures where available.
- Korean evaluation tokenization.
- Unicode, spacing, punctuation, and case handling.
- chrF character orders, beta, and whitespace policy.
- Reference count and aggregation procedure.
- Decoding and maximum output length.

For an initial original-paper-style chrF configuration from the separate metric review, character orders 1–6 and beta = 1 are candidates. Fix the setting before final comparisons rather than selecting it to maximize a test gain.

### 10.2. WER Only for an Explicit Recognition Task

If the model generates only Korean sentences, gloss WER is not applicable.

If gloss supervision and a recognition head are later added, evaluate decoded gloss sequences with gloss WER in a separate column. Recognition loss, gloss WER, and sentence translation scores are different quantities.

### 10.3. Qualitative Error Analysis

Inspect a small, clearly selected sample for:

- Missing or substituted actions/entities.
- Negation and quantity errors.
- Repeated words or incomplete sentences.
- Detection failures and unusually long/short inputs.
- Differences relevant to independently annotated non-manual phenomena.

References may not encode all emphasis or stance distinctions. If those are central, suitable annotations or qualified KSL review are needed beyond ordinary overlap metrics.

## 11. Experiment Order and Fair Comparisons

| Step | Experiment | Main question |
|---|---|---|
| 1 | Hand-only GRU baseline | Does the basic translation pipeline learn and generalize? |
| 2 | Hand-only preprocessing/regularization ablation | Which documented changes improve this baseline? |
| 3 | Hand + face early fusion with comparable setup | Does the selected facial input add useful information? |
| 4 | Separate-stream/fusion extension | Does structured interaction help beyond simple fusion? |
| 5 | Controlled facial timing shifts | Is the trained model sensitive to relative timing? |
| Optional | Hand-only Transformer | Does another temporal architecture improve the manual baseline? |

Change one main factor at a time. Keep splits, references, tokenizer, scorer, and decoding matched. Report parameter-count or supervision changes that prevent a perfectly matched comparison.

For timing shifts, explicitly distinguish test-time perturbation from training a new shifted-input model. Control boundary handling, missingness, and sequence length. A decrease under perturbation does not itself prove understanding of KSL grammar.

## 12. Model Selection and Final Reporting

Select checkpoints and hyperparameters using validation data. Monitor validation loss, generated metrics, and examples, but keep one declared checkpoint rule.

When feasible, repeat the finalized configuration across seeds and report mean/variation. Keep test references and evaluation IDs fixed and do not silently discard empty predictions.

Retain:

- Dataset manifest and split definitions.
- Feature extraction/normalization configuration.
- Tokenizer artifacts fitted on training data.
- Training configuration, seeds, and selected checkpoints.
- Generated sentences and reference mappings.
- Metric configuration and qualitative observations.

### Proposed Results Template

| Model | Supervision | Selection rule | Test BLEU-4 ↑ | Test chrF ↑ | Gloss WER ↓ | Notes |
|---|---|---|---|---|---|---|
| Hand-only baseline | Sentence pairs | Validation BLEU-4 | Not run | Not run | N/A | Initial baseline |
| Hand + face | Same sentence pairs | Same rule | Not run | Not run | N/A unless added | Modality comparison |
| Shifted-face condition | Specify perturbation protocol | Fixed protocol | Not run | Not run | Same applicability | Timing sensitivity |

## 13. Risks and Interpretation

- A small repeated sentence inventory can encourage memorization.
- Unseen-signer evaluation does not automatically evaluate unseen sentence meanings.
- Low-quality landmarks can obscure the benefit of an otherwise useful representation.
- Excessive normalization or sampling can remove meaningful movement/timing.
- A weak manual baseline may reflect engineering problems rather than fundamental insufficiency of hands.
- Improved automatic scores do not alone establish preservation of facial grammar.
- The paper’s scores, dropout, batch size, and augmentation factor are not guaranteed targets or optimal choices for our corpus.

## 14. What We Can Apply from This Paper

The most useful transferable ideas are a structured keypoint-to-sentence pipeline, explicit normalization and sampling, held-out-signer awareness, gradient control and regularization, Korean tokenization, and evaluation against multiple valid references where available.

For our project, apply those principles through a small reproducible hand-only baseline first. Introduce facial input, fusion mechanisms, and timing tests only after data handling and generated-text evaluation are stable. Treat every proposed setting as a choice to validate, rather than assume that reproducing a hyperparameter reproduces the paper’s result.

## 15. Literature Review Summary

Ko et al. (2019) demonstrate a practical training and evaluation setup for landmark-based KSL translation, including coordinate normalization, randomized frame selection, Adam training, regularization, Korean morphological tokenization, and testing on held-out signers. The study informs our initial experimental structure, while its multimodal inputs and restricted emergency-domain data differ from our proposed hand-only baseline. Our strategy therefore adapts its principles, validates settings on training/validation data, and preserves a controlled path toward later hand-plus-face and temporal-alignment experiments.

---

## Paper 02 — Sign Language Transformers: Joint End-to-end Sign Language Recognition and Translation

- **Paper page:** https://arxiv.org/abs/2003.13830
- **Reference:** Camgoz, N. C., Koller, O., Hadfield, S., & Bowden, R. (2020). *Sign Language Transformers: Joint End-to-end Sign Language Recognition and Translation*. CVPR.

### 1. Purpose and Training Approach

The paper jointly learns continuous sign recognition and sentence translation. A visual Transformer encoder is supervised through gloss recognition, while a Transformer decoder generates written text from continuous encoder representations.

**Translation path:** Video → CNN spatial embeddings with positional encoding → Transformer encoder → Transformer decoder → sentence.

**Auxiliary recognition path:** Encoder outputs → gloss classifier → CTC recognition objective.

The sentence decoder does not have to consume a hard, decoded gloss sequence first. However, the joint model still uses gloss annotations during training.

For our proposed hand-landmark baseline, replacing the CNN input with a feature projection would be an adaptation, not an exact reproduction.

### 2. Paper-Reported Implementation and Training Settings

| Item | Reported setting |
|---|---|
| Framework | Modified JoeyNMT, primarily PyTorch; TensorFlow CTC beam decoding |
| Transformer hidden size | 512 |
| Attention heads | 8 per layer |
| Initialization | Xavier |
| Dropout | 0.1 on Transformer layers and word embeddings |
| Optimizer | Adam |
| Initial learning rate | 0.001 |
| Adam beta values | beta1 = 0.9, beta2 = 0.998 |
| Weight decay | 0.001 |
| Batch size | 32 |
| Validation frequency | Every 100 training iterations |
| Plateau patience | 8 validation evaluations |
| Learning-rate reduction | Multiply by 0.7 on plateau |
| Learning-rate endpoint | Continue until below 0.000001 |
| Development decoding | Greedy |
| Final decoding exploration | Beam settings reported from 0 to 10; length penalty alpha from 0 to 2 |
| Decoder-setting selection | Development set, then fixed for test |

The paper’s scheduler description says the development score should “decrease.” That direction suits an error or loss, whereas translation BLEU should increase. For implementation, explicitly identify the monitored quantity and its optimization direction rather than copy this wording into an ambiguous scheduler.

These settings belong to the paper’s architecture and experimental environment. They are not automatically suitable for our smaller proposed model or KSL dataset.

### 3. Joint Objective and Annotation Requirements

The conceptual training objective is:

`L_total = lambda_R × L_recognition + lambda_T × L_translation`

- CTC supervises the ordered gloss sequence without manual sign timestamps.
- Translation supervision trains target-sentence generation.
- The loss weights determine the relative importance of the two tasks.

The joint configuration requires both gloss sequences and sentence translations. Sentence pairs alone support a translation-only baseline, not the full recognition-supervised objective.

CTC also needs enough encoder time steps to align the target sequence. Temporal downsampling must account for target length and repeated labels; otherwise, some training alignments can become impossible.

### 4. Validation and Recognition–Translation Trade-offs

Selected Table 1 values:

| Configuration | Dev WER ↓ | Dev BLEU-4 ↑ | Test WER ↓ | Test BLEU-4 ↑ |
|---|---:|---:|---:|---:|
| Translation-only Sign2Text | — | 20.69 | — | 20.17 |
| Joint “Best Recog.” | 24.61 | 22.12 | 24.49 | 21.80 |
| Joint “Best Trans.” | 24.98 | 22.38 | 26.16 | 21.32 |

The “Best Trans.” configuration has higher development BLEU but lower test BLEU than “Best Recog.” This illustrates why development selection and held-out performance must remain distinct.

Do not report 22.38 as a test result. Do not select whichever configuration performs best on the test set after seeing these outcomes.

These German benchmark scores are not target values for our KSL experiment.

### 5. What Can Be Applied to Our Project?

#### A. Use a Staged Experiment Plan

First establish the sentence-supervised hand-only GRU baseline from the initial strategy. Once preprocessing, masking, generation, and scoring work, consider a hand-only Transformer using the same inputs.

This separates an architecture comparison from the later question of whether facial input helps.

**Candidate Transformer extension:** Hand features → projection + positional information → small Transformer encoder–decoder → Korean text.

Do not copy the full 512-dimensional network solely because it appears in the paper. Choose a size using available data, hardware, and validation evidence.

#### B. Treat Joint Gloss Supervision as Optional

Audit the selected KSL dataset before deciding whether to add CTC. If suitable gloss sequences exist, compare translation-only and joint training under clearly labelled conditions.

If gloss labels are unavailable, continue with sentence supervision. No gloss annotations should be assumed to exist merely because the reviewed benchmark has them.

#### C. Define Validation Frequency in Useful Units

The paper evaluates every 100 iterations. For our dataset, choose a frequency that provides useful feedback without spending most training time generating validation translations.

Record validation cadence in steps or epochs and define patience in the same units. Eight evaluations are not necessarily eight epochs.

#### D. Coordinate Learning-Rate Reduction and Early Stopping

A proposed validation-driven schedule is:

1. Train and periodically evaluate generated validation translations.
2. Track the declared monitored quantity, with the correct direction.
3. Reduce the learning rate after a defined plateau.
4. Allow a defined opportunity for learning after a reduction.
5. Stop when the documented stopping criterion is met.

If early-stopping patience expires before scheduler patience, the reduction will never be used. The final configuration must avoid that inconsistency.

For example, if retaining the earlier five-evaluation early-stop proposal, any plateau reduction should occur earlier, or stopping should allow a documented post-reduction interval. These are project scheduling choices, not settings taken from this paper.

#### E. Separate Checkpoint Selection from Decoder Tuning

Select model settings on validation data. Start with greedy decoding for a reproducible baseline; investigate a small beam/length-penalty search only after training is stable.

Record the validation budget used for both. Keep the selected policy fixed during final testing and controlled modality comparisons, or explain differences explicitly.

#### F. Keep Training Loss and Generated Metrics Distinct

Monitor training/validation loss to diagnose optimization. Use generated sentence metrics for translation reporting.

If a recognition head exists, evaluate decoded gloss WER separately. A lower CTC loss or better WER does not guarantee better sentence translation.

### 6. Combined Strategy from Papers 01 and 02

| Decision | Ko et al. (2019) lesson | Camgoz et al. (2020) lesson | Proposed application |
|---|---|---|---|
| Input | Structured keypoint sequences | Positionally encoded visual embeddings | Begin with hand features; adapt representations explicitly |
| First model | GRU/attention is practical | Transformer provides another temporal architecture | GRU first, optional Transformer comparison |
| Learning rate | Fixed step decay | Development-driven plateau reduction | Choose one coherent documented schedule |
| Regularization | High dropout for their limited data | Lower Transformer dropout plus weight decay | Tune locally; do not treat values as interchangeable |
| Supervision | Sentence/gloss experiments | Explicit joint CTC and translation objective | Sentence-only first; optional CTC if annotations permit |
| Evaluation | Korean text and multi-reference considerations | WER/BLEU separation and decoder tuning | Match metrics to outputs and keep validation/test separate |

### 7. Updated Initial Training and Evaluation Plan

1. Audit KSL data, annotations, references, and signer/session identities.
2. Freeze splits and prevent related-recording or augmentation leakage.
3. Build and inspect a small hand-feature prototype with timestamps and masks.
4. Implement a compact GRU–attention sentence translator and verify tiny-subset fitting.
5. Train with a coherent scheduler/stopping policy selected on validation data.
6. Score free-generated Korean text using documented BLEU-4 and chrF settings.
7. Fix decoding settings using validation only and report final held-out results.
8. Consider a hand-only Transformer as a separately labelled architecture comparison.
9. Add facial input while keeping other conditions comparable.
10. Add controlled timing perturbations after an aligned multimodal model works.
11. Consider joint gloss supervision only if appropriate annotations and resources are available.

The order is a proposed project workflow, not a claim that either paper implemented our hand–face timing study.

### 8. Limitations and Risks

- Transformer training can be data- and compute-sensitive; attention is not automatically better for our corpus.
- The original system uses video appearance embeddings and German targets, unlike our proposed hand features and Korean targets.
- Gloss-supervised and sentence-only configurations have different annotation advantages.
- Temporal downsampling can affect both CTC feasibility and future timing analysis.
- Beam settings and checkpoint selection can change scores independently of input modality.
- A well-controlled evaluation still does not make BLEU/chrF a direct measure of non-manual grammatical understanding.

### 9. Literature Review Summary

Camgoz et al. (2020) provide a Transformer training framework with optional joint CTC recognition and translation supervision, development-driven scheduling, and validation-selected decoding. For our initial strategy, the main applications are explicit annotation requirements, coherent validation/scheduling rules, separate recognition and translation metrics, and controlled architecture comparisons. We will retain a simple sentence-supervised manual baseline first, introducing Transformer or joint-recognition extensions only as clearly defined later experiments.

---

## Paper 03 — Keypoint based Sign Language Translation without Glosses

- **Paper page:** https://arxiv.org/abs/2204.10511
- **Reference:** Kim, Y., Kwak, M., Lee, D., Kim, Y., & Baek, H. (2022). *Keypoint based Sign Language Translation without Glosses*. arXiv:2204.10511v2.

### 1. Purpose and Approach

The paper translates keypoint sequences directly into written sentences without requiring intermediate gloss labels. It emphasizes that normalization and frame processing materially affect learning.

**Pipeline:** Video → landmark extraction → body-part-specific normalization → frame selection/augmentation → bidirectional GRU encoder → Bahdanau attention → GRU decoder → text.

The full representation includes more than hands. A hand-only version would be our adaptation.

“Without glosses” means the translation model does not require gloss targets; it still needs paired sentence supervision, and its landmark extractor can depend on pretrained models.

### 2. Paper-Reported Training Settings

| Item | Reported setting |
|---|---|
| Framework | PyTorch |
| Hardware | NVIDIA RTX A6000; AMD EPYC 7302 CPU |
| Optimizer | Adam |
| Objective | Cross-entropy |
| Learning rate | 0.001 |
| Training duration | 100 epochs |
| Dropout | 0.5 |
| Hidden-state dimension | 512 |
| Encoder | Bidirectional GRU |
| Decoder | GRU with Bahdanau attention |
| Korean tokenization | MeCab POS tagger through KoNLPy |
| German tokenization | NLTK-based processing |
| Reported metrics | BLEU-4, ROUGE-L, METEOR |

These values are not validated starting settings for our corpus. Do not invent unreported batch size, clipping, or stopping details from this summary. A reproduction would require checking the authors’ full implementation.

The 100-epoch duration does not establish that our initial baseline should train twice as long as the 50-epoch configuration discussed in Paper 01.

### 3. Normalization and Frame Selection

#### Body-Part-Specific Normalization

The authors investigate geometric normalization tailored to body parts, comparing it with alternatives such as standardization and other reference-based transforms.

**Transferable lesson:** Normalization is an experimental factor. A transform that makes coordinates look standardized can also remove relevant scale, position, or movement information.

For our hand-only input, check whether normalization preserves wrist trajectories and relative hand geometry. Do not copy a body-referenced formula using shoulder or facial anchors while describing the resulting input as strictly hand-only without disclosing that dependency.

#### SASS: Stochastic Augmentation and Skip Sampling

The paper combines temporal sampling and augmentation to adjust videos toward a representative frame count. It compares sampling-only, augmentation-only, and combined approaches.

The input remains temporally ordered. This is not permission to shuffle video frames arbitrarily.

For our future timing analysis, document which original frames correspond to each sampled time step. Apply a shared sampling schedule across hand and face streams so unrelated sampling noise does not create artificial misalignment.

### 4. Dataset Splits and Source Cautions

The paper describes its available KETI material as having ten signers and no supplied test partition, and reports a random approximately 8:1:1 split. It lists 6,043 training, 800 development, and 801 test videos.

This differs from Paper 01’s fourteen-signer dataset description and held-out-signer evaluation. Treat these as different reported data usages rather than assume the datasets/splits are identical.

**Consequences:**

- Random video splitting does not establish signer-independent generalization.
- Alternate views and related recordings should be checked for cross-partition leakage.
- Scores from these two papers cannot be compared as a controlled model improvement on an identical split.

The text also contains an inconsistency: later input-shape notation uses a leading count of 6,403, which differs from the listed 6,043 training videos. Do not copy that shape as an authoritative project requirement.

For PHOENIX14T, the reported train/development/test counts are 7,096 / 519 / 642.

### 5. Selected Results and Their Scope

The paper reports the following final translation results:

| Dataset | Development BLEU-4 ↑ | Test BLEU-4 ↑ |
|---|---:|---:|
| KETI, paper’s split | 85.30 | 84.39 |
| PHOENIX14T | 12.81 | 13.31 |

These are reference-overlap scores, not accuracy percentages. They reflect different datasets, languages, sentence inventories, and evaluation conditions.

The preprocessing ablations motivate testing normalization and sampling. They do not establish that a particular preprocessing method is universally best or that a hand-only KSL model should achieve these numbers.

### 6. What Can Be Applied to Our Project?

#### A. Keep the First Baseline Gloss-Free

If our KSL data provides videos and Korean sentences but no usable gloss labels, direct sentence-supervised training is viable as a design direction.

Do not make CTC recognition a prerequisite. The auxiliary gloss objective in Paper 02 is a separate option with additional annotation requirements.

#### B. Test Preprocessing Before Increasing Model Complexity

A candidate sequence of experiments is:

| Experiment | Factor changed | Purpose |
|---|---|---|
| Baseline preprocessing | Fixed normalization and deterministic sampling | Establish a reproducible reference |
| Normalization alternative | Coordinate transformation only | Test sensitivity to geometry handling |
| Sampling alternative | Temporal sampling only | Test temporal-resolution effects |
| Training augmentation | Training-time resampling only | Test generalization benefit |
| Encoder alternative | GRU versus bidirectional GRU or Transformer | Separate architecture from preprocessing |

Keep splits, targets, scoring, and other settings matched. Do not attribute a gain to one factor if several were changed together.

#### C. Start with Deterministic Evaluation

Use stochastic augmentation only for training initially. For validation and test, choose a deterministic frame schedule covering the utterance.

If evaluation-time sampling or ensembling is later tested, label it as a separate inference procedure and give all compared systems an equivalent opportunity or disclose the difference.

#### D. Preserve Timing for Later Facial Experiments

Maintain source timestamps and validity masks. Choose temporal resolution with attention to short facial events rather than adopting a fixed frame count merely because a paper did so.

If hand and face streams eventually have different sampling rates, define their time correspondence explicitly. A shared timeline does not require semantically related events to occur simultaneously.

#### E. Treat Bidirectionality as a Separate Choice

A bidirectional GRU can use past and future video context, which suits complete recorded-video translation. It is not directly causal live processing.

Our earlier unidirectional GRU is a proposed compact baseline; the bidirectional variant can be tested separately. If used, document how forward/backward states initialize or project into the decoder, rather than assuming their dimensions already match.

#### F. Fix Korean Evaluation Processing

This paper uses MeCab, whereas Paper 01 uses Kkma. That difference reinforces the need to record tokenization rather than assume all Korean BLEU results are equivalent.

Choose training tokenization and evaluation tokenization deliberately. Preserve detokenized generated text for rescoring and chrF evaluation.

### 7. Updated Initial Strategy Across the Three Papers

| Design issue | Initial project decision | Later option |
|---|---|---|
| Required supervision | Korean sentence pairs | Joint gloss training only if valid annotations exist |
| Baseline model | Compact hand-feature GRU–attention translator | Bidirectional GRU or Transformer comparison |
| Normalization | Documented hand-only transform preserving motion | Body-part-specific alternative after checking dependencies |
| Temporal processing | Deterministic ordered sampling with masks | Training-only stochastic augmentation |
| Training size/settings | Validate manageable settings locally | Larger hidden size or longer training only with evidence |
| Partitioning | Official or grouped split matched to the intended claim | Additional held-out-signer analysis if identifiers permit |
| Evaluation | Corpus BLEU-4 + chrF; optional ROUGE-L | Gloss WER only for a separate recognition output |
| Non-manual study | Add face after a stable manual baseline | Controlled time shifts with matched preprocessing |

### 8. Recommended Initial Ablation Record

| Run | Split | Normalization | Sampling | Augmentation | Encoder | Seed | Validation result |
|---|---|---|---|---|---|---|---|
| Baseline | To be fixed | To be fixed | Deterministic | None | GRU | To be set | Not run |
| Normalization test | Same | Alternative | Same | None | Same | Matched | Not run |
| Sampling test | Same | Same | Alternative | None | Same | Matched | Not run |
| Augmentation test | Same | Same | Same evaluation rule | Training only | Same | Matched | Not run |

This is a planning template. Test results should not be used to select each successive preprocessing choice.

### 9. Risks and Interpretation

- High performance on a restricted randomly split corpus can overstate generalization to new signers or sentence meanings.
- Landmark and frame-processing errors can dominate architecture differences.
- Aggressive resampling may obscure the timing phenomenon we want to study.
- Different Korean tokenizers and reference policies can change reported scores.
- Larger hidden states, higher dropout, and more epochs are not automatically improvements.
- A gloss-free objective removes an annotation requirement, not the need for high-quality paired data and validation.

### 10. Literature Review Summary

Kim et al. (2022) propose gloss-free keypoint translation using a bidirectional GRU, Bahdanau attention, customized normalization, and stochastic frame processing. The main lessons for our initial strategy are to establish direct sentence supervision, treat preprocessing as a controlled experimental factor, and preserve temporal correspondence for later multimodal analysis. Differences in KETI split usage and Korean tokenization require particular caution when comparing published scores or choosing project settings.

---

## Paper 04 — Gloss-free Sign Language Translation: Improving from Visual-Language Pretraining

- **Paper page:** https://arxiv.org/abs/2307.14768
- **Task 6 focus:** Staged pretraining, sentence-supervised translation, augmentation, validation, and fair comparisons.

### 1. Main Idea

The paper investigates whether visual–language pretraining improves translation without gloss supervision. It uses paired sign videos and written sentences to learn representations before training the final translator.

**Stage 1:** Video–text contrastive learning + masked-text reconstruction → pretrained components.

**Stage 2:** Transfer the visual encoder and text decoder parameters → train video-to-sentence translation.

“Gloss-free” does not mean unsupervised: paired sentence translations remain necessary. The visual backbone also uses ImageNet pretraining. The authors borrow the contrastive-learning principle associated with CLIP; this should not be described simply as feeding videos into an unchanged pretrained CLIP model.

### 2. Architecture and Training Objectives

The visual pathway combines a ResNet18 frame encoder, temporal convolution/pooling, and a Transformer encoder. A Transformer decoder generates the target sentence.

During pretraining, contrastive learning brings matching video–sentence representations together relative to mismatched pairs in a batch. A masked self-supervised text task trains sentence reconstruction. These objectives prepare components for translation; they are distinct from the final autoregressive translation loss.

The video–text contrastive objective concerns paired utterances. It does **not** explicitly establish frame-level alignment between hand movements and facial grammatical markers.

### 3. Settings Reported in the Supplied Version

| Component | Paper-reported setting |
|---|---|
| Spatial backbone | ImageNet-pretrained ResNet18 |
| Transformer | 3 encoder layers and 3 decoder layers |
| Hidden / feed-forward dimensions | 1024 / 4096 |
| Attention heads | 8 |
| Dropout | 0.1 |
| Image processing | Resize to 256 × 256; crop to 224 × 224, random during training and central during inference |
| Pretraining data | Training partition of each respective benchmark |
| Pretraining batch size | 16, with automatic mixed precision |
| Pretraining optimizer | SGD |
| Pretraining learning rate | Cosine schedule from 0.01 to 0.00001 |
| Pretraining duration | 80 epochs |
| Translation objective | Cross-entropy with label smoothing 0.2 |
| Translation batch size | 8 |
| Translation optimizer | SGD with momentum 0.9 |
| Translation learning rate | Initial 0.01, cosine annealing |
| Translation duration | 200 epochs |
| Inference | Beam size 5, length penalty 1 |

These are reported settings, not proposed defaults for our compact hand-feature GRU. In particular, switching to SGD or copying 280 total epochs is not justified merely by this paper’s results.

The beam configuration is reported in Section 4.2. That statement alone does not establish a checkpoint-selection rule or document every validation-tuning decision; we should define our own protocol explicitly.

### 4. Evaluation and Evidence

The authors report BLEU-n and ROUGE-L. Higher values indicate greater reference overlap, not translation accuracy percentages. chrF is part of our proposed evaluation plan, rather than a metric reported here.

The paper compares its approach with gloss-free and gloss-based systems, and examines pretraining and augmentation through ablations. Section 4.3 reports approximately +5.7 test BLEU-4 over CSGCR on PHOENIX14T. This is a benchmark-specific comparison with that prior system, not an isolated estimate of the pretraining effect.

The ablation discussion reports a much smaller pretraining benefit under lightweight augmentation (approximately +0.3 development and +0.1 test BLEU-4). Under the stronger augmentation setting discussed by the authors, development BLEU-4 rises from 19.84 to 22.05. The practical lesson is that pretraining and augmentation interact; the headline gain should not be attributed to a single component without checking matched conditions.

The paper’s stronger RGB system does not establish that the same gains transfer to Korean hand landmarks, or that facial information caused its improvement.

### 5. What Can Be Applied to Our Project?

At this Week 1 stage, everything below is a proposed strategy. No extraction, implementation, or training is assumed complete.

#### A. Retain a Simple Supervised Baseline First

Start with the planned hand-feature → GRU–attention → Korean text model using paired sentences. This gives us a reference before introducing pretraining objectives and additional model components.

Direct sentence supervision is compatible with a gloss-free approach. Gloss CTC remains optional and requires appropriate annotations.

#### B. Consider Pretraining as a Later Controlled Experiment

If resources and data permit, investigate paired hand-sequence/text pretraining before translation fine-tuning. A hand-sequence encoder would replace the RGB visual pathway, so this would be our adaptation rather than a reproduction of GFSLT-VLP.

Keep architecture, splits, training data, decoding, and scoring matched between pretrained and non-pretrained conditions. Report the extra optimization steps and compute. Where feasible, add a longer supervised-training control to help distinguish pretraining benefits from simply spending more compute.

Do not combine a pretraining change with the first addition of facial features if the purpose is to isolate the effect of facial information.

#### C. Prevent Pretraining Leakage

Use only the training partition for project-specific contrastive pretraining, masked-text training, augmentation, tokenizer fitting, and normalization statistics.

Validation supports model selection; the test partition remains held out. Record all external pretrained components and their known training sources. If deliberately using additional unlabelled or text data, disclose it and evaluate it as a different data condition.

#### D. Handle Repeated Sentences in Contrastive Learning

A KSL corpus may contain several videos with identical or equivalent translations. A basic one-positive-per-row contrastive loss can treat another valid match in the batch as a negative.

Before adopting such a loss, inspect repeated references and choose an explicit policy—for example, grouping known equivalent references or using multiple positives. Do not assume different video IDs imply different meanings, and do not automatically equate all superficially similar sentences.

#### E. Test Augmentation Separately

The paper motivates checking augmentation rather than assuming pretraining will work independently of it. For our project, begin with modest training-only transformations whose linguistic effect is understood.

For later hand–face inputs, apply temporal resampling jointly using the same source timeline. Avoid transformations that erase short facial events or change the relative timing being studied. RGB cropping and colour augmentation do not transfer directly to landmark coordinates.

#### F. Define Validation and Decoding Explicitly

Keep the previously proposed validation-generated BLEU-4 checkpoint rule, with chrF as a complementary measure. Save the best checkpoint under that declared rule and use a coherent scheduler/early-stopping policy.

Greedy decoding remains a suitable first baseline. If testing beam search, tune beam size and length penalty on validation data, record the search budget, and freeze the chosen procedure for final testing. The paper’s beam size 5 and penalty 1 are candidates, not guaranteed optimal values for Korean.

#### G. Keep the Hand–Face Research Question Separate

Visual–text pretraining addresses cross-modal representation learning. Our question concerns whether facial information and its relative timing improve KSL translation.

Adding face features, adding pretraining, and shifting face timing are separate experimental factors. A contrastive loss or attention visualization alone would not show that the model understands non-manual grammar.

### 6. Proposed Experiment Order Across All Four Papers

| Step | Experiment | Purpose |
|---|---|---|
| 1 | Sentence-supervised hand-only GRU baseline | Verify the complete training and generation pipeline |
| 2 | Controlled normalization/sampling tests | Improve preprocessing without changing modality |
| 3 | Optional hand-only Transformer | Compare temporal architectures |
| 4 | Hand + face under a matched training protocol | Measure the contribution of selected facial features |
| 5 | Fixed-model facial timing perturbations | Test sensitivity to relative timing |
| Optional later branch | Pretraining versus no pretraining for the same architecture and modality | Evaluate representation learning separately |

All rows are planned experiments, not results. Keep one fixed split and documented Korean scoring procedure. Report model size, supervision, external weights, training budget, seeds, and inference settings.

### 7. Updated Initial Training and Evaluation Strategy

The initial strategy remains a compact, sentence-supervised hand-only translator with inspected features, deterministic validation/test processing, padding and validity masks, tiny-subset learning checks, and validation-based selection. Evaluate freely generated Korean sentences using corpus BLEU-4 and chrF; reserve gloss WER for an actual gloss-recognition output.

This paper adds a later research option: staged visual–language pretraining with controlled augmentation. It does not require us to replace the initial baseline, adopt an RGB backbone, or reproduce its large training budget.

### 8. Limitations and Interpretation

- The supplied experiments concern German and Chinese sign-language benchmarks, not KSL.
- The original RGB representation differs from a strictly hand-only numerical input.
- Pretraining introduces additional computation and implementation complexity.
- Contrastive batch composition matters when references repeat.
- Component gains depend on augmentation and training conditions.
- More reference overlap does not establish preservation of facial grammar.
- Our test split must not become a source of pretraining examples or iterative design decisions.

### 9. Literature Review Summary

Zhou et al. (2023) propose GFSLT-VLP, which pretrains visual and textual components using contrastive learning and masked-text reconstruction before gloss-free sentence translation. The main lessons for our initial strategy are to separate pretraining from translation optimization, prevent leakage, examine augmentation interactions, and report extra data and compute. We can retain the simple hand-only baseline first and consider a controlled pretraining adaptation only after the core translation and evaluation pipeline is reliable.

---

## Paper 05 — A Simple Multi-Modality Transfer Learning Baseline for Sign Language Translation

- **Paper page:** https://arxiv.org/abs/2203.04287
- **Task 6 focus:** Progressive pretraining, parameter transfer, component-specific learning rates, gloss supervision, and task-specific evaluation.

### 1. Main Idea and Meaning of “Multi-Modality”

The authors independently prepare a visual network and a language translation network, connect them through a visual–language mapper, and jointly train the resulting translator.

Here, “multi-modality” refers to vision and language. It does not mean separate hand and face streams, and the paper is not an explicit study of hand–face temporal coordination.

**Training sequence:**

1. Pretrain the visual backbone on Kinetics-400, then WLASL.
2. Adapt the visual network to the target dataset’s Sign2Gloss task using CTC.
3. Initialize the translation network with pretrained mBART and adapt it on target-dataset Gloss2Text pairs.
4. Connect the networks through a learned mapper and train Sign2Text with CTC and sentence cross-entropy.

Unlike Paper 04’s GFSLT-VLP, this approach uses gloss annotations. Direct video-to-text inference does not make its training gloss-free.

### 2. Architecture and Continuous Feature Transfer

The visual encoder uses the first four S3D blocks followed by a temporal head. Spatially pooled backbone features have temporal resolution T/4 and dimension 832; the head produces 512-dimensional gloss representations.

The translation network uses mBART: a Transformer with 12 encoder layers, 12 decoder layers, model dimension 1024, and 16 attention heads.

A fully connected MLP mapper bridges the visual and language representations. For PHOENIX-2014T, the default input to this mapper is the continuous gloss representation before the classifier. For CSL-Daily, the authors instead use gloss probabilities and an embedding-based initialization described in the supplement.

Thus, the default PHOENIX Sign2Text path is:

**Video → visual encoder → continuous features → learned mapper → translation encoder–decoder → text.**

It need not decode an intermediate discrete gloss sequence during translation, although CTC gloss supervision is used in training. The paper also evaluates a separate Sign2Gloss2Text pipeline that does decode glosses.

### 3. Training Settings Reported in Appendix A

| Stage or component | Paper-reported configuration |
|---|---|
| Default optimization, unless otherwise specified | Batch size 8; Adam; weight decay 0.001; cosine annealing |
| General visual pretraining | Kinetics-400 → WLASL; procedure follows the cited S3D work |
| Within-domain visual pretraining | Sign2Gloss with CTC; 80 epochs; initial learning rate 0.001 |
| Visual augmentation in that stage | Temporally consistent spatial random crop, range 0.7–1.0; frame-rate augmentation ×0.5–×1.5 |
| Image input | Frames resized to 224 × 224 |
| Visual evaluation | All frames; resize without cropping |
| Translation initialization | mBART-large-cc25 |
| Within-domain translation pretraining | Gloss2Text cross-entropy; 80 epochs; initial learning rate 0.00001 |
| Translation regularization in that stage | Dropout 0.3; label smoothing 0.2 |
| Joint training | 40 epochs; CTC and sentence cross-entropy, reported loss weight 1.0 |
| Joint translation-network learning rate | 0.00001 |
| Joint trainable visual layers and mapper learning rate | 0.001 |
| Frozen component during joint training | S3D backbone |
| Translation inference | Beam width 4; length penalty 1 |
| Gloss decoding | CTC beam widths 1–10; choose using development performance |

The default optimizer settings should not be assumed to override the separately cited general-domain visual-pretraining procedure. The authors also prune language embeddings for German or Chinese to reduce memory use; this is not a ready-made Korean tokenizer configuration.

“End-to-end” describes the connected translation framework here; it does not imply every backbone parameter is updated during joint training.

### 4. Evaluation and Selected Results

| Task | Output | Reported metric family |
|---|---|---|
| Sign2Gloss | Gloss sequence from video | WER |
| Gloss2Text | Sentence from reference glosses | BLEU and ROUGE |
| Sign2Gloss2Text | Sentence through predicted glosses | BLEU and ROUGE |
| Sign2Text | Sentence from the connected visual–language model | BLEU and ROUGE |

Table 1 reports these PHOENIX-2014T BLEU-4 results for the authors’ systems:

| System | Development BLEU-4 | Test BLEU-4 |
|---|---:|---:|
| Sign2Gloss2Text | 24.63 | 24.60 |
| Sign2Text | 27.61 | 28.39 |

These are benchmark-specific overlap scores, not accuracy percentages or targets for our KSL baseline. The comparison supports the usefulness of retaining continuous visual information in this system; it does not isolate facial information as the cause.

The authors describe reference-gloss-to-text performance as a conventional “virtual upper bound,” but their connected system can exceed it. It is therefore a diagnostic reference, not a mathematical ceiling: glosses can omit information available in video.

### 5. What Can Be Applied to Our Project?

All applications below are proposed Week 1 choices. No implementation or training is assumed complete.

#### A. Separate Component Preparation from Joint Training

The paper motivates checking components before connecting them. For our smaller baseline, inspect the hand representation and verify that the sentence decoder can learn a tiny paired training subset before attempting large-scale training.

If we later use pretrained components, document initialization, frozen layers, trainable layers, and the transition between stages. We do not need to reproduce the complete S3D–mBART system to adopt this disciplined workflow.

#### B. Use a Learned Input Adapter When Representations Differ

A projection could connect numerical hand features to a temporal encoder. Later, separate adapters could bring hand and facial features into a compatible dimension before fusion.

This is our adaptation of the mapper principle. A matching feature dimension does not itself guarantee semantic compatibility or correct temporal alignment; training and controlled evaluation remain necessary.

#### C. Keep the First Baseline Sentence-Supervised

Our proposed hand-only GRU–attention translator can use Korean sentence pairs without gloss labels. Reproducing MMTLB’s full training procedure would require appropriate gloss supervision and substantially more resources.

If usable gloss sequences become available, auxiliary CTC can be a separate experiment. Check that the encoder’s output length supports the gloss target, including repeated-label constraints, before adding CTC.

#### D. Use Different Learning Rates Only When Justified

The paper uses a smaller learning rate for the pretrained translation network and a larger one for newly adapted layers. This motivates parameter groups when a future model combines pretrained and newly initialized components.

For a GRU baseline trained from scratch, retain a simple documented optimizer first. Do not copy the paper’s 100-fold learning-rate difference without the corresponding pretrained setup.

#### E. Investigate Freezing as a Compute Choice

Freezing a pretrained feature extractor can reduce optimization cost. If features are cached, record the exact extractor checkpoint and preprocessing. Cached features also limit which input augmentations remain possible.

Compare frozen and trainable settings as distinct conditions if resources permit. Freezing results from this RGB benchmark do not establish the best policy for our landmark extractor or hand-feature encoder.

#### F. Preserve Temporal Resolution

The supplementary downsampling ablation reports degraded performance after additional input downsampling. This reinforces the need to test temporal sampling rather than assuming that fewer frames preserve all relevant information.

For our future facial study, retain timestamps and masks and use a shared sampling schedule. Do not apply independent frame-rate augmentation to the two streams when the experiment is intended to preserve their original relationship.

#### G. Audit Korean Compatibility Before Language-Model Transfer

Any future pretrained language model must support the intended Korean text representation. Check the chosen checkpoint’s tokenizer, language coverage, memory cost, and input interface before adopting it.

A pretrained decoder may generate fluent but visually unsupported sentences. Evaluate content errors, negation, quantities, and missing entities alongside BLEU-4 and chrF.

#### H. Control Additional Supervision and Data

Record external pretraining datasets, pretrained weights, gloss availability, and extra training stages for every condition. Project-specific adaptation must use training-partition data; validation controls selection and test remains held out.

Compare hand-only and hand-plus-face models under matched transfer-learning conditions. A model with extra gloss supervision or language pretraining has additional advantages beyond its input modality.

### 6. Relationship to Paper 04

| Issue | GFSLT-VLP, Paper 04 | MMTLB, Paper 05 |
|---|---|---|
| Gloss supervision | Not used | Used for visual adaptation and joint training; gloss-to-text adaptation also uses glosses |
| Main preparation strategy | Video–text contrastive learning and masked-text reconstruction | Progressive visual and language transfer followed by joint training |
| Visual backbone | ResNet18 plus temporal modelling | S3D plus temporal head |
| Translation pathway | Continuous visual features to text | Mapped visual representations to a pretrained translation network |
| Most useful project lesson | Evaluate pretraining and augmentation together | Track component initialization, freezing, learning rates, and annotation requirements |

Neither paper directly tests our proposed hand–face timing hypothesis.

### 7. Updated Initial Strategy Across Five Papers

1. Audit data, annotation availability, related recordings, and reference quality; freeze appropriate splits.
2. Prototype and inspect hand features with timestamps, lengths, and validity masks.
3. Train a compact hand-only GRU–attention translator using sentence cross-entropy.
4. Verify tiny-subset learning, free generation, and reproducible Korean scoring.
5. Select checkpoints and decoding on validation data; report held-out BLEU-4 and chrF.
6. Test preprocessing and optional temporal architectures through controlled comparisons.
7. Add facial input under matched training conditions, then conduct carefully controlled timing perturbations.
8. Consider pretrained components, freezing, parameter-group learning rates, or gloss CTC as separately labelled extensions when annotations and resources permit.

### 8. Literature Review Summary

Chen et al. propose progressively transferring visual and language knowledge into sign language translation, connecting independently pretrained networks through a learned mapper. For our training and evaluation strategy, the strongest applications are explicit component preparation, careful handling of pretrained parameters, task-specific metrics, and disclosure of additional supervision. The full method is gloss-supervised and considerably larger than our initial hand-only model, so its design principles inform later options while the first baseline remains compact and sentence-supervised.
