# Week 1 — Literature Review & Baseline Design (KSL Translation)
**Summary of Tasks 1–6**

> **Scope:** This document summarizes the literature-informed design for our KSL hand-and-face translation project. It describes proposed choices, not completed implementation, confirmed team agreement, or experimental results.

## 1. Project Goal and Research Questions

Our project investigates whether selected facial information and its timing relative to hand movements improve Korean Sign Language translation into written Korean.

The initial research questions are:

1. What translation performance can a hand-only model achieve?
2. Does adding facial information improve translation under comparable conditions?
3. Is the multimodal model sensitive to the relative timing of hand and facial information?

Non-manual signals can contribute to sign-language meaning, but their functions depend on language and context. We should not assume a facial movement always corresponds to a fixed grammatical label.

## 2. Summary of the Six Tasks

For clarity, this summary numbers the multimodal architecture review as Task 2 and the baseline design as Task 4. Some earlier report headings retained the task numbers originally requested.

| Task | Literature takeaway | Proposed project application |
|---|---|---|
| **1. Study CNN, RNN/LSTM, and Transformer approaches** | Spatial representations and temporal sequence modelling serve different roles; recognition and translation are different tasks | Use extracted hand features with a temporal encoder and sentence decoder; consider architecture comparisons later |
| **2. Review multimodal architectures** | Separate visual streams and fusion can combine complementary information | Compare simple hand–face fusion with a later separate-stream model |
| **3. Identify limitations of manual-only translation** | Manual representations can omit non-manual information relevant to meaning and discourse | Use a hand-only reference and test facial additions; supplement scores with targeted error analysis |
| **4. Design a hand-only baseline** | Keypoint-to-sentence models offer a manageable alternative to raw-video modelling | Propose hand landmarks → projection → GRU encoder → attention → GRU decoder |
| **5. Choose evaluation metrics** | Text overlap and gloss recognition require different measures; preprocessing affects scores | Use corpus BLEU-4 and chrF for Korean sentences; gloss WER only for a recognition output |
| **6. Define training and evaluation strategy** | Data splits, preprocessing, validation, decoding, and transfer conditions must be explicit | Establish a reproducible sentence-supervised baseline before adding facial inputs or pretraining |

## 3. What the Literature Contributes

| Research group or paper | Main contribution to our design |
|---|---|
| Camgoz et al. (2018), Neural Sign Language Translation | Frame the objective as sequence-to-sentence translation |
| Ko et al., Human Keypoint Estimation | Motivate structured visual inputs and document Korean preprocessing |
| Cui et al., staged CNN–BLSTM recognition | Distinguish spatial and temporal modelling; recognize that gloss recognition needs a translation extension |
| Camgoz et al. (2020), Sign Language Transformers | Consider Transformer modelling and optional joint gloss supervision |
| Multi-channel Transformers; Two-Stream Network; Cross-Attention Influence Model; STMC | Explore separate representations, fusion, and cue-specific temporal modelling |
| KSL visual prosody and Visual Grammar studies | Motivate attention to non-manual meaning and qualitative evaluation |
| Kim et al., Keypoint Translation without Glosses | Treat normalization and temporal processing as experimental factors |
| chrF; BLEU; Post’s BLEU reporting study | Choose complementary metrics and preserve reproducible scoring settings |
| Zhou et al., GFSLT-VLP | Consider gloss-free visual–language pretraining as a later extension |
| Chen et al., Multi-Modality Transfer Learning | Track pretrained components, gloss supervision, freezing, and component-specific learning rates |

These papers do not establish that our proposed hand–face timing experiment is novel or that facial additions will improve our chosen dataset. Those claims require further evidence.

## 4. Proposed Initial Baseline

**Video → both-hand landmark extraction → normalization → feature projection → GRU encoder → Bahdanau attention → GRU decoder → Korean sentence**

The translator would initially receive hand information and detection-validity information. Facial inputs would be introduced in a later comparison.

Candidate stored information includes:

- Video ID and source timestamps or frame indices.
- Both hands’ landmark sequences, with a documented coordinate convention.
- Left/right hand identity and validity masks.
- Sequence length and Korean reference sentence(s).
- Available signer/session metadata and split assignment.

For illustration, two hands × 21 landmarks × 3 coordinates would provide 126 coordinate values per frame. The extractor, dimensionality, normalization, and final format remain to be agreed; this is not a completed pipeline.

Normalization should preserve useful wrist trajectories and relative hand geometry. Missing detections and padding must be represented separately.

## 5. Data and Split Strategy

Before implementation, confirm the dataset, permitted subset, sentence references, metadata, and visibility of relevant regions.

Use appropriate official splits when available. Otherwise, group related recordings before partitioning. Hold out signer identities if evaluating unseen-signer generalization and the metadata permits it.

Keep alternate views, repeated recordings, and augmented variants within the same split. Use training data for fitting tokenizers and dataset-dependent statistics. Reserve validation for selection and test for finalized evaluation.

A random video split does not automatically demonstrate generalization to new signers or new sentence meanings.

## 6. Proposed Starting Training Configuration

| Item | Initial proposal |
|---|---|
| Supervision | Paired hand sequences and Korean sentences |
| Objective | Target-token cross-entropy, excluding padding |
| Optimizer / learning rate | Adam / 0.001 |
| Batch size | Start at 16 and adjust for memory and sequence lengths |
| Hidden dimension | 256 |
| Dropout | Start at 0.2 on appropriate representations |
| Gradient clipping | Global norm 1.0 |
| Duration | Up to 50 epochs with a coherent validation/stopping policy |
| Checkpoint selection | Validation corpus BLEU-4 from generated sentences |
| Initial inference | Greedy decoding |
| Repeats | Prefer three seeds when feasible |

These are starting choices to validate, not settings shown to work for our corpus. A scheduler and early-stopping rule must allow time to learn after any learning-rate reduction.

First check video–text pairing, shapes, masks, special tokens, tiny-subset fitting, and free generation. Teacher forcing is appropriate for training, but final translation scores must come from generation without reference-token assistance.

## 7. Evaluation Plan

| Measure | Use |
|---|---|
| **Corpus BLEU-4** | Token and phrase overlap for generated Korean sentences |
| **chrF** | Complementary character-level overlap |
| Optional ROUGE-L | Comparison with literature reporting sequence overlap |
| Gloss WER | Only when an explicit gloss-recognition output and references exist |
| Qualitative analysis | Meaning errors, extraction failures, and independently identified non-manual distinctions |

Fix Korean text reconstruction, normalization, tokenization, reference handling, scorer versions, metric settings, and decoding. Save predictions and keep failed or empty outputs in evaluation.

BLEU and chrF are not accuracy percentages. They also cannot directly establish understanding of facial grammar, especially when reference text omits the relevant distinction.

## 8. Planned Experiments

| Order | Condition | Question |
|---|---|---|
| 1 | Hand-only baseline | Does the basic pipeline learn and generalize? |
| 2 | Controlled normalization/sampling changes | Which preprocessing choices help? |
| 3 | Hand + face with simple fusion | Does the selected facial representation add information? |
| 4 | Separate temporal streams and fusion | Does structured interaction help beyond simple fusion? |
| 5 | Fixed multimodal model with shifted facial input | Is translation sensitive to relative timing? |
| Optional | Hand-only Transformer | Does the temporal architecture improve the manual baseline? |
| Optional | Matched pretraining comparison | Does additional representation learning help? |

Keep splits, references, scoring, and other conditions comparable; disclose model-size, compute, or supervision differences.

For timing shifts, control boundaries, padding, missing detections, and sequence length. A decrease shows sensitivity to the perturbation; further analysis is needed to connect it specifically to linguistic timing.

## 9. Decisions Still Requiring Team Agreement

- [ ] Dataset and initial subset.
- [ ] Official or grouped split and intended generalization claim.
- [ ] Hand and facial feature definitions, coordinate conventions, and extraction tools.
- [ ] Shared video IDs, timestamps, sampling schedule, and validity-mask format.
- [ ] Missing-detection and normalization policies.
- [ ] Korean tokenizer, references, and fixed evaluation settings.
- [ ] First architecture, training budget, scheduler, and stopping rule.
- [ ] Responsibilities for extraction, integration, modelling, and evaluation.
- [ ] Feasibility of qualified KSL review or a targeted annotated subset.

## 10. Week 1 Outcome and Next Step

The Week 1 design establishes a literature-informed direction: begin with a compact hand-only sentence translator, evaluate it reproducibly, and introduce facial information through controlled comparisons.

This summary documents the planning work. Implementation and team agreement should be marked complete only when the corresponding artifacts and decisions exist.

The next practical step is to settle the dataset split and feature contract, then build a small end-to-end prototype and verify that it can learn a tiny training subset before scaling up.
