# Week 4 — Integrate Both Streams into the Translation Model (hands + face → Korean)

**Issue:** #12 [Week 4][Person 3] Integrate Both Streams into Translation Model

**Status:** Done. Hand and face streams are connected end to end to the Week 3 decoder, in three designs: mid-level fusion (main), early fusion, and Person 2's pipeline as written (version 2). 32/32 checks pass, including a dummy test where a word is visible **only** on the face. Trained on the **b8 split** (same clips as Week 3) with face-masked controls for every design, a face ablation at test time, fixes against signer-specific face shortcuts, and 3 seeds of the chosen model. All numbers are on **dev** (1,928 clips, unseen signers); test is untouched until Week 5.

**Headline:** the face does **not** clearly improve translation for unseen signers. Naive fusion makes it **worse** in all three designs, because the face features carry *who* is signing (only 5 training signers). With per-clip face normalisation + face dropout the harm disappears: the chosen multimodal model, `w4_concat_fix`, **ties** with hands-only on dev cross-entropy over 3 seeds (1.2525 ± 0.0036 vs 1.2530 ± 0.0037) and is **slightly but consistently higher** on BLEU-4 / chrF2 (15.66 ± 0.15 / 23.21 ± 0.16 vs 15.38 ± 0.19 / 22.95 ± 0.18; every seed above the hands-only mean, but not significant with 3 seeds, t ≈ 2). The face contribution is small but measurable (masking the face: −0.36 BLEU-4).

**Code:**

| File | Contents |
|---|---|
| `features/nonmanual/face_features.py` | Face loader for `face_trimmed` (29 values + "face usable" flag), subfolder search, `face_norm="clip"` |
| `models/encoders/multimodal_encoder.py` | `MultimodalEncoder`: hand encoder + face encoder + fusion, `fusion_level="mid"` or `"early"` |
| `models/fusion/cross_attention_fusion.py` | Person 2's cross-attention + gated fusion with configurable sizes (version 1), `ConcatFusion` baseline, gate bias option |
| `features/nonmanual/temporal_alignment.py` | Person 2's alignment code, copied unchanged from `nuhaa-dev` |
| `features/nonmanual/nuhaa_inputs.py` | Version 2 inputs: Person 2's alignment on the trimmed hand + face files → 173 values per frame |
| `models/fusion/nuhaa_fusion.py` | Person 2's fusion module, copied as written from her W4 notebook (version 2) |
| `models/encoders/nuhaa_encoder.py` | Version 2: her fusion → (optional temporal encoder) → decoder |
| `models/fusion/test_fusion_integration.py` | 19 checks for Week 4 (`python models/fusion/test_fusion_integration.py`) |
| `training/train_translation.py` | Week 3 script extended: `fusion`, `fusion_level`, `face_dir`, `use_face`, `face_norm`, `face_dropout`, `fusion_gate_bias`, `nuhaa_post`; `fusion_report`; dummy data with a face-only word. Defaults = Week 3 hands-only, so Week 3 runs and checkpoints are unchanged |
| `features/manual/hand_features.py` | `augment(..., return_index=True)` so the face uses the same frames (random draws unchanged) |
| `notebooks/week4/P3_week4_fusion.ipynb` | Everything, in order: A checks → B dummy → C real data → D fixes → E version 2 |

---

## 1. Summary

```text
hand_trimmed/<id>.npz ─► hand features (T, 170) ─► HandEncoder (from ctc_b8_x8) ─► (B, T/4, 256) ─┐
face_trimmed/<id>.npz ─► face features (T, 29 + flag) ─► FaceEncoder (same design) ─► (B, T/4, 128) ─┤
                                                                                                    ▼
                         Person 2's cross-attention + gated fusion  (or concatenation) ─► (B, T/4, 256) ─► Week 3 decoder ─► Korean
```

| | |
|---|---|
| Data | b8 split x8: train 17,887 / dev 1,928 / test 2,379, same clips as Week 3. Face files for 100% of clips; usable face on 99.1–99.8% of frames; 0 length mismatches |
| Main model | Mid-level fusion: hand encoder initialised from `ctc_b8_x8`, translation loss only, same decoder and training as `w3_hand_ctcinit_noctc` |
| Best multimodal | `w4_concat_fix`: concatenation + per-clip face normalisation + face dropout 0.5; 5.53M parameters (Week 3: 5.04M) |
| Cost | Fusion runs 250–310 s/epoch vs ≈ 155 s for hands only |

**Findings:**

1. **The integration works.** All 32 checks pass. With a word visible only on the face (dummy data), every fusion design learns it (8/8 vs 4/8 with the face masked), so the face really reaches the decoder.
2. **Naive fusion hurts on unseen signers.** In all three designs the face model is worse than the same model with the face masked (dev CE +0.029 to +0.091), with *lower* training loss: overfitting through the face.
3. **Cause: the face features carry signer identity.** With 5 training signers, resting face, usual head angle and camera angle are an easy shortcut. Same lesson as raw hand location in Week 2.
4. **Removing identity fixes the harm.** Per-clip normalisation + face dropout: `w4_xattn` 1.3309 → 1.2699, `w4_concat` 1.2684 → 1.2564.
5. **After the fix the face adds little.** Over 3 seeds the chosen model ties with hands-only on dev CE and is +0.28 BLEU-4 / +0.26 chrF2 higher (consistent, not significant); the face is used only slightly (masked: −0.36 BLEU-4).
6. **Design matters more than the face.** Person 2's pipeline as written (image-scaled hands, no temporal encoder) is far weaker even without the face (BLEU-4 9.99 vs 15.42). Adding a temporal encoder helps only partly (10.81), so the hand features are the main cause.
7. **Chosen model: `w4_concat_fix`** — best dev CE of all Week 4 models and the fixed model that actually uses the face (Section 7). It stays close to hands-only mainly because the hands already carry most of the sentence and 5 training signers are too few to learn transferable facial grammar (Section 8).

---

## 2. What each Week 4 task meant, and how it was done

| Issue #12 item | What it means | How it was done |
|---|---|---|
| Connect manual feature encoder | Hands go through the Week 2 encoder | `MultimodalEncoder.hand` = `HandEncoder(170)`, weights from `ctc_b8_x8` (`init_from_ctc` now loads into the hand branch) |
| Connect facial feature encoder | Face gets its own encoder | `face_features.py` reads `face_trimmed` (29 values + flag); `MultimodalEncoder.face` = same design as the hand encoder, 128-d |
| Integrate temporal alignment and cross-attention | Both streams describe the same moments; fusion looks across them | (1) `trim_face_to_hand.py`: face row t = hand row t; (2) augmentation and the 400-frame limit pick the same frames for both; (3) both encoders shorten time by the same 4×, so step s covers the same frames in both; then Person 2's cross-attention + gate |
| Connect fused representation to decoder | Decoder reads fused features | `SignTranslationModel(MultimodalEncoder, 256, …)`; the decoder, loss, beam search and evaluation are Week 3's, unchanged |
| Implement complete forward pass | One call from inputs to sentence | Hands and face are passed side by side in one tensor `(B, T, 170 + 30)`; the encoder splits them, so the Week 3 training loop runs unchanged |
| Verify input and output shapes | Every size and mask is right | Checks `test_aligned_streams`, `test_shapes`, `test_masks_and_gate`, `test_early_fusion`, `test_nuhaa_model` |
| Test end-to-end training on a small batch | The whole model can learn | `test_overfit_small_batch` (memorises 8 sentences), `test_face_only_word`, notebook Part B, real-data smoke runs |
| Resolve integration errors with teammates | Make the three people's parts fit | Section 10 |

---

## 3. Design choices and why

### 3.1 Where to fuse: mid-level (main)

| | Mid-level (main) | Early | Version 2 (Person 2's pipeline) |
|---|---|---|---|
| Fusion on | encoded streams, T/4 steps | raw frames (170 hand + 30 face) | raw frames (126 hand + 29 face + 16 time) |
| After fusion | decoder | TConv + BiLSTM, then decoder | decoder (as in her `prepare_decoder_input`) |
| Hand encoder start | `ctc_b8_x8` | from scratch | from scratch |
| Fair hands-only baseline | `w3_hand_ctcinit_noctc` (3 seeds) | `w3_hand_noctc` | `w3_hand_noctc` |

**Why mid-level is the main design:** a single frame of keypoints says little; signs and facial markers are movements. Fusing encoded movements lets attention match meaningful units, keeps the gloss-pretrained hand encoder (Week 3's best setting), and makes attention 16× cheaper. Cost: coarser timing (4-frame steps) and the face can't change how hand movements are encoded.

### 3.2 Changes to Person 2's module (version 1)

| Change | Why |
|---|---|
| Takes encoded streams (256 / 128) instead of raw 126 / 29 | Keeps the pretrained hand encoder |
| Output 256 instead of 128 | Decoder gets the same width as in Week 3: otherwise a second difference besides the face |
| Sinusoidal positions over steps instead of the 16-d frame-index encoding | After trimming and 4× shortening both streams share the same steps; her own fallback |

Layers, masking rules and the gate are hers, unchanged. Version 2 uses her module and alignment code as written.

### 3.3 Missing data and masks

| Case | Handling |
|---|---|
| No face file | Zeros + flag 0 → gate forced to 1 (hands only). No clip dropped, so the clip set equals Week 3 |
| No face on a frame / NaN feature / invalid head rate | Value 0, flag 0 for that frame; a step is valid if any of its 4 frames is |
| Padded steps | Fused output 0; the decoder's padding mask comes from the lengths, as in Week 3 |
| A clip with no valid key for attention | Person 2's safe attention: one zero key un-masked, context set to 0 (no NaN) |

### 3.4 Controls

Every face model has a **face-masked control**: the same architecture and parameters, trained with `use_face=False`. Comparing against it separates "face information" from "a bigger model". `fusion_report` also scores a trained model with the face masked **at test time** (no retraining) and reports the mean gate.

---

## 4. Checks

### 4.1 Unit checks: **32/32 passed**

13 Week 3 decoder checks (nothing broke) + 19 Week 4 checks:

| Check | Proves |
|---|---|
| face loader, clip norm | NaN / missing face / invalid head rate → 0 + flag 0; wrong length is an error; normalisation removes the clip offset and keeps movements |
| same frames, aligned streams | augmentation picks the same frames for both streams (Week 3 random draws unchanged); hand and face encoders give identical step counts and lengths |
| shapes, masks and gate | `(B, T, 200)` → memory `(B, S, 256)` → logits `(B, L, V)`; no face → gate exactly 1; padded steps 0; no NaN for a clip with no face |
| face is used | changing the face changes the memory; with the face masked it changes **nothing** |
| gradients | every part (hand enc, face enc, both attention directions, gate, decoder) gets a gradient |
| CTC init | `ctc_b8_x8` goes into the hand branch only; early fusion / version 2 refuse it with a clear error |
| overfit | the full model memorises 8 sentences from 8 dummy clips |
| face-only word | identical hands, two sentences differing only by a raised brow: **8/8 with the face, 4/8 masked** — mid, early, version 2 (with and without encoder) |
| face dropout, gate bias | face hidden in training only, never in evaluation; gate bias initialised |
| version 2 inputs, dataset | Person 2's alignment on real-layout files: image scaling, masks, her temporal encoding; config checks |

### 4.2 Dummy end-to-end (notebook Part B)

Week 3 dummy hands + dummy face; half the clips have a raised brow and their sentence ends with **질문** (the hands can't show it). CPU, 30 epochs.

| Run | BLEU-4 | chrF2 | 질문 correct |
|---|---|---|---|
| hands only | 89.24 | 87.23 | 55% |
| fusion, face masked | 89.78 | 89.17 | 57% |
| fusion (mid) | 13.90 | 23.02 | **85%** |
| fusion (early) | 1.08 | 9.63 | **90%** |
| fusion (mid), face masked at test | 8.35 | 18.92 | 50% |

The face reaches the decoder: only fusion models get the marker right, and masking it brings them back to guessing. But the fusion models learned the **rest of the sentence much more slowly** in 30 epochs, an early sign that a randomly initialised face path can disturb learning; real data shows the same (Section 5).

### 4.3 Real-data checks

Face coverage 17,887 / 1,928 / 2,379 clips (100%); usable face frames 99.7% / 99.1% / 99.8% (sample of ~300 per split); 0 length mismatches. Smoke runs (64 clips, 2 epochs) for version 1 and version 2: loss decreases, no errors.

---

## 5. Experiments: does the face help?

### 5.1 Results (best checkpoint by dev CE, greedy, dev 1,928)

| Run | Face | Design | Best epoch | dev CE ↓ | BLEU-4 | chrF2 | s/epoch |
|---|---|---|---|---|---|---|---|
| `w3_hand_ctcinit_noctc` (3 seeds) | – | Week 3 | – | **1.2530 ± 0.0037** | 15.38 ± 0.19 | 22.95 ± 0.18 | ≈ 155 |
| `w3_hand_noctc` | – | Week 3, from scratch | 55/60 | 1.2676 | 15.42 | 22.98 | 152 |
| `w4_xattn` | yes | mid, cross-attention | 35/43 | 1.3309 | 15.52 | 22.95 | 312 |
| `w4_xattn_noface` | masked | mid, cross-attention | 49/57 | 1.2712 | 15.47 | 23.02 | 311 |
| `w4_concat` | yes | mid, concatenation | 54/60 | 1.2684 | 15.72 | 23.06 | 271 |
| `w4_early` | yes | early, from scratch | 58/60 | 1.3151 | 14.80 | 21.90 | 262 |
| `w4_early_noface` | masked | early, from scratch | 53/60 | 1.2862 | 14.86 | 22.09 | 264 |
| `w4_xattn_fix` | yes | mid, cross-attn + fixes | 53/60 | 1.2699 | **16.05** | **23.53** | 288 |
| `w4_concat_fix` | yes | mid, concat + fixes | 56/60 | 1.2564 | 15.79 | 23.20 | 288 |
| `w4_concat_fix_s1` | yes | same, seed 1 | 56/60 | 1.2520 | 15.69 | 23.38 | – |
| `w4_concat_fix_s2` | yes | same, seed 2 | 58/60 | 1.2492 | 15.50 | 23.06 | – |
| **`w4_concat_fix` (3 seeds)** | yes | mean ± SD | – | **1.2525 ± 0.0036** | **15.66 ± 0.15** | **23.21 ± 0.16** | ≈ 290 |
| `w4_v2` | yes | Person 2's pipeline | 36/44 | 1.4812 | 9.08 | 15.11 | ≈ 250 |
| `w4_v2_noface` | masked | Person 2's pipeline | 60/60 | 1.3901 | 9.99 | 16.40 | ≈ 257 |
| `w4_v2_enc` | yes | Person 2's pipeline + temporal encoder | 40/48 | 1.4362 | 10.81 | 17.17 | 370 |

### 5.2 Face vs its own control

| Design | dev CE with face − control | Verdict |
|---|---|---|
| mid, cross-attention | 1.3309 − 1.2712 = **+0.060** (≈ 16 Week 3 seed SD) | face hurts |
| early | 1.3151 − 1.2862 = **+0.029** | face hurts |
| version 2 | 1.4812 − 1.3901 = **+0.091** | face hurts |
| mid, concatenation | 1.2684 − 1.2712 = −0.003 | no effect |

### 5.3 Face ablation at test time (`fusion_report`, same trained model)

| Model | Gate mean (1 = hands only) | dev CE with → masked | BLEU-4 with → masked |
|---|---|---|---|
| `w4_xattn` | 0.65 | 1.331 → 1.436 | 15.52 → **12.01** |
| `w4_early` | 0.54 | 1.315 → 1.932 | 14.80 → **5.11** |
| `w4_concat` | – | 1.268 → 1.276 | 15.72 → 15.43 |
| `w4_xattn_fix` | 0.92 | 1.270 → 1.273 | 16.05 → 15.99 |
| `w4_concat_fix` | – | 1.256 → 1.263 | 15.79 → 15.43 |
| `w4_v2` | 0.48 | 1.481 → 1.876 | 9.08 → **3.26** |

The cross-attention models without fixes **rely heavily** on the face (masking it costs 3.5–9.7 BLEU-4; version 2 gives the face slightly more weight than the hands, gate 0.48), yet they are worse than their controls: they use the face in a way that doesn't transfer.

### 5.4 Why the face hurts: overfitting through signer identity

Training vs dev loss at epoch 30:

| Run | train CE | dev CE |
|---|---|---|
| `w4_xattn` | **1.987** | 1.360 |
| `w4_xattn_noface` | 2.031 | **1.317** |
| `w4_v2` | **2.142** | 1.507 |
| `w4_v2_noface` | 2.214 | **1.485** |

With the face, the model fits the training signers **better** and unseen signers **worse**. The training set has 5 signers (YJ 7,649 · J 7,357 · PHS 1,465 · JHJ 1,389 · LSH 27 clips). Face features contain much that is constant per person (resting face, mouth shape, usual head angle, camera angle), which lets the model recognise the signer and memorise their sentences instead of learning facial grammar. The most flexible fusion (cross-attention) overfits most; concatenation least. This is the same lesson as raw hand location in Week 2: signer-specific information hurts on unseen signers.

### 5.5 Fixes against signer-specific shortcuts (Part D)

| Option | What it does | Targets |
|---|---|---|
| `face_norm="clip"` | subtract each clip's mean face (head rates left as they are) | removes identity, keeps movements (brow raise, head tilt) |
| `face_dropout=0.5` | in training, hide the face for half of the clips | model can't depend on face shortcuts |
| `fusion_gate_bias=2.0` | gate starts ≈ 0.88 (mostly hands) | start close to the pretrained hands-only model |

**Result:** the harm disappears (`w4_xattn` 1.3309 → 1.2699; `w4_concat` 1.2684 → 1.2564), which supports the identity explanation. But the face then contributes little: `w4_xattn_fix` hardly uses it (gate 0.92, masking costs 0.05 BLEU-4), so its higher BLEU-4 is **not** from the face (training regularisation or seed). `w4_concat_fix` uses it slightly (masking: +0.007 CE, −0.36 BLEU-4).

### 5.6 Version 2: Person 2's pipeline as written (Part E)

Even **without** the face it is far below hands-only from scratch (BLEU-4 9.99 vs 15.42; dev CE 1.390 vs 1.268), and with the face it overfits like `w4_xattn`. Likely reasons, all in the hand path:

| Version 2 | Version 1 |
|---|---|
| hands as image coordinates (x / 1920, y / 1080): depend on where the signer stands and their size | hand-centred, size-normalised, plus velocity |
| no temporal encoder: fused single frames go straight to the decoder | TConv + BiLSTM over movements |
| ≈ 0.32M parameters outside the decoder | ≈ 1.56M (hand encoder) + face encoder + fusion |
| raw face | (with fixes) per-clip normalised face + face dropout |

`w4_v2_noface` was still improving at epoch 60, but the gap is too large to close.

**Follow-up: version 2 + temporal encoder (`w4_v2_enc`, `nuhaa_post="encoder"`).** A TConv + BiLSTM between her fusion and the decoder separates the two hand-path causes:

| Run | Temporal encoder | dev CE | BLEU-4 | chrF2 |
|---|---|---|---|---|
| `w4_v2` | no | 1.4812 | 9.08 | 15.11 |
| `w4_v2_enc` | yes | 1.4362 | 10.81 | 17.17 |
| `w3_hand_noctc` (hands only, from scratch) | yes | 1.2676 | 15.42 | 22.98 |

The encoder closes only ≈ 21% of the dev-CE gap to hands-only ((1.481 − 1.436) / (1.481 − 1.268)). So missing temporal modelling explains part of version 2's weakness; **the image-coordinate hand features explain most of it** — the same lesson as raw hand location in Week 2. (`w4_v2_enc` has the face and no fixes, so part of its gap is also face overfitting.)

---

## 6. Answers to the research questions

| Question | Answer |
|---|---|
| **RQ1: Does adding the face improve translation?** | **Not clearly, for unseen signers.** Naive fusion hurts in every design; with identity removed it ties with hands-only on dev CE and is slightly but consistently higher on BLEU-4 / chrF2 over 3 seeds (+0.28 / +0.26, not significant). The face is used only slightly. |
| **RQ2: Cross-attention or concatenation?** | **Concatenation**, on this data: it overfits least (no harm even without fixes) and gives the best dev CE with fixes. Cross-attention is flexible enough to exploit identity. |
| **Where to fuse?** | **Mid-level.** Early fusion and version 2 lose the pretrained hand encoder and are worse with and without the face. |

---

## 7. Chosen model: `w4_concat_fix`

### 7.1 Choice and reasons

**We choose `w4_concat_fix`** (concatenation fusion + per-clip face normalisation + face dropout 0.5) as the Week 4 multimodal model, with the Week 3 hands-only model as the reference.

| Reason | Evidence |
|---|---|
| **Best by our selection rule.** As in Week 3, models are chosen by dev cross-entropy (BLEU varies more between seeds). | Best dev CE of all Week 4 models: 1.2564, vs 1.2699 for `w4_xattn_fix` (gap ≈ 3.6 Week 3 seed SD) |
| **It actually uses the face.** Week 4 is about integrating the face, so the chosen model should depend on it. | Masking the face at test time: +0.007 CE, −0.36 BLEU-4, −0.37 chrF2 |
| **Consistent with the other results.** Concatenation overfit least even before the fixes. | `w4_concat` was the only face model not worse than the control (−0.003 CE); with fixes it is the best |
| **Simpler and cheaper.** No attention between the streams; easier to explain and to check. | 5.53M parameters vs 6.71M for `w4_xattn_fix` |
| **Stable across seeds.** | 3 seeds: dev CE 1.2525 ± 0.0036, BLEU-4 15.66 ± 0.15, chrF2 23.21 ± 0.16 — spread similar to Week 3 |

### 7.2 Why not `w4_xattn_fix` (highest BLEU-4 / chrF2)

`w4_xattn_fix` has the highest BLEU-4 / chrF2 (16.05 / 23.53), but:

1. **Its gain is not from the face.** The gate is 0.92 (almost hands only), and with the face masked at test time it still scores 15.99 BLEU-4 (−0.05) and +0.003 CE. As a multimodal model it is close to a hands-only model; the gain more likely comes from training differently (face dropout acting as regularisation, the gate starting near "hands only") or from seed variation.
2. **It is one seed.** Week 3 seeds varied by ±0.19 BLEU-4; fusion runs may vary more. Choosing it would mean switching from our selection rule (dev CE) to the noisiest metric because one run scored higher.
3. **It is worse on dev CE** (1.2699 vs 1.2564).

If the goal were only the highest translation score, `w4_xattn_fix` would be worth confirming with seeds; for a model that shows what the face contributes, `w4_concat_fix` is the honest choice.

### 7.3 Seeds: multimodal vs hands-only (3 seeds each, best checkpoint, greedy, dev)

| Metric | Week 3 hands only | `w4_concat_fix` | Difference | Welch t |
|---|---|---|---|---|
| dev CE ↓ | 1.2530 ± 0.0037 | 1.2525 ± 0.0036 | −0.0005 | ≈ −0.2 |
| BLEU-4 | 15.38 ± 0.19 | 15.66 ± 0.15 | +0.28 | ≈ 2.0 |
| chrF2 | 22.95 ± 0.18 | 23.21 ± 0.16 | +0.26 | ≈ 1.9 |

Seeds of `w4_concat_fix`: dev CE 1.2564 / 1.2520 / 1.2492; BLEU-4 15.79 / 15.69 / 15.50; chrF2 23.20 / 23.38 / 23.06.

- **Dev CE: a tie.**
- **BLEU-4 and chrF2: consistently a little higher.** All three seeds are above the hands-only mean, and the first seed was not a lucky run (spread ±0.15, like Week 3). But with 3 seeds each, |t| ≈ 2 is below the ≈ 2.8 needed for p < 0.05: a consistent small improvement, **not a proven one**.

**For the presentation:** "Over 3 seeds, the multimodal model matches hands-only on cross-entropy and is consistently slightly better on BLEU-4 (+0.28) and chrF2 (+0.26), but the gain is within what 3 seeds can confirm."

### 7.4 Before Week 5

Decoding sweep on dev for `w4_concat_fix`, then **one** test evaluation (and the same for the hands-only reference).

---

## 8. Why the multimodal model is so close to hands-only

Over 3 seeds the chosen model ties with hands-only on dev CE (1.2525 vs 1.2530) and is only slightly higher on BLEU-4 / chrF2 (+0.28 / +0.26, not significant). The pipeline is not the reason: on dummy data with a word shown only on the face, every design learned it (85–100% vs ≈ 50% without the face). The reasons are in the data, the features and the metrics:

| Reason | Explanation | Evidence |
|---|---|---|
| **1. Most of the information is in the hands** | The content of the sentence (what is said) is carried by the manual signs. The face mainly adds grammatical and emotional markers (question, negation, intensity), which change only a small part of the Korean sentence. A hands-only model already gets most of what it can get. | Week 3 hands-only already reaches 15.4 BLEU-4; the glosses (manual signs) cover the content words |
| **2. Only 5 training signers** | With so few faces, the model can't separate facial grammar from the person's face. Without fixes it learned identity (and got worse); after removing identity, little face signal remains that transfers to new signers. | Face models fit training better but dev worse (Section 5.4); fixes removed the harm but not much more |
| **3. The fixes deliberately reduce face dependence** | Face dropout hides the face for half of the training clips and the clip normalisation removes everything constant in a clip. That stops the overfitting, but also limits how much the model can rely on the face. | `w4_xattn_fix` gate 0.92; masking the face changes `w4_concat_fix` by only 0.36 BLEU-4 |
| **4. The face features are coarse** | 29 values per frame (blendshapes, eyebrows, mouth, head angles) from tracking that can be noisy; the 4× shortening pools each marker over 4 frames. Short or subtle facial grammar may be lost. | – |
| **5. The metrics barely see what the face adds** | A wrong question ending or negation changes a few characters out of a whole sentence; BLEU-4, chrF2 and CE are averaged over all characters and clips. A real but small improvement on those words is nearly invisible. | An error analysis on question / negation sentences would show it better (Section 11) |
| **6. The shared bottleneck is generalisation to new signers** | Hands-only already has a large train–dev gap (train BLEU-4 ≈ 27 vs dev ≈ 16, Week 3). Adding the face doesn't fix that gap: it is the same problem (too few signers) and the face makes it harder, not easier. | Week 3 fit check; Section 5.4 |
| **7. The domain** | NIKL sentences here are mostly customer-service dialogue (requests, explanations, times, procedures), which may have fewer face-only grammatical markers than everyday conversation. | – |

**In one sentence:** the face carries little information that the hands don't already give, and with only 5 training signers the model can't learn that little part in a way that works for new people — so the multimodal model ends up close to hands-only.

---

## 9. Limitations

| Limitation | Effect |
|---|---|
| One seed for every Week 4 run except the chosen model | Differences under ~2 SD (≈ 0.007 CE, 0.4 BLEU-4) between single runs are not results yet; the chosen model has 3 seeds |
| 3 seeds per model | Enough to show the BLEU-4 / chrF2 gain is consistent, not enough to make it significant (t ≈ 2) |
| No own face-masked control for concatenation | `w4_concat(_fix)` is compared with `w4_xattn_noface` (different fusion) and with its test-time ablation |
| 5 training signers (one with 27 clips) | The main reason the face doesn't transfer; more signers would be the real fix |
| Coarse face features (29 values) | Subtle, precisely timed facial grammar may not be captured |
| Sentence-level metrics | BLEU-4 / chrF2 barely change when a single question ending or negation is wrong |
| Fixes combined | Which of the three fixes matters was not separated (one run each needed) |
| Cost | Fusion doubles training time (≈ 250–310 vs 155 s/epoch) |

---

## 10. Integration issues with teammates (resolved)

| Issue | Who | Resolution |
|---|---|---|
| Fusion expected raw 126-d hand frames | Person 2 | Version 1 fuses encoded streams (sizes are arguments); version 2 uses her inputs as written |
| Fused width 128 vs hands-only 256 | Person 2 | `fusion_dim=256` in version 1; 128 in version 2 |
| Exported fused NPZs come from an untrained fusion | Person 2 | Not used: fusion is trained end to end |
| Aligned NPZs: pixel-scale hands, union of untrimmed frames | Person 1, Person 2 | Version 1: hands from `hand_trimmed`, face from `face_trimmed`. Version 2: her alignment run on the trimmed files (same frames), hands scaled as in Person 1's `normalize_hand_landmarks.py` |
| Face files in per-part subfolders (`face_trimmed_sp3 … sp10`) | Person 2 | Loader searches subfolders; a video ID found twice is an error |
| Mask conventions (True = valid vs True = padding) | Person 2 | True = valid inside fusion; converted once to the decoder's padding mask |
| Missing face (no file / frame / feature) | Person 2 | Zeros + flag 0, gate forced to 1; no clip dropped |
| `features/non-manual/` can't be imported (hyphen) | – | New code in `features/nonmanual/`; `trim_face_to_hand.py` stays a script |

---

## 11. Next steps (Week 5)

1. Decoding sweep on dev for `w4_concat_fix`; then test **once** (and the hands-only reference, for the same comparison on test).
2. If time: single-fix runs (normalisation only / dropout only) to find which one matters.
3. Error analysis on dev: do sentences with questions or negation improve with the face?

---

## 12. References

- Camgöz, N. C., Koller, O., Hadfield, S., & Bowden, R. (2020). Sign Language Transformers: Joint end-to-end sign language recognition and translation. *CVPR*.
- Vaswani, A., et al. (2017). Attention is all you need. *NeurIPS*.
- Srivastava, N., et al. (2014). Dropout: A simple way to prevent neural networks from overfitting. *JMLR*. (Basis for modality-level dropout.)
