# Results

Hand-only baselines for KSL on the NIKL corpus (Person 3, Weeks 1–3): first on one NIKL part (sp_10), then a data-scaling study on 4 and 8 parts. **Week 4** adds the hand + face (multimodal) translation models (A0).

There are two tasks with different metrics, so they are kept in **separate tables**. BLEU and WER can't be compared with each other.

| Task | Output | Metric | Notebook |
|---|---|---|---|
| **A. Translation** | Korean sentence | BLEU-4, chrF2 (higher is better) | GRU: `notebooks/week1/P3_week1_hand_baseline.ipynb` · Week 3 decoder: `notebooks/week3/P3_week3_translation_decoder.ipynb` · Week 4 hand + face: `notebooks/week4/P3_week4_fusion.ipynb` |
| **B. Gloss recognition** | Gloss sequence (e.g. `지금/부터/2시간/안(안쪽)에/해결/꼭`) | WER (lower is better) | `notebooks/week2/P3_week2_hand_ctc_baseline.ipynb` |

---

## 1. Final models (use these for later work)

| Task | Final model | Split | Val/dev score | Test | Run folder |
|---|---|---|---|---|---|
| **A. Translation** | **Week 3:** CTC `HandEncoder` (initialised from `ctc_b8_x8`) + Transformer decoder, translation loss only | b8 x8 | BLEU-4 **16.51**, chrF2 **24.06** (beam 5); greedy **15.38 ± 0.19** / **22.95 ± 0.18** (3 seeds) | beam 5 **18.05 ± 0.27** / **25.40 ± 0.17**; greedy 16.94 ± 0.34 / 24.10 ± 0.28 (3 seeds) | `results/translation/b8/w3_hand_ctcinit_noctc` |
| **A. Translation, hands + face (Week 4)** | Same as above + face encoder, **concatenation fusion**, per-clip face normalisation, face dropout 0.5 (`w4_concat_fix`) | b8 x8 | greedy **15.66 ± 0.15** / **23.21 ± 0.16** (3 seeds); val CE 1.2525 ± 0.0036 (ties hands-only) | beam 5 **18.20 ± 0.26** / **25.49 ± 0.18**; greedy 16.95 ± 0.23 / 24.13 ± 0.17 (3 seeds); ties hands-only (t = 0.70) | `results/translation/b8/w4_concat_fix` (+ `_s1`, `_s2`) |
| *(earlier A reference)* | GRU + Bahdanau attention | b8 x8 | BLEU-4 10.39, chrF2 17.11 (seed 42) | — | `results/gru/b8/gru_b8_x8_aug_do3` |
| **B. Gloss recognition** | BiLSTM + CTC | b8 x8 | WER **47.91 ± 0.79** (3 seeds) | — (Week 5) | `results/ctc/b8/ctc_b8_x8` |

**Shared setting (the hand + face models use the same one):**

| Item | Setting |
|---|---|
| Data | b8 split, x8: 17,887 train clips (NIKL sp_3–10) |
| Input | Person 1's repaired hands, trimmed to the signing part, `norm="frame"` + velocity → 170 values per frame |
| Regularisation | **Augmentation on** (speed ±20%, rotation ±0.15 rad, scale ±10%) + **dropout 0.3** |
| Stopping | Early stopping on val/dev loss; checkpoint by val BLEU-4 (GRU) / **lowest val cross-entropy (Week 3 decoder)** / dev WER (B) |
| Week 3 decoding | Beam 5, length penalty α = 1.0, no n-gram blocking (chosen on val) |

The final Weeks 1–3 runs include `best.pt`; **Week 4 checkpoints are kept locally** (not in the repository; backup on the team Drive). The test set was scored **once**, in Week 5, on the two final translation models only (`results/final/`).

**Folder layout (`results/`):**

```
results/
├── results_table.md
├── plots/      learning curves (old/big/b8), fit checks (b8)
├── ctc/
│   ├── big/    ctc_big_x1, x2, x4            (4-part split)
│   └── b8/     ctc_b8_x1, x2, x4, x8         (8-part split; final: ctc_b8_x8 + best.pt)
├── gru/
│   ├── big/    gru_big_x1, x2, x4
│   └── b8/     gru_b8_x1, x2, x4, x8, x8_aug_do3   (final GRU: gru_b8_x8_aug_do3 + best.pt)
└── translation/
    └── b8/     Week 3 decoder: w3_hand_noctc, w3_hand_v1, w3_hand_ctcinit,
                w3_hand_ctcinit_noctc (+ _s1, _s2), w3_hand_traj
                (final: w3_hand_ctcinit_noctc + best.pt)
                Week 4 hand + face: w4_xattn, w4_xattn_noface, w4_concat, w4_early,
                w4_early_noface, w4_xattn_fix, w4_concat_fix (+ _s1, _s2),
                w4_v2, w4_v2_noface, w4_v2_enc   (no best.pt; final: w4_concat_fix)
```

Each run folder has `config.json`, `history.json` and the best val/dev predictions; GRU runs also have `tokenizer.json` and `split_audit.json`, CTC runs `vocab.json`, Week 3 and Week 4 runs `tokenizer.json` and `gloss_vocab.json` (the chosen Week 3 run also has the decoding sweep, `decode_sweep_dev.json`; Week 4 fusion runs that were analysed also have `fusion_report_dev.json` and the face-masked scores `dev_*_noface_*`). Runs marked *(local)* below (extra seeds and ablations, old-split runs) are kept on the laptop and are not in the repository.

---

## 2. Splits

| | Old split (Weeks 1–2) | Big split (4 parts) | **b8 split (8 parts, final)** |
|---|---|---|---|
| NIKL parts | sp_10 | sp_7–10 | sp_3–10 |
| Train (J, JHJ, LSH, PHS, YJ) | 2,299 | 2,299 / 4,527 / 8,993 (x1 / x2 / x4) | 2,299 / 4,527 / 8,993 / **17,887** (x1 / x2 / x4 / x8) |
| Val / dev (MK, MY) | 289 | 1,004 | **1,928** |
| Test (SJ) | 317 | 1,216 | **2,379** |
| Independent by | signer, sentence | signer, sentence, conversation | signer, sentence, conversation |
| Made by | `make_splits` (notebook) | `make_big_splits.py` | `make_b8_splits.py` |
| Folders | `nikl_data*`, `ctc_splits*` | `nikl_data_big_x*`, `ctc_splits_big_x*` | `nikl_data_b8_x*`, `ctc_splits_b8_x*` |

- "Val" (Task A) and "dev" (Task B) are the same clips within a split.
- **Conversation slots:** each NIKL part is a different turn of the same conversations. A clip's slot is its sp_10 ID; the ID number is 10 lower per part (sp_10 `…0950`, sp_9 `…0940`, …, sp_3 `…0880`). A slot belongs to one split only, so no val/test conversation leaks into training. About 93% of slots keep the same signer in every part.
- Within the big and b8 splits, val/dev and test are **identical at every scale**; only train grows.
- Numbers from different splits are **not directly comparable** (different val/test clips).
- All 8 parts have the same 8 signers: more parts add examples, not new signers.

---

## A. Translation (hands → Korean sentence)

### A0. Week 4: hands + face (b8, val 1,928)

All runs: the Week 3 setting (Transformer decoder, translation loss only, label smoothing 0.1, dropout 0.3, augmentation on, 60 epochs, checkpoint = lowest val CE, greedy) **plus a face stream**: Person 2's 29 face features from `face_trimmed` (same frames as the hands; face on 99.1–99.8% of frames). Each face model has a **face-masked control** (same architecture and parameters, `use_face=False`), so the face is the only difference. Details and reasons: `docs/week4/week4_summary.md`.

| Run | Face | Design | Hand encoder start | Val BLEU-4 ↑ | Val chrF2 ↑ | Test BLEU-4 | Test chrF2 | Checkpoint epoch / run | Lowest val CE ↓ | Params | s/epoch |
|---|---|---|---|---|---|---|---|---|---|---|---|
| *`w3_hand_ctcinit_noctc` (3 seeds, reference)* | – | hands only | `ctc_b8_x8` | *15.38 ± 0.19* | *22.95 ± 0.18* | — | — | – | *1.253 ± 0.004* | 5,043,694 | ≈ 155 |
| *`w3_hand_noctc` (reference, from scratch)* | – | hands only | random | *15.42* | *22.98* | — | — | 55 / 60 | *1.268* | 5,043,694 | 152 |
| `w4_xattn` | yes | mid-level, cross-attention (Person 2) | `ctc_b8_x8` | 15.52 | 22.95 | — | — | 35 / 43 | 1.331 | 6,712,046 | 312 |
| `w4_xattn_noface` | masked | same | `ctc_b8_x8` | 15.47 | 23.02 | — | — | 49 / 57 | 1.271 | 6,712,046 | 311 |
| `w4_concat` | yes | mid-level, concatenation | `ctc_b8_x8` | 15.72 | 23.06 | — | — | 54 / 60 | 1.268 | 5,527,022 | 271 |
| `w4_early` | yes | early (raw frames) + cross-attention | random | 14.80 | 21.90 | — | — | 58 / 60 | 1.315 | – | 262 |
| `w4_early_noface` | masked | same | random | 14.86 | 22.09 | — | — | 53 / 60 | 1.286 | – | 264 |
| `w4_xattn_fix` | yes | cross-attention + fixes ¹ + gate bias 2.0 | `ctc_b8_x8` | 16.05 | 23.53 | — | — | 53 / 60 | 1.270 | 6,712,046 | 288 |
| **`w4_concat_fix`** | **yes** | **concatenation + fixes ¹** | **`ctc_b8_x8`** | **15.79** | **23.20** | **17.00** | **24.15** | 56 / 60 | **1.256** | 5,527,022 | 288 |
| ↳ **3 seeds (42, 1, 2; `_s1`, `_s2`)** | | | | **15.66 ± 0.15** (15.79 / 15.69 / 15.50) | **23.21 ± 0.16** (23.20 / 23.38 / 23.06) | | | 56, 56, 58 / 60 | **1.2525 ± 0.0036** (1.2564 / 1.2520 / 1.2492) | | |
| `w4_v2` | yes | Person 2's pipeline as written ² | random | 9.08 | 15.11 | — | — | 36 / 44 | 1.481 | 3,772,910 | ≈ 250 |
| `w4_v2_noface` | masked | same | random | 9.99 | 16.40 | — | — | 60 / 60 | 1.390 | 3,772,910 | ≈ 257 |
| `w4_v2_enc` | yes | same + temporal encoder before the decoder | random | 10.81 | 17.17 | — | — | 40 / 48 | 1.436 | 5,352,942 | 370 |

¹ Fixes against signer-specific face shortcuts: per-clip face normalisation (`face_norm="clip"`) + face dropout 0.5 in training.
² Person 2's `temporal_alignment.py` + her `CrossAttentionFusion` as written (126 image-scaled hand values + 29 face + her 16-d frame-index encoding → 128), fused frames straight to the decoder.

**Face ablation at test time** (same trained model, face masked, no retraining; `fusion_report`):

| Run | Gate mean (1 = hands only) | Val CE with → masked | Val BLEU-4 with → masked |
|---|---|---|---|
| `w4_xattn` | 0.65 | 1.331 → 1.436 | 15.52 → 12.01 |
| `w4_early` | 0.54 | 1.315 → 1.932 | 14.80 → 5.11 |
| `w4_concat` | – | 1.268 → 1.276 | 15.72 → 15.43 |
| `w4_xattn_fix` | 0.92 | 1.270 → 1.273 | 16.05 → 15.99 |
| `w4_concat_fix` | – | 1.256 → 1.263 | 15.79 → 15.43 |
| `w4_v2` | 0.48 | 1.481 → 1.876 | 9.08 → 3.26 |

**Final multimodal vs hands only (3 seeds each, greedy):**

| Metric | Week 3 hands only | `w4_concat_fix` | Difference | Welch t |
|---|---|---|---|---|
| Val CE ↓ | 1.2530 ± 0.0037 | 1.2525 ± 0.0036 | −0.0005 | ≈ −0.2 |
| Val BLEU-4 | 15.38 ± 0.19 | 15.66 ± 0.15 | +0.28 | ≈ 2.0 |
| Val chrF2 | 22.95 ± 0.18 | 23.21 ± 0.16 | +0.26 | ≈ 1.9 |

- **Naive fusion hurts on unseen signers:** face vs face-masked control +0.060 (cross-attention), +0.029 (early), +0.091 (Person 2's pipeline) val CE, with *lower* training loss (epoch 30: 1.987 vs 2.031 for `w4_xattn` vs control). The face features carry signer identity (5 training signers), the same lesson as raw hand location in B3.
- **Removing identity fixes the harm:** per-clip normalisation + face dropout bring `w4_xattn` 1.331 → 1.270 and `w4_concat` 1.268 → 1.256.
- **Final: `w4_concat_fix`** — best val CE of all Week 4 runs, and the fixed model that actually uses the face (masked: −0.36 BLEU-4). Over 3 seeds it **ties** with hands-only on val CE and is **consistently slightly higher** on BLEU-4 / chrF2 (every seed above the hands-only mean), but not significant with 3 seeds (|t| ≈ 2 < 2.8).
- `w4_xattn_fix` has the highest single-run BLEU-4 / chrF2, but its score barely changes with the face masked (gate 0.92), so the gain is not from the face.
- **Person 2's pipeline is much weaker even without the face** (BLEU-4 9.99 vs 15.42 from scratch). A temporal encoder closes only ≈ 21% of the val-CE gap (`w4_v2_enc`), so the image-coordinate hand features are the main cause.
- Dummy check: with a word shown only on the face, every fusion design gets it right (85–90% vs 55–57% without the face).
- Time on GTX 1650: ≈ 250–370 s/epoch, ≈ 4–6 h per run (hands only ≈ 155 s).

**Why the multimodal model ends up close to hands-only** (details: `docs/week4/week4_summary.md`, Section 8):

The pipeline is not the reason: with a word shown only on the face (dummy data), every fusion design learns it. The reasons are in the data, the features and the metrics:

| Reason | Explanation | Evidence |
|---|---|---|
| **Most of the information is in the hands** | The manual signs carry the content of the sentence; the face mainly adds markers (question, negation, intensity) that change only a small part of the Korean sentence. | Hands only already reaches 15.4 BLEU-4; the glosses (manual signs) cover the content words |
| **Only 5 training signers** | Too few faces to separate facial grammar from the person's face. Without fixes the model learned identity (and got worse); after removing identity, little transferable face signal is left. | Face models fit train better but val worse (epoch 30: train CE 1.987 vs 2.031, val 1.360 vs 1.317) |
| **The fixes limit face dependence on purpose** | Face dropout hides the face for half of the training clips; clip normalisation removes everything constant in a clip. This stops the overfitting but also limits how much the face can be used. | `w4_xattn_fix` gate 0.92; masking the face changes `w4_concat_fix` by only −0.36 BLEU-4 |
| **Coarse face features** | 29 values per frame from tracking that can be noisy; the 4× time reduction pools each marker over 4 frames, so short or subtle markers may be lost. | – (likely cause, not tested) |
| **The metrics barely see it** | A wrong question ending or negation changes a few characters out of a whole sentence; CE, BLEU-4 and chrF2 average over all characters and clips. | An error analysis on question / negation sentences would show it better (Week 5) |
| **Generalisation to new signers is the shared bottleneck** | Hands only already has a large train–val gap (train BLEU-4 ≈ 27 vs val ≈ 16, A1). The face doesn't fix it: it is the same problem (too few signers), and the face makes it harder. | A1 fit check; overfitting above |
| **The domain** | Mostly customer-service dialogue (requests, explanations, times, procedures), which may have few face-only markers. | – (likely cause, not tested) |

**In one sentence:** the face carries little information that the hands don't already give, and with only 5 training signers the model can't learn that small part in a way that works for new people, so the multimodal model stays close to hands-only.

### A1. Week 3: Transformer decoder on the CTC `HandEncoder` (b8, val 1,928) — final hands-only

All runs: Week 2 `HandEncoder` (frame MLP → temporal conv → BiLSTM, 256) + Transformer decoder (3 layers, d_model 256, 4 heads, FF 1024, pre-LN, tied embeddings), Korean characters (1,006 tokens), label smoothing 0.1, dropout 0.3, augmentation on, 60 epochs, AdamW 5e-4 with 1-epoch warm-up, checkpoint = lowest val cross-entropy, seed 42. Scores with **greedy** decoding. Details and reasons: `docs/week3/week3_summary.md`.

**2 × 2: how to use the gloss annotations** (encoder start × training loss). **Final model in bold.**

| Run | Encoder start | Loss | Val BLEU-4 ↑ | Val chrF2 ↑ | Test BLEU-4 | Test chrF2 | Checkpoint epoch / run | Lowest val CE ↓ | Val gloss WER | Params |
|---|---|---|---|---|---|---|---|---|---|---|
| `w3_hand_noctc` | random | translation | 15.42 | 22.98 | — | — | 55 / 60 | 1.268 | – | 5,043,694 |
| `w3_hand_v1` | random | translation + CTC | 13.23 | 20.51 | — | — | 60 / 60 | 1.285 | 45.6 | 6,371,099 |
| **`w3_hand_ctcinit_noctc`** | **`ctc_b8_x8`** | **translation** | **15.60** | **23.14** | **17.31** | **24.37** | 60 / 60 | **1.252** | – | 5,043,694 |
| ↳ **3 seeds (42, 1, 2; `_s1`, `_s2`)** | | | **15.38 ± 0.19** (15.60 / 15.29 / 15.25) | **22.95 ± 0.18** | | | | **1.253 ± 0.004** | | |
| `w3_hand_ctcinit` | `ctc_b8_x8` | translation + CTC | 12.17 | 19.26 | — | — | 60 / 60 | 1.315 | 48.5 | 6,371,099 |
| `w3_hand_traj` (`norm="frame_traj"`, 176 inputs) | `ctc_b8_x8` | translation | 15.62 | 23.25 | — | — | 60 / 60 | 1.249 | – | 5,045,230 |

- **+5.0 BLEU-4 / +5.8 chrF2 over the GRU** with greedy decoding (seed means), **+6.1 / +7.0 with beam 5**. Both encoder and decoder differ from the GRU, so this is their combined effect.
- **The gloss (CTC) loss hurts translation:** +0.017 val CE from scratch, +0.062 with the pretrained encoder (4.6 and 16.5 seed SDs). It also slows learning. But learning to translate *improves* gloss recognition: WER 45.6 vs 47.91 ± 0.79 for the CTC-only model.
- **Pretraining the encoder on glosses helps only without the CTC loss:** −0.015 val CE (3.9 seed SDs); BLEU-4 equal within noise. Best use of the glosses: pretrain, then translation only.
- **Trajectory features** (wrist velocity + hand-to-hand position in hand-size units, signer-independent): slightly better on every metric (1.2–1.7 seed SDs), **no clear effect from one run**. Unlike raw location in B3 (Week 2), they don't hurt. The reference stays `norm="frame"`.
- **Fit check** (1,928 train clips vs val, chosen run): train CE 0.714 vs val 1.252, train BLEU-4 26.87 vs val 15.60. No rising val loss in any run (no classic overfitting); part of the gap is the unseen val signers. Even on training clips BLEU-4 stays ≈ 27, which pointed to missing information (no face, no hand location); Week 4 (A0) shows the face adds only a little. The CTC-loss runs fit **both** train and val worse (train BLEU-4 ≈ 20).
- Output variety ≈ 1,890 different outputs for 1,928 clips; repetition loops 3–17 (greedy).
- Time on GTX 1650: ≈ 155–185 s/epoch, ≈ 2.6–3 h per run.

**Decoding (chosen run, val):**

| Decoding | Val BLEU-4 ↑ | Val chrF2 ↑ | Loops | Length ratio |
|---|---|---|---|---|
| greedy | 15.60 | 23.14 | 3 | 0.91 |
| greedy + 4-gram blocking | 15.46 | 23.02 | 0 | 0.91 |
| beam 3, α 0.6 | 16.27 | 23.92 | 2 | 0.88 |
| beam 3, α 1.0 | 16.50 | 24.06 | 2 | 0.89 |
| beam 5, α 0.6 | 16.27 | 23.90 | 0 | 0.87 |
| **beam 5, α 1.0 (chosen)** | **16.51** | **24.06** | **0** | 0.89 |
| beam 5, α 1.0 + 4-gram blocking | 16.43 | 24.07 | 0 | 0.89 |

Beam search: +0.9 BLEU-4 / +0.9 chrF2 without retraining. α = 1.0 beats 0.6 in every case (beam search otherwise shortens the outputs). Beam 5 has no loops, so blocking isn't needed.

### A2. b8 split (val 1,928, test 2,379) — GRU baseline

x1–x8 use the old setting (no augmentation, dropout 0.2) so the learning curve is consistent; the regularisation runs are at x8. **Final GRU in bold** (the final translation model is now the Week 3 decoder, A1).

| Run | Train clips | Aug | Dropout | Val BLEU-4 ↑ | Val chrF2 ↑ | Test BLEU-4 | Test chrF2 | Checkpoint epoch / run | Lowest val loss | Params |
|---|---|---|---|---|---|---|---|---|---|---|
| `gru_b8_x1` | 2,299 | off | 0.2 | 4.97 | 9.79 | — | — | 13 / 16 | 1.994 | 1,734,890 |
| `gru_b8_x2` | 4,527 | off | 0.2 | 6.34 | 11.57 | — | — | 13 / 16 | 1.828 | 1,805,638 |
| `gru_b8_x4` | 8,993 | off | 0.2 | 7.42 | 12.98 | — | — | 11 / 17 | 1.663 | 1,871,003 |
| `gru_b8_x8` | 17,887 | off | 0.2 | 9.33 | 15.93 | — | — | 20 / 21 | 1.495 | 1,934,830 |
| ↳ 3 seeds (42, 1, 2; `_s1`, `_s2` *(local)*) | | | | **9.46 ± 0.12** | **15.88 ± 0.06** | | | | | |
| `gru_b8_x8_aug` *(local)* | 17,887 | on | 0.2 | 9.37 | 16.23 | — | — | 22 / 31 | | |
| `gru_b8_x8_do3` *(local)* | 17,887 | off | 0.3 | 9.49 | 16.38 | — | — | 27 / 30 | | |
| **`gru_b8_x8_aug_do3`** | **17,887** | **on** | **0.3** | **10.39** | **17.11** | **— (Week 5)** | **— (Week 5)** | 43 / 45 | **1.466** | 1,934,830 |

- **Still rising at x8:** x4 → x8 is the biggest step (+2.0 BLEU-4, ≈ 17× the seed spread). More data would likely still help translation.
- **Augmentation or dropout alone does nothing; together +0.93 BLEU-4** (≈ 8× the seed spread) and +1.2 chrF2. The model learns twice as long before val stops improving.
- **Fit check** (train vs val loss, `plots/fit_check_gru_b8.png`): not underfitting; mild overfitting that shrinks with data (gap 1.14 → 0.97 → 0.77 → 0.58 from x1 to x8; 0.48 with aug + dropout 0.3). Early stopping keeps the best-val checkpoint.
- Output variety at x8: 1,911 different outputs for 1,928 clips.
- Plot: `plots/learning_curve_gru_b8.png`. The final setting has 1 seed; seeds 1 and 2 are planned (cell C5l).

### A3. Big split (val 1,004, test 1,216) — earlier step

Setting `gru_v2_trim_frame` (no augmentation, dropout 0.2), seed 42.

| Run | Train clips | Val BLEU-4 ↑ | Val chrF2 ↑ | Checkpoint epoch / run | Different outputs (of 1,004) | Params |
|---|---|---|---|---|---|---|
| `gru_big_x1` | 2,299 | 4.66 | 9.21 | 16 / 16 | 992 | 1,734,890 |
| `gru_big_x2` | 4,527 | 5.74 | 10.68 | 13 / 16 | 994 | 1,805,638 |
| `gru_big_x4` | 8,993 | 7.27 | 12.95 | 15 / 17 | 1,002 | 1,871,003 |

Same trend as b8 (+56% BLEU-4 from x1 to x4). Plot: `plots/learning_curve_gru.png`.

### A4. Old split (val 289, test 317) — Weeks 1–2 *(local)*

| Run | Input | Val BLEU-4 ↑ | Val chrF2 ↑ | Test BLEU-4 | Test chrF2 | Different outputs (of 289) |
|---|---|---|---|---|---|---|
| Floor: random training sentence | none | 0.09 | 2.28 | — | — | – |
| Floor: "네 고객님 어떤 문의 사항이 있으신가요" for every clip | none | 1.67 | 4.22 | — | — | 1 |
| `transformer_v1` | own Part A features | 1.62 | 4.09 | — | — | 6 |
| `gru_v1` (Baseline v1) | own Part A features | 2.14 | 5.30 | 2.25 † | 5.93 † | 104 |
| `gru_v2` (3 seeds) | Person 1 NPZ, full clips, `norm="video"` | 4.56 ± 0.06 | 8.63 ± 0.19 | — | — | 285 |
| `gru_v2_trim` | Person 1 NPZ, trimmed, `norm="video"` | 4.46 | 8.11 | — | — | 285 |
| **`gru_v2_trim_frame` (3 seeds, chosen)** | Person 1 NPZ, trimmed, `norm="frame"` | **4.80 ± 0.18** | **8.75 ± 0.21** | — | — | 287 |

- **Person 1's shared features roughly double BLEU-4** (2.14 → 4.59); `gru_v1` and `transformer_v1` mostly repeated stock sentences.
- Trimmed + `norm="frame"` is at least as good as the alternatives, and clearly best for CTC (B3), so it became the setting for every later model.

† `gru_v1` was scored on test once, early. It was **not** used to choose any setting.

### A5. Summary rows (b8 split, shared setting)

| Model | Input | Val BLEU-4 | Val chrF2 | Test BLEU-4 | Test chrF2 | Run folder | Issue |
|---|---|---|---|---|---|---|---|
| GRU hands-only baseline | Hands | 10.39 | 17.11 | — | — | `gru_b8_x8_aug_do3` | #6 |
| Week 3 decoder on CTC `HandEncoder`, hands only | Hands | 15.38 ± 0.19 (greedy) · 16.51 (beam 5) | 22.95 ± 0.18 (greedy) · 24.06 (beam 5) | **18.05 ± 0.27** (beam 5) · 16.94 ± 0.34 (greedy) | **25.40 ± 0.17** (beam 5) · 24.10 ± 0.28 (greedy) | `w3_hand_ctcinit_noctc` | #9 |
| Mid-level cross-attention fusion | Hands + face | 15.52 | 22.95 | — | — | `w4_xattn` | #12 |
| Early fusion | Hands + face | 14.80 | 21.90 | — | — | `w4_early` | #12 |
| Person 2's pipeline as written | Hands + face | 9.08 | 15.11 | — | — | `w4_v2` | #12 |
| **Concatenation fusion + face fixes (final multimodal)** | **Hands + face** | **15.66 ± 0.15** (greedy) · 16.93 (beam 5, seed 42) | **23.21 ± 0.16** (greedy) · 24.54 (beam 5, seed 42) | **18.20 ± 0.26** (beam 5) · 16.95 ± 0.23 (greedy) | **25.49 ± 0.18** (beam 5) · 24.13 ± 0.17 (greedy) | `w4_concat_fix` | #12 |
| Final multimodal, face masked at test | Hands (face removed) | 15.43 (greedy, seed 42) | 22.83 (greedy, seed 42) | 18.21 ± 0.33 (beam 5) · 16.90 ± 0.19 (greedy) | 25.48 ± 0.25 (beam 5) · 24.13 ± 0.17 (greedy) | `w4_concat_fix` | #15 |
| Final multimodal, face shifted ±1 s at test (`w4_concat_fix`, 3 seeds) | Hands + face (face −32 / +32 frames) | | | 18.12 ± 0.33 / 18.01 ± 0.27 (beam 5) | 25.35 ± 0.26 / 25.27 ± 0.21 (beam 5) | `w4_concat_fix` (`*_faceshift±32_*`) | #15 |

Fusion rows are compared with the hands-only row of the **same model and setting** (and with their face-masked controls, A0), so the face stream is the only difference. **Test (Week 5, #15):** hands + face **ties** hands only (BLEU-4 +0.15, t = 0.70; chrF2 +0.08, t = 0.59), and masking the face changes nothing (−0.01 / 0.00). The face shows only in question marking: question F1 0.622 (face) vs 0.595 (face masked) vs 0.584 (hands only), same direction in all 3 seeds, significant in 1–2. Details: `docs/week5/week5_summary.md`, all tables: `results/final/week5_tables.md`.

### How Task A is scored

| Item | Setting |
|---|---|
| Output units | Korean characters (NFC); vocabulary from train only (746 at x1 → 1,006 at x8; Week 3 uses exactly the same vocabulary) |
| Decoding | GRU: greedy, max 160 characters · Week 3: greedy during training, final **beam 5, α = 1.0**, max 120 characters |
| BLEU-4 | sacreBLEU corpus BLEU, `tokenize=ko-mecab`, exponential smoothing |
| chrF2 | sacreBLEU chrF, character order 6, β = 2 |
| Checkpoint | GRU: highest val BLEU-4 (ties: chrF2, then lower val loss) · Week 3: **lowest val cross-entropy** (val BLEU-4 moves ±0.5 between epochs) |
| LR / early stopping | Val loss. GRU: LR halved after 2 epochs without gain, stop after 7 · Week 3: halved after 3, stop after 8 |
| Training | GRU: hidden 256, Adam 1e-3, batch 16, max 50 epochs · Week 3: AdamW 5e-4 + 1-epoch warm-up, batch 16, max 60 epochs, label smoothing 0.1, gradient clip 1.0 |
| Val loss | Plain cross-entropy per character (no label smoothing), comparable between GRU and Week 3 |

sacreBLEU signatures are saved in each run's `history.json`.

---

## B. Gloss recognition (hands → gloss sequence, CTC)

### B1. b8 split (dev 1,928, test 2,379) — final

All runs: trimmed, `norm="frame"`, augmentation on; dropout 0.3 unless stated. **Final model in bold.**

| Run | Train clips | Gloss vocab | Dropout | Dev WER ↓ | Test WER | Exact sequences (dev) | Unseen dev glosses | Checkpoint epoch / run | Lowest dev loss | Params |
|---|---|---|---|---|---|---|---|---|---|---|
| `ctc_b8_x1` | 2,299 | 1,935 | 0.3 | 66.73 | — | 2.7% | 8.5% | 41 / 43 | 4.78 | 2,055,311 |
| `ctc_b8_x2` | 4,527 | 2,670 | 0.3 | 58.82 | — | 4.0% | 6.5% | 35 / 37 | 4.07 | 2,244,206 |
| `ctc_b8_x4` | 8,993 | 3,725 | 0.3 | 51.49 | — | 6.4% | 5.0% | 26 / 27 | 3.35 | 2,515,341 |
| `ctc_b8_x8` (seed 42) | 17,887 | 5,165 | 0.3 | 48.15 | — | 8.5% | 3.8% | 29 / 30 | 3.09 | 2,885,421 |
| ↳ **3 seeds (42, 1, 2; `_s1`, `_s2` *(local)*)** | | | | **47.91 ± 0.79** (48.15 / 48.55 / 47.03) | **— (Week 5)** | | | | | |
| `ctc_b8_x8_do4` *(local)* | 17,887 | 5,165 | 0.4 | 48.29 | — | | 3.8% | | 3.17 | |
| `ctc_b8_x8_do5` *(local)* | 17,887 | 5,165 | 0.5 | 48.28 | — | | 3.8% | | 3.31 | |

- **More data helps, with diminishing returns:** −7.9, −7.3, then −3.6 WER per doubling. The x8 step is still ≈ 4.5× the seed spread.
- **Most of the gain is better recognition of known glosses:** unseen dev glosses fall only 4.7 points while WER falls about 19.
- **Stronger dropout does not help** (within seed noise, no smaller gap), so dropout stays at 0.3.
- **Fit check** (`plots/fit_check_ctc_b8.png`): not underfitting; clear overfitting that shrinks with data (gap 3.86 → 3.36 → 2.57 → 2.42). Since dropout doesn't close it, it is mainly a **signer gap**: dev signers sign differently from the 5 training signers.
- Plot: `plots/learning_curve_ctc_b8.png`. Time on GTX 1650: ≈ 1 min/epoch at x1, ≈ 4 min/epoch at x8.

### B2. Big split (dev 1,004, test 1,216) — earlier step

Setting `ctc_trim_frame`; 3 seeds per scale (seed 42 in the repo, seeds 1 and 2 *(local)*).

| Run | Train clips | Gloss vocab | Dev WER seeds 42 / 1 / 2 | Dev WER mean ± std ↓ | Unseen dev glosses |
|---|---|---|---|---|---|
| `ctc_big_x1` | 2,299 | 1,935 | 66.87 / 68.43 / 66.06 | 67.12 ± 1.20 | 8.5% |
| `ctc_big_x2` | 4,527 | 2,670 | 58.58 / 55.83 / 55.21 | 56.54 ± 1.79 | 6.5% |
| `ctc_big_x4` | 8,993 | 3,725 | 51.85 / 53.74 / 53.82 | 53.14 ± 1.12 | 5.1% |

Plots: `plots/learning_curve_ctc.png`, `plots/learning_curve_ctc_seeds.png`.

### B3. Old split (dev 289, test 317) — Week 2 *(local)*

| Run | Clips | `norm` | Dev WER ↓ | Test WER ↓ | Exact sequences (dev) |
|---|---|---|---|---|---|
| `ctc_hand_v1` (first baseline) ‡ | full | frame | 77.44 | 74.58 | 0.35% |
| `ctc_hand_v1_novel` (no velocity) ‡ | full | frame | 77.07 | — | 1.04% |
| `ctc_hand_v2` | full | video | 81.61 | — | 0.3% |
| `ctc_hand_v2_trim` | trimmed | video | 75.85 | — | 0.3% |
| `ctc_trim_both` | trimmed | both | 73.72 | — | 1.7% |
| **`ctc_trim_frame` (3 seeds, chosen)** | trimmed | **frame** | **68.02 ± 1.35** (68.60 / 68.98 / 66.47) | — | 2.1% |

- **Trimming helps:** −5.8 WER (81.61 → 75.85); it removes 24.4% of frames (rest pose) and makes epochs ≈ 35% faster.
- **Per-frame (shape-only) normalisation is clearly best:** 68.60 vs 73.72 (`both`) vs 75.85 (`video`), 4–6× the seed spread.
- Velocity: no measurable benefit (−0.37 WER, within noise).

‡ Older tokenizer (split glosses at spaces as well as `/`). `ctc_hand_v1` was scored on test once, early; it was not used to choose any setting.

### B4. Planned rows (b8 split, shared setting)

| Model | Input | Dev WER | Test WER | Run folder |
|---|---|---|---|---|
| Hands-only reference | Hands | 47.91 ± 0.79 | — | `ctc_b8_x8` |
| CTC on hands + face (if done) | Hands + face | | — | |

### How Task B is scored

| Item | Setting |
|---|---|
| Model | Frame MLP → temporal conv (sequence 4× shorter) → 2-layer BiLSTM (hidden 256) → linear → CTC |
| Output units | Glosses split on `/` (a space stays inside a gloss, e.g. `1시 30분`); vocabulary from train only + blank + unk |
| Decoding | Greedy CTC (merge repeats, drop blanks) |
| WER | Corpus level: (missing + wrong + extra glosses) ÷ reference glosses, against the original glosses (an unseen gloss always counts as an error) |
| Checkpoint | Lowest dev WER (ties: lower dev loss) |
| LR / early stopping | Dev loss; stop after 10 epochs without gain (WER sits at 100% during CTC's early "all blank" phase) |
| Training | AdamW 1e-3, weight decay 1e-4, batch 16, max 50 epochs, gradient clip 5.0, max 400 frames |

---

## Pipeline checks (not results)

| Check | Task | Outcome |
|---|---|---|
| Synthetic-data software check | A | Padding invariance, causal decoding, zero attention on padding: PASS |
| Overfit 20 training clips | A | BLEU-4 0 → 74.2 (Part A features), → 100.0 (Person 1 NPZ) |
| Learnable dummy data (300 clips) | B | Dev WER 100 → 0.00 by epoch 13 |
| Real-data smoke test (30 clips) | B | Runs end to end; glosses tokenised correctly after the `/` fix |
| New parts sp_3–9: extraction + repair + trimming | A, B | 2,905 / 2,905 clips per part, 0 failures; 0 duplicate IDs across parts |
| b8 split: every NPZ path exists | A, B | `missing: 0` for every split file |
| b8 split: leakage (`split_audit.json`) | A, B | No signer, conversation slot or Korean sentence shared between train, val and test |
| Week 3 decoder on dummy encoder outputs (`models/decoder/test_translation_decoder.py`) | A | 13/13 checks: masks (padding noise ×100 changes nothing), causality, loss padding, generation, beam = greedy at beam 1, n-gram blocking, overfit 8 sentences (greedy and beam), real `HandEncoder`, fusion-format memory, widened CTC init |
| Week 3 dummy end-to-end (synthetic hands, unseen dummy signer) | A | Val BLEU-4 96.40, chrF2 95.43, gloss WER 0.7 |
| Week 3 bug found by the checks | A | Beam search stopped too early (dropped the final `?`); fixed before real training |
| Trajectory features on 200 val clips | A | Values usable in 92–94% of frames, velocities ≈ 0.06–0.16 hand sizes/frame, 0% clipped |
| Week 4 fusion checks (`models/fusion/test_fusion_integration.py`) | A | 19/19 (+ Week 3's 13/13): face loader and masks, same frames for both streams, aligned encoder steps, shapes, gate = 1 without face, face masked changes nothing, gradients in every part, CTC init into the hand branch only, overfit 8 sentences, face-only word, early fusion, Person 2's alignment on real-layout files |
| Week 4 face-only word (dummy) | A | Identical hands, two sentences differing only by a raised brow: 8/8 with the face, 4/8 masked (mid, early, version 2) |
| Week 4 dummy end-to-end (질문 shown only on the face) | A | 질문 correct: fusion 85–90%, hands only / face masked 50–57% |
| Week 4 face coverage (b8) | A | Face file for 17,887 / 1,928 / 2,379 clips (100%); usable face on 99.7% / 99.1% / 99.8% of frames; 0 length mismatches |
| Week 4 integration bug found by the checks | A | CTC-init refusal for early fusion was checked after loading the file; order fixed |

---

## Limitations shared by both tasks

- **Test scored once** (Week 5) for the two final translation models only (3 seeds each, `results/final/`). The GRU baseline and the CTC gloss model were not scored on test.
- **Dev vs test:** Week 4's face effect on dev (masking the face: −0.36 BLEU-4) is gone on test (+0.01), likely partly because `w4_concat_fix` was chosen on dev from 8 designs. Compare models within one split only (test scores are ≈ 1.3–1.6 BLEU-4 higher than dev for every model).
- **One test signer (SJ) and 5 training signers:** the bigger test set makes the estimate more precise, not more general across signers. The signer gap is the main remaining error source for CTC.
- **Seeds:** 3 seeds for `gru_v2_trim_frame`, `ctc_trim_frame`, all `ctc_big_*`, `gru_b8_x8`, `ctc_b8_x8`, the final Week 3 model (`w3_hand_ctcinit_noctc`) and the final Week 4 model (`w4_concat_fix`). The final GRU (`gru_b8_x8_aug_do3`) and the ablation rows (including the other Week 3 runs) are single runs, so differences under about 2× the seed spread shouldn't be over-read.
- **Hand location not used:** `norm="frame"` centres each hand on its wrist and scales it in every frame, so the models see handshape and finger motion, not where the hands are, how they move through space, or where they are relative to each other. It was clearly best with 5 training signers. A signer-independent version (`norm="frame_traj"`: wrist velocity + hand-to-hand position) doesn't hurt and shows a slight positive trend (A1), but needs more seeds to confirm.
- **8 of 10 NIKL parts used** (sp_1 and sp_2 are not). Translation is still improving at x8, so more parts would mainly help Task A.
- **Face:** with 5 training signers the face features mostly encode identity; with identity removed the face adds only a little (A0). Only the final multimodal model has 3 seeds; the other Week 4 rows are single runs.
- **Absolute scores are low** (BLEU-4 ≈ 10, WER ≈ 48): unseen signers, unseen sentences, a large sparse gloss vocabulary and free Korean translations all cap the scores.
