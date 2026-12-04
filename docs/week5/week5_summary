# Week 5 — Final Training + Evaluation (hands only vs hands + face, test set)

**Issue:** #15 [Week 5][Person 3] Final Training + Evaluation

**Status:** Done. The two final models (3 seeds each) were scored **once** on the held-out test set (2,379 clips, signer SJ, never used for any choice), with the same decoding, after checks against Person 1's Week 5 dataset quality report. Also scored: the multimodal model with the face masked at test time, a paired bootstrap per seed pair, a question / negation marker analysis, a breakdown by NIKL non-manual-signal annotations, a **hand–face timing test** (face shifted at test time) and a **signer-identity probe**.

**Headline:** on test, **adding the face does not measurably improve translation quality.** Beam 5, 3 seeds: BLEU-4 **18.20 ± 0.26** (hands + face) vs **18.05 ± 0.27** (hands only), chrF2 **25.49 ± 0.18** vs **25.40 ± 0.17** (Welch t = 0.70 / 0.59, far from significant). Masking the face of the trained multimodal model changes nothing (18.21 / 25.48), so its overall score does not come from the face. **The one place the face shows up is question marking:** question-marker F1 **0.622** (face) vs **0.595** (same model, face masked) vs **0.584** (hands only). The face model gets more question markers right than the masked model in every seed, but the difference is significant in only one seed (McNemar p = 0.004; 0.059 and 0.36 in the other two), and it is smaller than on dev.

**Two follow-up tests explain why the gain is so small:**
- **Signer-identity probe:** a linear classifier names the signer from the raw face features **99.8%** of the time (chance 12.5%). The trained face encoder still identifies the signer **71.5%** of the time **with** the Week 4 fix (92.6% without). The hand encoder identifies the signer only 32%. The fix reduced the identity the face encoder learned, but most of what it carries is still *who* is signing.
- **Timing test:** for questions, the useful face information sits in the **last ≈ 0.5–1 s of the clip**. Hiding the face there costs as much as hiding the whole face, while hiding the first second costs nothing. Small timing errors (≤ ±267 ms) don't matter; **delaying the face by ≈ 1 s** pushes question F1 (0.577) below the face-masked model (0.595), so a badly timed face misleads the model.

**Code:**

| File | Contents |
|---|---|
| `evaluation/final_eval.py` | Pre-test checks; `run_test` (scores a run once, later runs load the saved file); per-sentence BLEU-4 / chrF2 statistics checked against sacreBLEU; paired bootstrap; question / negation markers + exact McNemar; NIKL `nms` breakdown; settings table |
| `notebooks/week5/P3_week5_final_evaluation.ipynb` | Everything in order: 1 checks → 2 dev decoding check → 3 test → 4–6 comparison → 7 settings → 8 tables and figures |
| `notebooks/week5/P3_week5_time_shift.ipynb` | Timing test: face shifted ±4…±32 frames + edge controls (Section 7) |
| `notebooks/week5/P3_week5_signer_probe.ipynb`, `evaluation/signer_probe.py` | Signer-identity probe on input features and trained encoders (Section 8) |
| `training/train_translation.py`, `features/nonmanual/face_features.py` | `face_shift`, `face_shift_control` (evaluation only; default 0 = unchanged) |
| `results/final/` | `week5_tables.md`, `time_shift.*`, `signer_probe.*`, CSVs (per run, summary, bootstrap, markers, McNemar, nms, settings, checks), `test_scores.png`, `test_question_f1.png` |

---

## 1. What each Week 5 task meant, and how it was done

| Task | How |
|---|---|
| Finalize training configuration | Fixed in Weeks 3–4 on dev; Section 2 checks it is the one every final checkpoint was trained with. Settings table: `results/final/training_settings.csv` |
| Train hand-only baseline | `w3_hand_ctcinit_noctc` (+ `_s1`, `_s2`), trained in Week 3. Not retrained: Person 1's audit changed nothing (Section 2) |
| Train multimodal translation model | `w4_concat_fix` (+ `_s1`, `_s2`), trained in Week 4 |
| Evaluate both models on the same held-out test set | Same 2,379 clips, same decoding (beam 5, α 1.0; greedy also reported), each scored once (Section 3) |
| Calculate translation metrics | BLEU-4 (sacreBLEU, ko-mecab) and chrF2, as in all earlier weeks; plus question / negation marker precision, recall and F1 (Section 5) |
| Compare model performance | Seeds (mean ± SD, Welch t), paired bootstrap on the same clips, face-masked control (Sections 3–6) |
| Record training settings and results | `results/final/`, `results/results_table.md` (test columns filled) |
| Prepare final performance tables and conclusions | `results/final/week5_tables.md`, figures, Sections 3–8 |

## 2. Checks before the test set was used

Based on Person 1's Week 5 quality report (`ink-dev`, `features/quality/reports/`). **25/25 passed** (`results/final/pre_test_checks.csv`).

| Check | Result | Why it matters |
|---|---|---|
| Split sizes = Person 1's audited 17,887 / 1,928 / 2,379; no clip in two splits | Pass | We test on exactly the data she validated (22,194 / 22,194 valid, 0 missing) |
| Every final checkpoint trained on this split (SHA-256 of the split files saved at training time) | Pass (6 / 6) | No model saw a different split |
| Hands normalised per frame (`norm="frame"`) | Pass (6 / 6) | Her report flags all hand NPZs as pixel-scale. Our loader centres each hand on its wrist and divides by its hand size every frame, so the model never sees pixel coordinates |
| Her 8 high-missingness review candidates | 6 in train, 2 in val, **0 in test** | Test set unchanged → no retraining, no re-selection |

## 3. Main result (test, 2,379 clips, 3 seeds per model)

| Decoding | Metric | Hands only | Hands + face | Difference | Welch t | Face masked at test | Face − masked |
|---|---|---|---|---|---|---|---|
| greedy | BLEU-4 | 16.94 ± 0.34 | 16.95 ± 0.23 | +0.01 | 0.04 | 16.90 ± 0.19 | +0.05 |
| greedy | chrF2 | 24.10 ± 0.28 | 24.13 ± 0.17 | +0.03 | 0.17 | 24.13 ± 0.17 | 0.00 |
| **beam 5** | **BLEU-4** | **18.05 ± 0.27** | **18.20 ± 0.26** | +0.15 | 0.70 | 18.21 ± 0.33 | −0.01 |
| **beam 5** | **chrF2** | **25.40 ± 0.17** | **25.49 ± 0.18** | +0.08 | 0.59 | 25.48 ± 0.25 | 0.00 |

Significant at p < 0.05 needs |t| > 2.78 with 3 + 3 seeds. Per run: `results/final/test_scores_per_run.csv`.

**Paired bootstrap** (beam 5, same test clips, 1,000 resamples; B − A, 95% CI):

| Seed | Face − hands BLEU-4 | Face − hands chrF2 | Face − masked BLEU-4 | Face − masked chrF2 |
|---|---|---|---|---|
| 42 | +0.01 [−0.54, 0.53] | +0.10 [−0.35, 0.56] | −0.07 [−0.33, 0.19] | −0.04 [−0.27, 0.17] |
| 1 | **+0.53 [0.07, 1.05]**, p = 0.015 | +0.28 [−0.12, 0.73] | −0.04 [−0.32, 0.25] | −0.03 [−0.26, 0.19] |
| 2 | −0.08 [−0.61, 0.44] | −0.12 [−0.56, 0.34] | +0.07 [−0.21, 0.32] | +0.09 [−0.13, 0.30] |

- **Hands + face vs hands only: a tie.** 1 of 6 bootstrap tests is significant, and it comes from the weakest hands-only seed (17.81). The direction is not consistent across seeds.
- **Face vs face masked: no difference at all** (all 6 CIs include 0, differences ≤ 0.09). Overall, the trained multimodal model does not rely on the face.
- **Beam 5 helps both models the same way:** +1.1–1.3 BLEU-4 / +1.3–1.4 chrF2 over greedy, with fewer repetition loops (6–10 → 1–2 per run). On dev, `w4_concat_fix` also gains from beam 5 (15.79 → 16.93 BLEU-4), so using one decoding setting for both models was fair.
- **Test scores are higher than dev** (beam 5 hands only: 18.05 vs 16.51 dev). Test is one signer (SJ), dev is two (MK, MY), so the difficulty differs. Compare models **within** a split, never test vs dev.

## 4. Dev vs test: the Week 4 face effect did not hold up

| | Dev (Week 4, seed 42, greedy) | Test (seed 42, greedy) |
|---|---|---|
| Hands + face − hands only, BLEU-4 | +0.19 (15.79 vs 15.60) | −0.31 (17.00 vs 17.31) |
| Masking the face, BLEU-4 | **−0.36** (15.79 → 15.43) | **+0.01** (17.00 → 17.01) |
| Masking the face, chrF2 | −0.37 | +0.10 |

Week 4 chose `w4_concat_fix` partly because it "actually uses the face" (−0.36 BLEU-4 when masked, on dev). On test that dependence is gone. Two likely reasons:
1. **Selection on dev.** `w4_concat_fix` was picked from 8 Week 4 designs on dev, so part of its dev advantage was luck that doesn't carry over to new clips.
2. **Different signers.** The face signal that helped on MK / MY doesn't transfer to SJ. This matches Week 4's main finding: with 5 training signers, facial information is hard to learn in a signer-independent way.

This is why the test set was kept untouched until now: with only dev numbers, Week 4's conclusion would have overstated the face's contribution.

## 5. Where the face should matter: questions and negation

BLEU and chrF average over whole sentences, but facial grammar marks small parts of a sentence, so they were measured directly. **Question** = sentence ends with `?`. **Negation** = contains 안 / 않 / 못 / 없 / 아니 / 말고 / 마세요. Beam 5, mean over 3 seeds:

| Marker | Model | Precision | Recall | F1 |
|---|---|---|---|---|
| question | hands only | 0.613 | 0.561 | 0.584 ± 0.022 |
| question | hands + face, face masked | 0.621 | 0.571 | 0.595 ± 0.007 |
| question | **hands + face** | **0.639** | **0.606** | **0.622 ± 0.005** |
| negation | hands only | 0.653 | 0.622 | 0.636 |
| negation | hands + face, face masked | 0.686 | 0.612 | 0.646 |
| negation | hands + face | 0.673 | 0.607 | 0.638 |

**Question marker: exact McNemar test on clips where only one model gets it right**

| Seed | Face vs face masked (only masked right / only face right) | p | Face vs hands only | p |
|---|---|---|---|---|
| 42 | 58 / **94** | **0.004** | 113 / **162** | **0.004** |
| 1 | 54 / 65 | 0.36 | 137 / 149 | 0.52 |
| 2 | 51 / 73 | 0.059 | 108 / 144 | **0.027** |

- **Questions: a small effect that comes from the face.** Removing the face from the same trained model lowers question F1 in all 3 seeds (0.622 → 0.595), and the face model beats hands only in all 3 seeds. It is significant in 1 seed (2 for face vs hands only). Because the masked model is identical apart from the face, this difference can only come from the face input. Yes/no questions are marked mainly on the face in sign languages (raised brows, head movement), so this is where we expected it.
- **The effect is smaller than on dev** (dev seed 42: F1 0.67 vs 0.59 masked, p ≈ 1e-8; test 0.62 vs 0.60). It is consistent but weak.
- **Negation: no effect** (F1 0.636–0.646). Likely reason (not tested): negation in this data usually has its own manual sign (glosses such as 아니다, 없다), so the hands already carry it.
- **Why BLEU doesn't show it:** a question ending changes 1–3 characters of a ~28-character sentence, and only part of the test sentences are questions. A few dozen extra correct `?` across 2,379 clips moves corpus BLEU by far less than seed noise (±0.26).
- **Limitation:** the NIKL Korean text doesn't always write `?` on questions (e.g. "제가 며칠 전에 산 상품 혹시 반품 가능한가요"), so this counts only questions the annotators marked.

**Examples** (seed 42, face right, face masked wrong):

| Reference | Hands only | Hands + face | Face masked |
|---|---|---|---|
| 이거는 따로 비용이 드나요? | 네 고객님 현금으로 들어가시는 건가요? | 네 고객님 혹시 사용하시는 건가요? | 네 고객님 리모컨이 안 나오는데요 |
| 네 그거 화이트로 바꿀 수 있나요? | 네 고객님 확인해 보니 가능하십니다 | 네 고객님 확인 가능한가요? | 네 고객님 확인 가능하십니다 |
| 혹시 고객님 간편회원이신가요 통합회원이신가요? | 혹시 최대 회원으로 통합 회원으로 회원되셨나요? | 혹시 기존에 멤버십 통합 회원이 되어 있나요? | 혹시 기존에 멤버십 통합 회원이고요 |
| …반값 할인 쿠폰도 취소됐잖아요 이거 복원되나요? | …칠프로 취소했는데 복구가 가능합니다 | …할인 쿠폰을 복구가 가능한가요? | …쿠폰을 취소했는데 복구가 가능합니다 |

The words often differ little; the face mostly changes the **sentence type** (statement → question).

## 6. NIKL non-manual-signal annotations

The NIKL corpus marks non-manual signals per clip (`nms` field, kept in `splits/x8/test.jsonl`); 316 of 2,379 test clips (13%) have one. chrF2, beam 5, mean over 3 seeds:

| Group | Clips | Hands only | Hands + face | Face masked | Face − hands | Face − masked |
|---|---|---|---|---|---|---|
| no nms | 2,063 | 25.28 | 25.42 | 25.39 | +0.14 | +0.02 |
| any nms | 316 | 26.23 | 25.94 | 26.06 | −0.28 | −0.12 |
| `Hno` | 313 | 26.10 | 25.84 | 25.96 | −0.27 | −0.12 |
| `Tbt` | 168 | 26.19 | 25.79 | 25.98 | −0.41 | −0.19 |
| `Mctr` | 158 | 29.31 | 29.04 | 29.03 | −0.27 | +0.01 |
| `EBf` | 42 | 20.32 | 19.87 | 19.13 | −0.45 | +0.74 |
| `Mo1` | 29 | 26.16 | 26.04 | 25.88 | −0.12 | +0.16 |

- **The face does not help more on clips with annotated non-manual signals.** Face − masked on "any nms" is −0.15, +0.26 and −0.46 across seeds; every CI includes 0.
- `EBf` (face − masked +0.74) is the only group pointing the "right" way, but it has only 42 clips.
- Check the meaning of each code in the NIKL annotation guide before naming them in the report.
- Most annotated clips carry `Hno` (313 of 316), so the groups overlap heavily and say little about individual markers.

## 7. Does hand–face timing matter? (face shifted at test time)

Planned in Week 1 (Task 1, 2, 4 reports). The trained `w4_concat_fix` (3 seeds) was scored again with the face moved *k* frames against the hands (30 fps, so 1 frame ≈ 33 ms). No retraining. Frames left without a face get zeros + flag 0, like an undetected face. Clips are 138 frames (4.6 s) long on median. Notebook: `notebooks/week5/P3_week5_time_shift.ipynb`; tables `results/final/time_shift.*`.

| *k* | What changes for the model |
|---|---|
| **+k** (face later = hands early) | face frames moved later; the face of the **last** *k* frames is pushed out of the clip; the first *k* positions are empty |
| **−k** (face earlier = hands late) | face frames moved earlier; all face content kept, but the **last** *k* positions are empty |
| **edge control +k** | no move; first *k* face frames hidden |
| **edge control −k** | no move; last *k* face frames hidden |

**Results** (beam 5, test, mean over 3 seeds; BLEU-4 changed by at most 0.2 everywhere, within seed noise):

| Setting | Question F1 | Seeds below normal | McNemar p vs normal (seeds 42 / 1 / 2) |
|---|---|---|---|
| normal timing | **0.622** | – | – |
| face masked (whole clip) | 0.595 | 3 / 3 | 0.004 / 0.36 / 0.059 |
| hands-only model | 0.584 | – | – |
| shift ±4 frames (±133 ms) | 0.622 / 0.617 | – | all > 0.25 |
| shift ±8 frames (±267 ms) | 0.621 / 0.602 | – | all > 0.10 |
| **hide first 1 s of face** (control +32) | **0.619** | 2 / 3 (by ≤ 0.011) | 0.25 / 0.43 / 0.47 |
| **hide last 1 s of face** (control −32) | **0.589** | 3 / 3 | **0.001 / 0.33 / < 0.001** |
| hide last 0.5 s of face (control −16) | 0.601 | 3 / 3 | 0.020 / 1.0 / 0.025 |
| face 1 s **earlier** (shift −32) | 0.603 | 3 / 3 | 0.037 / 0.50 / 0.019 |
| face 1 s **later** (shift +32) | **0.577** | 3 / 3 | **< 0.001 / 0.11 / < 0.001** |

What this shows:
1. **The question information in the face is at the end of the clip.** Hiding the last second of face lowers question F1 to 0.589, the same as hiding the whole face (0.595). Hiding the first second changes nothing (0.619). This fits sentence-final marking of questions on the face. Which facial feature carries it (brows, head, mouth) was not tested.
2. **Small timing errors don't matter.** Shifts up to ±8 frames (±267 ms) stay within noise, so the model tolerates the timing differences between the hand and face trackers.
3. **A face that is late is worse than no face.** With the face 1 s late, question F1 falls to 0.577, below the face-masked model (0.595) and the hands-only model (0.584), in all 3 seeds. This shift also pushes out the last second of face, so the fair comparison is "hide last 1 s" (0.589): the extra −0.012 is from wrong timing. That part is small and only suggestive with 3 seeds.
4. **Face earlier hurts less than face later** (−32: 0.603 vs +32: 0.577). Moving the face earlier keeps the end-of-sentence face content, only at the wrong place. This direction matches SignBind-LLM (2025, ASL), where a late face stream also hurt most.
5. **Negation and BLEU are unaffected** (negation F1 0.628–0.647 everywhere), as expected from Section 5.

**Design limit:** the +k edge control hides the *first* frames, while a +k shift loses the *last* frames' content. So for +k, use the −k control (same content lost) as the comparison, as in point 3.

## 8. Do the features tell WHO is signing? (signer-identity probe)

Week 4 explained the harm of naive face fusion by signer identity, inferred from loss curves. Here it is measured. A logistic-regression classifier names the signer of each clip from (a) clip mean + SD of the input features, or (b) the time-averaged encoder outputs of trained models. 4,227 clips, 8 signers (≤ 600 clips each), 5-fold cross-validation grouped by sentence, balanced accuracy, chance = 12.5%. Notebook: `notebooks/week5/P3_week5_signer_probe.ipynb`; tables `results/final/signer_probe.*`.

| Features | Signer accuracy |
|---|---|
| **Input:** face, raw | **99.8%** |
| **Input:** face, per-clip normalised | 91.9% |
| **Input:** hands (model input, normalised per frame) | 74.1% |
| **Encoder:** hand encoder, hands-only model (Week 3) | 32.8% |
| **Encoder:** hand encoder, all 4 multimodal models | 31.9–34.2% |
| **Encoder:** face encoder, concatenation, **no fix** | **92.6%** |
| **Encoder:** face encoder, cross-attention, **no fix** | **89.9%** |
| **Encoder:** face encoder, concatenation **+ fix** (final) | **71.5%** |
| **Encoder:** face encoder, cross-attention **+ fix** | 61.2% |

What this shows:
1. **The raw face is a near-perfect signer ID** (99.8%), confirming the Week 4 explanation directly.
2. **Per-clip normalisation alone removes little identity at the input** (99.8 → 91.9%). It removes the resting face, but people also differ in *how much* they move their face and head, and the 3 head-rate columns are not normalised. The Week 4 description "keeps movements, drops identity" was too strong.
3. **The fix reduces what the trained face encoder learns about identity** (92.6 → 71.5% for concatenation, 89.9 → 61.2% for cross-attention), but it stays 5–6× above chance. Normalisation and face dropout were introduced together, so their separate effects are unknown.
4. **The hand encoder keeps little identity** (≈ 33%) although its input still identifies the signer 74% of the time. The CTC-pretrained hand encoder learned to drop *who* and keep *what*; the face encoder did not.
5. This explains Sections 3–5: most of what the face stream gives the decoder is still identity, which doesn't help with new signers, so only a small grammatical signal (questions) gets through.

**Checks and limits:**
- In this sample every sentence is signed by only one signer, so the sentence itself could hint at the signer. But the hand encoder, which carries the content, reaches only ≈ 33%, so content explains at most that much. The face encoder's 72–93% is identity, not content.
- "Signer" here also includes each signer's recording setup (camera, session); the two can't be separated.
- One signer (LSH) has only 27 clips.

## 9. Training settings (final runs)

Identical for both models except the face stream (full table: `results/final/training_settings.csv`):

| Item | Setting |
|---|---|
| Data | b8 x8: train 17,887 / dev 1,928 / test 2,379 (Person 1's audited split) |
| Hand input | Person 1's repaired hands, trimmed, `norm="frame"` + velocity → 170 per frame |
| Face input (B only) | Person 2's 29 face features on the same frames, per-clip normalisation, face dropout 0.5, concatenation fusion |
| Encoder | `HandEncoder` initialised from `ctc_b8_x8` (frame MLP → temporal conv ×4 → 2-layer BiLSTM 256) |
| Decoder | Transformer, 3 layers, d_model 256, 4 heads, FF 1024, characters (1,006) |
| Training | AdamW 5e-4, 1-epoch warm-up, batch 16, 60 epochs, label smoothing 0.1, dropout 0.3, augmentation on, translation loss only |
| Checkpoint | Lowest dev cross-entropy |
| Decoding | Beam 5, length penalty 1.0 (chosen on dev in Week 3); greedy also reported |
| Parameters | A: 5,043,694 · B: 5,527,022 |
| Seeds | 42, 1, 2 |
| Time (GTX 1650) | A ≈ 155 s/epoch · B ≈ 230–290 s/epoch; test scoring ≈ 1.5 min greedy, ≈ 5 min beam 5 per run |

## 10. Answers to the research questions

| RQ | Answer |
|---|---|
| **1. Do non-manual features improve translation over a manual-only baseline?** | **Not measurably in overall quality** (test BLEU-4 18.20 vs 18.05, chrF2 25.49 vs 25.40; t < 1; face masking changes nothing). **A small, consistent gain in question marking** (F1 0.622 vs 0.584 hands only, 0.595 face masked; all seeds same direction, significant in 1–2 of 3). |
| **2. Does temporal alignment matter, and does cross-attention capture it better?** | **Timing matters only for large errors.** Shifts up to ±267 ms change nothing; a face 1 s late lowers question F1 below having no face at all (0.577 vs 0.595), and the question information sits in the last ≈ 1 s of the clip (Section 7). Cross-attention was not better than concatenation once identity shortcuts were removed (Week 4, dev; gate 0.92). |
| **3. Which non-manual features contribute most?** | Only question marking shows a face effect, from the end of the clip. Negation does not (it has its own manual signs here), and clips with annotated NIKL non-manual signals show no face gain. Most of what the face stream carries is signer identity (face encoder 72% signer accuracy with the fix, Section 8). |

**In one sentence:** with only 5 training signers, the face encoder mostly learns *who* is signing; what transfers to a new signer is a small, end-of-sentence question cue that is robust to small timing errors but broken by a 1 s delay.

## 11. Limitations

| Limitation | Effect |
|---|---|
| One test signer (SJ) | Results show how well the models transfer to one new person; another signer could differ |
| 3 seeds per model | Only differences larger than ≈ 0.6 BLEU-4 can be detected |
| Question detection uses `?` in the reference | NIKL doesn't always mark questions with `?`; questions without it are missed |
| Negation detected by word list | Rough; some negations are missed and some matches aren't negation |
| `w4_concat_fix` chosen on dev from 8 designs | Its dev advantage was partly selection luck (Section 4) |
| BLEU / chrF only | No human evaluation of meaning |
| Timing test at test time only | The model was trained on aligned data; a model trained with shifted faces could behave differently |
| Identity fix only partial | Face encoder still names the signer 72% of the time (Section 8); stronger signer-removal methods (e.g. adversarial training) were not tried |
| GRU baseline and CTC gloss model not scored on test | Only the two final translation models were scored, as planned |

## 12. Handoff to Person 2 (#14)

For the alignment visualisation and ablation work, use:
- `results/final/` (tables, figures) and the `test_*_predictions.json` files in each run folder (with face, face masked, hands only)
- Section 5 examples as a starting point for "where the face helps / hurts"
- For attention plots use `w4_xattn_fix`: the final model (`w4_concat_fix`) uses concatenation and has no attention weights
