# Week 2 — Hand-Only Baseline (KSL, NIKL)

**Issue:** #6 [Week 2][Person 3] Hand-Only Baseline

**Status:** Done. A hand-only gloss recognition baseline (CTC) is implemented, checked on dummy data, trained on real NIKL hand features from Person 1, and scored once on the held-out test signer. The planned sentence-translation baseline (GRU + attention, Week 1 design) is implemented and passed its overfit check, but has not had a full training run yet.

**Notebook:** `P3_week2_hand_ctc_baseline.ipynb`

---

## 1. Summary

This week I built and trained the first model that reads **only the signer's hands** and predicts what was signed. It is the "manual-only" reference point for the whole project: in Weeks 4–5, the hand + face model is compared against it to answer our main research question, *does facial information improve KSL translation?*

| Item | Result |
|---|---|
| Task | Hand keypoints → **gloss sequence** (e.g. `지금/부터/2시간/안(안쪽)에/해결/꼭`) |
| Input | Person 1's NIKL hand features: 2 hands × 21 joints × (x, y, confidence) per frame |
| Model | Frame MLP → temporal convolution (4× shorter) → 2-layer BiLSTM → CTC, about 2.0M parameters |
| Data split | By signer: train J, JHJ, LSH, PHS, YJ (2,299 clips); dev MK, MY (289); test SJ (317) |
| **Dev WER** | **77.44%** (`ctc_hand_v1`) |
| **Test WER** | **74.58%**; 5 of 317 test clips fully correct (1.58%) |
| Ablation | Without velocity features: dev WER 77.07% (no meaningful difference) |
| Pipeline check | Dummy data: dev WER 0.00% (proves the code works end to end) |

In plain words: on a signer the model has never seen, it makes about three errors for every four glosses in the reference, mostly by leaving glosses out. That is low, but expected for this data (Section 6), and it is the number later models have to beat.

---

## 2. What each Week 2 task meant, and how it was done

| Issue #6 item | What it means | What I did |
|---|---|---|
| Implement baseline model architecture | Build the simplest reasonable model that learns from hand movement alone | `HandEncoder` + CTC head (Section 4) |
| Define model inputs and outputs | Fix what goes in and what comes out, so teammates can build around it | In: Person 1's hand NPZ files. Out: a gloss list per clip (Section 3) |
| Implement sequence encoding | Turn a variable-length clip into a sequence of vectors that capture the signing | Keypoint normalization + temporal conv + BiLSTM |
| Implement initial text prediction approach | Decide how the model produces words | CTC over glosses with greedy decoding |
| Create training and validation scripts | Code that trains, scores on dev, saves the best model | `train()` and `evaluate_run()` |
| Test on sample or dummy features | Prove the code is correct before trusting real results | Synthetic dataset; dev WER reached 0% |
| Train an initial baseline on real features | First real result | `ctc_hand_v1` on NIKL |
| Record baseline performance | Write the numbers down so later models can be compared | Section 5 |

---

## 3. Pipeline

```mermaid
flowchart TD
    A["NIKL JSON (133 keypoints per frame)"] --> B["Person 1: nikl_hand_pipeline.py<br/>hands only → one NPZ per video"]
    B --> C["Person 1: repair_hand_landmarks.py<br/>mask low-confidence joints, fill gaps ≤ 3 frames"]
    C --> D["make_splits: fixed signer split<br/>train / dev / test .jsonl"]
    D --> E["hand_features: wrist-centred, hand-size-scaled<br/>(T, 86) or (T, 170) with velocity"]
    E --> F["Frame MLP → TemporalConv (T/4) → BiLSTM<br/>= HandEncoder (reused in Weeks 3–4)"]
    F --> G["Linear → CTC over 1,938 glosses"]
    G --> H["Greedy decoding → gloss sequence → WER"]
```

**Inputs.** Each clip is Person 1's NPZ file. The model reads `hand_model_input` (T, 2, 21, 3) and `hand_input_available` (T, 2, 21), plus the labels stored in the same file (`gloss`, `korean_text`, `signer_id`).

**Outputs.** A list of glosses per clip. `HandEncoder` also exposes its intermediate output, `(B, T/4, 256)` plus lengths, which is the interface for the Week 3 decoder (#9) and Week 4 fusion (#12).

---

## 4. Design choices and why

### 4.1 Data

| Choice | Why |
|---|---|
| **Use Person 1's hand files, not my own extraction** | Everyone must use the same features, otherwise the hand-only vs hand + face comparison is not fair. It also tested Person 1's pipeline end to end on real data. |
| **Use the validity mask, not the confidence value** | Person 1's repair step fills short gaps by interpolation and sets those joints' confidence to 0. Using confidence would throw the repaired joints away; the mask (`hand_input_available`) keeps them. |
| **Fixed signer split, same as the GRU notebook** | Testing on unseen signers is the realistic setting. Using exactly the same signers in both baselines makes their results comparable. |
| **Splits are never overwritten** | Re-splitting after seeing results would leak information into model choices. The code refuses to write into an existing split folder. |
| **Glosses split on `/` only** | In NIKL, `/` separates glosses and a space is part of one gloss (`1시 30분`). Found during the smoke test (Section 7). |
| **Vocabulary built from training glosses only** | Building it from dev/test would leak information. Glosses never seen in training are reported as "unseen", not hidden. |

### 4.2 Features

| Choice | Why |
|---|---|
| **Centre each hand on its wrist and divide by wrist→middle-finger-base length** | Removes where the hand is in the image and how big it looks, so the model focuses on **handshape and finger movement**. Aimed at generalizing to unseen signers with different body sizes and camera distances. See the limitation in Section 6. |
| **Hand-present flags (one per hand)** | A missing hand is set to zeros. Without a flag, the model can't tell "hand missing" from "joints at the wrist". |
| **Velocity features (frame-to-frame change)** | Signs are movements, so explicit motion might help. Tested by ablation: no measurable benefit (Section 5.3). |
| **Clips longer than 400 frames are evenly subsampled** | Keeps GPU memory bounded on a 4 GB card. 400 frames is about 13 s at 30 fps. |
| **Augmentation: small rotation and speed change (±20%)** | Signers differ in wrist angle and signing speed; this makes training more varied with only 2,299 clips. The ±10% scale augmentation has no effect, because hand-size normalization removes scale anyway. |

### 4.3 Model

| Choice | Why |
|---|---|
| **Frame MLP (2 × Linear + LayerNorm)** | Turns 86–170 raw numbers per frame into a learned 256-value description of the hand pose. LayerNorm keeps training stable. |
| **Temporal convolution with 4× downsampling** | Captures short movement patterns over a few frames, and makes the sequence 4× shorter, so the LSTM is faster. One gloss spans many frames at 30 fps, so detail isn't lost: a 195-frame clip with 6 glosses still has 49 steps. Follows the CNN + BiLSTM + CTC design in Cui et al. (2017). |
| **2-layer bidirectional LSTM** | Each gloss is read in the context of the whole sentence, before and after. Bidirectional is fine because we translate finished clips, not live video. |
| **Hidden size 256, about 2M parameters, dropout 0.3** | Kept small because there are only 2,299 training clips and 1,938 gloss classes; a bigger model would overfit faster. |
| **`HandEncoder` as a separate module** | The same encoder is reused by the Week 3 decoder and the Week 4 fusion, so Week 2 work carries forward. |

### 4.4 Output and training

| Choice | Why |
|---|---|
| **Predict glosses with CTC** | NIKL provides gloss sequences but not the exact frame where each gloss starts. CTC learns from the **order** of glosses alone, with no timing labels. It is the standard approach for continuous sign recognition. |
| **Glosses before Korean sentences** | Glosses map closely to the hand movements, so they are an easier first target that shows whether the hands carry learnable signal. Korean sentences need the Week 3 decoder. |
| **Greedy decoding** | Simple and deterministic. Beam search is a later improvement. |
| **WER scored against the original glosses** | Unseen glosses always count as errors. An early version mapped them all to `<unk>`, which could have inflated the score (Section 7). |
| **AdamW, learning rate 0.001, weight decay 0.0001, batch 16** | Standard, stable defaults for LSTM models; matches Week 1's batch size and learning rate. |
| **Gradient clipping at 5.0** | LSTM + CTC training can have sudden large gradients. Week 1 planned 1.0; 5.0 was used here, and both are common choices. |
| **`zero_infinity=True` in the CTC loss** | If a clip is too short for its gloss sequence, CTC loss would be infinite and break training. This skips such cases instead. |
| **Learning rate and early stopping follow dev loss; checkpoint chosen by dev WER** | CTC first predicts only "blank" for several epochs, so WER sits at 100% while the model is still improving. Following WER cut the learning rate too early in the first dummy run. Dev loss shows progress from the start. The saved model is still the one with the best dev WER, the score we report. |
| **Seed 42; every run saved in its own folder** | Reproducible: two dummy runs with seed 42 gave identical numbers. Folders are never overwritten. |
| **Test set used once** | Test scored only after settings and checkpoint were fixed on dev, so the test score is an honest estimate. |

---

## 5. Results

### 5.1 Main results

| Run | Data | Dev WER ↓ | Test WER ↓ | Exact sequences (dev / test) | Best epoch | Notes |
|---|---|---|---|---|---|---|
| dummy | synthetic, 300 clips | 0.00 | – | 100% / – | 40 | pipeline check, CPU |
| **ctc_hand_v1** | NIKL, signer split | **77.44** | **74.58** | 0.35% / 1.58% | 48 | **official baseline**; with velocity; GTX 1650, 19.6 min |
| ctc_hand_v1_novel | NIKL, signer split | 77.07 | – | 1.04% / – | 44 | ablation, dev only; no velocity; 14.5 min |

**WER** (word error rate) = (missing + wrong + extra glosses) ÷ number of reference glosses. Lower is better; 100% means nothing useful was predicted.

### 5.2 Learning behaviour (`ctc_hand_v1`)

- **Blank phase:** WER stayed at 100% for the first 2 epochs, then started to fall (99.0% at epoch 3).
- **Steady improvement:** dev WER 92.3% → 88.7% → 83.8% at epochs 10, 20 and 30, then 77.4% at epoch 48.
- **Overfitting:** train loss fell to 1.58, but dev loss bottomed out at 5.60 (epoch 38). Training stopped at epoch 48 after 10 epochs without dev-loss improvement.
- **Short predictions:** predictions average 3.9 glosses against 6.5 in the references, so most errors are **missing** glosses. The model skips signs it is unsure about.

### 5.3 Velocity ablation

Removing velocity features changed dev WER by **−0.37 points** (77.44 → 77.07), about 7 of 1,888 glosses, from one run each. That is within normal run-to-run variation, so the conclusion is **velocity gives no measurable benefit**. Without velocity, dev loss was lower (5.46 vs 5.60) and predictions were longer (5.1 vs 3.9 glosses). A likely reason: the BiLSTM can already infer motion from consecutive positions, and the extra 84 noisy inputs per frame make overfitting easier.

### 5.4 What the model gets right

On unseen signers, it reliably recognizes frequent, conversational glosses: `안녕하세요`, `감사(고마움)`, `맞다(옳다)`, `부탁`, `회원 가입`, `취소`, `가능`, `무엇`. Some dev predictions are close to the reference:

| Run | Reference | Prediction |
|---|---|---|
| v1 | 나 물건 사다 때(시간) … 결제 끝 그런데 환불 어떻게 주다 | 나 물건 사다 때(시간) 그러나 알려주다 |
| v1 | 친절 설명 감사(고마움) 상담 | 친절 설명 감사(고마움) 바란다 |
| v1_novel | 회원 가입 잘 알다 주다 감사(고마움) | 회원 가입 잘 알려주다 감사(고마움) |
| v1_novel | 돕다 무엇 환영 오다 이유 무엇 | 돕다 무엇 환영 오다 이유 무엇 (exact) |

It fails on rare, content-specific glosses (product names, numbers, fingerspelled `#` words), which appear once or twice in training, or never.

---

## 6. Why the scores are low, and limitations

| Reason | Effect |
|---|---|
| **Unseen signers** | Dev and test signers never appear in training, the hardest and most realistic setting. |
| **Large, sparse vocabulary** | 1,938 gloss classes from 2,299 clips; most glosses appear only a few times. |
| **Unseen glosses** | 9.8% of dev glosses never occur in training, so WER can't go below about 10%. |
| **Small dataset, one seed** | Only one run per setting; Week 1 planned 3 seeds with mean ± std. Differences under about 1 point should not be over-read. |
| **⚠ Per-frame wrist centring removes hand location** | Week 1 decided to **keep per-video normalization and never centre each hand per frame**, because where the hands are in signing space carries meaning (e.g. directional verbs like 말해주다), and so does the distance between the hands. This baseline centres each hand on its wrist every frame, so it sees handshape and finger motion but **not** where the hands are or how they travel. This deviates from the Week 1 design and probably costs accuracy. Fix in Section 8. |
| **Gloss recognition, not translation** | WER on glosses is not the BLEU/chrF translation score planned in Week 1 (Model A). A hand-only BLEU score still has to come from the GRU notebook or the Week 3 decoder. |
| **Old tokenizer in both NIKL runs** | Both runs used the version that split glosses at spaces (e.g. `1시 30분` → two tokens). This affects a small number of glosses and both runs equally, so the ablation comparison is still fair. |

---

## 7. Checks, problems found and fixes

| Check | What happened | Fix / outcome |
|---|---|---|
| Dummy data, first run (10 epochs) | WER stayed at 100% with empty predictions; learning rate was being cut while WER was stuck | Learning rate and early stopping switched to dev loss; 40 epochs at batch 8 |
| Dummy data, second run | Blank phase until epoch 6, WER 0.00% by epoch 13 | **Pipeline confirmed correct** |
| Real-data smoke test, first try | Only 3 clips found: Person 1's pipeline had been run with `--limit 3` | Reran Person 1's scripts on the full dataset |
| Real-data smoke test | Glosses like `혹시/물/배수관` read as one token | Tokenizer splits on `/` |
| Real-data predictions | Unseen glosses all mapped to the same `<unk>` token, which could be "matched" | WER now scored against the original glosses; unseen-gloss rate printed |
| Real-data predictions | `1시 30분` split into two glosses | Tokenizer keeps spaces inside a gloss |
| Training on CPU | Estimated 2–5 hours per run | Installed the CUDA 12.8 build of PyTorch; GTX 1650 runs at about 25 s/epoch (about 20 min per run) |
| Empty dev split | Crashed at the end of training | Training now stops early with a clear error message |

---

## 8. How this helps the project, and next steps

**What this week gives the team:**

1. **A manual-only reference score** (test WER 74.58%) that the hand + face models in Weeks 4–5 can be compared against on the same signers.
2. **A reusable `HandEncoder`** with a fixed output interface for the Week 3 translation decoder (#9) and Week 4 stream integration (#12).
3. **Person 1's hand pipeline validated end to end** on all 2,905 clips, including the masking and interpolation conventions.
4. **A fixed signer split** shared with the GRU baseline, with checks against overwriting.
5. **Training infrastructure** (dummy check, smoke test, early stopping, logging, single test evaluation) ready for later models.
6. **Data facts:** 1,938 gloss classes, 9.8% of dev glosses unseen in training, `/`-separated glosses with spaces inside some glosses.

**Next steps:**

| Priority | Step | Why |
|---|---|---|
| 1 | Add the hand **location** back: wrist positions normalized once per video (e.g. by frame size or shoulder width) as extra features, compared on dev | Fixes the deviation from Week 1 in Section 6; signing-space location carries meaning |
| 2 | Run the GRU translation baseline (`gru_v1`) on the GPU | Gives the hand-only **BLEU / chrF** score that Model A needs for the Week 4–5 comparison |
| 3 | Week 3 decoder (#9) on top of `HandEncoder` | Moves from glosses to Korean sentences |
| 4 | Agree one feature format with Person 1 and Person 2 | The GRU notebook still uses its own data preparation; all models should read the same features and split |
| 5 | 3 seeds for the final configuration | Turns single numbers into mean ± std, as planned in Week 1 |

---

## 9. Files

| File | Contents |
|---|---|
| `P3_week2_hand_ctc_baseline.ipynb` | All code: features, model, splits, training, evaluation, results |
| `runs/ctc_hand_v1/` | `config.json`, `history.json`, `vocab.json`, `best_dev_predictions.json`, `test_scores.json`, `test_predictions.json`, `best.pt` (not committed) |
| `runs/ctc_hand_v1_novel/` | Same, for the no-velocity ablation (no test score) |
| `ctc_splits/` | `train.jsonl`, `dev.jsonl`, `test.jsonl` (signer split) |

Data, features and checkpoints stay outside the repository.

---

## 10. References

1. Cui, R., Liu, H., & Zhang, C. (2017). Recurrent Convolutional Neural Networks for Continuous Sign Language Recognition by Staged Optimization. *CVPR*, 7361–7369.
2. Graves, A., Fernández, S., Gomez, F., & Schmidhuber, J. (2006). Connectionist Temporal Classification: Labelling Unsegmented Sequence Data with Recurrent Neural Networks. *ICML*, 369–376.
3. Camgoz, N. C., Koller, O., Hadfield, S., & Bowden, R. (2020). Sign Language Transformers: Joint End-to-end Sign Language Recognition and Translation. *CVPR*.
4. Ko, S.-K., Kim, C. J., Jung, H., & Cho, C. (2019). Neural Sign Language Translation based on Human Keypoint Estimation. arXiv:1811.11436.
