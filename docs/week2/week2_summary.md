# Week 2 — Hand-Only Baseline (KSL, NIKL)

**Issue:** #6 [Week 2][Person 3] Hand-Only Baseline

**Status:** A hand-only gloss recognition baseline (CTC) is implemented, checked on dummy data, trained on Person 1's NIKL hand features and scored once on the held-out test signer (`ctc_hand_v1`). Since then, three fixes were made (tokenizer, augmentation, hand normalisation option) and two preprocessing questions were tested on dev: **clip trimming** and **hand normalisation**. The best setting, **trimmed clips + per-frame normalisation** (`ctc_trim_frame`), lowers dev WER from 77.44% to **68.60%** and is now used by every later model (Section 5.2). The translation baseline from the Week 1 design was improved in the same way (`gru_v1` → `gru_v2_trim_frame`, Section 5.6). **Update:** training data was then scaled from 1 to 8 NIKL parts (sp_3–10) on a signer- and conversation-independent split: dev WER **47.91 ± 0.79** (`ctc_b8_x8`). Stronger dropout did not help, so the final setting stays augmentation + dropout 0.3 (Sections 11–12).

**Notebooks:** `notebooks/week2/P3_week2_hand_ctc_baseline.ipynb` (CTC); `notebooks/week1/P3_week1_hand_baseline.ipynb` (GRU translation). Tools: `features/manual/trim_to_signing.py`. All results: `results/results_table.md`.

---

## 1. Summary

This week I built and trained the first model that reads **only the signer's hands** and predicts what was signed. It is the starting point for the "manual-only" side of the project: its `HandEncoder` becomes the hand stream of the Week 3 translation model, and that model, run with hands only, is what the hand + face model is compared against in Weeks 4–5 to answer our main research question, *does facial information improve KSL translation?*

| Item | Result |
|---|---|
| Task | Hand keypoints → **gloss sequence** (e.g. `지금/부터/2시간/안(안쪽)에/해결/꼭`) |
| Input | Person 1's NIKL hand features: 2 hands × 21 joints × (x, y) per frame, plus hand flags and velocity |
| Model | Frame MLP → temporal convolution (4× shorter) → 2-layer BiLSTM → CTC, about 2.1M parameters |
| Split (sp_10) | By signer: train J, JHJ, LSH, PHS, YJ (2,299 clips); dev MK, MY (289); test SJ (317) |
| Split (8 parts, final) | Same signers, also by conversation: train up to 17,887; dev 1,928; test 2,379 (Sections 11–12) |
| First baseline (`ctc_hand_v1`, sp_10) | Dev WER **77.44%**, test WER **74.58%** (scored once) |
| Best setting on sp_10 (`ctc_trim_frame`) | Dev WER **68.02 ± 1.35%** (3 seeds; seed 42: 68.60), 2.1% of dev clips fully correct (v1: 0.35%) |
| Trimming (rest frames removed) | −5.8 WER points (per-video normalisation: 81.61 → 75.85); epochs ≈ 35% faster |
| Normalisation (trimmed clips) | Per frame 68.60 < location + shape 73.72 < per video 75.85 |
| Velocity ablation (v1) | No measurable benefit (77.07 vs 77.44) |
| Translation baseline (sp_10) | `gru_v1` val BLEU-4 2.14 → `gru_v2_trim_frame` **4.83**; different outputs 104 → 287 of 289 |
| More data (8-part split) | Dev WER 66.73 (x1, 2,299 clips) → **47.91 ± 0.79** (x8, 17,887 clips); diminishing returns (Section 12) |
| **Final hands-only model** (`ctc_b8_x8`) | 8 parts, trimmed, per frame, augmentation on, dropout 0.3: dev WER **47.91 ± 0.79%** (3 seeds); dropout 0.4 / 0.5 no better (Section 12.6). Reference for the fusion models |

Scores on the sp_10 split (dev 289 clips) and the 8-part split (dev 1,928 clips) are on different clips, so they show the trend but are not directly comparable.

In plain words: on signers the model has never seen, the first version made about three errors for every four reference glosses. Removing the rest frames at the start and end of each clip, and describing each hand by its own shape, brings this down to about two errors in three. Training on 8 times more data (same signers, more examples per sign) brings it down to about one error in two (47.91%). That is still high, but expected for this data (Section 6), and the final model `ctc_b8_x8` is the number later models have to beat.

---

## 2. What each Week 2 task meant, and how it was done

| Issue #6 item | What it means | What I did |
|---|---|---|
| Implement baseline model architecture | Build the simplest reasonable model that learns from hand movement alone | `HandEncoder` + CTC head (Section 4) |
| Define model inputs and outputs | Fix what goes in and what comes out, so teammates can build around it | In: Person 1's hand NPZ files (trimmed). Out: a gloss list per clip (Section 3) |
| Implement sequence encoding | Turn a variable-length clip into a sequence of vectors that capture the signing | Keypoint normalisation + temporal conv + BiLSTM |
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
    C --> T["trim_to_signing.py<br/>keep first gloss − 0.25 s … last gloss + 0.25 s<br/>(NIKL gloss timestamps; −24% frames)"]
    T --> D["make_splits: fixed signer split<br/>train / dev / test .jsonl"]
    D --> E["hand_features(norm='frame'): each hand centred on its wrist,<br/>scaled by its size; + hand flags + velocity → (T, 170)"]
    E --> F["Frame MLP → TemporalConv (T/4) → BiLSTM<br/>= HandEncoder (reused in Weeks 3–4)"]
    F --> G["Linear → CTC over 1,933 training glosses"]
    G --> H["Greedy decoding → gloss sequence → WER"]
```

**Inputs.** Each clip is a trimmed copy of Person 1's NPZ file. The model reads `hand_model_input` (T, 2, 21, 3) and `hand_input_available` (T, 2, 21), plus the labels stored in the same file (`gloss`, `korean_text`, `signer_id`). Trimmed files keep the **original video frame numbers** and store `trim_start_frame` / `trim_end_frame`, so the face stream can be cut to the same frames.

**Outputs.** A list of glosses per clip. `HandEncoder` also exposes its intermediate output, `(B, T/4, 256)` plus lengths, which is the interface for the Week 3 decoder (#9) and Week 4 fusion (#12).

---

## 4. Design choices and why

### 4.1 Data

| Choice | Why |
|---|---|
| **Use Person 1's hand files, not my own extraction** | Everyone must use the same features, otherwise the hand-only vs hand + face comparison is not fair. It also tested Person 1's pipeline end to end on real data. |
| **Use the validity mask, not the confidence value** | Person 1's repair step fills short gaps by interpolation and sets those joints' confidence to 0. Using confidence would throw the repaired joints away; the mask (`hand_input_available`) keeps them. |
| **Trim each clip to the signing part** | Every NIKL clip starts and ends with the hands at rest (24.4% of all frames). These frames carry no sign, but CTC must still align them. Trimming uses the NIKL gloss timestamps (`sign_script`), found for all 2,905 clips. Hand detection can't be used for this, because resting hands are still detected. A 0.25 s margin keeps the movement into the first sign and out of the last. |
| **Fixed signer split, same as the GRU notebook** | Testing on unseen signers is the realistic setting. Using exactly the same signers in both baselines makes their results comparable. The trimmed data has its own split folder with the same signers. |
| **Splits are never overwritten** | Re-splitting after seeing results would leak information into model choices. The code refuses to write into an existing split folder. |
| **Glosses split on `/` only** | In NIKL, `/` separates glosses and a space is part of one gloss (`1시 30분`). An earlier tokenizer also split on spaces; fixed (Section 7). |
| **Vocabulary built from training glosses only** | Building it from dev/test would leak information. Glosses never seen in training are reported as "unseen", not hidden. |

### 4.2 Features

| Choice | Why |
|---|---|
| **Per-frame normalisation (`norm="frame"`): centre each hand on its wrist, divide by wrist→middle-finger-base length** | Removes where the hand is in the image and how big it looks, so the model focuses on **handshape and finger movement**, which transfer to unseen signers. Tested against keeping hand location (Section 5.2): per-frame was clearly best. |
| **Other options kept for ablations** | `norm="video"`: one centre and scale per clip, keeps where the hands are in signing space. `norm="both"`: both representations side by side (338 values per frame). |
| **Hand-present flags (one per hand)** | A missing hand is set to zeros. Without a flag, the model can't tell "hand missing" from "joints at the wrist". |
| **Velocity features (frame-to-frame change)** | Signs are movements, so explicit motion might help. Tested by ablation: no measurable benefit (Section 5.4); kept for continuity with the GRU and fusion inputs. |
| **Clips longer than 400 frames are evenly subsampled** | Keeps GPU memory bounded on a 4 GB card. 400 frames is about 13 s at 30 fps. |
| **Augmentation: rotation (±0.15 rad), scale (±10%), speed (±20%)** | Signers differ in wrist angle, hand size and signing speed; this makes training more varied with only 2,299 clips. Rotation and scale are now applied **after** normalisation; before, hand-size normalisation cancelled the scale augmentation completely (Section 7). |

### 4.3 Model

| Choice | Why |
|---|---|
| **Frame MLP (2 × Linear + LayerNorm)** | Turns 170 raw numbers per frame into a learned 256-value description of the hand pose. LayerNorm keeps training stable. |
| **Temporal convolution with 4× downsampling** | Captures short movement patterns over a few frames, and makes the sequence 4× shorter, so the LSTM is faster. One gloss spans many frames at 30 fps, so detail isn't lost: a trimmed 137-frame clip with 6 glosses still has 35 steps. Follows the CNN + BiLSTM + CTC design in Cui et al. (2017). |
| **2-layer bidirectional LSTM** | Each gloss is read in the context of the whole sentence, before and after. Bidirectional is fine because we translate finished clips, not live video. |
| **Hidden size 256, about 2.1M parameters, dropout 0.3** | Kept small because there are only 2,299 training clips and about 1,900 gloss classes; a bigger model would overfit faster. |
| **`HandEncoder` as a separate module** | The same encoder is reused by the Week 3 decoder and the Week 4 fusion, so Week 2 work carries forward. |

### 4.4 Output and training

| Choice | Why |
|---|---|
| **Predict glosses with CTC** | NIKL provides gloss sequences, but the model needs no frame-level gloss labels: CTC learns from the **order** of glosses alone. It is the standard approach for continuous sign recognition. |
| **Glosses before Korean sentences** | Glosses map closely to the hand movements, so they are an easier first target that shows whether the hands carry learnable signal. Korean sentences need the Week 3 decoder. |
| **Greedy decoding** | Simple and deterministic. Beam search is a later improvement. |
| **WER scored against the original glosses** | Unseen glosses always count as errors. An early version mapped them all to `<unk>`, which could have inflated the score (Section 7). |
| **AdamW, learning rate 0.001, weight decay 0.0001, batch 16** | Standard, stable defaults for LSTM models; matches Week 1's batch size and learning rate. |
| **Gradient clipping at 5.0** | LSTM + CTC training can have sudden large gradients. Week 1 planned 1.0; 5.0 was used here, and both are common choices. |
| **`zero_infinity=True` in the CTC loss** | If a clip is too short for its gloss sequence, CTC loss would be infinite and break training. This skips such cases instead. |
| **Learning rate and early stopping follow dev loss; checkpoint chosen by dev WER** | CTC first predicts only "blank" for several epochs, so WER sits at 100% while the model is still improving. Dev loss shows progress from the start. The saved model is the one with the best dev WER, the score we report. |
| **Seed 42; every run saved in its own folder** | Reproducible; folders are never overwritten. |
| **Test set used once** | `ctc_hand_v1` was scored on test after its settings were fixed on dev. All later choices (trimming, normalisation) were made on **dev only**; the final model is scored on test once, in Week 5. |

---

## 5. Results

**WER** (word error rate) = (missing + wrong + extra glosses) ÷ number of reference glosses. Lower is better; 100% means nothing useful was predicted. All runs: same signer split, same model size and training settings, one seed each.

### 5.1 First baseline (`ctc_hand_v1`)

| Run | Data | Dev WER ↓ | Test WER ↓ | Exact sequences (dev / test) | Best epoch | Notes |
|---|---|---|---|---|---|---|
| dummy | synthetic, 300 clips | 0.00 | – | 100% / – | 40 | pipeline check, CPU |
| **ctc_hand_v1** | NIKL, full clips, per-frame norm | **77.44** | **74.58** | 0.35% / 1.58% | 48 | first official baseline; old tokenizer; GTX 1650, ≈ 25 s/epoch |
| ctc_hand_v1_novel | NIKL, full clips, per-frame norm | 77.07 | – | 1.04% / – | 44 | ablation, dev only; no velocity |

Learning behaviour:

- **Blank phase:** WER stayed at 100% for the first 2 epochs, then started to fall.
- **Steady improvement:** dev WER 92.3% → 88.7% → 83.8% at epochs 10, 20 and 30, then 77.4% at epoch 48.
- **Overfitting:** train loss fell to 1.58, but dev loss bottomed out at 5.60 (epoch 38).
- **Short predictions:** 3.9 glosses on average against 6.5 in the references, so most errors are **missing** glosses.

### 5.2 Trimming and normalisation (dev)

| Run | Clips | Normalisation | Dev WER ↓ | Exact (dev) | Lowest dev loss | Best epoch / stop | s/epoch |
|---|---|---|---|---|---|---|---|
| `ctc_hand_v2` | full | per video | 81.61 | 0.3% | 5.96 | 47 / 50 | 22.6 |
| `ctc_hand_v2_trim` | trimmed | per video | 75.85 | 0.3% | 5.61 | 43 / 44 | 14.6 |
| `ctc_trim_both` | trimmed | location + shape | 73.72 | 1.7% | 5.42 | 44 / 46 | 16.5 |
| **`ctc_trim_frame`** | **trimmed** | **per frame** | **68.60** | **2.1%** | **4.99** | **40 / 43** | 17.3 |

The `v2` runs also include the fixed tokenizer and the working scale augmentation, so they are compared with each other, not with `ctc_hand_v1`.

**Trimming helps (−5.8 WER points).** With everything else the same (per-video normalisation), removing the rest frames lowered dev WER from 81.61 to 75.85 and dev loss from 5.96 to 5.61, and made each epoch about 35% faster. *Why:* CTC has to align every frame with a gloss or a blank. Rest frames add sequence with no sign in it, and the start and end of a clip look the same in every sentence.

**Per-frame normalisation is best (68.60).** On trimmed clips, describing each hand by its own shape beats keeping hand location by 7.3 points, and adding location to shape (`both`) is in between. Dev loss agrees (4.99 vs 5.42 vs 5.61), and the gap is far above the run-to-run noise seen in the velocity ablation (0.37 points). *Why:* gloss recognition depends mainly on handshape and finger movement. Where the hands are, relative to the clip's centre, varies between signers, and with only 5 training signers the model can't learn to separate "where this signer holds their hands" from "where this sign is made". Location does carry meaning in KSL (directional verbs such as 말해주다), so this is a limitation of the data size, not a claim that location is unimportant.

**Example (dev, same clip for every run):**

| | Glosses |
|---|---|
| Reference | 일반 *(unseen)* 후 *(unseen)* 버튼 옆 *(unseen)* *(unseen)* 누르다 때(시간) |
| `ctc_hand_v2` | 안녕 회원 면(어미) 그런데 화면 누르다 나오다 |
| `ctc_hand_v2_trim` | 보통 회원 면(어미) 그런데 보다(구경) 보다(구경) 누르다 때(시간) |
| `ctc_trim_frame` | 네모 전(시간) 면(어미) 홈페이지 바꾸다 누르다 때(시간) |

All runs find 누르다 ("press"); trimming adds the sentence-final 때(시간) ("when"). Four of the ten reference glosses never occur in training, so this clip can't score better than 40% WER.

**Decision:** every later model (Week 3 decoder, hand-only reference, fusion models) uses **trimmed clips + `norm="frame"`**. The translation baseline agrees (Section 5.6).

**Seed check (CTC, trimmed + `norm="frame"`, dev).** Same settings, only the random seed changes (weight initialisation, shuffling, dropout, augmentation):

| Seed | Dev WER ↓ | Exact sequences | Lowest dev loss |
|---|---|---|---|
| 42 (`ctc_trim_frame`) | 68.60 | 2.1% | 4.99 |
| 1 (`ctc_trim_frame_s1`) | 68.98 | 2.1% | 5.13 |
| 2 (`ctc_trim_frame_s2`) | 66.47 | 2.8% | 4.94 |
| **Mean ± std** | **68.02 ± 1.35** | | |

The seed-to-seed spread (± 1.35) is 4–6 times smaller than the gap to the next settings (`both` 73.72, `video` 75.85), so the choice of trimmed + per-frame normalisation is not due to a lucky seed. GRU seeds (`gru_v2_trim_frame` vs `gru_v2`) are still running.

### 5.3 Dummy check with per-video normalisation

With `norm="video"`, the dummy check reached dev WER 73.03% after 40 epochs instead of 0.00%. This is a property of the dummy data, not a bug: each dummy gloss is defined only by a hand shape, placed at a random position. Per-frame normalisation removes the position, so the shape is easy to learn; per-video normalisation keeps it, so the model must learn to ignore it. It pointed to the same conclusion as the real data in Section 5.2.

### 5.4 Velocity ablation (v1)

Removing velocity features changed dev WER by **−0.37 points** (77.44 → 77.07), about 7 of 1,888 glosses, from one run each. That is within normal run-to-run variation, so **velocity gives no measurable benefit**. A likely reason: the BiLSTM can already infer motion from consecutive positions.

### 5.5 What the model gets right

On unseen signers, it reliably recognises frequent, conversational glosses: `안녕하세요`, `감사(고마움)`, `맞다(옳다)`, `부탁`, `회원 가입`, `취소`, `가능`, `무엇`. Some dev predictions (v1) are close to the reference:

| Reference | Prediction |
|---|---|
| 친절 설명 감사(고마움) 상담 | 친절 설명 감사(고마움) 바란다 |
| 회원 가입 잘 알다 주다 감사(고마움) | 회원 가입 잘 알려주다 감사(고마움) |
| 돕다 무엇 환영 오다 이유 무엇 | 돕다 무엇 환영 오다 이유 무엇 (exact) |

It fails on rare, content-specific glosses (product names, numbers, fingerspelled `#` words), which appear once or twice in training, or never.

### 5.6 Translation baseline (hands → Korean sentence)

The GRU + attention baseline from the Week 1 design (Week 1 notebook). Same signer split; val = the same 289 clips as dev. BLEU-4 (`ko-mecab`) and chrF2. Full details: `docs/week1/week1_summary.md`.

| Run | Input | Val BLEU-4 ↑ | Val chrF2 ↑ | Lowest val loss | Different outputs (of 289) |
|---|---|---|---|---|---|
| Floor: same greeting for every clip | none | 1.67 | 4.22 | – | 1 |
| `transformer_v1` | Part A features, full clips | 1.62 | 4.09 | 2.464 | 6 |
| `gru_v1` | Part A features, full clips | 2.14 | 5.30 | 2.144 | 104 |
| `gru_v2` | Person 1 NPZ, per video, full clips | 4.59 | 8.78 | 2.098 | 285 |
| `gru_v2_trim` | Person 1 NPZ, per video, trimmed | 4.46 | 8.11 | 2.111 | 285 |
| **`gru_v2_trim_frame`** | **Person 1 NPZ, per frame, trimmed** | **4.83** | **8.82** | **2.096** | **287** |

- **`gru_v1` mostly did not read the hands:** it gave the same sentence for 27 clips and beat the "same greeting" floor by only 0.47 BLEU-4.
- **With Person 1's features the GRU reacts to the hands:** BLEU-4 more than doubles, val loss falls, and almost every clip gets a different sentence.
- **Trimming and normalisation agree with CTC:** trimmed + per frame is at least as good as the alternatives on every measure. The GRU margins are small (one seed), but nothing contradicts the CTC decision.
- **What it learns:** the kind of sentence (greeting, thanks, request, question) and often the topic (회원 탈퇴, 취소, 이벤트), but not the specific content. 8 of 289 outputs contain repetition loops.

### 5.7 Gloss recognition vs translation

| | `ctc_hand_v1` | `gru_v1` | `gru_v2_trim_frame` |
|---|---|---|---|
| Task | Hands → glosses | Hands → Korean | Hands → Korean |
| Different outputs (of 289) | 286 | 104 | 287 |
| Most common output | 2× | 27× | 2× |

The CTC model showed from the start that **the hand features carry real sign information**. The weak step was translating straight into Korean: `gru_v1` fell back on typical sentences, while with better features the GRU now responds to the input as the CTC model does. Variety shows that a model reacts to its input, not that it is right, so it is read together with WER and BLEU.

---

## 6. Why the scores are low, and limitations

| Reason | Effect |
|---|---|
| **Unseen signers** | Dev and test signers never appear in training, the hardest and most realistic setting. |
| **Large, sparse vocabulary** | About 1,930 gloss classes from 2,299 clips; most glosses appear only a few times. |
| **Unseen glosses** | 9.8% of dev glosses never occur in training, so WER can't go below about 10%. |
| **Small dataset, one seed** | One run per setting; Week 1 planned 3 seeds with mean ± std. Differences under about 1 WER point should not be over-read; the 5–7 point differences in Section 5.2 are well above that. |
| **Hand location not used** | The chosen per-frame normalisation sees handshape and finger motion, but not where the hands are in signing space. This was tested, not assumed (Section 5.2): with 5 training signers, location hurt more than it helped. It may matter more with more signers or with a body reference point (e.g. shoulders), which our hand-only files don't contain. |
| **Gloss recognition, not translation** | WER on glosses is not the BLEU/chrF translation score. The two metrics can't be compared directly. |
| **Only `sp_10`** | Sections 1–7 use one part of NIKL. Later, 8 parts (sp_3–10) were added (Sections 11–12); they add examples of rare glosses but **no new signers** (the same 8 signers are in every part). |
| **Test not yet scored for the new setting** | `ctc_trim_frame` is chosen on dev; its test score is computed once, at the end, so it stays an honest estimate. |

---

## 7. Checks, problems found and fixes

| Check | What happened | Fix / outcome |
|---|---|---|
| Dummy data, first run (10 epochs) | WER stayed at 100% with empty predictions; learning rate was being cut while WER was stuck | Learning rate and early stopping switched to dev loss; 40 epochs at batch 8 |
| Dummy data, second run | Blank phase until epoch 6, WER 0.00% by epoch 13 | **Pipeline confirmed correct** |
| Real-data smoke test, first try | Only 3 clips found: Person 1's pipeline had been run with `--limit 3` | Reran Person 1's scripts on the full dataset |
| Real-data smoke test | Glosses like `혹시/물/배수관` read as one token | Tokenizer splits on `/` |
| Real-data predictions | Unseen glosses all mapped to the same `<unk>` token, which could be "matched" | WER now scored against the original glosses; unseen-gloss rate printed |
| Tokenizer in the notebook | Still split on spaces as well (`1시 30분` → 2 tokens), so both v1 runs used it | Split on `/` only; checked in the smoke test output (`'1시 30분'` is one token) |
| Scale augmentation | Applied before normalisation, so per-frame hand-size scaling undid it: no effect | Rotation and scale now applied after normalisation |
| Rest frames | Clips start and end with ≈ 1–1.5 s of hands at rest (checked on video for `SXPAKOKS220760950`) | `trim_to_signing.py`: 2,905/2,905 clips trimmed with gloss timestamps, 24.4% of frames removed |
| Hand-detection fallback for trimming | Resting hands are detected in 100% of frames, so detection can't find the signing part | Gloss timestamps used; report shows which source each clip used |
| Training on CPU | Estimated 2–5 hours per run | CUDA build of PyTorch; GTX 1650, 15–25 s/epoch |
| Empty dev split | Crashed at the end of training | Training now stops early with a clear error message |

---

## 11. Addendum — More data: CTC learning curve (sp_7–10)

**Notebook:** `notebooks/week2/P3_week2_hand_ctc_baseline.ipynb`, section C3h (learning curve, big split).
**Question:** does the hand-only CTC model improve with more training data, and by how much?

### 11.1 Data added

| Step | What was done | Result |
|---|---|---|
| Download | NIKL parts sp_7, sp_8, sp_9 (in addition to sp_10) | 2,905 clips per part |
| Hand extraction | Person 1's `nikl_hand_pipeline.py`, read straight from each ZIP (keypoint JSONs, no video) | 2,905 / 2,905 succeeded per part, 0 failures |
| Repair | Person 1's `repair_hand_landmarks.py` | 2,905 / 2,905 per part |
| Trimming | `trim_to_signing.py`, default margin 0.25 s (same as sp_10) | 2,905 / 2,905 per part |
| Duplicate check | File IDs compared across sp_7–10 | 0 overlap between any two parts |

### 11.2 How the parts relate (found while checking for leakage)

- **IDs share a "slot" across parts.** Only the last two digits change: sp_7 = `…20`, sp_8 = `…30`, sp_9 = `…40`, sp_10 = `…50` (e.g. `SXPAKOKS2207609` + `20/30/40/50`).
- **A slot is one conversation; each part is a different turn of it.** Example slot `SXPAKOKS2207609`: sp_10 "지금부터 두 시간 안에 했으면 좋겠어요", sp_9 "그러면 시간대가 열한시 삼십분 괜찮으세요".
- **Same signer per slot in about 93% of cases** (sp_7 2,691, sp_8 2,706, sp_9 2,729 of 2,905).
- **Every sentence is new:** 0 sentences of sp_7–9 appear in sp_10, and each part has 2,905 unique sentences.
- **Same 8 signers in every part**, with almost identical counts per signer (e.g. SJ: 317 in sp_10, 317–325 in sp_7–9).

**Why it matters:** with a signer filter only, about 60 clips per part (173 in total) would put turns of a val/test **conversation** into training: same topic and vocabulary, which makes the test easier. So the split is now independent by signer **and** by conversation.

### 11.3 New split ("big split", `make_big_splits.py`)

| Rule | How |
|---|---|
| Signer-independent | train J, JHJ, LSH, PHS, YJ · dev MK, MY · test SJ (same as before) |
| Conversation-independent | A slot belongs to the split its sp_10 clip is in; a new clip is kept only if its signer's split matches its slot's split |
| Sentence-independent | No Korean sentence in two splits (checked by the script; shared ones are removed from train) |
| Fixed evaluation | dev and test contain all parts and are **identical for every scale**; only train grows |

| Scale | Train parts | Train clips | Dev clips | Test clips |
|---|---|---|---|---|
| x1 | sp_10 | 2,299 | 1,004 | 1,216 |
| x2 | + sp_9 | 4,527 | 1,004 | 1,216 |
| x4 | + sp_7, sp_8, sp_9 | 8,993 | 1,004 | 1,216 |

- Dev grew from 289 to 1,004 clips and test from 317 to 1,216 (about 4×), so differences between runs are measured more precisely.
- The old 289 / 317 split is kept unchanged as the record of Weeks 1–3. Old and new dev numbers are **not directly comparable** (different clips), which is why x1 was retrained on the new split.

### 11.4 Results (dev, 3 seeds each)

Setting unchanged from the chosen Week 2 model (`ctc_trim_frame`: trimmed clips, `norm="frame"`). Only the training data changes.

| Scale | Train clips | Gloss vocab | Parameters | Dev WER seeds 42 / 1 / 2 | **Dev WER mean ± std** ↓ | Unseen dev glosses |
|---|---|---|---|---|---|---|
| x1 | 2,299 | 1,935 | 2.06M | 66.87 / 68.43 / 66.06 | **67.12 ± 1.20** | 8.5% |
| x2 | 4,527 | 2,670 | 2.24M | 58.58 / 55.83 / 55.21 | **56.54 ± 1.79** | 6.5% |
| x4 | 8,993 | 3,725 | 2.52M | 51.85 / 53.74 / 53.82 | **53.14 ± 1.12** | 5.1% |

Run folders: `runs/ctc_big_x1`, `ctc_big_x1_s1`, `ctc_big_x1_s2` (and the same for x2, x4). Plot: `runs/learning_curve_ctc_seeds.png`.
The parameter count grows only because the output layer has one class per training gloss.

### 11.5 What the results show

- **More data helps, with diminishing returns.** x1 → x2: −10.6 WER (far beyond seed noise). x2 → x4: −3.4 WER (about twice the seed spread). The curve is starting to level off around 9,000 clips.
- **New vocabulary explains only part of the gain.** Unseen dev glosses fall by 3.4 points (8.5% → 5.1%), but WER falls by about 14. Most of the gain is better recognition of glosses already known: each sign gets more examples, from more contexts.
- **Consistent with the old split:** x1 on the big dev (67.12 ± 1.20) matches the Week 2 result on the old dev (68.02 ± 1.35).
- **Training is faster per clip but longer per run:** about 23 s/epoch at x1, about 69 s/epoch at x4; best epoch comes earlier with more data (seed 42: epoch 44 → 39 → 26).

### 11.6 Limitations and next steps

| Item | Note |
|---|---|
| Test set | Not scored on this split. Superseded by the 8-part split (Section 12): the final run is `ctc_b8_x8`. |
| Only 4 of 10 parts | Done: 4 more parts added (Section 12). |
| Single test signer | Test is still one person (SJ); the bigger test set makes the estimate more precise, not more general across signers. |
| Team | The big split should be shared with Persons 1 and 2 so all final models use the same dev and test. |

**Scripts:** `check_new_parts.py` (signer/sentence check per part), `make_big_splits.py` (big split, both notebook formats). `make_scaled_splits.py` was an earlier version that kept the old 289 / 317 dev/test; superseded.

---

## 12. Addendum — 8-part split (sp_3–10), fit check and regularisation

**Notebook:** `notebooks/week2/P3_week2_hand_ctc_baseline.ipynb`, sections C3j–C3l.
**Questions:** (1) does CTC keep improving with twice as much data? (2) is the model over- or underfitting? (3) does stronger dropout help?

### 12.1 Data added

| Step | What was done | Result |
|---|---|---|
| Download | NIKL parts sp_3, sp_4, sp_5, sp_6 | 2,905 clips per part |
| Hand extraction → repair → trimming | Same Person 1 pipeline as sp_7–10 (one PowerShell loop per part); sp_3 hand NPZs made by a teammate | 2,905 / 2,905 per part |
| Duplicate / signer / sentence check | `check_new_parts.py` | 0 overlap; same 8 signers; all sentences new |

### 12.2 Slot rule (fixed for the older parts)

- The conversation ID number is **10 lower per part**: sp_10 `…0950`, sp_9 `…0940`, …, sp_4 `…0890`, sp_3 `…0880`.
- The 4-part rule ("drop the last 2 digits") breaks for sp_3 and sp_4, which cross a hundreds boundary. The new rule is arithmetic: slot = the sp_10 ID, i.e. `vid[:8] + str(int(vid[8:]) + (10 − k) × 10)` for part sp_k.
- `make_b8_splits.py` checks the rule: about 93% of slots keep the same signer in every part, and the script stops if this falls below 70%.

### 12.3 New split ("b8", `make_b8_splits.py`)

Same rules as the big split (Section 11.3): signer-, conversation- and sentence-independent; dev/test fixed, only train grows.

| Scale | Train parts | Train clips | Dev clips | Test clips |
|---|---|---|---|---|
| x1 | sp_10 | 2,299 | 1,928 | 2,379 |
| x2 | + sp_9 | 4,527 | 1,928 | 2,379 |
| x4 | + sp_7, sp_8, sp_9 | 8,993 | 1,928 | 2,379 |
| x8 | + sp_3 … sp_9 | 17,887 | 1,928 | 2,379 |

- Shares at x8: about 80 / 9 / 11. What matters for precise evaluation is the absolute dev/test size (now ≈ 2,000 clips each), not the ratio.
- All NPZ paths checked (`missing: 0`). Results are **not comparable** with the 4-part or old split (different dev/test clips).

### 12.4 Learning curve (dev; setting `ctc_trim_frame`: augmentation on, dropout 0.3)

| Scale | Train clips | Gloss vocab | **Dev WER** ↓ | Unseen dev glosses |
|---|---|---|---|---|
| x1 | 2,299 | 1,935 | 66.73 | 8.5% |
| x2 | 4,527 | 2,670 | 58.82 | 6.5% |
| x4 | 8,993 | 3,725 | 51.49 | 5.0% |
| **x8** | **17,887** | 5,165 | **47.91 ± 0.79** (seeds 42 / 1 / 2: 48.15 / 48.55 / 47.03) | 3.8% |

Run folders: `runs/ctc_b8_x1` … `ctc_b8_x8` (+ `_s1`, `_s2` for x8). About 2.3 min/epoch at x8 on the GTX 1650.

- **More data keeps helping, with diminishing returns:** −7.9, −7.3, then −3.6 WER per doubling. The last step is still about 4.5× the seed spread, so it is real.
- **Most of the gain is better recognition of known glosses:** unseen dev glosses fall only 4.7 points while WER falls about 19.
- **Gloss recognition is levelling off, translation is not** (Week 1 summary, Addendum 2: +2.0 BLEU-4 from x4 to x8).

### 12.5 Over- / underfitting check (`fit_check`, train vs dev loss per epoch)

| Run | Train loss (end) | Best dev loss | Gap | Best epoch | Dev rise after best |
|---|---|---|---|---|---|
| `ctc_b8_x1` | 0.91 | 4.78 | 3.86 | 33 | 0.04 |
| `ctc_b8_x2` | 0.71 | 4.07 | 3.36 | 27 | 0.03 |
| `ctc_b8_x4` | 0.78 | 3.35 | 2.57 | 17 | 0.04 |
| `ctc_b8_x8` | 0.67 | 3.09 | 2.42 | 20 | 0.01 |

Plot: `runs/fit_check_ctc_b8.png`.

- **Not underfitting:** train loss gets very low at every scale.
- **Overfitting at every scale:** a large train–dev gap; dev loss flattens while train loss keeps falling.
- **More data reduces it:** the gap shrinks 3.86 → 2.42 and the best dev loss falls 4.78 → 3.09.
- **Early stopping** keeps the best-dev checkpoint, so the reported WER is honest: overfitting limits the score, it does not inflate it.

### 12.6 Regularisation at x8: stronger dropout (seed 42)

A change counts only if it beats the baseline by more than 2× the seed spread (WER ≤ 46.3).

| Run | Dropout | Dev WER ↓ | Train loss (end) | Best dev loss | Gap |
|---|---|---|---|---|---|
| **`ctc_b8_x8`** | **0.3** | **48.15** | 0.67 | **3.09** | 2.42 |
| `ctc_b8_x8_do4` | 0.4 | 48.29 | 0.74 | 3.17 | 2.43 |
| `ctc_b8_x8_do5` | 0.5 | 48.28 | 0.81 | 3.31 | 2.50 |

- **No effect on WER** (within seed noise) and **no smaller gap**: stronger dropout only slows training while dev loss gets slightly worse.
- So the remaining gap is mainly a **signer gap** (dev signers MK, MY sign differently from the 5 training signers): more data and more signers reduce it; standard regularisation does not.

### 12.7 Decision

**Final hands-only CTC setting:** BiLSTM + CTC, Person 1's repaired hands (170 features), trimmed clips, `norm="frame"`, **augmentation on, dropout 0.3** (the defaults) → run **`ctc_b8_x8`**, dev WER **47.91 ± 0.79** (3 seeds).

- The GRU translation model now uses the same regularisation (Week 1 summary, Addendum 2), so both tasks share one setting.
- The hands + face fusion models must use the same setting, so that any gain comes from the face features only.

### 12.8 Limitations and next steps

| Item | Note |
|---|---|
| Test set | Not scored yet. Score once in Week 5 on `ctc_b8_x8` (test signer SJ, 2,379 clips). |
| Signer gap | Main remaining source of error; only 5 training signers. Signer-level normalisation or more signers would target it, not more dropout. |
| Single test signer | Test is still one person (SJ): the bigger test set makes the estimate more precise, not more general across signers. |
| Fusion | Needs the face features (Person 2) for all 8 parts. |
| Team | The b8 split should be shared with Persons 1 and 2 so all final models use the same dev and test. |

**Scripts:** `make_b8_splits.py` (8-part split, both notebook formats, slot check). `make_big_splits.py` (4-part split, Section 11) is kept as the record of that step.

---

## 8. How this helps the project, and next steps

**What this week gives the team:**

1. **A manual-only gloss recognition baseline**: test WER 74.58% (`ctc_hand_v1`), and a better dev setting (68.60%) for all later work.
2. **A tested preprocessing decision** for every model: trimmed clips + per-frame normalisation, backed by both CTC and translation results.
3. **A reusable `HandEncoder`** with a fixed output interface for the Week 3 translation decoder (#9) and Week 4 stream integration (#12).
4. **Trimming tools that keep the streams aligned:** trimmed hand files keep the original frame numbers, so Person 2's existing face features can be cut to the same frames (`trim_face_to_hand.py`) without re-running face extraction.
5. **Person 1's hand pipeline validated end to end** on all 2,905 clips.
6. **Data facts:** about 1,930 gloss classes, 9.8% of dev glosses unseen in training, `/`-separated glosses with spaces inside some glosses, 24.4% of frames are rest pose.

**Next steps:**

| Priority | Step | Why |
|---|---|---|
| 1 | Week 3 decoder (#9): CTC `HandEncoder` (trimmed, per frame) + Korean sentence decoder, keeping the CTC gloss loss during training | Joint training (Camgoz et al. 2020) forces the encoder to recognise individual signs; aims at the "content missed" errors of the GRU |
| 2 | Train the Week 3 model **hands only** (`w3_hand_v1`) as the hand-only reference for fusion | Fusion (#12) is built on the Week 3 model, so the same model without the face is the fair comparison |
| 3 | Choose checkpoints by **lowest val loss**, and report output variety for every run | At BLEU ≈ 2–5, val BLEU-4 is noisy and can pick a collapsed early epoch |
| 4 | Beam search with repeated n-gram blocking | Removes repetition loops in translation without retraining |
| 5 | Re-run the dummy check with `norm="frame"` and the current code (3 seeds for the final configuration: done, `ctc_b8_x8`) | Confirms the updated pipeline end to end |
| 6 | Score the final CTC model `ctc_b8_x8` on test once, in Week 5 (8-part split, 2,379 clips) | Keeps the test result honest |
| 7 | Week 3 and fusion models on the 8-part split, same setting (augmentation + dropout 0.3) | Hand-only and hand + face models must differ only in the face stream |

---

## 9. Files

| File | Contents |
|---|---|
| `notebooks/week2/P3_week2_hand_ctc_baseline.ipynb` | All code: features (`norm` options), model, splits, training, evaluation, results |
| `features/manual/trim_to_signing.py` | Trims repaired hand NPZs to the signing part; writes `trim_report.csv` |
| `features/manual/trim_face_to_hand.py` | Cuts Person 2's full-clip face NPZs to the trimmed hand frames |
| `results/results_table.md` | All results: translation (BLEU/chrF) and gloss recognition (WER) tables |
| `runs/ctc_hand_v1/`, `runs/ctc_hand_v1_novel/` | First baseline and velocity ablation (`test_scores.json` for v1 only) |
| `runs/ctc_hand_v2/`, `runs/ctc_hand_v2_trim/`, `runs/ctc_trim_both/`, `runs/ctc_trim_frame/` | Trimming and normalisation runs: `config.json`, `history.json`, `vocab.json`, `best_dev_predictions.json`, `best.pt` (not committed) |
| `ctc_splits/`, `ctc_splits_trimmed/` | `train.jsonl`, `dev.jsonl`, `test.jsonl` (same signers) |
| `check_new_parts.py`, `make_big_splits.py`, `make_b8_splits.py` | Per-part signer/sentence check; 4-part split; 8-part split (both notebook formats, slot check) |
| `ctc_splits_big_x1/x2/x4`, `ctc_splits_b8_x1/x2/x4/x8` | 4-part and 8-part splits (dev/test fixed, train grows) |
| `runs/ctc_big_*`, `runs/ctc_b8_*` | Learning-curve, seed and dropout runs (Sections 11–12) |

Data, features and checkpoints stay outside the repository.

---

## 10. References

1. Cui, R., Liu, H., & Zhang, C. (2017). Recurrent Convolutional Neural Networks for Continuous Sign Language Recognition by Staged Optimization. *CVPR*, 7361–7369.
2. Graves, A., Fernández, S., Gomez, F., & Schmidhuber, J. (2006). Connectionist Temporal Classification: Labelling Unsegmented Sequence Data with Recurrent Neural Networks. *ICML*, 369–376.
3. Camgoz, N. C., Koller, O., Hadfield, S., & Bowden, R. (2020). Sign Language Transformers: Joint End-to-end Sign Language Recognition and Translation. *CVPR*.
4. Ko, S.-K., Kim, C. J., Jung, H., & Cho, C. (2019). Neural Sign Language Translation based on Human Keypoint Estimation. arXiv:1811.11436.
