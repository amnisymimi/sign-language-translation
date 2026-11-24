# Week 2 — Hand-Only Baseline (KSL, NIKL)

**Issue:** #6 [Week 2][Person 3] Hand-Only Baseline

**Status:** A hand-only gloss recognition baseline (CTC) is implemented, checked on dummy data, trained on Person 1's NIKL hand features and scored once on the held-out test signer (`ctc_hand_v1`). Since then, three fixes were made (tokenizer, augmentation, hand normalisation option) and two preprocessing questions were tested on dev: **clip trimming** and **hand normalisation**. The best setting, **trimmed clips + per-frame normalisation** (`ctc_trim_frame`), lowers dev WER from 77.44% to **68.60%** and is now used by every later model (Section 5.2). The translation baseline from the Week 1 design was improved in the same way (`gru_v1` → `gru_v2_trim_frame`, Section 5.6).

**Notebooks:** `notebooks/week2/P3_week2_hand_ctc_baseline.ipynb` (CTC); `notebooks/week1/P3_week1_hand_baseline.ipynb` (GRU translation). Tools: `features/manual/trim_to_signing.py`. All results: `results/results_table.md`.

---

## 1. Summary

This week I built and trained the first model that reads **only the signer's hands** and predicts what was signed. It is the starting point for the "manual-only" side of the project: its `HandEncoder` becomes the hand stream of the Week 3 translation model, and that model, run with hands only, is what the hand + face model is compared against in Weeks 4–5 to answer our main research question, *does facial information improve KSL translation?*

| Item | Result |
|---|---|
| Task | Hand keypoints → **gloss sequence** (e.g. `지금/부터/2시간/안(안쪽)에/해결/꼭`) |
| Input | Person 1's NIKL hand features: 2 hands × 21 joints × (x, y) per frame, plus hand flags and velocity |
| Model | Frame MLP → temporal convolution (4× shorter) → 2-layer BiLSTM → CTC, about 2.1M parameters |
| Data split | By signer: train J, JHJ, LSH, PHS, YJ (2,299 clips); dev MK, MY (289); test SJ (317) |
| First baseline (`ctc_hand_v1`) | Dev WER **77.44%**, test WER **74.58%** (scored once) |
| **Best setting (`ctc_trim_frame`)** | Dev WER **68.60%**, 2.1% of dev clips fully correct (v1: 0.35%) |
| Trimming (rest frames removed) | −5.8 WER points (per-video normalisation: 81.61 → 75.85); epochs ≈ 35% faster |
| Normalisation (trimmed clips) | Per frame 68.60 < location + shape 73.72 < per video 75.85 |
| Velocity ablation (v1) | No measurable benefit (77.07 vs 77.44) |
| Translation baseline | `gru_v1` val BLEU-4 2.14 → `gru_v2_trim_frame` **4.83**; different outputs 104 → 287 of 289 |

In plain words: on signers the model has never seen, the first version made about three errors for every four reference glosses. Removing the rest frames at the start and end of each clip, and describing each hand by its own shape, brings this down to about two errors in three. That is still high, but expected for this data (Section 6), and it is the number later models have to beat.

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
| **Only `sp_10`** | One part of NIKL is used so far; more parts mean more signers and more examples of rare glosses. |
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
| 5 | 3 seeds for the final configuration; re-run the dummy check with `norm="frame"` and the current code | Mean ± std as planned; confirms the updated pipeline end to end |
| 6 | Score `ctc_trim_frame` (or the final CTC model) on test once, in Week 5 | Keeps the test result honest |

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

Data, features and checkpoints stay outside the repository.

---

## 10. References

1. Cui, R., Liu, H., & Zhang, C. (2017). Recurrent Convolutional Neural Networks for Continuous Sign Language Recognition by Staged Optimization. *CVPR*, 7361–7369.
2. Graves, A., Fernández, S., Gomez, F., & Schmidhuber, J. (2006). Connectionist Temporal Classification: Labelling Unsegmented Sequence Data with Recurrent Neural Networks. *ICML*, 369–376.
3. Camgoz, N. C., Koller, O., Hadfield, S., & Bowden, R. (2020). Sign Language Transformers: Joint End-to-end Sign Language Recognition and Translation. *CVPR*.
4. Ko, S.-K., Kim, C. J., Jung, H., & Cho, C. (2019). Neural Sign Language Translation based on Human Keypoint Estimation. arXiv:1811.11436.
