# Results

Hand-only baselines for KSL on the NIKL corpus (Weeks 1–3), a data-scaling study on four NIKL parts, and the rows that the hand + face models (Weeks 4–5) will fill in.

There are two tasks, scored with different metrics, so they are kept in **separate tables**:

| Task | Output | Metric | Notebook |
|---|---|---|---|
| **A. Translation** | Korean sentence | BLEU-4, chrF2 (higher is better) | `notebooks/week1/P3_week1_hand_baseline.ipynb` |
| **B. Gloss recognition** | Gloss sequence (e.g. `지금/부터/2시간/안(안쪽)에/해결/꼭`) | WER (lower is better) | `notebooks/week2/P3_week2_hand_ctc_baseline.ipynb` |

| Task | Current baseline | Score (big split, val/dev 1,004) |
|---|---|---|
| Translation (hands → Korean) | `gru_big_x4` | BLEU-4 **7.27**, chrF2 **12.95** (1 seed) |
| Gloss recognition (hands → glosses) | `ctc_big_x4` | Dev WER **53.14 ± 1.12** (3 seeds) |

BLEU and WER can't be compared with each other. Rows can be compared **within** a table, and only when they use the **same split**.

### Two splits

| | Old split (Weeks 1–3) | Big split (from Week 3, data scaling) |
|---|---|---|
| NIKL parts | sp_10 | sp_7, sp_8, sp_9, sp_10 |
| Train | J, JHJ, LSH, PHS, YJ — 2,299 clips | same signers — 2,299 / 4,527 / 8,993 clips (x1 / x2 / x4) |
| Val / dev | MK, MY — 289 clips | MK, MY — **1,004** clips (all four parts) |
| Test | SJ — 317 clips | SJ — **1,216** clips (all four parts) |
| Independent by | signer, sentence | signer, sentence **and conversation** |
| Folders | `nikl_data*`, `ctc_splits*` | `nikl_data_big_x*`, `ctc_splits_big_x*` |

- "val" in Task A and "dev" in Task B are the same clips within a split.
- **Conversation:** NIKL IDs share a *slot* across parts; only the last two digits change (sp_7 `…20`, sp_8 `…30`, sp_9 `…40`, sp_10 `…50`). A slot is one conversation (each part is a different turn), so in the big split a slot belongs to one split only. With a signer rule alone, about 60 clips per part from val/test conversations would have entered training.
- In the big split, val/dev and test are **identical for x1, x2, x4**; only train grows. Made by `make_big_splits.py`.
- Numbers from the two splits are **not directly comparable** (different val/test clips).

---

## A. Translation (hands → Korean sentence)

### A1. Old split (val 289, test 317)

| Model | Input | Val BLEU-4 | Val chrF2 | Test BLEU-4 | Test chrF2 | Best epoch | Params | Run folder | Issue |
|---|---|---|---|---|---|---|---|---|---|
| GRU + Bahdanau (Baseline v1) | Hands (own Part A features) | 2.14 | 5.30 | 2.25 † | 5.93 † | 14 / 19 | 1,724,138 | `gru_v1` | #6 |
| Transformer | Hands (own Part A features) | 1.62 | 4.09 | — | — | 8 / 28 | 1,133,930 | `transformer_v1` | #6 (optional) |
| GRU, Person 1's NPZs, full clips, `norm="video"` | Hands (shared features) | 4.59 | 8.78 | — | — | 14 / 17 | 1,734,890 | `gru_v2` | |
| ↳ 3 seeds (42, 1, 2) | | 4.56 ± 0.06 | 8.63 ± 0.19 | | | | | `gru_v2`, `_s1`, `_s2` | |
| GRU, trimmed clips, `norm="video"` | Hands (shared features) | 4.46 | 8.11 | — | — | 13 / 16 | 1,734,890 | `gru_v2_trim` | |
| **GRU, trimmed clips, `norm="frame"` (chosen)** | Hands (shared features) | **4.83** | **8.82** | — | — | 14 / 16 | 1,734,890 | `gru_v2_trim_frame` | |
| ↳ **3 seeds (42, 1, 2)** | | **4.80 ± 0.18** | **8.75 ± 0.21** | | | | | `gru_v2_trim_frame`, `_s1`, `_s2` | |
| Floor: one random training sentence for every clip | none | 0.09 | 2.28 | — | — | — | 0 | — | reference |
| Floor: "네 고객님 어떤 문의 사항이 있으신가요" for every clip | none | 1.67 | 4.22 | — | — | — | 0 | — | reference |

- **Person 1's features help most:** `gru_v1` → `gru_v2` roughly doubles BLEU-4 (2.14 → 4.59) and chrF2 (5.30 → 8.78).
- **Trimming makes no real difference for the GRU** (4.59 → 4.46, within noise); per-frame normalisation is at least as good on every measure, so **trimmed + `norm="frame"` is the chosen setting** (same as for CTC).
- Seed spread is small (± 0.06–0.21), so the step from `gru_v1` to `gru_v2` is real; the differences between `gru_v2` variants are close to noise.

The floor rows use no video at all, so they show what a model scores without reading the input. Real models have to clearly beat them.

† `gru_v1` already has a test score (`results/gru_v1/test_scores.json`, 317 clips). The plan was to score test once, in Week 5 (#15). This number must **not** be used to choose any setting; all choices are made on val. The other test columns stay empty (—) until Week 5.

### A2. Big split: learning curve (val 1,004, test 1,216)

Same setting as `gru_v2_trim_frame` (GRU, trimmed, `norm="frame"`, seed 42). Only the amount of training data changes.

| Scale | Train parts | Train clips | Character vocab | Params | Val BLEU-4 ↑ | Val chrF2 ↑ | Test BLEU-4 | Test chrF2 | Best epoch | Different outputs (of 1,004) | Run folder |
|---|---|---|---|---|---|---|---|---|---|---|---|
| x1 | sp_10 | 2,299 | 746 | 1,734,890 | 4.66 | 9.21 | — | — | 16 / 16 | 992 (top 3×) | `gru_big_x1` |
| x2 | + sp_9 | 4,527 | 838 | 1,805,638 | 5.74 | 10.68 | — | — | 13 / 16 | 994 (top 3×) | `gru_big_x2` |
| **x4** | + sp_7, sp_8, sp_9 | 8,993 | 923 | 1,871,003 | **7.27** | **12.95** | — (Week 5) | — (Week 5) | 15 / 17 | 1,002 (top 3×) | `gru_big_x4` |

- **Translation improves steadily with data:** BLEU-4 +56%, chrF2 +41% from x1 to x4, with no sign of levelling off yet.
- **Consistent with the old split:** x1 (4.66 / 9.21) is close to `gru_v2_trim_frame` on the old val (4.80 ± 0.18 / 8.75 ± 0.21).
- One seed per scale; the gaps (> 1 BLEU-4) are much larger than the old-split seed spread (± 0.18). Seeds for x4 would confirm it.
- Plot: `runs/learning_curve_gru.png`.

### A3. Planned rows (Weeks 3–5)

| Model | Input | Val BLEU-4 | Val chrF2 | Test BLEU-4 | Test chrF2 | Run folder | Issue |
|---|---|---|---|---|---|---|---|
| Week 3 decoder on CTC `HandEncoder`, hands only (**reference for fusion**) | Hands (shared features) | | | — | — | `w3_hand_v1` | #9 |
| Early fusion | Hands + face | | | — | — | `fusion_early_v1` | #12 |
| Cross-attention fusion | Hands + face | | | — | — | `fusion_xattn_v1` | #12 |
| Cross-attention, shifted face | Hands + face (time-shifted) | | | — | — | `fusion_xattn_shift` | #15 |

Fusion rows are built on the Week 3 model, so they are compared with the Week 3 hands-only row (same model, same hand features; the face stream is the only difference). If these models use the big split, Person 2's face features are also needed for sp_7–9.

### How Task A is scored

| Item | Setting |
|---|---|
| Output units | Korean characters (NFC); vocabulary fitted on train only (746 characters on sp_10 train; 838 / 923 at x2 / x4) |
| Decoding | Greedy, max 160 characters |
| BLEU-4 | sacreBLEU corpus BLEU, `tokenize=ko-mecab`, exponential smoothing |
| chrF2 | sacreBLEU chrF, character order 6, β = 2, no word n-grams |
| Checkpoint | Highest val BLEU-4 (ties: chrF2, then lower val loss) |
| LR / early stopping | Val loss: LR halved after 2 epochs without gain; stop after 7 |

At BLEU ≈ 1–2, val BLEU-4 jumps from epoch to epoch, so "highest val BLEU-4" can pick an early checkpoint that only repeats typical sentences (`transformer_v1`: epoch 8). **From Week 3 on, checkpoints are chosen by lowest val loss**, and every run reports its output variety. (The `gru_v2*` and `gru_big_*` runs still used the BLEU-4 rule, to stay comparable with `gru_v1`.)

Exact sacreBLEU signatures are saved in each run's `history.json` and `test_scores.json`.

### Output variety

BLEU/chrF near the floor can't tell "reads the hands" from "repeats a typical sentence": `transformer_v1` gives one sentence for almost every clip and still scores about the same as the greeting floor. So every model also reports how many different outputs it gives.

| Model | Split | Different outputs | Most common output | Top 5 outputs cover |
|---|---|---|---|---|
| `ctc_hand_v1` (glosses, Task B) | old (289) | 286 | 2× | — |
| `gru_v1` | old (289) | 104 | 27× (9%) | 29% |
| `transformer_v1` | old (289) | 6 | ≈282× variants of one sentence | — |
| `gru_v2` | old (289) | 285 | 2× | — |
| `gru_v2_trim_frame` | old (289) | 287 | 2× | — |
| `gru_big_x1` / `x2` / `x4` | big (1,004) | 992 / 994 / 1,002 | 3× | — |

With Person 1's features the GRU no longer falls back on stock sentences. Variety shows a model reacts to its input, not that it is right; read it together with the scores.

### Run notes

**`gru_v1`, Baseline v1** (2026-11-19, local GPU, CUDA)
- Config: hidden 256, dropout 0.2, Adam 0.001, batch 16, input 128 (126 hand values + 2 hand-validity bits).
- Val loss was lowest at epoch 12 (2.144), then rose while train loss kept falling (1.55 → 1.23): overfitting. Early stopping ended training at epoch 19. LR 1e-3 → 5e-4 (epoch 16) → 2.5e-4 (epoch 19).
- **Output variety (val, 289 clips):** 104 different sentences. The most frequent are "네 고객님 상품 구매 시 꼭 반품 신청하시면 됩니다" (27×) and "네 고객님 어떤 문의이실까요? 고객님" (17×). The GRU does respond to the hands, but often falls back on stock customer-service phrases.
- Beats the greeting floor (1.67 / 4.22) by +0.47 BLEU-4 and +1.08 chrF2 on val.

**`transformer_v1`, optional comparison** (2026-11-19, local GPU, CUDA)
- Config: d_model 128, 2 encoder + 2 decoder layers, 4 heads, dropout 0.2, Adam 0.001, batch 16.
- Best checkpoint epoch 8. Val loss lowest at epoch 21 (2.464); stopped at epoch 28. LR 1e-3 → 5e-4 (19) → 2.5e-4 (25) → 1.25e-4 (28).
- **Output collapse:** only 6 distinct outputs for 289 val clips. 282 are variants of "네 고객님 어떤 문의 사항이 있으신가요"; 7 loop ("이트 이트 …") up to the 160-character limit. It learned the most typical training sentence instead of reading the hands.
- Worse than the GRU on every val measure, and slightly below the greeting floor: it adds nothing over a fixed sentence.

**`gru_v2` series** (Person 1's NPZs, 170 values per frame: 84 positions + 2 hand flags + 84 velocities)
- Same model, split, tokenizer and scoring as `gru_v1`; only the input changes.
- Lowest val loss 2.096–2.113 across all `gru_v2*` runs (vs 2.144 for `gru_v1`).

**`gru_big_*`** (big split, 2026-11-25)
- Early stopping after 16–17 epochs at every scale. The character vocabulary grows with the data (746 → 838 → 923), so the output layer and parameter count grow slightly.

---

## B. Gloss recognition (hands → gloss sequence, CTC)

### B1. Old split (dev 289, test 317)

| Model | Clips | `norm` | Dev WER ↓ | Test WER ↓ | Exact sequences (dev / test) | Best epoch | Params | Run folder | Issue |
|---|---|---|---|---|---|---|---|---|---|
| BiLSTM + CTC (first Week 2 baseline) ‡ | full | frame | 77.44 | **74.58** | 0.35% / 1.58% | 48 | ≈2.0M | `ctc_hand_v1` | #6 |
| Ablation: no velocity ‡ | full | frame | 77.07 | — | 1.04% / — | 44 | | `ctc_hand_v1_novel` | #6 |
| Fixed tokenizer + augmentation | full | video | 81.61 | — | 0.3% / — | 47 / 50 | 2,055,311 | `ctc_hand_v2` | |
| Trimmed clips | trimmed | video | 75.85 | — | 0.3% / — | 43 / 44 | 2,055,311 | `ctc_hand_v2_trim` | |
| Location + shape | trimmed | both | 73.72 | — | 1.7% / — | 44 / 46 | | `ctc_trim_both` | |
| **Shape only (chosen)** | trimmed | **frame** | **68.60** | — | 2.1% / — | 40 / 43 | 2,055,311 | `ctc_trim_frame` | |
| ↳ seed 1 | trimmed | frame | 68.98 | — | 2.1% / — | 46 / 46 | | `ctc_trim_frame_s1` | |
| ↳ seed 2 | trimmed | frame | 66.47 | — | 2.8% / — | 42 / 43 | | `ctc_trim_frame_s2` | |
| ↳ **3 seeds (42, 1, 2)** | trimmed | frame | **68.02 ± 1.35** | | | | | | |

‡ Old tokenizer (split glosses at spaces). ⚠ The notebook's run summary currently reads `ctc_hand_v1` as dev WER 76.44 at epoch 24/24, not 77.44 at epoch 48: its `history.json` may have been overwritten by a later run. The reported 77.44 / 74.58 are from the original run; check the run folder before quoting.

- **Trimming helps CTC:** −5.8 WER (81.61 → 75.85); it removes 24.4% of frames (rest pose at the start and end) and makes epochs ≈ 35% faster.
- **Per-frame (shape-only) normalisation is clearly best:** 68.60 vs 73.72 (`both`) vs 75.85 (`video`); dev loss agrees (4.99 vs 5.42 vs 5.61).
- Velocity features: no measurable benefit (−0.37 WER, within noise).

### B2. Big split: learning curve (dev 1,004, test 1,216)

Same setting as `ctc_trim_frame` (trimmed, `norm="frame"`). Only the amount of training data changes. 3 seeds per scale.

| Scale | Train parts | Train clips | Gloss vocab | Params | Dev WER seeds 42 / 1 / 2 | **Dev WER mean ± std** ↓ | Test WER | Unseen dev glosses | Run folders |
|---|---|---|---|---|---|---|---|---|---|
| x1 | sp_10 | 2,299 | 1,935 | 2,055,311 | 66.87 / 68.43 / 66.06 | **67.12 ± 1.20** | — | 8.5% | `ctc_big_x1`, `_s1`, `_s2` |
| x2 | + sp_9 | 4,527 | 2,670 | 2,244,206 | 58.58 / 55.83 / 55.21 | **56.54 ± 1.79** | — | 6.5% | `ctc_big_x2`, `_s1`, `_s2` |
| **x4** | + sp_7, sp_8, sp_9 | 8,993 | 3,725 | 2,515,341 | 51.85 / 53.74 / 53.82 | **53.14 ± 1.12** | — (Week 5) | 5.1% | `ctc_big_x4`, `_s1`, `_s2` |

- **More data helps, with diminishing returns:** x1 → x2 −10.6 WER (far beyond seed noise), x2 → x4 −3.4 WER (about twice the seed spread). The curve starts to level off around 9,000 clips.
- **New vocabulary explains only part of the gain:** unseen dev glosses fall by 3.4 points, WER by about 14. Most of the gain is better recognition of glosses already known.
- **Consistent with the old split:** x1 (67.12 ± 1.20) matches `ctc_trim_frame` on the old dev (68.02 ± 1.35).
- **Recognition vs translation:** CTC starts to level off at x4, while the GRU translation scores (A2) keep rising. More data matters more for translation.
- Plot: `runs/learning_curve_ctc_seeds.png` (mean ± std). Time on GTX 1650: ≈ 23 s/epoch at x1, ≈ 69 s/epoch at x4.

**WER** = (missing + wrong + extra glosses) ÷ reference glosses. 100% means nothing useful was predicted.

Test so far was scored once, on `ctc_hand_v1`, after its settings and checkpoint were fixed on dev. The final setting is scored once in Week 5, on the big test set.

### How Task B is scored

| Item | Setting |
|---|---|
| Model | Frame MLP → temporal conv (2 × [Conv1d k=5, BN, ReLU, MaxPool 2], sequence 4× shorter) → 2-layer BiLSTM (hidden 256) → linear → CTC |
| Input | Person 1's repaired hand features (`hand_model_input`), plus velocity; from `ctc_hand_v2_trim` on, clips trimmed with `trim_to_signing.py` (margin 0.25 s) |
| `norm` | `frame`: each hand centred on its wrist and scaled by hand size every frame (shape only) · `video`: once per video (location kept) · `both`: location + shape |
| Output units | Glosses split on `/` (spaces kept inside a gloss, from `ctc_hand_v2` on); vocabulary fitted on train only (1,935 glosses on sp_10 train) + blank + unk |
| Decoding | Greedy CTC (merge repeats, drop blanks) |
| WER | Corpus level: total edits ÷ total reference glosses, scored against the original glosses (an unseen gloss is always an error) |
| Checkpoint | Lowest dev WER (ties: lower dev loss) |
| LR / early stopping | Dev loss; stop after 10 epochs without gain. Dev loss is used because WER sits at 100% during CTC's early "all blank" phase |
| Training | dropout 0.3, AdamW 1e-3 (weight decay 1e-4), batch 16, max 50 epochs, augmentation on, gradient clip 5.0, seed 42 unless stated |

### Run notes

**`ctc_hand_v1`** (GTX 1650, 19.6 min)
- WER 100% for 2 epochs (blank phase), then 92.3 → 88.7 → 83.8% at epochs 10/20/30, 77.4% at epoch 48.
- Overfitting: train loss fell to 1.58; dev loss bottomed out at 5.60 (epoch 38).
- Predictions are short: 3.9 glosses on average vs 6.5 in the references, so most errors are **missing** glosses.
- Reliably recognises frequent conversational glosses (`안녕하세요`, `감사(고마움)`, `맞다(옳다)`, `부탁`, `회원 가입`, `취소`); fails on rare content glosses (product names, numbers, fingerspelled `#` words).

**`ctc_hand_v1_novel`** (ablation, 14.5 min)
- −0.37 WER points vs `ctc_hand_v1` (about 7 of 1,888 dev glosses), one run each: within run-to-run noise, so **velocity gives no measurable benefit**.

### Why WER is high
- Unseen glosses: 9.8% of old-split dev glosses (8.5% of big-split dev glosses at x1, 5.1% at x4) never occur in training and always count as errors.
- Large, sparse vocabulary: 1,935 gloss classes from 2,299 clips at x1; most glosses appear only a few times.
- Unseen signers: dev and test signers never appear in training.

---

## Pipeline checks (not results)

| Check | Task | Outcome | Run folder |
|---|---|---|---|
| Synthetic-data software check | A | Padding invariance, causal decoding, zero attention on padding: PASS | — |
| Overfit 20 training clips (dropout 0, batch 4, CPU) | A | Train loss 4.70 → 0.075; BLEU-4 0 → 74.2 by epoch 98 | `overfit20_gru_v2` |
| Learnable dummy data (300 clips, 40 epochs, CPU) | B | Dev WER 100 → 0.00 (first reached at epoch 13); 100% exact sequences | — |
| Real-data smoke test (30 clips, 2 epochs, CPU) | B | Runs end to end; glosses tokenised correctly after the `/` fix | `ctc_smoke_cpu` |
| New parts sp_7–9: extraction + repair + trimming | A, B | 2,905 / 2,905 clips per part, 0 failures; 0 duplicate IDs across sp_7–10 | — |
| Big split: every NPZ path exists | A, B | `missing: 0` for every split file at x1, x2, x4 | — |
| Big split: leakage | A, B | No signer, conversation (slot) or Korean sentence in two splits | — |

## Limitations shared by both tasks
- **Test not scored yet** for the chosen settings; done once, in Week 5, on the big test set (1,216 clips).
- **One test signer (SJ):** the big test set makes the estimate more precise, not more general across signers.
- **Seeds:** 3 seeds for the chosen settings (`gru_v2_trim_frame`, `ctc_trim_frame`, all `ctc_big_*`); other rows are single runs, so differences under about 1 point shouldn't be over-read. `gru_big_*` is one seed per scale.
- **Shared hand features (resolved):** from `gru_v2` / `ctc_hand_v2` on, both tasks read Person 1's repaired NPZs (`hand_model_input` + `hand_input_available`), so Task A and Task B models see the same input. `gru_v1` and `transformer_v1` used their own Part A features (÷ frame size once per video, 128 values per frame); `ctc_hand_v1*` used an older tokenizer.
- **Hand location:** the chosen `norm="frame"` centres each hand on its wrist every frame, so the models see handshape and finger motion but **not** where the hands are in signing space. Week 1 planned to keep the location (directional verbs such as 말해주다), but on the data `frame` was clearly best for CTC (68.60 vs 73.72 with location + shape) and at least as good for the GRU. Worth revisiting in the fusion models.
- **4 of 10 NIKL parts used:** the other 6 parts are not used. CTC is levelling off at x4; translation is still improving, so more parts would help translation most.
- **Face features for the big split:** the hand + face models need Person 2's face features for sp_7–9 too, otherwise fusion can only be compared on sp_10.
