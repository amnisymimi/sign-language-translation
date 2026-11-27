# Results

Hand-only baselines for KSL on the NIKL corpus (Person 3, Weeks 1–3): first on one NIKL part (sp_10), then a data-scaling study on 4 and 8 parts. The last part of each task table holds the rows that the hand + face models (Weeks 4–5) will fill in.

There are two tasks with different metrics, so they are kept in **separate tables**. BLEU and WER can't be compared with each other.

| Task | Output | Metric | Notebook |
|---|---|---|---|
| **A. Translation** | Korean sentence | BLEU-4, chrF2 (higher is better) | `notebooks/week1/P3_week1_hand_baseline.ipynb` |
| **B. Gloss recognition** | Gloss sequence (e.g. `지금/부터/2시간/안(안쪽)에/해결/꼭`) | WER (lower is better) | `notebooks/week2/P3_week2_hand_ctc_baseline.ipynb` |

---

## 1. Final hands-only reference (use this for later work)

| Task | Final model | Split | Val/dev score | Test | Run folder |
|---|---|---|---|---|---|
| **A. Translation** | GRU + Bahdanau attention | b8 x8 | BLEU-4 **10.39**, chrF2 **17.11** (seed 42) | — (Week 5) | `results/gru/b8/gru_b8_x8_aug_do3` |
| **B. Gloss recognition** | BiLSTM + CTC | b8 x8 | WER **47.91 ± 0.79** (3 seeds) | — (Week 5) | `results/ctc/b8/ctc_b8_x8` |

**Shared setting (the hand + face models must use the same one):**

| Item | Setting |
|---|---|
| Data | b8 split, x8: 17,887 train clips (NIKL sp_3–10) |
| Input | Person 1's repaired hands, trimmed to the signing part, `norm="frame"` + velocity → 170 values per frame |
| Regularisation | **Augmentation on** (speed ±20%, rotation ±0.15 rad, scale ±10%) + **dropout 0.3** |
| Stopping | Early stopping on val/dev loss; checkpoint by val BLEU-4 (A) / dev WER (B) |

Both final runs include `best.pt`. The test set is scored **once**, in Week 5, on these two models only.

**Folder layout (`results/`):**

```
results/
├── results_table.md
├── plots/      learning curves (old/big/b8), fit checks (b8)
├── ctc/
│   ├── big/    ctc_big_x1, x2, x4            (4-part split)
│   └── b8/     ctc_b8_x1, x2, x4, x8         (8-part split; final: ctc_b8_x8 + best.pt)
└── gru/
    ├── big/    gru_big_x1, x2, x4
    └── b8/     gru_b8_x1, x2, x4, x8, x8_aug_do3   (final: gru_b8_x8_aug_do3 + best.pt)
```

Each run folder has `config.json`, `history.json` and the best val/dev predictions; GRU runs also have `tokenizer.json` and `split_audit.json`, CTC runs `vocab.json`. Runs marked *(local)* below (extra seeds and ablations, old-split runs) are kept on the laptop and are not in the repository.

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

### A1. b8 split (val 1,928, test 2,379) — final

x1–x8 use the old setting (no augmentation, dropout 0.2) so the learning curve is consistent; the regularisation runs are at x8. **Final model in bold.**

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

### A2. Big split (val 1,004, test 1,216) — earlier step

Setting `gru_v2_trim_frame` (no augmentation, dropout 0.2), seed 42.

| Run | Train clips | Val BLEU-4 ↑ | Val chrF2 ↑ | Checkpoint epoch / run | Different outputs (of 1,004) | Params |
|---|---|---|---|---|---|---|
| `gru_big_x1` | 2,299 | 4.66 | 9.21 | 16 / 16 | 992 | 1,734,890 |
| `gru_big_x2` | 4,527 | 5.74 | 10.68 | 13 / 16 | 994 | 1,805,638 |
| `gru_big_x4` | 8,993 | 7.27 | 12.95 | 15 / 17 | 1,002 | 1,871,003 |

Same trend as b8 (+56% BLEU-4 from x1 to x4). Plot: `plots/learning_curve_gru.png`.

### A3. Old split (val 289, test 317) — Weeks 1–2 *(local)*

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

### A4. Planned rows (Weeks 3–5, b8 split, shared setting)

| Model | Input | Val BLEU-4 | Val chrF2 | Test BLEU-4 | Test chrF2 | Run folder | Issue |
|---|---|---|---|---|---|---|---|
| Hands-only reference | Hands | 10.39 | 17.11 | — | — | `gru_b8_x8_aug_do3` | #6 |
| Week 3 decoder on CTC `HandEncoder`, hands only | Hands | | | — | — | `w3_hand_v1` | #9 |
| Early fusion | Hands + face | | | — | — | `fusion_early_v1` | #12 |
| Cross-attention fusion | Hands + face | | | — | — | `fusion_xattn_v1` | #12 |
| Cross-attention, shifted face | Hands + face (time-shifted) | | | — | — | `fusion_xattn_shift` | #15 |

Fusion rows are compared with the hands-only row of the **same model and setting**, so the face stream is the only difference. This needs Person 2's face features for all 8 parts (sp_3–10), cut to the trimmed frames with `trim_face_to_hand.py`.

### How Task A is scored

| Item | Setting |
|---|---|
| Output units | Korean characters (NFC); vocabulary from train only (746 at x1 → ≈ 1,000 at x8) |
| Decoding | Greedy, max 160 characters |
| BLEU-4 | sacreBLEU corpus BLEU, `tokenize=ko-mecab`, exponential smoothing |
| chrF2 | sacreBLEU chrF, character order 6, β = 2 |
| Checkpoint | Highest val BLEU-4 (ties: chrF2, then lower val loss) |
| LR / early stopping | Val loss: LR halved after 2 epochs without gain; stop after 7 |
| Training | GRU hidden 256, Adam 1e-3, batch 16, max 50 epochs |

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

---

## Limitations shared by both tasks

- **Test not scored yet** for the final models; done once, in Week 5, on the b8 test set (2,379 clips).
- **One test signer (SJ) and 5 training signers:** the bigger test set makes the estimate more precise, not more general across signers. The signer gap is the main remaining error source for CTC.
- **Seeds:** 3 seeds for `gru_v2_trim_frame`, `ctc_trim_frame`, all `ctc_big_*`, `gru_b8_x8` and `ctc_b8_x8`. The final GRU (`gru_b8_x8_aug_do3`) and the ablation rows are single runs, so differences under about 2× the seed spread shouldn't be over-read.
- **Hand location not used:** `norm="frame"` gives handshape and finger motion, not where the hands are in signing space. It was clearly best with 5 training signers; worth revisiting in the fusion models.
- **8 of 10 NIKL parts used** (sp_1 and sp_2 are not). Translation is still improving at x8, so more parts would mainly help Task A.
- **Face features:** the fusion models need Person 2's face features for sp_3–10, cut to the same trimmed frames.
- **Absolute scores are low** (BLEU-4 ≈ 10, WER ≈ 48): unseen signers, unseen sentences, a large sparse gloss vocabulary and free Korean translations all cap the scores.
