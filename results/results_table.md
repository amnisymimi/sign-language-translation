# Results

Hand-only baselines for KSL on the NIKL corpus (Weeks 1–2), with the rows that the hand + face models (Weeks 4–5) will fill in.

There are two tasks, scored with different metrics, so they are kept in **separate tables**:

| Task | Output | Metric | Notebook |
|---|---|---|---|
| **A. Translation** | Korean sentence | BLEU-4, chrF2 (higher is better) | `notebooks/week1/P3_week1_hand_baseline.ipynb` |
| **B. Gloss recognition** | Gloss sequence (e.g. `지금/부터/2시간/안(안쪽)에/해결/꼭`) | WER (lower is better) | `notebooks/week2/P3_week2_hand_ctc_baseline.ipynb` |

BLEU and WER can't be compared with each other. Rows can be compared **within** a table.

Both tasks use the **same signer split**: train J, JHJ, LSH, PHS, YJ (2,299 clips); val/dev MK, MY (289); test SJ (317). No signer is in two splits and every sentence is unique, so val/dev and test have unseen signers *and* unseen sentences. ("val" in Task A and "dev" in Task B are the same 289 clips.)

---

## A. Translation (hands → Korean sentence)

| Model | Input | Val BLEU-4 | Val chrF2 | Test BLEU-4 | Test chrF2 | Best epoch | Params | Run folder | Issue |
|---|---|---|---|---|---|---|---|---|---|
| **GRU + Bahdanau (Baseline v1)** | Hands | **2.14** | **5.30** | 2.25 † | 5.93 † | 14 / 19 | 1,724,138 | `gru_v1` | #6 |
| Transformer | Hands | 1.62 | 4.09 | — | — | 8 / 28 | 1,133,930 | `transformer_v1` | #6 (optional) |
| Floor: one random training sentence for every clip | none | 0.09 | 2.28 | — | — | — | 0 | — | reference |
| Floor: "네 고객님 어떤 문의 사항이 있으신가요" for every clip | none | 1.67 | 4.22 | — | — | — | 0 | — | reference |
| Week 3 decoder on CTC `HandEncoder`, hands only (**reference for fusion**) | Hands (shared features) | | | — | — | | | `w3_hand_v1` | #9 |
| Early fusion | Hands + face | | | — | — | | | `fusion_early_v1` | #12 |
| Cross-attention fusion | Hands + face | | | — | — | | | `fusion_xattn_v1` | #12 |
| Cross-attention, shifted face | Hands + face (time-shifted) | | | — | — | | | `fusion_xattn_shift` | #15 |

Fusion rows are built on the Week 3 model, so they are compared with the Week 3 hands-only row (same model, same hand features; the face stream is the only difference).

The floor rows use no video at all, so they show what a model scores without reading the input. Real models have to clearly beat them.

† `gru_v1` already has a test score (`results/gru_v1/test_scores.json`, 317 clips). The plan was to score test once, in Week 5 (#15). This number must **not** be used to choose any setting; all choices are made on val. The other test columns stay empty (—) until Week 5.

### How Task A is scored

| Item | Setting |
|---|---|
| Output units | Korean characters (NFC); vocabulary fitted on train only (746 characters) |
| Decoding | Greedy, max 160 characters |
| BLEU-4 | sacreBLEU corpus BLEU, `tokenize=ko-mecab`, exponential smoothing |
| chrF2 | sacreBLEU chrF, character order 6, β = 2, no word n-grams |
| Checkpoint | Highest val BLEU-4 (ties: chrF2, then lower val loss) |
| LR / early stopping | Val loss: LR halved after 2 epochs without gain; stop after 7 |

At BLEU ≈ 1–2, val BLEU-4 jumps from epoch to epoch, so "highest val BLEU-4" can pick an early checkpoint that only repeats typical sentences (`transformer_v1`: epoch 8). **From Week 3 on, checkpoints are chosen by lowest val loss**, and every run reports its output variety.

Exact sacreBLEU signatures are saved in each run's `history.json` and `test_scores.json`.

### Output variety (val/dev, same 289 clips)

BLEU/chrF near the floor can't tell "reads the hands" from "repeats a typical sentence": `transformer_v1` gives one sentence for almost every clip and still scores about the same as the greeting floor. So every model also reports how many different outputs it gives.

| Model | Different outputs (of 289) | Most common output | Top 5 outputs cover |
|---|---|---|---|
| `ctc_hand_v1` (glosses, Task B) | 286 | 2× | — |
| `gru_v1` | 104 | 27× (9%) | 29% |
| `transformer_v1` | 6 | ≈282× variants of one sentence | — |

Variety shows a model reacts to its input, not that it is right; read it together with the scores.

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

---

## B. Gloss recognition (hands → gloss sequence, CTC)

| Model | Input | Dev WER ↓ | Test WER ↓ | Exact sequences (dev / test) | Best epoch | Params | Run folder | Issue |
|---|---|---|---|---|---|---|---|---|
| **BiLSTM + CTC (official Week 2 baseline)** | Hands + velocity | **77.44** | **74.58** | 0.35% / 1.58% | 48 | ≈2.0M | `ctc_hand_v1` | #6 |
| Ablation: no velocity | Hands | 77.07 | — | 1.04% / — | 44 | | `ctc_hand_v1_novel` | #6 |

**WER** = (missing + wrong + extra glosses) ÷ reference glosses. 100% means nothing useful was predicted.

Test was scored once, on `ctc_hand_v1`, after its settings and checkpoint were fixed on dev.

### How Task B is scored

| Item | Setting |
|---|---|
| Model | Frame MLP → temporal conv (2 × [Conv1d k=5, BN, ReLU, MaxPool 2], sequence 4× shorter) → 2-layer BiLSTM (hidden 256) → linear → CTC |
| Input | Person 1's repaired hand features (`hand_model_input`), each hand centred on its wrist per frame, plus velocity |
| Output units | Glosses split on `/`; vocabulary fitted on train only (1,938 glosses + blank + unk) |
| Decoding | Greedy CTC (merge repeats, drop blanks) |
| WER | Corpus level: total edits ÷ total reference glosses, scored against the original glosses (an unseen gloss is always an error) |
| Checkpoint | Lowest dev WER (ties: lower dev loss) |
| LR / early stopping | Dev loss; stop after 10 epochs without gain. Dev loss is used because WER sits at 100% during CTC's early "all blank" phase |
| Training | dropout 0.3, Adam 1e-3, batch 16, max 50 epochs, augmentation on, gradient clip 5.0, seed 42 |

### Run notes

**`ctc_hand_v1`** (GTX 1650, 19.6 min)
- WER 100% for 2 epochs (blank phase), then 92.3 → 88.7 → 83.8% at epochs 10/20/30, 77.4% at epoch 48.
- Overfitting: train loss fell to 1.58; dev loss bottomed out at 5.60 (epoch 38).
- Predictions are short: 3.9 glosses on average vs 6.5 in the references, so most errors are **missing** glosses.
- Reliably recognises frequent conversational glosses (`안녕하세요`, `감사(고마움)`, `맞다(옳다)`, `부탁`, `회원 가입`, `취소`); fails on rare content glosses (product names, numbers, fingerspelled `#` words).

**`ctc_hand_v1_novel`** (ablation, 14.5 min)
- −0.37 WER points vs `ctc_hand_v1` (about 7 of 1,888 dev glosses), one run each: within run-to-run noise, so **velocity gives no measurable benefit**.

### Why WER is high
- 9.8% of dev glosses never occur in training, so WER can't go below about 10%.
- 1,938 gloss classes from 2,299 clips; most glosses appear only a few times.
- Per-frame wrist centring removes **where** the hands are in signing space, which deviates from the Week 1 design (keep per-video normalisation). Probably costs accuracy; fix planned.
- Both runs used an older tokenizer that split glosses at spaces (e.g. `1시 30분` → 2 tokens). Affects few glosses and both runs equally.

---

## Pipeline checks (not results)

| Check | Task | Outcome | Run folder |
|---|---|---|---|
| Synthetic-data software check | A | Padding invariance, causal decoding, zero attention on padding: PASS | — |
| Overfit 20 training clips (dropout 0, batch 4, CPU) | A | Train loss 4.70 → 0.075; BLEU-4 0 → 74.2 by epoch 98 | `overfit20_gru_v2` |
| Learnable dummy data (300 clips, 40 epochs, CPU) | B | Dev WER 100 → 0.00 (first reached at epoch 13); 100% exact sequences | — |
| Real-data smoke test (30 clips, 2 epochs, CPU) | B | Runs end to end; glosses tokenised correctly after the `/` fix | `ctc_smoke_cpu` |

## Limitations shared by both tasks
- One seed per setting; Week 1 planned 3 seeds (mean ± std). Differences under about 1 point shouldn't be over-read.
- The two notebooks still prepare hand features separately. The clips and signer split are the same, but the models do not see the same input numbers:

| | Task A (Week 1: GRU / Transformer) | Task B (Week 2: CTC) |
|---|---|---|
| Source | Own Part A: raw NIKL JSON, keypoints 91–132 (both hands) | Person 1's `repair_hand_landmarks.py` output (`hand_model_input` in the NPZs) |
| Gap filling | Own linear interpolation of short gaps (`min_conf`, `max_gap`) | Person 1's repair and interpolation |
| Normalisation | x, y ÷ frame size, once per video: **hand location in signing space kept** | Each hand centred on its wrist and scaled by hand size, every frame: **hand location lost** |
| Values per frame | 128: 42 joints × (x, y, confidence) + 2 hand-present bits | 170: 84 positions + 2 hand flags + 84 velocities |
| Augmentation | None | Random rotation (±0.15 rad), scale (±10%), speed (±20%) |

  Differences between Task A and Task B models may therefore come partly from feature preparation, not only from the model or task. For the Weeks 4–5 question (*does the face help?*), the hand-only baseline and the hand + face models must read **exactly the same hand features**, so that the face stream is the only difference. **Decision: all later models use Person 1's repaired NPZs** (`hand_model_input` + `hand_input_available` from `repair_hand_landmarks.py`). They also store `korean_text`, `gloss` and `signer_id`, and have one row per video frame starting at frame 0, which matches Person 2's face-frame indices for fusion. Coordinates are stored in pixels, so the hand location is kept by normalising **once per video** (e.g. ÷ frame size), not by per-frame wrist centring. The hand-only reference for the fusion rows is the Week 3 model run with hands only on these features (`w3_hand_v1`).
