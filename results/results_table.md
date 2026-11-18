# Results

Hand-only vs. hand + face KSL → Korean translation on the NIKL corpus.
Every model uses the same fixed split (`splits/`), character tokenizer, greedy decoding and scorer, so rows can be compared directly.

## Main results

| Model | Input | Val BLEU-4 | Val chrF2 | Test BLEU-4 | Test chrF2 | Best epoch | Params | Run folder | Issue |
|---|---|---|---|---|---|---|---|---|---|
| GRU + Bahdanau (Baseline v1) | Hands | 2.14 | 5.30 | — | — | 14 / 19 | 1,724,138 | `gru_v1` | #6 |
| Transformer | Hands | 1.62 | 4.09 | — | — | 8 / 28 | 1,133,930 | `transformer_v1` | #6 (optional) |
| Floor: one random training sentence for every clip | none | 0.09 | 2.28 | — | — | — | 0 | — | reference |
| Floor: "네 고객님 어떤 문의 사항이 있으신가요" for every clip | none | 1.67 | 4.22 | — | — | — | 0 | — | reference |
| Early fusion | Hands + face | | | — | — | | | `fusion_early_v1` | #12 |
| Cross-attention fusion | Hands + face | | | — | — | | | `fusion_xattn_v1` | #12 |
| Cross-attention, shifted face | Hands + face (time-shifted) | | | — | — | | | `fusion_xattn_shift` | #15 |

The floor row (one fixed sentence for every clip, no video) shows what a model scores without using the input; real models must clearly beat it.

Test columns stay empty (—) until all settings are fixed on validation; test is scored once, in Week 5 (#15).

## How scores are computed

| Item | Setting |
|---|---|
| Split | By signer. Train 2,299 clips (J, JHJ, LSH, PHS, YJ); val 289 (MK, MY); test 317 (SJ). All 2,905 sentences unique |
| Output units | Korean characters (NFC); vocabulary fitted on train only (746 characters) |
| Decoding | Greedy, max 160 characters |
| BLEU-4 | sacreBLEU corpus BLEU, `tokenize=ko-mecab`, exponential smoothing |
| chrF2 | sacreBLEU chrF, character order 6, β = 2, no word n-grams |
| Checkpoint | Highest val BLEU-4 (ties: chrF2, then lower val loss) |
| LR / early stopping | Validation loss: LR halved after 2 epochs without gain; stop after 7 |

Exact sacreBLEU signatures are saved in each run's `history.json`.

## Run notes

### `gru_v1` — Baseline v1 (2026-11-19, local GPU, CUDA)
- Config: hidden 256, dropout 0.2, Adam 0.001, batch 16, input 128 (126 hand values + 2 hand-validity bits).
- Validation loss was lowest at epoch 12 (2.144), then rose while training loss kept falling (1.55 → 1.23): overfitting. Early stopping ended training at epoch 19.
- Learning rate: 1e-3 → 5e-4 (epoch 16) → 2.5e-4 (epoch 19).
- Best checkpoint (epoch 14): val BLEU-4 2.14, chrF2 5.30.
- Low absolute scores are expected: val clips are unseen signers *and* unseen sentences.

**Output variety (val, 289 clips):** 104 different sentences. The most frequent are "네 고객님 상품 구매 시 꼭 반품 신청하시면 됩니다" (27×) and "네 고객님 어떤 문의이실까요? 고객님" (17×), so the GRU does respond to the hand input but often falls back on stock customer-service phrases. It beats the greeting floor (1.67 / 4.22) by +0.47 BLEU-4 and +1.08 chrF2.

### `transformer_v1` — optional comparison (2026-11-19, local GPU, CUDA)
- Config: d_model 128, 2 encoder + 2 decoder layers, 4 heads, dropout 0.2, Adam 0.001, batch 16.
- Best checkpoint (epoch 8): val BLEU-4 1.62, chrF2 4.09. Validation loss lowest at epoch 21 (2.464); stopped at epoch 28. LR 1e-3 → 5e-4 (19) → 2.5e-4 (25) → 1.25e-4 (28).
- **Output collapse:** only 6 distinct outputs for 289 val clips; 282 are variants of "네 고객님 어떤 문의 사항이 있으신가요", 7 loop ("이트 이트 …") to the 160-character limit. The model learned the most typical training sentence instead of reading the hands, so its BLEU comes from shared generic words.
- Worse than the GRU on BLEU-4, chrF2 and validation loss, and slightly below the greeting floor (1.67 / 4.22): it adds nothing over a fixed sentence.

## Pipeline checks (not results)

| Check | Outcome | Run folder |
|---|---|---|
| Overfit 20 training clips (dropout 0, batch 4, CPU) | Train loss 4.70 → 0.075; BLEU-4 0 → 74.2 by epoch 98 | `overfit20_gru_v2` |
| Synthetic-data software check (C2) | Padding invariance, causal decoding, zero attention on padding: PASS | — |
