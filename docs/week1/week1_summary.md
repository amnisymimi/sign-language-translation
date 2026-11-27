# Week 1 — Literature Review, Baseline Design and Hand-Only Translation Baseline (KSL, NIKL)

**Issue:** #3 [Week 1][Person 3] Literature Review + Baseline Design (baseline training: #6)

**Status:** Design done and implemented. The hand-only translation baseline (hands → Korean sentence) has been trained in two versions: `gru_v1` (original design) and `gru_v2` (the team's shared hand features). Ablations on clip trimming and hand normalisation are finished, and the setting for all later models is fixed: **trimmed clips + per-frame hand normalisation** (Section 6). Test was scored once, on `gru_v1`; all later choices were made on validation only. **Update:** training data was then scaled from 1 to 8 NIKL parts (sp_3–10) on a new signer- and conversation-independent split, and regularisation was tested; the final hands-only setting is now **augmentation + dropout 0.3** (`gru_b8_x8_aug_do3`, val BLEU-4 10.39; Addendum 2).

**Notebook:** `notebooks/week1/P3_week1_hand_baseline.ipynb`. Tools: `features/manual/trim_to_signing.py`, `features/manual/trim_face_to_hand.py`. All results: `results/results_table.md`.

---

## 1. Summary

The project asks whether **facial information** improves Korean Sign Language (KSL) → Korean translation. To answer that, we first need a model that translates from **the hands only**, so that the hand + face model has a fair reference. Week 1 designed that baseline from the literature, and it has now been built, trained, diagnosed and improved.

| Item | Result |
|---|---|
| Dataset | NIKL KSL corpus: first `sp_10` only (2,905 clips), then 8 parts `sp_3–10` (23,240 clips); 8 signers, every sentence unique |
| Split (sp_10) | By signer: train J, JHJ, LSH, PHS, YJ (2,299); val MK, MY (289); test SJ (317) |
| Split (8 parts, final) | Same signers, also by conversation: train up to 17,887; val 1,928; test 2,379 |
| Model | GRU encoder → Bahdanau attention → GRU decoder, Korean characters, ≈1.7M parameters |
| `gru_v1` (original design, sp_10) | Val BLEU-4 **2.14**, chrF2 **5.30**; 104 different outputs for 289 clips |
| Best setting on sp_10 (`gru_v2_trim_frame`) | Val BLEU-4 **4.80 ± 0.18**, chrF2 **8.75 ± 0.21** (3 seeds); 287 different outputs for 289 clips |
| Main finding | `gru_v1` mostly repeated stock sentences; with the shared features the model reacts to the hands for almost every clip |
| Decision for Weeks 3–5 | Trimmed clips (rest frames removed) + per-frame hand normalisation, for every model |
| More data (8-part split) | Val BLEU-4 4.97 (x1, 2,299 clips) → **9.46 ± 0.12** (x8, 17,887 clips); still rising (Addendum 2) |
| **Final hands-only model** (`gru_b8_x8_aug_do3`) | 8 parts + augmentation + dropout 0.3: val BLEU-4 **10.39**, chrF2 **17.11** (Addendum 2). Reference for the fusion models |

Scores on the sp_10 split (val 289 clips) and the 8-part split (val 1,928 clips) are on different clips, so they show the trend but are not directly comparable.

In plain words: the first model mostly guessed a typical customer-service sentence. After fixing the input features, it produces a different sentence for almost every clip, gets short conversational sentences right, and often finds the right topic, but still cannot translate long sentences with specific content. Training on 8 times more data roughly doubles BLEU-4, and adding augmentation + dropout gives the final hands-only model.

---

## 2. Research questions

1. What translation quality can a **hand-only** model reach on NIKL? *(answered for the baseline, Section 5)*
2. Does adding **facial information** improve translation under matched conditions? *(Weeks 4–5)*
3. Is the multimodal model sensitive to the **timing** between hands and face? *(Week 5)*

---

## 3. Literature review (short)

Full reviews: Task 1–6 reports in `docs/week1/`.

| Topic | Key papers | What we took from it |
|---|---|---|
| Recognition vs translation | Cui et al. 2017; Camgoz et al. 2018 | Two different tasks: gloss recognition (WER) and sentence translation (BLEU). Glosses help translation a lot (Sign2Gloss2Text 18.13 vs Sign2Text 9.58 BLEU-4) |
| Joint training | Camgoz et al. 2020 (Sign Language Transformers) | An auxiliary CTC gloss loss on the encoder improves translation (9.58 → 21.80 BLEU-4). NIKL has glosses, so this is available to us |
| Keypoints for KSL | Ko et al. 2019; Kim et al. 2022 | Keypoint input works for KSL, so we do not need RGB video for the hand stream |
| Multimodal fusion | Multi-channel Transformers 2020; TwoStream 2022; STMC 2020; Chaudhary et al. 2024 | Separate hand and face streams with cross-attention already exist; the face helps, but gains can be small. Our contribution is the **controlled KSL study**, not the architecture |
| Non-manual signals in KSL | Lee & Choi 2025; Lee, Dai & Jhang 2025 | Eyebrows, gaze and eye configuration mark prominence and interaction in KSL, so a hands-only model may miss meaning |

**Defensible claim:** hand-only input may lose information needed for some translations. We test this; we do not assume it.

---

## 4. Data

### 4.1 What one NIKL clip contains

| Field | Example (`SXPAKOKS220760950`) | Use |
|---|---|---|
| `krlgg_sntenc.koreanText` | 지금부터 두 시간 안에 했으면 좋겠어요 | Translation target |
| `sign_lang_sntenc` | 지금/부터/2시간/안(안쪽)에/해결/꼭 | Gloss sequence (CTC, WER) |
| `sign_script` | Start/end time of every gloss, strong and weak hand | Trimming (Section 4.3) |
| `nms_script` | `EBf` 1.399–3.174 s, `Hno` 4.898–5.365 s | Human-annotated face/head signals |
| `landmarks` | 195 frames × 133 keypoints × (x, y, confidence) | Model input (hands: points 91–132) |
| `potogrf` | 30 fps, 1920 × 1080, signer ID | Signer split |

### 4.2 Split

All 2,905 sentences are unique, and no signer is in two splits. So validation and test contain **unseen signers and unseen sentences**: the model must write sentences it has never seen, from people it has never seen. This is the main reason absolute BLEU is low (Section 7).

### 4.3 Rest frames and trimming

Every clip starts and ends with the signer's hands at rest. In `SXPAKOKS220760950`, the first gloss starts at 1.40 s and the last ends at 5.40 s of a 6.5 s clip; the video confirms hands down at the sides before and after.

`trim_to_signing.py` keeps each clip from **0.25 s before the first gloss to 0.25 s after the last**, using the NIKL gloss timestamps:

| | Value |
|---|---|
| Clips trimmed with gloss timestamps | 2,905 / 2,905 |
| Frames removed | 137,088 of 561,919 (**24.4%**) |
| Average clip length | 193 → 146 frames |

**Why not trim by "hand detected"?** Hands at rest are still detected (100% of frames in the sample clip), so detection cannot tell rest from signing. Gloss timestamps can.

The trimmed files keep the **original frame numbers** and store `trim_start_frame` / `trim_end_frame`, so Person 2's face features can be cut to exactly the same frames (`trim_face_to_hand.py`) without re-running face extraction.

---

## 5. Baseline: design, implementation and results

### 5.1 Model

```mermaid
flowchart TD
    A["NIKL JSON landmarks"] --> B["Person 1: hand NPZ + repair<br/>(mask low-confidence joints, fill short gaps)"]
    B --> T["trim_to_signing.py<br/>remove rest frames (−24% frames)"]
    T --> C["hand_features (same code as the CTC notebook)<br/>norm='frame': each hand centred on its wrist,<br/>scaled by hand size + velocity → 170 per frame"]
    C --> D["Linear projection → GRU encoder (hidden 256)"]
    D --> E["Bahdanau attention (padding-masked)"]
    E --> F["GRU decoder → Korean characters"]
    G["Face stream (Person 2)"] -. "Weeks 4–5" .-> E
```

| Component | Setting | Why |
|---|---|---|
| Output units | Korean characters (NFC), 746 from training sentences | Simple, no unknown words; subwords are a later option |
| Encoder / decoder | GRU, hidden 256, Bahdanau attention | Standard SLT baseline (Camgoz 2018); small enough for 2,299 clips |
| Training | Adam 1e-3, batch 16, dropout 0.2, gradient clip 1.0, up to 50 epochs | Week 1 design |
| LR and early stopping | Validation loss (LR halved after 2 epochs without gain; stop after 7) | Loss is smooth; BLEU jumps at this level |
| Checkpoint | Highest validation BLEU-4 | Week 1 design; changed to lowest val loss from Week 3 (Section 8) |
| Decoding | Greedy, max 160 characters | Beam search is a later improvement |
| Scores | sacreBLEU BLEU-4 (`ko-mecab`), chrF2; signatures saved | Comparable with other work |

### 5.2 Checks before trusting results

| Check | Result |
|---|---|
| Synthetic data: padding invariance, causal decoding, zero attention on padding | PASS (GRU and Transformer) |
| Overfit 20 training clips, Part A features (`overfit20_gru_v2`) | BLEU-4 0 → 74.2 |
| Overfit 20 training clips, Person 1 NPZ features (`overfit20_gru_npz`) | BLEU-4 → 100.0 |
| Split audit | No signer or sentence shared between splits |

The model can memorise clips, so the low validation scores are not a code bug: they come from the data and the input features.

### 5.3 Results (validation, 289 clips)

| Run | Input features | Clips | BLEU-4 ↑ | chrF2 ↑ | Lowest val loss ↓ | Different outputs |
|---|---|---|---|---|---|---|
| Floor: random training sentence | none | – | 0.09 | 2.28 | – | – |
| Floor: "네 고객님 어떤 문의 사항이 있으신가요" for every clip | none | – | 1.67 | 4.22 | – | 1 |
| `transformer_v1` | Part A | full | 1.62 | 4.09 | 2.464 | 6 |
| `gru_v1` | Part A | full | 2.14 | 5.30 | 2.144 | 104 |
| `gru_v2` | Person 1 NPZ, `norm="video"` | full | 4.59 | 8.78 | 2.098 | 285 |
| `gru_v2_trim` | Person 1 NPZ, `norm="video"` | trimmed | 4.46 | 8.11 | 2.111 | 285 |
| **`gru_v2_trim_frame`** | **Person 1 NPZ, `norm="frame"`** | **trimmed** | **4.83** | **8.82** | **2.096** | **287** |

One seed per setting. Test: only `gru_v1` has been scored (BLEU-4 2.25, chrF2 5.93, 317 clips); the final model is scored once in Week 5.

### 5.4 What changed from v1 to v2, and why it helped

`gru_v1` gave the same sentence ("네 고객님 상품 구매 시 꼭 반품 신청하시면 됩니다") for 27 clips and only beat the "same sentence for every clip" floor by 0.47 BLEU-4: it was mostly **not reading the hands**. The Transformer was worse: 282 of 289 outputs were one sentence.

`gru_v2` changed the **input features only** (same model, split, tokenizer and scoring):

| | `gru_v1` (Part A) | `gru_v2` (Person 1 NPZ) |
|---|---|---|
| Gap filling | Own interpolation | Person 1's repair (mask + short-gap interpolation) |
| Missing joints | Low confidence values stay in the input | Set to 0, with a hand-present flag |
| Normalisation | x, y ÷ frame size | Centred and scaled by the signer's own hand size |
| Velocity | No | Yes |
| Values per frame | 128 | 170 |

Result: BLEU-4 2.14 → 4.59, chrF2 5.30 → 8.78, lower validation loss, and 104 → 285 different outputs. Because validation loss also fell, this is a real improvement, not BLEU noise. These four changes were made together, so their individual effects are not separated.

**Correction to the Week 1 design.** The design said to normalise once per video and never centre each hand per frame, to keep hand location (important for directional verbs like 말해주다). The experiments did not support this: per-frame normalisation was best for both tasks (Section 6). A likely reason is that with only 5 training signers, absolute hand location varies more between signers than it helps, while hand shape transfers well to new signers.

### 5.5 What the model gets right and wrong (`gru_v2_trim_frame`)

| Reference | Prediction | Verdict |
|---|---|---|
| 네 안녕하세요 문의드릴 게 있어 왔어요 | 네 안녕하세요 문의 드릴 게 있어서 왔어요 | Correct meaning |
| 네 알겠습니다 감사합니다 그럼 수고하세요 | 네 알겠습니다 감사합니다 수고하세요 | Correct meaning |
| 네 회원가입 잘 알려주셔서 감사합니다 | 네 회원 가입해 주셔서 고객님 알겠습니다 감사합니다 | Right topic and speech act |
| 저 죄송하지만 회원 탈퇴 건으로 물어볼 게 있어서 왔는데요 | 네 고객님 감사합니다 회원 탈퇴 시 보여드리면 되는 거 같아요 | Right topic (회원 탈퇴) |
| 네 빔 프로젝트 지난 주에 에이에스 받았는데 또 안 되거든요 | (generic agent sentence) | Content missed; wrong speaker role |
| 네 그렇습니다 포토 리뷰 쓰시고 적립금도 받으십시오 | 네 그렇습니다 그럼 그러면 그러면 … 됩니다 | Repetition loop |

Patterns:

1. **Sentence type is learned:** greetings, thanks, requests and questions are usually recognised.
2. **Topic words often come through** (회원 가입/탈퇴, 등급, 취소, 이벤트, 결제), but not always in the right sentence.
3. **Specific content is missed:** numbers, product names, technical and fingerspelled words. This matches the CTC model, which recognises frequent conversational glosses but not rare content glosses.
4. **Speaker role is confused:** customer sentences often come out as agent sentences ("네 고객님 …"), the most common style in training.
5. **Repetition loops** in 8 of 289 outputs (one reaches the 160-character limit): a known weakness of greedy character-level decoding.

In one line: **the model recognises what kind of sentence is signed, but not yet what it is about.**

---

## 6. Ablations and the decision for Weeks 3–5

Both tasks were run with the same signer split, so the choices can be compared across them. CTC results come from the Week 2 notebook (dev, 289 clips).

| Setting | GRU val BLEU-4 / chrF2 | CTC dev WER ↓ |
|---|---|---|
| Per-video normalisation, full clips | 4.59 / 8.78 | 81.61 |
| Per-video normalisation, trimmed | 4.46 / 8.11 | 75.85 |
| Location + shape (`norm="both"`), trimmed | – | 73.72 |
| **Per-frame normalisation, trimmed** | **4.83 / 8.82** | **68.60** |
| (`ctc_hand_v1`: per-frame, full clips, old tokenizer) | – | 77.44 |

**Seed check (GRU translation, validation).** Same settings, only the random seed changes (weight initialisation, shuffling, dropout):

| Run | Seed | Val BLEU-4 ↑ | Val chrF2 ↑ | Lowest val loss ↓ | Different outputs (of 289) |
|---|---|---|---|---|---|
| `gru_v2` (full clips, `norm="video"`) | 42 | 4.59 | 8.78 | 2.098 | 285 |
| | 1 | 4.49 | 8.42 | 2.110 | 283 |
| | 2 | 4.61 | 8.70 | 2.113 | 285 |
| | **mean ± std** | **4.56 ± 0.06** | **8.63 ± 0.19** | **2.107 ± 0.008** | |
| `gru_v2_trim_frame` (trimmed, `norm="frame"`) | 42 | 4.83 | 8.82 | 2.096 | 287 |
| | 1 | 4.96 | 8.92 | 2.101 | 287 |
| | 2 | 4.60 | 8.51 | 2.101 | 282 |
| | **mean ± std** | **4.80 ± 0.18** | **8.75 ± 0.21** | **2.100 ± 0.003** | |

Trimmed + per-frame is slightly better on average on all three measures (+0.24 BLEU-4, +0.12 chrF2, −0.007 val loss), but the gaps are about one standard deviation, so for translation the two settings are **about equal**. The choice rests on the CTC result, where the same setting is clearly best over 3 seeds (dev WER 68.02 ± 1.35 vs 73.72 and 75.85; Week 2 summary). For the GRU it is at least as good, so nothing argues against using it for every model.

- **Trimming** helps CTC clearly (≈ 6 WER points) and does not change the GRU. CTC has to align every frame with a gloss, so rest frames hurt it; the GRU's attention can already ignore them. Trimming also makes epochs ≈ 40% faster.
- **Per-frame normalisation** is best on both tasks; for CTC by more than 5 WER points, far above the run-to-run noise seen in the velocity ablation (0.37 points).
- **Decision:** every later model (Week 3 decoder, hand-only reference, fusion models) uses **trimmed clips + `norm="frame"`**, so the hand + face comparison differs only in the face stream.

---

## 7. Why the scores are low, and limitations

- **Unseen sentences and signers:** every validation sentence is new, so the model must generate, not retrieve.
- **Small data:** 2,299 training clips; the decoder learns Korean from scratch, character by character.
- **Free translations:** references contain words that are not signed (네, 제, sentence endings), which caps BLEU; chrF2 is reported for that reason.
- **One seed per setting:** the Week 1 plan asked for 3 seeds (mean ± std). GRU differences under ≈ 0.5 BLEU-4 should not be over-read.
- **Checkpoint by BLEU:** at BLEU ≈ 4, BLEU jumps between epochs, so the saved checkpoint (epoch 14) is later than the lowest validation loss (epoch 9).
- **Mixed change v1 → v2:** four feature changes were made together (Section 5.4).
- **Only `sp_10`** of NIKL was used for Sections 4–6. Later, 8 parts (sp_3–10) were added on a new split (Addenda 1 and 2); sp_1 and sp_2 are still unused.

---

## Addendum — More data: GRU translation learning curve (sp_7–10)

**Notebook:** `notebooks/week1/P3_week1_hand_baseline.ipynb`, new cells after C5f (learning curve, big split).
**Question:** does the hand-only translation model (hands → Korean sentence) improve with more training data?

### Data and split

Same data and split as the CTC learning curve (Week 2 summary, Section 11): NIKL parts sp_7–10, Person 1's extraction + repair + trimming, split by signer **and** by conversation, with dev/test fixed for every scale.

| Scale | Train parts | Train clips | Val clips | Test clips | Data folder |
|---|---|---|---|---|---|
| x1 | sp_10 | 2,299 | 1,004 | 1,216 | `nikl_data_big_x1` |
| x2 | + sp_9 | 4,527 | 1,004 | 1,216 | `nikl_data_big_x2` |
| x4 | + sp_7, sp_8, sp_9 | 8,993 | 1,004 | 1,216 | `nikl_data_big_x4` |

### Setting

Unchanged from the chosen setting `gru_v2_trim_frame`: GRU + Bahdanau attention, Person 1's repaired hands (170 features per frame), trimmed clips, `norm="frame"`, seed 42, checkpoint chosen by val BLEU-4. Only the training data changes.

### Results (val, seed 42)

| Scale | Train clips | Character vocab | Parameters | **Val BLEU-4** ↑ | **Val chrF2** ↑ | Best epoch | Different outputs (of 1,004) |
|---|---|---|---|---|---|---|---|
| x1 | 2,299 | 746 | 1.73M | **4.66** | **9.21** | 16 / 16 | 992 (most common 3×) |
| x2 | 4,527 | 838 | 1.81M | **5.74** | **10.68** | 13 / 16 | 994 (most common 3×) |
| x4 | 8,993 | 923 | 1.87M | **7.27** | **12.95** | 15 / 17 | 1,002 (most common 3×) |

Run folders: `runs/gru_big_x1`, `gru_big_x2`, `gru_big_x4`. Plot: `runs/learning_curve_gru.png`.
Reference on the old split (289 val clips): `gru_v2_trim_frame`, 3 seeds, BLEU-4 4.80 ± 0.18, chrF2 8.75 ± 0.21.

### What the results show

- **Translation improves steadily with more data:** BLEU-4 4.66 → 5.74 → 7.27 (+56% from x1 to x4), chrF2 9.21 → 10.68 → 12.95 (+41%).
- **No sign of levelling off yet**, unlike gloss recognition (CTC), which gains −10.6 then only −3.4 WER. A possible explanation (hypothesis, not tested): translation must also learn to produce whole Korean sentences, which needs more examples than recognising individual signs.
- **Gaps are larger than seed noise** on the old split (± 0.18 BLEU-4), so the trend is very likely real; seeds on the big split would confirm it.
- **Consistent with the old split:** x1 on the big val (4.66 / 9.21) is close to `gru_v2_trim_frame` on the old val (4.80 ± 0.18 / 8.75 ± 0.21).
- **Output variety** is near the maximum at every scale (992–1,002 of 1,004), so it does not distinguish the runs; the repetition problem seen earlier was specific to `transformer_v1`.

### Limitations and next steps

| Item | Note |
|---|---|
| One seed per scale | Done for the 8-part split: 3 seeds at x8 (Addendum 2). |
| Absolute scores still low | BLEU-4 7.27 is far from usable translation; chrF2 is the steadier measure at this level. |
| Test set | Not scored on this split. Superseded by the 8-part split (Addendum 2): the final run is `gru_b8_x8_aug_do3`. |
| More parts | Done: 4 more parts added (Addendum 2). |

---

## Addendum 2 — 8-part split (sp_3–10), fit check and final setting

**Notebook:** `notebooks/week1/P3_week1_hand_baseline.ipynb`, cells C5j–C5l.
**Questions:** (1) does translation keep improving with twice as much data? (2) is the model over- or underfitting? (3) does regularisation help, and what is the final hands-only setting?

### Data and split

Same pipeline and split rules as the 4-part split (Week 2 summary, Section 12), now with NIKL parts sp_3–10. Dev/test are fixed for every scale; only train grows.

| Scale | Train parts | Train clips | Val clips | Test clips | Data folder |
|---|---|---|---|---|---|
| x1 | sp_10 | 2,299 | 1,928 | 2,379 | `nikl_data_b8_x1` |
| x2 | + sp_9 | 4,527 | 1,928 | 2,379 | `nikl_data_b8_x2` |
| x4 | + sp_7, sp_8, sp_9 | 8,993 | 1,928 | 2,379 | `nikl_data_b8_x4` |
| x8 | + sp_3 … sp_9 | 17,887 | 1,928 | 2,379 | `nikl_data_b8_x8` |

Shares at x8: about 80 / 9 / 11. Results on this split are **not comparable** with the 4-part or old 289 / 317 split (different val/test clips).

### 1. Learning curve (setting: no augmentation, dropout 0.2, as `gru_v2_trim_frame`)

| Scale | Train clips | **Val BLEU-4** ↑ | **Val chrF2** ↑ | Different outputs (of 1,928) |
|---|---|---|---|---|
| x1 | 2,299 | 4.97 | 9.79 | 1,864 |
| x2 | 4,527 | 6.34 | 11.57 | 1,889 |
| x4 | 8,993 | 7.42 | 12.98 | 1,890 |
| **x8** | **17,887** | **9.46 ± 0.12** (3 seeds) | **15.88 ± 0.06** | 1,911 |

Run folders: `runs/gru_b8_x1`, `gru_b8_x2`, `gru_b8_x4`, `gru_b8_x8` (+ `_s1`, `_s2`).

- **Translation keeps improving, with no sign of levelling off:** x4 → x8 is the biggest step (+2.0 BLEU-4, +2.9 chrF2), about 17× the seed spread.
- This confirms the 4-part finding: translation needs more data than gloss recognition, whose curve is flattening (Week 2 summary, Section 12).

### 2. Over- / underfitting check (`fit_check`, train vs val loss per epoch)

| Run | Train loss (end) | Best val loss | Gap | Best epoch |
|---|---|---|---|---|
| `gru_b8_x1` | 0.85 | 1.99 | 1.14 | 9 |
| `gru_b8_x2` | 0.86 | 1.83 | 0.97 | 9 |
| `gru_b8_x4` | 0.90 | 1.66 | 0.77 | 10 |
| `gru_b8_x8` | 0.92 | 1.49 | 0.58 | 14 |

Loss is per character (not comparable with CTC loss). Plot: `runs/fit_check_gru_b8.png`.

- **Not underfitting:** train loss is well below val loss at every scale.
- **Mild overfitting**, reduced by data: the gap halves (1.14 → 0.58) and the best val loss falls (1.99 → 1.49).
- **Early stopping** keeps the best-val checkpoint, so overfitting limits the scores but does not inflate them.

### 3. Regularisation at x8 (seed 42, one change at a time)

A change counts only if it beats the baseline by more than 2× the seed spread (BLEU-4 ≥ 9.75).

| Run | Augmentation | Dropout | Val BLEU-4 ↑ | Val chrF2 ↑ | Best epoch | Gap |
|---|---|---|---|---|---|---|
| `gru_b8_x8` | off | 0.2 | 9.33 | 15.93 | 20 / 21 | 0.58 |
| `gru_b8_x8_aug` | on | 0.2 | 9.37 | 16.23 | 22 / 31 | 0.61 |
| `gru_b8_x8_do3` | off | 0.3 | 9.49 | 16.38 | 27 / 30 | 0.47 |
| **`gru_b8_x8_aug_do3`** | **on** | **0.3** | **10.39** | **17.11** | 43 / 45 | 0.48 |

Augmentation = speed ±20%, rotation ±0.15 rad, scale ±10% (same as the CTC model).

- **Neither change helps alone; together they give +0.93 BLEU-4** (about 8× the seed spread) and +1.2 chrF2. Augmentation adds variety; dropout stops the model memorising it.
- The model learns for about twice as long (best epoch 43 vs 20) before val stops improving.

### Decision

**Final hands-only translation setting:** GRU + Bahdanau attention, Person 1's repaired hands (170 features), trimmed clips, `norm="frame"`, **augmentation on, dropout 0.3**, checkpoint by val BLEU-4 → run **`gru_b8_x8_aug_do3`** (val BLEU-4 10.39, chrF2 17.11).

- This is the same regularisation as the CTC model (Week 2), so both tasks now use one setting.
- The hands + face fusion models must use the same setting, so that any gain comes from the face features only.
- The learning curve (Section 1) stays on the old setting, so its four points remain consistent.

### Limitations and next steps

| Item | Note |
|---|---|
| Final setting: one seed | Seeds 1 and 2 of `gru_b8_x8_aug_do3` (cell in C5l) would give mean ± std; the +0.93 gain is already about 8× the old seed spread. |
| Absolute scores still low | BLEU-4 10.4 is far from usable translation; chrF2 is the steadier measure at this level. |
| Test set | Not scored yet. Score once in Week 5 on `gru_b8_x8_aug_do3` (test signer SJ, 2,379 clips). |
| More data | Curve still rising at x8; the 2 remaining NIKL parts (sp_1, sp_2) would likely still help. |
| Fusion | Needs the face features (Person 2) for all 8 parts. |

---

## 8. Next steps

| Step | Why |
|---|---|
| Week 3 decoder on the CTC `HandEncoder`, trimmed + `norm="frame"` | One shared hand encoder for all later models |
| Joint CTC + translation loss | Forces the encoder to recognise individual signs (Camgoz 2020); targets the "content missed" problem |
| Checkpoint by lowest validation loss; report output variety | BLEU at this level is too noisy for selection |
| Beam search + repeated n-gram blocking | Removes repetition loops without retraining |
| Seeds 1 and 2 of `gru_b8_x8_aug_do3` | Mean ± std for the final setting, as planned (cell in C5l) |
| Fusion: trimmed hand + Person 2's face features, cut with `trim_face_to_hand.py` | Same frames for both streams; face extraction not repeated |
| Fusion on the 8-part split, same setting (augmentation + dropout 0.3) | Any gain then comes from the face only; needs face features for sp_3–10 |
| Face statistics from training signers only | Avoid val/test information leaking into normalisation |
| Test the face on question vs statement | Questions are often marked on the face (e.g. `EBf`), a sentence type the hand-only model confuses |

---

## 9. Open items from the Week 1 plan

- [x] Corpus statistics: 2,905 clips, 8 signers, all sentences unique.
- [x] Fixed split saved in `splits/` (signer-independent, no shared sentences).
- [x] Feature contract with Person 1 (hand NPZ) and Person 2 (face NPZ): shared video IDs and original frame indices.
- [x] Normalisation / sampling ablations (Section 6).
- [ ] Confirm non-manual code meanings (`EBf`, `Hno`, `Tbt`) and `hand_pos` in the NIKL guide.
- [ ] Check whether non-manual timings are snapped to gloss boundaries (5 of 8 spans in 3 sample clips were).
- [x] 3 seeds for the 8-part x8 setting (BLEU-4 9.46 ± 0.12). Seeds for the final setting (`gru_b8_x8_aug_do3`) still to run.
- [x] Further NIKL parts: sp_3–9 processed on the laptop (GTX 1650) by reading straight from the ZIPs; no AWS needed.

---

## 10. References

1. Camgoz, N. C., Hadfield, S., Koller, O., Ney, H., & Bowden, R. (2018). Neural Sign Language Translation. *CVPR*, 7784–7793.
2. Ko, S.-K., Kim, C. J., Jung, H., & Cho, C. (2019). Neural Sign Language Translation based on Human Keypoint Estimation. arXiv:1811.11436.
3. Camgoz, N. C., Koller, O., Hadfield, S., & Bowden, R. (2020). Sign Language Transformers: Joint End-to-end Sign Language Recognition and Translation. *CVPR*. arXiv:2003.13830.
4. Cui, R., Liu, H., & Zhang, C. (2017). Recurrent Convolutional Neural Networks for Continuous Sign Language Recognition by Staged Optimization. *CVPR*, 7361–7369.
5. Camgoz, N. C., Koller, O., Hadfield, S., & Bowden, R. (2020). Multi-channel Transformers for Multi-articulatory Sign Language Translation. arXiv:2009.00299.
6. Chen, Y., Zuo, R., Wei, F., Wu, Y., Liu, S., & Mak, B. (2022). Two-Stream Network for Sign Language Recognition and Translation. *NeurIPS*. arXiv:2211.01367.
7. Chaudhary, L., Xu, F., & Nwogu, I. (2024). Cross-Attention Based Influence Model for Manual and Nonmanual Sign Language Analysis. arXiv:2409.08162.
8. Zhou, H., Zhou, W., Zhou, Y., & Li, H. (2020). Spatial-Temporal Multi-Cue Network for Continuous Sign Language Recognition. *AAAI*. arXiv:2002.03187.
9. Lee, J., & Choi, Y. (2025). Visual prosody in Korean Sign Language: (non)manual cues for boundary and prominence. *Frontiers in Psychology, 16*, 1601842.
10. Lee, S., Dai, Z., & Jhang, S.-E. (2025). Visual Grammar as a Theoretical Framework for Sign Language Analysis: A Multimodal Study of Korean Sign Language. *Sign Languages and Linguistics Convergence Research, 2*(2), 137–162.
11. Kim, Y., Kwak, M., Lee, D., Kim, Y., & Baek, H. (2022). Keypoint based Sign Language Translation without Glosses. arXiv:2204.10511.
12. Popović, M. (2015). chrF: character n-gram F-score for automatic MT evaluation. *WMT*, 392–395.
13. Papineni, K., Roukos, S., Ward, T., & Zhu, W.-J. (2002). BLEU: a Method for Automatic Evaluation of Machine Translation. *ACL*, 311–318.
14. Post, M. (2018). A Call for Clarity in Reporting BLEU Scores. *WMT*, 186–191.
