# Data splits

Two fixed splits exist. Both are **split by signer** with the same signers in each part, so results can be compared fairly **within** a split, but not across the two (different val/test clips).

| | Old split (Weeks 1–3) | Big split (from Week 3, data scaling) |
|---|---|---|
| NIKL parts | sp_10 | sp_7, sp_8, sp_9, sp_10 |
| Train signers | J, JHJ, LSH, PHS, YJ | J, JHJ, LSH, PHS, YJ |
| Val / dev signers | MK, MY | MK, MY |
| Test signer | SJ | SJ |
| Independent by | signer, sentence | signer, sentence **and conversation** |
| Use for | earlier results (`gru_v1` … `ctc_trim_frame`) | all new models, including the Week 4–5 fusion comparison |

"val" (GRU notebook) and "dev" (CTC notebook) are the same clips within a split.

---

## 1. Old split (sp_10 only)

| Split | Clips | Share | Signers |
|---|---|---|---|
| train | 2,299 | 79% | J, JHJ, LSH, PHS, YJ |
| val   | 289   | 10% | MK, MY |
| test  | 317   | 11% | SJ |

- Source: NIKL Sign Language Parallel Corpus 2022 (sp_10), 2,905 clips, 8 signers.
- Method: split by signer (`sl_speaker_id`): every assignment of signers to splits was tried
  and the one closest to 80/10/10 was kept (seed 42).
- No signer appears in two splits, and every sentence is unique, so val and test
  contain unseen signers *and* unseen sentences.
- Made by Part A of `notebooks/week1/P3_week1_hand_baseline.ipynb`; details in `split_report.json`.
- Files in this folder: `train.jsonl`, `val.jsonl`, `test.jsonl`, `split_report.json`.

---

## 2. Big split (sp_7–10)

### 2.1 Sizes

dev and test are **the same for every scale**; only train grows.

| Scale | Train parts | Train clips | Val / dev clips | Test clips |
|---|---|---|---|---|
| x1 | sp_10 | 2,299 | 1,004 | 1,216 |
| x2 | sp_10 + sp_9 | 4,527 | 1,004 | 1,216 |
| x4 | sp_10 + sp_7 + sp_8 + sp_9 | 8,993 | 1,004 | 1,216 |

- x1 train is exactly the old train set.
- Val / dev and test contain **all four parts** (about 4× bigger than the old 289 / 317), so differences between models are measured more precisely.
- At x4 the shares are about 80% / 9% / 11%.

### 2.2 Rules

| Rule | How |
|---|---|
| **By signer** | A clip goes to the split of its signer (train J, JHJ, LSH, PHS, YJ · dev MK, MY · test SJ). |
| **By conversation** | NIKL IDs share a *slot* across parts: only the last two digits change (sp_7 `…20`, sp_8 `…30`, sp_9 `…40`, sp_10 `…50`). A slot is one conversation; each part is a different turn of it. A slot belongs to the split its sp_10 clip is in, and a new clip is kept only if its signer's split matches its slot's split. |
| **By sentence** | No Korean sentence appears in two splits (shared ones would be removed from train). |

**Why the conversation rule:** about 93% of slots have the same signer in every part, not 100%. With the signer rule alone, about 60 clips per part (≈ 173 in total) from val/test **conversations** would have entered training: same topic and vocabulary, so the test would be easier than it should be.

Example slot `SXPAKOKS2207609`:

| Part | ID | Korean sentence |
|---|---|---|
| sp_10 | `SXPAKOKS220760950` | 지금부터 두 시간 안에 했으면 좋겠어요 |
| sp_9 | `SXPAKOKS220760940` | 그러면 시간대가 열한시 삼십분 괜찮으세요 |

### 2.3 How it was made

1. Download sp_7, sp_8, sp_9 (each 2,905 clips; same 8 signers as sp_10).
2. Person 1's `nikl_hand_pipeline.py` on each ZIP (reads the keypoint JSONs directly) → `repair_hand_landmarks.py` → `trim_to_signing.py` (margin 0.25 s, same as sp_10). 2,905 / 2,905 clips per part, 0 failures, 0 duplicate IDs across parts.
3. `make_big_splits.py` builds the split folders for both notebooks from the existing sp_10 split plus the trimmed NPZs of sp_7–9.
4. Check: every NPZ path in every split file exists (`missing: 0` for all files).

### 2.4 Folders

Stored next to the data (`D:\project DL\DATASET`), not in this repository, because the files contain absolute NPZ paths.

| Notebook | Folders | Files |
|---|---|---|
| GRU (Week 1) | `nikl_data_big_x1`, `_x2`, `_x4` | `train.jsonl`, `val.jsonl`, `test.jsonl`, `split_report.json` |
| CTC (Week 2) | `ctc_splits_big_x1`, `_x2`, `_x4` | `train.jsonl`, `dev.jsonl`, `test.jsonl` |

NPZ locations inside the split files: sp_10 → `DATASET\hand_trimmed\`, sp_7–9 → `D:\project DL\hand_trimmed\sp_X\`.

### 2.5 For teammates

- Use **x4** for new models unless a feature is missing for sp_7–9.
- The hand + face models need **face features for sp_7–9** too. If they only exist for sp_10, train on **x1** and compare with a hands-only model on **x1** as well.
- Never move sp_7–9 clips of MK, MY or SJ into training, and never add clips to val/test from a slot that is used in train.

---

## Rules (both splits)

1. Train on `train` only; fit vocabularies and statistics on `train` only.
2. Use `val` / `dev` to choose settings and checkpoints.
3. Score `test` once, at the end (Week 5), for final results.
4. Never re-split or change a split. If a change is ever needed, discuss it with the team first; make a **new** folder, never overwrite an existing one (the scripts refuse to).
5. Only compare numbers from the same split.
