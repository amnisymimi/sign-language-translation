# Data splits (NIKL KSL)

Fixed train / val / test splits for the hand-only and hand + face models.
**Splits are made once and never changed.** Every result in the report names the split it was scored on.

> **We use `x8/` (the 8-part split).** Final models train on `train_x8.jsonl` (17,887 clips), choose settings on `val.jsonl` and are scored once on `test.jsonl`. The smaller scales (`train_x1` … `train_x4`) are only for the learning curve. `x4/` is kept as the record of earlier results.

| Folder | Parts | Train scales | Val | Test | Made by |
|---|---|---|---|---|---|
| `x4/` | sp_7–sp_10 (4 parts) | x1, x2, x4 | 1,004 | 1,216 | `make_big_splits.py` (earlier results) |
| **`x8/`** | **sp_3–sp_10 (8 parts)** | x1, x2, x4, **x8** | **1,928** | **2,379** | `x8/make_b8_splits.py` (**current — use this**) |

Results on `x4/` and `x8/` are **not comparable** with each other, or with the original sp_10-only split (val 289 / test 317), because val and test contain different clips.

## Split rules (both folders)

1. **By signer.** No signer appears in two splits, so test measures unseen signers.
   - train: J, JHJ, LSH, PHS, YJ
   - val: MK, MY
   - test: SJ
2. **By conversation.** NIKL records the same conversation in every part. Its clip ID number is 10 lower per part:
   sp_10 `…0950`, sp_9 `…0940`, …, sp_4 `…0890`, sp_3 `…0880`.
   A conversation ("slot") belongs to the split of its sp_10 clip. A clip from another part is kept only if its signer's split matches its slot's split; otherwise it is dropped. So no conversation appears in two splits.
3. **By sentence.** No Korean sentence appears in two splits (checked; there were none to remove).
4. **Val and test are fixed.** They contain all parts of the folder and are identical at every scale. Only train grows, so a change in score comes from the training data alone.

## `x8/` — 8-part split (current)

The final setting is **x8**: train on `train_x8.jsonl`, 3 seeds (42, 1, 2), mean ± std.

| Scale | Train parts | Train clips | Val | Test |
|---|---|---|---|---|
| x1 | sp_10 | 2,299 | 1,928 | 2,379 |
| x2 | + sp_9 | 4,527 | 1,928 | 2,379 |
| x4 | + sp_7, sp_8, sp_9 | 8,993 | 1,928 | 2,379 |
| x8 | + sp_3, sp_4, sp_5, sp_6, sp_7, sp_8, sp_9 | 17,887 | 1,928 | 2,379 |

- Each part has 2,905 clips. Between 134 (sp_7) and 176 (sp_3) per part are dropped by the conversation rule; nothing is dropped for any other reason.
- 90–94% of clips in each part have the same signer as their sp_10 conversation, which confirms the ID-to-conversation mapping.
- All parts processed the same way: Person 1's `nikl_hand_pipeline.py` → `repair_hand_landmarks.py` → `trim_to_signing.py` (margin 0.25 s). sp_3 was processed by a teammate with the same pipeline.
- Full counts per part and per scale, unique sentences / glosses and the leakage checks are in `x8/split_report.json`.

## Files

```
x8/
  train_x1.jsonl  train_x2.jsonl  train_x4.jsonl  train_x8.jsonl   training set for each scale
  val.jsonl                                                        same for every scale
  test.jsonl                                                       same for every scale
  split_report.json                                                counts, rules and checks
  make_b8_splits.py                                                makes the split
  make_b8_report.py                                                writes split_report.json
```

One JSON object per line (GRU notebook format). Main fields:

| Field | Meaning |
|---|---|
| `sample_id` | NIKL clip ID, e.g. `SXPAKOKS220761850` |
| `signer_id` | signer code |
| `text` | Korean sentence (translation target) |
| `gloss` | gloss sequence (list) |
| `num_frames` | frames after trimming |
| `feature_path` | path to the clip's hand `.npz` |
| `source` | part (`sp_3` … `sp_9`); sp_10 rows keep their original raw-JSON path here |
| `split` | `train`, `val` or `test` |

**`feature_path` is an absolute path on the machine that made the split** (`D:\project DL\...`). To use the split elsewhere, keep the clip assignment and replace that prefix with your own NPZ folder.

The CTC notebook uses the same split in its own format (`train/dev/test.jsonl`, dev = val). It is made by the same script and is not stored here.

## Re-making the split

Needs the trimmed NPZs of all 8 parts and the original sp_10 split (`DATASET/ctc_splits_trimmed`, `DATASET/nikl_data_trimmed`). Edit the paths at the top of the script, then:

```
python make_b8_splits.py     # writes DATASET/ctc_splits_b8_x* and DATASET/nikl_data_b8_x*
python make_b8_report.py     # writes split_report_b8.json
```

The script refuses to overwrite existing split folders, so an existing split can never change by accident.

## Rules for using the splits

- Choose every setting on **val** only.
- Score **test once**, at the end, on the final setting (Week 5).
- Use 3 seeds (42, 1, 2) for the final configuration and report mean ± std.
