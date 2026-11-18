# Fixed data split (do not change)

Every model in all 5 weeks uses this split, so results can be compared fairly.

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
- Made by Part A of `notebooks/week2/person3_hand_baseline.ipynb`; details in `split_report.json`.

## Rules
1. Train on `train` only; fit vocabularies and statistics on `train` only.
2. Use `val` to choose settings and checkpoints.
3. Score `test` once, at the end, for final results.
4. Never re-split. If a change is ever needed, discuss it with the team first.
