# Week 2 — Hand-Only Baseline (Person 3, Issue #6)

Model A in the experimental plan: **manual (hand) features only**. Week 2 predicts the **gloss sequence** with CTC. Week 3 (#9) adds the Korean-sentence translation decoder on top of the same `HandEncoder`.

## 1. Inputs and outputs

| | Format |
|---|---|
| **Input data** | Person 1's per-video NPZ (`features/manual/`). The baseline reads the repaired arrays `hand_model_input` (T, 2, 21, 3) and `hand_input_available` (T, 2, 21) from `repair_hand_landmarks.py` output. It falls back to `hand_keypoints` / `hand_valid` from `nikl_hand_pipeline.py`. Labels (`gloss`, `korean_text`, `signer_id`) are read from the same NPZ. |
| **Frame features** | (T, 170): 84 positions (each hand centred on its wrist and scaled by wrist→middle-MCP length) + 2 hand-present flags + 84 velocities. Joints marked unavailable by the mask are zeroed. The confidence channel is ignored because interpolated joints have conf = 0. |
| **Encoder output** | `(B, T/4, 256)` + lengths. This is the interface for the Week 3 decoder and Week 4 fusion. |
| **Prediction** | Gloss sequence (`sign_lang_sntenc`, whitespace-tokenized), CTC greedy decoding |
| **Metrics** | Gloss WER (%), exact-sequence accuracy. BLEU/chrF are used once the decoder produces Korean sentences. |

## 2. Architecture

```text
hand features (B, T, 170)
  -> Frame MLP: 2 x [Linear -> LayerNorm -> ReLU -> Dropout]       (B, T, 256)
  -> TemporalConv: 2 x [Conv1d k=5 -> BN -> ReLU -> MaxPool 2]       (B, T/4, 256)
  -> BiLSTM, 2 layers                                                (B, T/4, 256)   <- HandEncoder output
  -> Linear -> CTC over gloss vocabulary (blank = 0)                 (B, T/4, |V|)
```

About 1M parameters. Training augmentation: random rotation (±0.15 rad), scale (±10%), and speed (±20%).
This follows the CNN + BiLSTM + CTC continuous sign recognition baselines from the Week 1 review (Cui et al., 2017), applied to keypoints instead of RGB frames.

## 3. Files

| Path | Purpose |
|---|---|
| `models/encoders/hand_features.py` | Mask-aware normalization and feature building (NumPy) |
| `models/encoders/hand_encoder.py` | `HandEncoder`, reused in Weeks 3 and 4 |
| `models/hand_ctc_baseline.py` | `HandCTCModel` = encoder + CTC head |
| `training/make_splits.py` | Scans an NPZ folder and writes train/dev/test `.jsonl`, split **by signer** |
| `training/dataset.py` | Dataset + padding collate |
| `training/text.py` | Gloss vocabulary, CTC greedy decoding |
| `training/train_baseline.py` | Training loop. Early stopping on dev WER; writes `log.csv`, `best.pt`, `vocab.json`, `config.json` |
| `training/make_dummy_data.py` | Learnable synthetic NPZs in Person 1's format |
| `evaluation/metrics.py` | WER, sentence accuracy |
| `evaluation/evaluate_baseline.py` | Metrics JSON + per-clip predictions TSV |
| `tests/test_hand_baseline_numpy.py` | Torch-free tests |

## 4. How to run (from the repo root)

```bash
pip install -r requirements.txt
python tests/test_hand_baseline_numpy.py

# (a) Pipeline check on dummy data
python -m training.make_dummy_data data/dummy/hand
python -m training.make_splits data/dummy/hand data/dummy/splits
python -m training.train_baseline --train data/dummy/splits/train.jsonl --dev data/dummy/splits/dev.jsonl \
    --out runs/hand_dummy --epochs 30
python -m evaluation.evaluate_baseline --ckpt runs/hand_dummy/best.pt --split data/dummy/splits/test.jsonl

# (b) Real NIKL features (Person 1's scripts)
python features/manual/nikl_hand_pipeline.py <nikl_json_or_zip> data/nikl/hand_raw
python features/manual/repair_hand_landmarks.py data/nikl/hand_raw data/nikl/hand_clean
python -m training.make_splits data/nikl/hand_clean data/nikl/splits
python -m training.train_baseline --train data/nikl/splits/train.jsonl --dev data/nikl/splits/dev.jsonl \
    --out runs/hand_nikl
python -m evaluation.evaluate_baseline --ckpt runs/hand_nikl/best.pt --split data/nikl/splits/test.jsonl
```

On dummy data, each gloss has a distinct hand motion, so dev WER should drop well below 100% within a few epochs. If it stays near 100%, something in the pipeline is broken.

`data/` and `runs/` are git-ignored. Do not commit features or checkpoints.

## 5. Open points for the team

- **Gloss format:** check that whitespace splitting of `sign_lang_sntenc` gives sensible tokens on real NIKL files. Numbered or tagged glosses may need cleaning.
- **Signer split:** `make_splits` holds out whole signers. If NIKL has fewer than 3 signers it falls back to a random split and prints a warning.
- **Body pose:** this baseline uses hands only. Pose keypoints (#7) can be added later as extra feature columns.

## 6. Baseline results

| Run | Data | Target | Dev WER ↓ | Test WER ↓ | Seq. acc ↑ | Best epoch | Notes |
|---|---|---|---|---|---|---|---|
| hand_dummy | synthetic (800 clips) | gloss | | | | | pipeline check |
| hand_nikl | NIKL | gloss | | | | | |
| hand_nikl_novel | NIKL | gloss | | | | | `--no_velocity` ablation |
