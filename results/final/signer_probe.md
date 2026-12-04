# Week 5 — signer-identity probe

4227 clips, 8 signers, 5-fold CV grouped by sentence, logistic regression, balanced accuracy.

| level | features | dims | signer accuracy | SD over folds | chance |
|---|---|---|---|---|---|
| input features | face (raw) | 58 | 0.998 | 0.001 | 0.125 |
| input features | face (per-clip normalised) | 58 | 0.919 | 0.020 | 0.125 |
| input features | hands (model input) | 340 | 0.741 | 0.021 | 0.125 |
| trained encoder | hands only (Week 3): hand encoder | 256 | 0.328 | 0.010 | 0.125 |
| trained encoder | concatenation, no fix: hand encoder | 256 | 0.319 | 0.008 | 0.125 |
| trained encoder | concatenation, no fix: face encoder | 128 | 0.926 | 0.019 | 0.125 |
| trained encoder | cross-attention, no fix: hand encoder | 256 | 0.342 | 0.021 | 0.125 |
| trained encoder | cross-attention, no fix: face encoder | 128 | 0.899 | 0.048 | 0.125 |
| trained encoder | concatenation + fix (final): hand encoder | 256 | 0.321 | 0.016 | 0.125 |
| trained encoder | concatenation + fix (final): face encoder | 128 | 0.715 | 0.009 | 0.125 |
| trained encoder | cross-attention + fix: hand encoder | 256 | 0.340 | 0.018 | 0.125 |
| trained encoder | cross-attention + fix: face encoder | 128 | 0.612 | 0.027 | 0.125 |
