# Alignment and ablation analysis: facial features in KSL translation

2026-12-05 · Notebook: [W5_P2_Alignment_Ablation.ipynb](../../../notebooks/week5/W5_P2_Alignment_Ablation.ipynb)

## Key findings

Facial features give a modest gain that is mainly visible in question marking. BLEU-4 and chrF2 are essentially unchanged.

- **Question-marker F1:** 0.622 with the face, 0.595 with the face hidden, 0.584 for the hands-only model.
- **Where in time:** the model draws on the face mainly near the end of a question.
- **Alignment:** shifting the face by about 1 s lowers question F1 slightly; about 0.5 s has little effect.
- **Feature groups:** no single facial group clearly accounts for the gain.
- **Cross-attention:** its hand-to-face weights do not show temporal alignment.

The final model concatenates hand and face encodings, with per-clip face normalisation and face dropout 0.5. The test set has 2,379 clips from one signer, including 553 questions. Values are means over 3 seeds with beam size 5.

## Face contribution and timing

The face raises question-marker F1, but the size and significance of the gain vary by seed.

| Model | BLEU-4 | chrF2 | Question F1 | Negation F1 |
| --- | --- | --- | --- | --- |
| Hands only (trained separately) | 18.05 | 25.40 | 0.584 | 0.636 |
| Hands and face (final) | 18.20 | 25.49 | 0.622 | 0.638 |
| Final model, face hidden at test | 18.21 | 25.48 | 0.595 | 0.646 |

Exact McNemar tests on question marking gave p = 0.004, 0.36 and 0.059 against the hidden face (seeds 42, 1, 2). Against hands only, p = 0.004, 0.52 and 0.027.

### Time windows

Hiding the face at the end of a clip costs more than hiding it at the start. Question F1 is 0.622 with the full face and 0.595 with none.

| Hidden window | At the start | At the end |
| --- | --- | --- |
| 0.5 s | 0.620 | 0.601 |
| 1.1 s | 0.619 | 0.589 |

### Time shifts

Shifting the face removes some frames, so each shift is compared with a control that removes the same content without shifting.

| Face shift (frames at 30 fps) | Question F1, shifted | Question F1, matched control | Difference | Seeds lower |
| --- | --- | --- | --- | --- |
| 32 earlier | 0.603 | 0.619 | -0.016 | 3 of 3 |
| 16 earlier | 0.617 | 0.620 | -0.003 | 3 of 3 |
| 16 later | 0.597 | 0.601 | -0.004 | 2 of 3 |
| 32 later | 0.577 | 0.589 | -0.012 | 3 of 3 |

![Timing and time-window ablation](timing_and_window_ablation.png)

### Where the face supports the question mark

A 0.53 s window of face input was hidden at successive positions in all 553 questions. The drop in log-probability of the question mark was near zero in the first 40% of a clip. It peaked in the final tenth at about 0.045 (95% interval about 0.03 to 0.06), a small effect.

The question mark is generated last, so this shows where the model uses the face. It does not show where the signer marks the question.

![Face support for the question mark by position](question_occlusion_by_position.png)

## Feature groups and individual clips

Removing any facial feature group lowered question F1 in all three seeds, but the ranking of groups is not reliable. Groups were removed at test time without retraining.

| Removed | Question F1 | Negation F1 | BLEU-4 |
| --- | --- | --- | --- |
| Nothing | 0.622 | 0.638 | 18.20 |
| Eyes (6 values) | 0.602 | 0.647 | 18.20 |
| Mouth and jaw (10 values) | 0.607 | 0.635 | 18.06 |
| Head pose and motion (6 values) | 0.609 | 0.634 | 18.22 |
| Eyebrows (7 values) | 0.613 | 0.640 | 18.10 |
| Whole face | 0.595 | 0.646 | 18.21 |

Only 5 of 15 exact McNemar tests (5 removals × 3 seeds) reached p < 0.05. One survived Bonferroni correction: head features, seed 2. The eye features gave the largest average drop, at least 0.012 in every seed.

![Feature-group ablation](feature_group_ablation.png)

### Where the face helps or hurts

Most clips do not change consistently. A clip counts as helped or hurt when question-marker correctness, with the face against without it, differs by a net of at least two seeds.

| Clips | Helped | Hurt | Same or mixed |
| --- | --- | --- | --- |
| Questions (553) | 23 | 5 | 525 |
| Other sentences (1,826) | 12 | 9 | 1,805 |
| All (2,379) | 35 | 14 | 2,330 |

Mean chrF2 change was 0.18 for questions and -0.07 for other sentences, with a median of zero. Example clips: helped SXPAKOKS221013820 and SXPAKOKS220949920; hurt SXPAKOKS220818040 and SXPAKOKS220940930.

## Cross-attention and gate (comparison model)

Hand-to-face cross-attention collapsed onto a single time step, so it cannot be read as alignment. This model is a comparison model, not the final one.

| Direction (2,379 clips) | Mean peak weight | Queries sharing a clip's most common step | Most common step |
| --- | --- | --- | --- |
| Hand to face | 0.995 | 100% | Step 13 (about 1.73 to 1.87 s) in 98.9% of clips |
| Face to hand | 0.297 | 51% | Step 2 or 1 in 37% of clips |

Steps are counted from 0 and cover 4 frames each. In the hand-to-face direction, every hand step in a clip takes essentially the same attended face information. That step also carries context from the whole clip, so it does not mean the face at 1.8 s is special. The cause of the fixed position was not tested.

The gate weight on the face-side stream averaged 0.07 in the middle of clips, 0.11 in the first tenth and 0.12 in the last tenth. That stream already includes attended hand context, so the weight is not a pure measure of face use.

![Cross-attention heatmap, comparison model](attention_SXPAKOKS220816640.png)

## Figures for slides

| Figure file | Slide message |
| --- | --- |
| [test_scores.png](../test_scores.png) | Overall scores with and without the face |
| [timing_and_window_ablation.png](timing_and_window_ablation.png) | Timing matters a little; the end of the clip matters more |
| [question_occlusion_by_position.png](question_occlusion_by_position.png) | The model uses the face mainly near the end of a question |
| [timeline_SXPAKOKS220816640.png](timeline_SXPAKOKS220816640.png) | Selected example: support rises as brow raise and jaw opening increase |
| [timeline_SXPAKOKS220993810.png](timeline_SXPAKOKS220993810.png) | Selected example: strongest end-of-clip support |
| [feature_group_ablation.png](feature_group_ablation.png) | Question marking draws on several facial cues |
| [attention_SXPAKOKS220816640.png](attention_SXPAKOKS220816640.png) | Comparison model: attention collapsed onto one step |
| [signer_probe.png](../signer_probe.png) | Face features still identify the signer |

`time_shift.png` is left off this list: its edge control removes different frames from the shift beside it.

## Limitations

- All test clips come from one signer, so results may not carry over to other signers.
- Three seeds give limited power, and many differences are close to seed-to-seed variation.
- Test-time removal gives the model inputs it may handle differently from a retrained model.
- Timeline clips were selected from cases where the face helped; co-occurring movements do not prove cause.
- Signer identity remains recoverable: a linear probe reached 0.715 accuracy on the final face encoder (chance 0.125).
