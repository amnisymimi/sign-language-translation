# Week 1 — Literature Review & Baseline Architecture Proposal (KSL Translation)

**Issue:** [Week 1][Person 3] Literature Review + Baseline Design

**Status:** Proposed design. Dataset chosen (NIKL); no features extracted, no model trained, no results yet.

---

## 1. Summary

We will first train a **hand-only** model that translates a Korean Sign Language (KSL) clip into a Korean sentence, then test whether adding **facial information**, and its **timing relative to the hands**, improves translation.

| Item | Decision |
|---|---|
| Dataset | NIKL Korean–KSL corpus (2,905 clips in our list) |
| Baseline input | Both hands only: 42 provided keypoints × (x, y, confidence) = 126 values per frame |
| Baseline model | Linear projection → GRU encoder → Bahdanau attention → GRU decoder → Korean sentence |
| Supervision | Korean sentence pairs (gloss-free). Auxiliary CTC on NIKL glosses is a separately labelled extension |
| Metrics | Corpus BLEU-4 and chrF2 (sacreBLEU); gloss WER only for a model with a gloss head |
| Split | Grouped by signer (`sl_speaker_id`) where possible; checked for repeated sentences |

Research questions:

1. What translation performance can a hand-only model achieve on NIKL?
2. Does adding facial information improve translation under matched conditions?
3. Is the multimodal model sensitive to the relative timing of hand and face streams?

---

## 2. Dataset: NIKL Korean Sign Language corpus

Facts below come from one sample clip (`SXPAKOKS220760950`) and the clip list. Corpus-wide statistics still need a script over all JSON files (Section 8).

### 2.1 What one sample contains

| JSON field | Sample value | Use |
|---|---|---|
| `krlgg_sntenc.koreanText` | 지금부터 두 시간 안에 했으면 좋겠어요 | Translation target |
| `sign_lang_sntenc` | 지금/부터/2시간/안(안쪽)에/해결/꼭 | Gloss sequence (CTC target, gloss WER reference) |
| `sign_script` (strong / weak hand) | 6 glosses each, with start/end times in seconds | Gloss timing |
| `nms_script` | `EBf` 1.399–3.174 s, `Hno` 4.898–5.365 s; 6 other codes empty | Human-annotated non-manual signals with timing |
| `landmarks` | 195 frames × 133 points × (x, y, confidence), in pixels | Model input; no keypoint extraction needed |
| `potogrf` | 30 fps, 1920 × 1080, 6.5 s; speaker ID, age, sex, region | Signer-grouped split |
| `krlgg_sntenc` realm / theme / category | 문화 / 쇼핑 / 구어 > 무작위 구성 | Optional stratification |

The clip list contains 2,905 unique IDs (`SXPAKOKS220760950` … `SXPAKOKS221051350`).

### 2.2 Keypoint layout (COCO-WholeBody, 133 points)

| Indices | Part | Mean confidence in sample | Use |
|---|---|---|---|
| 0–12 | Upper body (shoulders 5, 6) | 0.77 | Not used in the hand-only baseline |
| 13–22 | Knees, ankles, feet | 0 (out of frame) | Drop |
| 23–90 | Face, 68 points | 0.87 | Face stream (Person 2) |
| 91–111 | Left hand, 21 points | 0.68 | Baseline input |
| 112–132 | Right hand, 21 points | 0.61; 11% of points < 0.3 | Baseline input |

In the sample, "left hand" points appear on the right side of the image, i.e. the signer's own left. The `hand_pos` field (values such as `[6, 4]`) is not yet understood; check the NIKL annotation guide before using it.

### 2.3 What this changes from the task reports

- **Gloss annotations exist**, so gloss WER and an optional CTC head become applicable (previously marked "only if available").
- **Keypoints are provided**, so the detector choice in Tasks 1, 4 and 6 is settled.
- **Non-manual signals are annotated by people**, which avoids the circularity warned about in Task 3 (labelling clips from facial landmarks and then testing whether the face helps). Code meanings (`EBf` ≈ eyebrow furrow, `Hno` ≈ head nod) must be confirmed in the NIKL guide.
- **Timing caution:** across three sample clips, 5 of 8 non-manual spans start at exactly the same time as a gloss (e.g. `EBf` and 혹시 both at 1.403 s). Non-manual times are often snapped to gloss boundaries, so annotated hand–face offsets are not reliable onset measurements for the timing experiment.

### 2.4 Checks from three sample clips

| Clip | Korean text | Glosses | Frames | Weak-hand track |
|---|---|---|---|---|
| …760950 | 지금부터 두 시간 안에 했으면 좋겠어요 | 지금/부터/2시간/안(안쪽)에/해결/꼭 | 195 | All 6 glosses |
| …761050 | 네 제 번호 말씀드리겠습니다 | 핸드폰/번호/말해주다 | 105 | `null` |
| …761150 | 혹시 배수 필터 쪽 열어서 그 물을 빼 보셔도 그렇던가요 | 혹시/물/배수관/수도꼭지열다/물빠져나가다/안돼 | 270 | 3 of 6 glosses |

- **Format is identical** in all three: same fields, 133 keypoints every frame, 30 fps, 1920 × 1080, similar hand confidence. The baseline design does not change.
- **Gloss source:** use `sign_lang_sntenc` (split on `/`) for CTC and WER. The weak-hand track can be `null` or partial, and strong-hand `gloss_id`s can differ from it (`시간:2시간` vs `2시간`).
- **Directional verbs:** 말해주다 is annotated with direction 1 → 2, so where the hands are in signing space carries meaning. Keep the per-video normalisation; never centre each hand per frame.
- **Free translations:** Korean references contain words that are not signed (네, 제; the question ending 그렇던가요 against the gloss 안돼). BLEU will be limited by this, which is another reason to report chrF2 and to test the face stream.
- **Same signer:** all three clips are signer `YJ`, and IDs are consecutive, so the clips may come in signer blocks. Count signers before fixing the split.
- **`Hno` meaning unconfirmed:** in clip …760950 the nose moves mostly vertically during `Hno` (29.6 px vs 3.4 px), consistent with a nod; in the other clips the movement has no clear direction. Confirm `Hno` and `Tbt` in the NIKL guide.

---

## 3. Literature review

### 3.1 CNN, RNN/LSTM and Transformer approaches ([Task 1](task_1_report.md))

| Paper | Model | Task | Key result / lesson |
|---|---|---|---|
| Cui et al. (2017) | CNN + temporal conv + BLSTM + CTC, staged training | Recognition (gloss) | Test WER 46.9 → 38.7 on PHOENIX-2014 via staged optimisation; learns from ordered glosses without timings |
| Camgoz et al. (2018) | CNN + attention RNN encoder–decoder | Translation | Test BLEU-4: Sign2Text 9.58, Sign2Gloss2Text 18.13, Gloss2Text 19.26 — gloss representations helped strongly |
| Ko et al. (2019) | OpenPose keypoints → GRU seq2seq / Transformer | KSL translation (KETI) | Keypoints work for KSL; restricted 105-sentence emergency domain, so scores do not transfer |
| Camgoz et al. (2020) | Transformer + auxiliary CTC | Joint recognition + translation | Video-to-text test BLEU-4 9.58 → 21.80; 24.54 is the separate Gloss2Text result |

**Takeaways:** recognition and translation are different tasks; temporal modelling matters; keypoints are viable for KSL; joint CTC helps when glosses exist (NIKL has them).

### 3.2 Multimodal architectures ([Task 2](task2_report.md))

| Paper | Streams | Fusion | Lesson |
|---|---|---|---|
| Multi-channel Transformers (Camgoz et al., 2020) | Hand, mouthing, pose | Within- and cross-channel attention; averaged decoder attention | Hand+mouthing beats hand-only (mean test BLEU-4 17.76 vs 16.02 with anchoring); naive early fusion of all three can be worse (15.19) |
| TwoStream (Chen et al., 2022) | RGB + keypoint heatmaps | Lateral connections, joint head, mBART | Adding mouth and face landmarks lowered recognition WER (36.88 → 27.19) |
| Cross-Attention Influence Model (Chaudhary et al., 2024) | Manual + face | Parallel decoder cross-attention | Closest to our plan; manual-only 9.82 vs manual+face 9.87 BLEU-4 — small gain; attention ≠ causal influence |
| STMC (Zhou et al., 2020) | Full frame, hands, face, pose | Intra-/inter-cue temporal paths + CTC | Keeping cue-specific paths helps (test WER 25.5 → 20.7); recognition only |

**Takeaway:** separate hand/face streams with cross-attention already exist, so our contribution must be the **controlled KSL study of specific non-manual signals and hand–face timing**, not the architecture itself.

### 3.3 Limitations of manual-only translation ([Task 3](task3_report.md))

- **KSL evidence (Lee & Choi, 2025):** eye contact, eyebrow movement and eye configuration are associated with prominence/focus in six Deaf KSL signers; boundary effects were weaker.
- **KSL discourse (Lee, Dai & Jhang, 2025):** gaze, face and posture contribute interactive meaning (stance, engagement) in qualitative analysis.
- **Neural evidence:** non-hand channels carry predictive information, but gains depend on representation, fusion and capacity (Camgoz 2020; Chaudhary 2024).
- **Evaluation gap:** plain Korean references may not encode focus or stance, so BLEU/chrF can miss what the face adds.

**Defensible claim:** hand-only input may omit information relevant to some translations; we test this rather than assume it.

---

## 4. Hand-only baseline ([Task 4](task4_report.md))

### 4.1 Architecture

```mermaid
flowchart TD
    A["NIKL JSON landmarks<br/>133 points × (x, y, conf)"] --> B["Select hands<br/>indices 91–132 (42 points)"]
    B --> C["Normalise per video<br/>divide x, y by 1920; keep trajectories"]
    C --> D["Frame vector: 42 × (x, y, conf) = 126<br/>mask = conf < 0.3"]
    D --> E["Linear 126 → 128 + ReLU"]
    E --> F["GRU encoder, hidden 256"]
    F --> G["Bahdanau attention<br/>(padding-masked)"]
    G --> H["GRU decoder, hidden 256"]
    H --> I["Korean sentence"]
    F -. "extension (labelled separately)" .-> J["CTC gloss head<br/>NIKL glosses"]
    K["Face stream, points 23–90<br/>(Person 2, Week 3–4)"] -. "not in baseline" .-> G
```

### 4.2 Configuration

| Component | Starting choice | Note |
|---|---|---|
| Input | 42 hand points × (x, y, confidence) = 126 per frame | Strictly hand-only: no face, shoulder or body points enter the model |
| Missing points | Confidence < 0.3 → missing; interpolate gaps ≤ 5 frames; otherwise neutral value + mask | Detection mask kept separate from padding mask |
| Normalisation | One fixed transform per video (divide by larger frame side, 1920) | Preserves wrist trajectories and inter-hand distance |
| Sampling | Deterministic, order-preserving; length chosen from training statistics | Same timeline later shared with the face stream |
| Projection | Linear 126 → 128, ReLU | |
| Encoder | 1-layer unidirectional GRU, hidden 256 | Bidirectional GRU / Transformer are later comparisons |
| Attention | Bahdanau additive, padding-masked | |
| Decoder | 1-layer GRU, hidden 256, target embedding 128 | |
| Dropout | 0.2 (explicit layers; built-in GRU dropout does nothing for 1 layer) | |
| Tokeniser | Small subword vocabulary fitted on training sentences only | |
| Loss | Token cross-entropy, padding excluded; teacher forcing | |
| Decoding | Greedy for the first baseline | Beam search tuned on validation only, later |

**Known limitation:** hand coordinates alone do not encode hand-to-face/body location explicitly, which matters for some signs.

---

## 5. Evaluation metrics ([Task 5](task5_report.md))

| Metric | Use | Setting to record |
|---|---|---|
| **Corpus BLEU-4** | Main sentence translation score | sacreBLEU, `tokenize=ko-mecab`; save the full signature |
| **chrF2** | Main complementary score | sacreBLEU defaults: char order 6, β = 2, no whitespace; β = 1 only as a labelled secondary score |
| ROUGE-L (optional) | Comparison with SLT papers | Implementation + version |
| **Gloss WER** | Only for models with a CTC gloss head | Corpus-level: total edits ÷ total reference glosses |
| Qualitative review | Negation, quantities, missing entities, non-manual cases | Fixed sample and rubric |

Rules: score detokenised outputs; identical sample IDs, references and decoding for every compared model; keep empty predictions; no score is an "accuracy percentage".

chrF2 (β = 2) is used as the main chrF because it has been the standard default since Popović's 2017 follow-up and is sacreBLEU's default, which keeps our numbers comparable with other work.

---

## 6. Training and evaluation strategy ([Task 6](task6_report.md))

### 6.1 Data split

- Split by **signer** (`sl_speaker_id`) if there are enough signers; otherwise document a grouped split.
- If the same sentence is signed by several people, also check sentence overlap between train and test.
- Fit the tokeniser and any statistics on training data only; validation for selection; test used once at the end.

### 6.2 Training settings

| Item | Starting choice |
|---|---|
| Optimiser | Adam, learning rate 0.001 |
| Batch size | 16 (adjust to length and memory) |
| Gradient clipping | Global norm 1.0 |
| Epochs | Up to 50, early stopping |
| Checkpoint rule | Validation corpus BLEU-4 (chrF2 monitored) |
| LR schedule | Reduce on plateau, with patience shorter than the early-stopping patience |
| Seeds | 3 per final configuration; report mean ± std |

### 6.3 Sanity checks before full training

1. Spot-check video ↔ sentence pairing.
2. Plot a few hand trajectories and masks.
3. Overfit a tiny training subset with free generation.
4. Run the scorer on identical and clearly different sentence pairs.

---

## 7. Planned experiments

| Order | Experiment | Question |
|---|---|---|
| 1 | Hand-only GRU baseline | Does the pipeline learn and generalise? |
| 2 | Normalisation / sampling ablations | Which preprocessing helps? |
| 3 | + CTC gloss head (`sign_lang_sntenc` glosses) | Does gloss supervision help? Report WER separately |
| 4 | Hand + face, early fusion | Does the face add information? |
| 5 | Separate streams + cross-attention | Does structured interaction beat simple fusion? |
| 6 | Shifted face stream (fixed trained model) | Is translation sensitive to hand–face timing? |
| Optional | Hand-only Transformer | Architecture comparison |

Change one factor at a time and keep splits, references, scorer and decoding fixed. Also report results on the subset of clips with NIKL non-manual annotations (e.g. clips with `EBf`, `Hno` or `Hs`).

---

## 8. Open items

- [ ] Script over all 2,905 JSONs: unique sentences, signer count, clip lengths, gloss vocabulary, non-manual code frequencies.
- [ ] Confirm non-manual code meanings and `hand_pos` from the NIKL guide.
- [ ] Check whether non-manual timings are snapped to gloss boundaries.
- [ ] Fix the split and save file lists in the repo.
- [ ] Agree the feature contract with Person 1 (hands) and Person 2 (face): shared video IDs, frame indices, masks.
- [ ] GPU budget per run.

---

## 9. References

1. Camgoz, N. C., Hadfield, S., Koller, O., Ney, H., & Bowden, R. (2018). Neural Sign Language Translation. *CVPR*, 7784–7793. https://openaccess.thecvf.com/content_cvpr_2018/html/Camgoz_Neural_Sign_Language_CVPR_2018_paper.html
2. Ko, S.-K., Kim, C. J., Jung, H., & Cho, C. (2019). Neural Sign Language Translation based on Human Keypoint Estimation. arXiv:1811.11436. https://arxiv.org/abs/1811.11436
3. Camgoz, N. C., Koller, O., Hadfield, S., & Bowden, R. (2020). Sign Language Transformers: Joint End-to-end Sign Language Recognition and Translation. *CVPR*. https://arxiv.org/abs/2003.13830
4. Cui, R., Liu, H., & Zhang, C. (2017). Recurrent Convolutional Neural Networks for Continuous Sign Language Recognition by Staged Optimization. *CVPR*, 7361–7369. https://openaccess.thecvf.com/content_cvpr_2017/html/Cui_Recurrent_Convolutional_Neural_CVPR_2017_paper.html
5. Camgoz, N. C., Koller, O., Hadfield, S., & Bowden, R. (2020). Multi-channel Transformers for Multi-articulatory Sign Language Translation. arXiv:2009.00299. https://arxiv.org/abs/2009.00299
6. Chen, Y., Zuo, R., Wei, F., Wu, Y., Liu, S., & Mak, B. (2022). Two-Stream Network for Sign Language Recognition and Translation. *NeurIPS*. https://arxiv.org/abs/2211.01367
7. Chaudhary, L., Xu, F., & Nwogu, I. (2024). Cross-Attention Based Influence Model for Manual and Nonmanual Sign Language Analysis. arXiv:2409.08162. https://arxiv.org/abs/2409.08162
8. Zhou, H., Zhou, W., Zhou, Y., & Li, H. (2020). Spatial-Temporal Multi-Cue Network for Continuous Sign Language Recognition. *AAAI*. https://arxiv.org/abs/2002.03187
9. Lee, J., & Choi, Y. (2025). Visual prosody in Korean Sign Language: (non)manual cues for boundary and prominence. *Frontiers in Psychology, 16*, 1601842. https://doi.org/10.3389/fpsyg.2025.1601842
10. Lee, S., Dai, Z., & Jhang, S.-E. (2025). Visual Grammar as a Theoretical Framework for Sign Language Analysis: A Multimodal Study of Korean Sign Language. *Sign Languages and Linguistics Convergence Research, 2*(2), 137–162.
11. Kim, Y., Kwak, M., Lee, D., Kim, Y., & Baek, H. (2022). Keypoint based Sign Language Translation without Glosses. arXiv:2204.10511. https://arxiv.org/abs/2204.10511
12. Popović, M. (2015). chrF: character n-gram F-score for automatic MT evaluation. *WMT*, 392–395. https://aclanthology.org/W15-3049/
13. Papineni, K., Roukos, S., Ward, T., & Zhu, W.-J. (2002). BLEU: a Method for Automatic Evaluation of Machine Translation. *ACL*, 311–318. https://aclanthology.org/P02-1040/
14. Post, M. (2018). A Call for Clarity in Reporting BLEU Scores. *WMT*, 186–191. https://aclanthology.org/W18-6319/
15. Zhou, B., et al. (2023). Gloss-free Sign Language Translation: Improving from Visual-Language Pretraining. *ICCV*. https://arxiv.org/abs/2307.14768
16. Chen, Y., Wei, F., Sun, X., Wu, Z., & Lin, S. (2022). A Simple Multi-Modality Transfer Learning Baseline for Sign Language Translation. *CVPR*. https://arxiv.org/abs/2203.04287
