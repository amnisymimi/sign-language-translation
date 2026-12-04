# Our contribution compared with previous research

**Project:** Korean Sign Language (KSL) → Korean translation from hand and face keypoints (NIKL Sign Language Parallel Corpus 2022, 22,194 clips, 8 signers; test signer never seen in training).

**Question we answer:** does the signer's face help sign language translation, and if so, where and why so little?

**Short answer:** for a new signer, the face does **not** raise overall translation quality, because with only 5 training signers the face features mostly encode **who** is signing. With a simple fix the harm disappears, and the face then gives a **small, measurable gain in question marking**, located at the **end of the sentence** and broken by a **1 s delay** of the face.

---

## 1. Previous research we build on

| Work | Sign language / data | What it did | What it left open (for our question) |
|---|---|---|---|
| Ko et al. (2019) | KSL, KETI emergency-domain corpus | Translation from face, hand and body keypoints | Doesn't isolate what the face contributes, or hand–face timing |
| Lee & Choi (2025) | KSL (6 Deaf signers, linguistic study) | Shows eyes, eyebrows and head mark prominence / focus in KSL | No translation model; whether a model can use these cues |
| Jeong et al. (2026) | KSL | Sign **recognition** with data augmentation, plus sentence generation | Face as a separate stream; test on new signers |
| Zhou et al. (2020), STMC | German SL (PHOENIX-2014T) | Multi-cue model (hands, face, body) | Whether the face helps for **unseen** signers; what the face actually carries |
| Camgoz et al. (2020), Multi-channel Transformers | German SL (PHOENIX-2014T) | Separate channels for hands, face, body | Same as above |
| Chaudhary, Xu & Nwogu (2024) | ASL | Cross-attention between manual and non-manual streams | What the face stream encodes (grammar vs identity) |
| Pham & Avramidis (2025) | Sign language recognition | Compares eyes, mouth and full face; facial features help recognition | Translation; unseen signers |
| **Thomas, Fish & Bowden (2025), SignBind-LLM** | ASL / BSL (How2Sign, BOBSL) | Fuses hand, fingerspelling and lip-reading experts; **shifted streams by ±5 / ±10 frames** | Shift as an ablation only; no control for frames lost at the edges; no per-phenomenon analysis |
| **Sazonov, Gurbuz & Malaia (2026), "Lost in Expression"** | Saudi SL (Isharah-1000, 18 signers) | Signer-independent split; attribution shows the face acts as a **signer-identification cue** | No face removal, no measurement of identity, no fix |
| **Karabüklü et al. (2026), ASL Minimal Translation Pairs** | ASL (ASLLRP, 1,275 videos) | Minimal pairs for 9 grammatical phenomena; masks face / hands / body | Model **ignores** the face for questions (near 4% on polar questions vs statements); not KSL; no identity analysis |

The first seven rows are from our Week 1 literature review (`docs/week1/`). The last three are the closest recent work, found in Week 5.

---

## 2. Our contributions

Each contribution says what earlier work found, what we added, our evidence, and how new it is.

### C1. A controlled test of the face for **unseen** KSL signers

| | |
|---|---|
| **Earlier work** | Multimodal models (STMC, Multi-channel Transformers, Pham & Avramidis) report that adding face channels improves scores, mostly on test sets whose signers also appear in training. |
| **What we did** | Same encoder, decoder and training for hands-only and hands + face; 3 seeds each; test signer never seen; test set used once; **same model with the face removed at test time** as a control; paired bootstrap and Welch's t. |
| **Result** | Test BLEU-4 **18.20 ± 0.26** (hands + face) vs **18.05 ± 0.27** (hands only), t = 0.70; removing the face from the trained model: 18.21 (no change). |
| **Novelty** | **New for KSL** in the work we found. The method (face-removal control, seeds, significance) is stricter than the single comparisons in earlier multimodal papers. |

### C2. **Measuring** that face features encode signer identity, and reducing it

| | |
|---|---|
| **Earlier work** | Sazonov et al. (2026) *inferred* from attribution maps that the face acts as a signer-identification cue in Saudi SL. They did not measure it or fix it. |
| **What we did** | (a) Showed naive face fusion makes translation **worse** for new signers (Week 4). (b) A fix: per-clip face normalisation + face dropout 0.5. (c) A **signer-identity probe**: a linear classifier names the signer from features or trained encoders (8 signers, chance 12.5%, cross-validation grouped by sentence). |
| **Result** | Raw face **99.8%** · face encoder without fix **92.6%** · with fix **71.5%** · hand encoder **32.8%**. The fix removed the harm to translation (dev CE ties hands-only) and cut learned identity by ≈ 21 points, but didn't remove it. |
| **Novelty** | **Extends** Sazonov et al.: same phenomenon in a second sign language, now **measured directly** at input and encoder level, with a fix that is tested. |

### C3. Where the face helps: **question marking**

| | |
|---|---|
| **Earlier work** | Karabüklü et al. (2026): an ASL model barely uses the face for grammar; polar-question accuracy near 4% and unaffected by face masking. Our Week 1 review: BLEU can't show non-manual meaning. |
| **What we did** | Question and negation markers in the output (precision / recall / F1), exact McNemar test per seed, face-removed control. |
| **Result** | Question F1 **0.622** (face) vs **0.595** (same model, face removed) vs **0.584** (hands only); lower without the face in all 3 seeds, significant in 1 (p = 0.004). Negation: no effect (it has its own hand signs in this data). |
| **Novelty** | **Different result from Karabüklü et al.:** in our KSL model the face *does* carry question information, though weakly. The methods differ (they score minimal pairs; we score the model's own outputs), so this is a contrast, not a direct replication. |

### C4. Hand–face **timing**: where the cue is, and how much misalignment the model tolerates

| | |
|---|---|
| **Earlier work** | SignBind-LLM (2025, ASL): shifting the face stream later hurt most, a small earlier shift helped slightly. No control for lost frames, no breakdown by phenomenon. |
| **What we did** | Face shifted ±4 … ±32 frames (±133 ms … ±1.07 s) at test time, 3 seeds; **edge controls** that hide the same frames without moving them; question F1 as the measure. |
| **Result** | Shifts up to ±267 ms: no effect. Hiding the **last** 1 s of face = removing the whole face (0.589 vs 0.595); hiding the **first** 1 s: no effect (0.619). Face **1 s late**: 0.577, worse than no face. Late hurts more than early (same direction as SignBind-LLM). |
| **Novelty** | **New for KSL**, and adds the edge control and the finding that the question cue sits at the **end of the sentence**. |

### C5. Evaluation practice: dev results can overstate the face

| | |
|---|---|
| **What we found** | On dev (Week 4), removing the face cost −0.36 BLEU-4; on test (Week 5) it cost nothing (+0.01). The final model was chosen from 8 designs on dev, so part of its dev advantage was selection luck. |
| **Why it matters** | Single-run, dev-only multimodal comparisons can overstate how much the face helps. Keeping the test set untouched until the end showed this. |
| **Novelty** | A methodological point, not a new method. |

---

## 3. Side by side with the three closest papers

| | SignBind-LLM (2025) | Sazonov et al. (2026) | Karabüklü et al. (2026) | **Ours (2026)** |
|---|---|---|---|---|
| Sign language | ASL, BSL | Saudi SL | ASL | **KSL** |
| Task | Translation | Recognition + translation | Translation (analysis) | **Translation** |
| Test signers unseen | not the focus | yes | not the focus | **yes** |
| Face removed at test (same model) | – | – | yes | **yes** |
| Seeds + significance tests | – | – | – | **3 seeds, bootstrap, Welch t, McNemar** |
| Signer identity | – | inferred (attribution) | – | **measured (probe) + fix** |
| Question / negation analysis | – | – | yes (minimal pairs) | **yes (output markers)** |
| Face helps questions? | – | – | no (declarative bias) | **yes, small** |
| Time shift of the face | yes (±5 / ±10 frames) | – | – | **yes (±4 … ±32) + edge control** |
| Where the face cue sits | – | – | – | **last ≈ 1 s of the sentence** |

"–" = not reported in the paper, as far as we found.

---

## 4. What is NOT new

- **The architecture.** CTC-pretrained hand encoder, Transformer decoder, concatenation and cross-attention fusion all exist in earlier work. Our only design addition is the training fix (per-clip face normalisation + face dropout).
- **The idea of each analysis.** Time shifts (SignBind-LLM), the identity problem (Sazonov et al.) and targeted grammar tests (Karabüklü et al.) were each done before, for other sign languages. Our contribution is doing them **together, for KSL, with controls**.
- **Scores.** Our BLEU-4 (18.2) can't be compared with published numbers: different language, data, and test conditions.

---

## 5. Limits of our evidence

| Limit | Effect on the claims |
|---|---|
| 5 training signers, 1 test signer | Results show transfer to one new person; another signer may differ |
| 3 seeds per model | Only differences above ≈ 0.6 BLEU-4 are detectable; the question effect is significant in 1 of 3 seeds |
| Question = `?` in the Korean reference | NIKL doesn't always write `?`; questions without it are missed |
| Timing test at test time only | A model trained with shifted faces could behave differently |
| "Signer" in the probe includes the recording setup | Person and camera/session can't be separated |
| Related work found by targeted search | Not a full systematic review; "new" means "in the work we found" |

---

## 6. How to say it (presentation / report)

> Recent studies on ASL and Saudi Sign Language suggest that translation models use the face mainly to recognise *who* is signing, and that standard metrics miss non-manual grammar. We tested this for Korean Sign Language on signers the model had never seen.
>
> We **measured** the identity problem: raw face features name the signer 99.8% of the time. A simple fix (per-clip face normalisation and face dropout) reduced what the model learns about identity (93% → 72%) and removed the harm to translation, but the face still gave no overall BLEU gain.
>
> The face's real contribution is **question marking** (F1 0.58 → 0.62), which BLEU can't show. That cue sits in the **last second of the sentence**: small timing errors don't affect it, but a face that is 1 s late is worse than no face at all.

**If asked "is this new?":** "Each idea was studied separately for other sign languages. To our knowledge, we are the first to combine them for KSL with face-removal controls, a direct measurement of signer identity and a tested fix. Unlike the 2026 ASL study, we find that the face does carry some question information."

---

## References

1. Ko, S.-K., Kim, C. J., Jung, H., & Cho, C. (2019). Neural Sign Language Translation based on Human Keypoint Estimation. arXiv:1811.11436.
2. Lee, J., & Choi, Y. (2025). Visual prosody in Korean Sign Language: (non)manual cues for boundary and prominence. *Frontiers in Psychology, 16*, 1601842.
3. Jeong, S.-Y., Jeong, H.-Y., & Ihm, S.-Y. (2026). Korean sign language recognition and sentence generation through data augmentation. *Computers, Materials & Continua, 87*(2).
4. Zhou, H., Zhou, W., Zhou, Y., & Li, H. (2020). Spatial-Temporal Multi-Cue Network for Continuous Sign Language Recognition. *AAAI*.
5. Camgoz, N. C., Koller, O., Hadfield, S., & Bowden, R. (2020). Multi-channel Transformers for Multi-articulatory Sign Language Translation. arXiv:2009.00299.
6. Chaudhary, L., Xu, F., & Nwogu, I. (2024). Cross-Attention Based Influence Model for Manual and Nonmanual Sign Language Analysis. arXiv:2409.08162.
7. Pham, D. N., & Avramidis, E. (2025). The importance of facial features in vision-based sign language recognition: Eyes, mouth or full face? *Adjunct Proc. 25th ACM Int. Conf. on Intelligent Virtual Agents*, 1–7.
8. Thomas, M., Fish, E., & Bowden, R. (2025). SignBind-LLM: Multi-Stage Modality Fusion for Sign Language Translation. arXiv:2509.00030.
9. Sazonov, D., Gurbuz, S. Z., & Malaia, E. (2026). Lost in Expression: Diagnosing Systemic Challenges with Non-Manual Generalization in Sign Language Understanding Tasks. *Proc. 12th Workshop on the Representation and Processing of Sign Languages (LREC)*, 438–449.
10. Karabüklü, S., Misra, K., Gueuwou, S., Brentari, D., Shakhnarovich, G., & Livescu, K. (2026). Targeted Linguistic Analysis of Sign Language Models with Minimal Translation Pairs. arXiv:2604.27232.

Our results: `docs/week5/week5_summary.md`, `results/final/`.
