# Week 1 — Literature Review & Baseline Design (KSL Translation)
**Task 3: Identify limitations of manual-only translation.**

### What Can Be Applied to Our Project?

This paper provides a linguistic framework for considering information that a manual-only translation system may omit. At this Week 1 stage, the following are possible applications, not completed implementations.

#### 1. Consider Meaning Beyond Individual Signs

The paper distinguishes three overlapping aspects of meaning:

| Aspect | Question for our project |
|---|---|
| Representational | Does the translation preserve the actions, entities, and circumstances expressed? |
| Interactive | Does it preserve relevant emphasis, stance, or viewer-directed meaning? |
| Compositional | Does it preserve relationships and organization across the utterance? |

These categories could guide qualitative error analysis. They are not separate model outputs or automatic evaluation metrics unless we develop and validate suitable annotations.

#### 2. Include Facial Information for a Specific Reason

Rather than adding facial features simply because they are available, we could select signals related to a defined research question.

Possible candidates include:

- Eyebrow movement and eye opening.
- Head orientation and movement.
- Mouth configuration.
- Gaze-related information, if it can be estimated reliably.

The paper motivates considering these resources in context. It does not establish fixed rules such as “raised eyebrows always indicate a question.”

A geometric measurement is also not a grammatical label: eyebrow height alone cannot establish focus or stance.

#### 3. Preserve Coordination Across Time

The paper uses ELAN to examine manual and non-manual activity on a shared timeline.

We could follow this principle by retaining:

- Video IDs and frame indices or timestamps.
- Separate hand and facial feature sequences.
- Validity masks for missing detections.
- The timing relationship between the original streams.

Preserving this relationship does not mean forcing related hand and facial events to occur simultaneously. Facial activity may begin before a manual sign or continue across several signs.

#### 4. Create a Small Annotated Analysis Subset

If qualified KSL assistance is available, we could annotate a small subset using separate tiers:

| Annotation tier | Possible content |
|---|---|
| Manual activity | Sign identity and relevant movement intervals |
| Non-manual activity | Observable eyebrow, eye, mouth, or head behaviour |
| Discourse interpretation | Independently reviewed focus, emphasis, or stance |
| Translation | Reference Korean sentence and any relevant interpretive notes |

Keep observable behaviour separate from its interpretation. For example, annotate an eyebrow movement first; do not automatically label it “focus” without considering the discourse.

This would support careful analysis without requiring full linguistic annotation of the entire training corpus.

#### 5. Compare Manual-Only and Multimodal Models

A possible evaluation plan is:

| Experiment | Purpose |
|---|---|
| Manual-only temporal baseline | Establish performance without facial observations |
| Manual + facial information | Test whether selected non-manual features help |
| Facial masking or removal | Examine dependence on facial observations |
| Temporally shifted facial input | Test sensitivity to relative hand–face timing |

These experiments are our proposed extensions. The paper itself does not train or compare translation models.

Use consistent data splits and training settings, and control for model size, missing detections, and artifacts introduced by masking or shifting.

#### 6. Evaluate What Ordinary Text Metrics May Miss

A translation may preserve lexical content while losing a subtle emphasis or stance distinction. If the reference Korean sentence does not express that distinction, BLEU may not detect the loss.

If such distinctions are central to our project, we could supplement translation metrics with:

- Qualitative analysis of selected errors.
- Qualified KSL assessment.
- A separately annotated focus-sensitive evaluation subset.

These additional assessments require clear criteria. We should not claim that a model preserves discourse meaning solely because its attention map highlights a face region.

#### 7. Use the Paper as Motivation, Not Proof of Model Superiority

The study is a small qualitative analysis of selected KSL excerpts. It supports investigating multimodal meaning but does not prove that adding facial features will improve our translation scores.

A suitable project hypothesis is:

> Manual-only representations may omit non-manual information relevant to KSL discourse. We will investigate whether selected facial signals and their relative timing improve translation or performance on specifically annotated examples.

#### Main Application

The most useful contribution is a framework for asking what information our translation preserves or loses. We can use it to guide feature selection, time-aligned annotation, and qualitative evaluation alongside controlled manual-only and multimodal experiments.

---
## Paper 01 — Visual prosody in Korean Sign Language: (non)manual cues for boundary and prominence

- **Article:** https://doi.org/10.3389/fpsyg.2025.1601842
- **Reference:** Lee, J., & Choi, Y. (2025). Visual prosody in Korean Sign Language: (non)manual cues for boundary and prominence. *Frontiers in Psychology, 16*, 1601842. https://doi.org/10.3389/fpsyg.2025.1601842

### 1. Why This Paper Matters for Task 3

This paper provides KSL-specific linguistic evidence that facial, gaze, and head signals participate in prosodic marking, particularly prominence or focus.

A translation system that represents only the hands may therefore omit observable information associated with how a signer highlights an element of an utterance.

**Evidence boundary:** The study does not train a translation model or compare manual-only and multimodal translation scores. It motivates our design and evaluation questions; it does not establish a numerical translation improvement from adding face features.

### 2. Key Concepts

| Term | Meaning in this review |
|---|---|
| Manual cues | Information expressed through hand configuration and movement, including timing and duration |
| Non-manual cues | Signals involving facial expression, eyes, gaze, head, mouth, and other non-hand articulators |
| Visual prosody | Visual organization comparable in function to rhythm, stress, and intonation, without assuming identical physical mechanisms |
| Prominence / focus | Highlighting an element as especially relevant or contrastive in context |
| Accentual Phrase (AP) | The prosodic grouping used in the study’s analysis |
| AP-initial versus AP-medial | Target signs occurring at the beginning versus within that grouping |

An AP boundary is not automatically a sentence boundary. Prosodic prominence is also not equivalent to a lexical sign’s identity.

### 3. Research Questions

The authors investigate whether manual and non-manual features are associated with:

1. Prominence: focused versus unfocused target signs.
2. Prosodic position: AP-initial versus AP-medial target signs.
3. Interactions between prominence and position.

A central question is whether non-manual cues primarily mark prominence rather than AP position in the elicited KSL material.

### 4. Method: What Did the Authors Do?

The study involves **six adult Deaf KSL signers** in a controlled card-arrangement task. Four minimal pairs of lexical signs were selected to control contrasts in location, movement, orientation, or handshape.

The task elicited four conditions:

| Condition | Prominence | Target position |
|---|---|---|
| AP-initial focused | Focused | Initial |
| AP-initial unfocused | Unfocused | Initial |
| AP-medial focused | Focused | Medial |
| AP-medial unfocused | Unfocused | Medial |

Manual and non-manual properties were annotated, including gaze/eye features, eyebrow movements, head behaviour, and sign-related properties. The paper describes Bayesian mixed-effects modelling with prominence and boundary position as predictors and signer as a random effect.

**This is not a CNN, RNN, or Transformer architecture paper.** Its contribution is linguistic evidence and analysis rather than a translation network.

### 5. Main Findings

#### A. Non-Manual Features Were Associated with Focus

The paper reports more frequent prominence-related cues in focused conditions, including eye contact, eyebrow movements, and eye configurations. The detailed results also report effects for head-down and left-leaning behaviour.

Examples of reported prominence associations in Table 4 include:

| Feature | Reported p-value |
|---|---:|
| Eye contact | 0.001 |
| Furrowed eyebrows | 0.001 |
| Raised eyebrows | < 0.001 |
| Wide eyes | < 0.001 |
| Squinted eyes | 0.003 |
| Head down | 0.033 |

These are the paper’s reported inferential statistics, not translation scores. They do not measure the percentage contribution of a feature to meaning or establish a fixed rule for every KSL utterance.

#### B. Boundary-Position Effects Were Weaker

The abstract and detailed results emphasize relatively weak boundary-position effects compared with prominence. The listed effects in Table 5 do not reach p < 0.05; squinted eyes show a reported p-value of 0.081 with an interval spanning zero.

A careful summary is therefore:

**In this controlled sample, the evidence more consistently associates the measured cues with prominence than with AP-initial versus AP-medial position.**

Do not turn this into a general claim that KSL has no non-manual boundary cues.

#### C. Signals Can Co-Occur

The qualitative examples describe clusters of facial, gaze, and head behaviours rather than a single universal indicator. A feature’s interpretation depends on context and co-occurring signals.

A useful implication is to examine multiple non-manual signals over time rather than treating one eyebrow position as a complete grammatical label.

### 6. Reading Cautions Within the Paper

Some discussion statements describe stronger boundary effects than the abstract and detailed statistical table support. For example, the discussion describes squinted eyes as a boundary cue, while Table 5 reports p = 0.081 and an interval spanning zero for that effect.

The methods describe Bayesian mixed-effects modelling, while the tables also report Wald-style confidence intervals and p-values. The table notes’ explanation of coefficient direction deserves care as well. We should avoid independently interpreting coefficient signs without confirming the response and contrast coding.

For this review, the defensible central conclusion is the prominence-related pattern shared by the abstract and detailed results. Stronger boundary claims should be checked against the underlying analysis before being used as project premises.

### 7. Limitations of Manual-Only Translation Suggested by This Study

The following are **project implications inferred from the linguistic findings**, not translation failures measured by the authors.

| Potential limitation | Why a hand-only representation may be insufficient | Qualification |
|---|---|---|
| Loss of prominence information | Facial/gaze/head signals can help indicate which element is highlighted | Hands can also convey prominence; this study does not show that all focus information is exclusively facial |
| Incomplete representation of the signed utterance | A hand-only input excludes measured non-manual behaviours | Omission does not guarantee an incorrect sentence in every example |
| Difficulty distinguishing discourse emphasis | Similar lexical content can be delivered under different focus conditions | A paired target sentence may not explicitly encode that contrast |
| Inability to inspect non-manual contribution | The input provides no facial or head evidence for the model to use | The model may still infer some information from context, but cannot observe the omitted signal directly |
| Potentially incomplete prosodic analysis | Non-manual activity contributes to visual prosody | This paper’s evidence for AP-position effects is weaker than for prominence |

**Working conclusion:** Manual-only translation may recover lexical content while leaving some prosodic or discourse information underrepresented. Whether this affects our target translations must be evaluated on suitable KSL examples.

### 8. What Can Be Applied to Our Project?

#### A. Include Non-Manual Features as a Hypothesis to Test

Candidate signals include eyebrow configuration, eye opening, head orientation, and gaze-related information. Mouth behaviour may also be relevant in the broader literature, but this paper should not be cited as proving every mouth feature improves translation.

A landmark detector can estimate some geometry, but true eye contact or gaze is not automatically recoverable from a few facial points. Feature selection must consider what can be measured reliably in our videos.

#### B. Preserve Manual Timing Too

Manual-only should not be equated with static handshape-only. A fair baseline should retain hand movement and temporal information, since manual prosody can also involve timing and duration.

A multimodal comparison should add facial information to a competent temporal manual baseline rather than weaken the manual baseline artificially.

#### C. Design Controlled Comparisons

| Proposed condition | Question |
|---|---|
| Manual-only temporal model | What can manual information support? |
| Manual + face/head model | Does observed non-manual information improve the chosen outcome? |
| Masked or removed facial regions | Which signals appear useful under a controlled intervention? |
| Temporally shifted face/head input | Is performance sensitive to the original relative timing? |

Temporal shifts are our proposed extension. The linguistic study compares prominence and AP position; it does not report this neural-model timing experiment.

#### D. Evaluate Focus-Sensitive Cases Separately

An ideal evaluation subset would contain examples whose focus or discourse interpretation is annotated by qualified KSL users. Compare ordinary translation quality with performance on that subset.

If the dataset does not label prominence, do not automatically generate focus labels from eyebrow movement and treat them as ground truth. That would assume the relationship we intend to investigate.

#### E. Check Whether Target Text Preserves the Distinction

A signed utterance may contain a focus distinction while the dataset assigns the same plain Korean sentence to both variants. In that case, BLEU alone may not reward preservation of the distinction.

Possible additional evaluation, if suitable labels and expertise are available:

- Human assessment of meaning and prominence preservation.
- A separate focus-identification task.
- Analysis of specifically annotated contrastive examples.

These are proposed evaluations, not procedures validated by this paper for machine translation.

#### F. Avoid Fixed Cross-Language Rules

Do not assume a facial configuration has the same function in KSL as in ASL or German Sign Language. The paper specifically emphasizes language-dependent prosodic patterns.

Likewise, avoid rules such as “raised eyebrows always mean a yes/no question.” This paper investigates prominence and AP position, not a comprehensive question-type classification.

### 9. Study Limitations

- Six participants limit generalization to the wider KSL community.
- A controlled lexical/card task is narrower than unrestricted conversation or our future translation corpus.
- The study examines elicited prominence and AP-position conditions, not every grammatical role of non-manual markers.
- It reports linguistic associations rather than causal effects on a translation model.
- It does not quantify BLEU, recognition WER, or accuracy differences between manual-only and multimodal systems.
- Internal reporting differences warrant caution for strong boundary-specific claims.

### 10. How This Supports Our Research Motivation

A carefully scoped motivation is:

> KSL production evidence associates facial, gaze, and head behaviours with prosodic prominence. A hand-only input may therefore omit information relevant to discourse interpretation. We propose to test whether adding selected non-manual features, and preserving their observed timing, improves KSL translation or focus-sensitive evaluation.

This is stronger and more defensible than claiming that manual-only translation always fails or that this paper proves a particular multimodal architecture is superior.

### 11. Literature Review Summary

Lee and Choi (2025) examined manual and non-manual cues to prominence and Accentual Phrase position in a controlled study of six Deaf KSL signers. Their abstract and detailed results indicate more consistent prominence-related non-manual patterns than boundary-position effects. The study provides KSL-specific motivation for evaluating facial and head information alongside manual features, while offering no direct neural translation comparison. Our project can use it to justify a testable hypothesis about omitted prosodic information, supported by controlled multimodal and timing experiments.

---

## Paper 02 — Cross-Attention Based Influence Model for Manual and Nonmanual Sign Language Analysis

- **Paper page:** https://arxiv.org/abs/2409.08162
- **Reference for the version reviewed:** Chaudhary, L., Xu, F., & Nwogu, I. (2024). *Cross-Attention Based Influence Model for Manual and Nonmanual Sign Language Analysis*. arXiv:2409.08162v1.

**Relation to Task 2:** This paper also appears in the architecture review. Here, the emphasis is the evidence about manual-only translation and its limits, rather than a full repetition of the architecture discussion.

### 1. Purpose

The authors investigate the contribution of manual body/hand information and non-manual facial information to sign language translation. Their model maintains separate encoders and uses parallel decoder cross-attention so that the output-to-input attention maps can be inspected separately for each stream.

The paper argues that omitting non-manual information can leave important aspects of signed communication unrepresented. The numerical experiments provide a more qualified picture: facial information contains useful signal, but simply adding it does not produce a large gain in every configuration.

### 2. Brief Method Overview

**Video → body/hand and face motion features → separate Transformer encoders → parallel decoder cross-attention → concatenation and linear projection → translated text.**

The selected landmarks comprise 48 upper-body/hand points and 72 facial points. A spatial-temporal graph convolutional feature extractor, pretrained on WLASL word-level recognition, produces motion embeddings. The paper also explores rotation-matrix features (`rotmat9d`).

The decoder attends separately to manual and facial representations. Its two attention outputs are concatenated and projected before further decoding.

**Terminology:** The paper’s manual branch includes upper-body and hand information; it is not strictly a hand-only model. When adapting this comparison, we must explicitly state whether our baseline includes body or head information.

### 3. Direct Translation Evidence

Selected PHOENIX14T values from Table 1:

| Input configuration | Feature representation | Reported BLEU-4 ↑ |
|---|---|---:|
| Manual only | 3D keypoints | 9.82 |
| Non-manual only | 3D keypoints | 6.25 |
| Manual + non-manual | 3D keypoints | 9.87 |
| Manual only | rotmat9d | 7.44 |
| Manual + non-manual | 3D keypoints + rotmat9d | 11.27 |

**How to interpret these results:**

- A face-only model achieves non-zero translation performance, showing predictive signal in the facial representation under this setting.
- With 3D keypoints, adding non-manual information changes BLEU-4 from 9.82 to 9.87: a gain of only 0.05 BLEU points.
- Without uncertainty estimates for this comparison, the small difference is insufficient to establish a reliable general improvement.
- The 11.27 configuration changes the feature representation as well as using both streams. Its improvement cannot be attributed solely to adding facial information.
- Face-only performance does not prove that every facial signal is grammatical or that all its information is unavailable from manual/contextual cues.

The paper also reports 12.30 BLEU-4 for a manual-plus-non-manual rotmat9d configuration in its ASLing transfer experiment. This is a different evaluation condition and should remain separate from the PHOENIX14T results.

BLEU measures reference-text overlap, not a percentage of correctly understood meaning.

### 4. Limitations of Manual-Only Translation Motivated by the Paper

| Potential limitation | Connection to this paper | What remains unproven |
|---|---|---|
| Omitted facial observations | Manual-only input excludes the separately modelled face stream | That every example requires facial input for a correct translation |
| Incomplete access to non-manual linguistic signals | Facial motion can contain information associated with signing | Which KSL grammatical distinctions are lost and how often |
| Restricted multimodal analysis | A manual-only model cannot directly attend to facial observations | That its internal prediction is necessarily wrong |
| Underrepresentation of complementary temporal information | Body/hand and facial streams can have different temporal attention patterns | That original hand–face timing causes the translation gain |
| Possible loss not reflected in plain-text metrics | Reference text may omit prosodic distinctions | This is an evaluation concern for our project, not an outcome directly established by this paper |

**Careful conclusion:** The paper motivates testing whether non-manual information complements a manual baseline. It does not show that manual-only translation always fails or that adding face features invariably improves performance.

### 5. Attention Analysis: Useful but Limited

The authors visualize body and face cross-attention weights to discuss their influence on generated tokens.

These maps indicate where each attention branch distributes weight over its input. They do not by themselves establish causal importance to the final sentence.

Each branch uses its own softmax normalization. Therefore, total body-attention mass and total face-attention mass cannot simply be interpreted as competing percentages of contribution. Value vectors, fusion projections, and later network operations also affect the output.

For our project, stronger evidence would combine attention visualization with modality removal, masking, and controlled temporal shifts.

### 6. What Can Be Applied to Our KSL Project?

No implementation is assumed completed. The following are proposed design and evaluation steps.

#### A. Define “Manual-Only” Precisely

Decide whether the baseline includes only hand landmarks, hands plus arms/torso, or a full-frame representation that may already contain facial information.

A full-frame RGB baseline is not strictly manual-only simply because no explicit face branch is present. This distinction matters when claiming a gain from non-manual input.

#### B. Compare Inputs Under Controlled Settings

| Proposed experiment | Purpose |
|---|---|
| Clearly defined manual-only input | Establish a baseline without facial observations |
| Facial-only input | Measure predictive information in the selected non-manual representation |
| Manual + facial input | Test complementarity |
| Manual + masked facial input | Test dependence on facial observations, with appropriate masking controls |
| Manual + temporally shifted facial input | Test sensitivity to relative timing |

Use consistent splits, preprocessing, tokenization, training budgets, and evaluation. Account for capacity differences, and repeat training where feasible to assess variability.

#### C. Inspect Face Feature Quality

The paper notes poor lighting and pose conditions in ASLing, which affected facial feature quality. We should inspect extraction validity and missingness before interpreting a weak multimodal result.

If added facial input does not help, plausible explanations include poor extraction, unsuitable features, insufficient data, an ineffective fusion design, or references that do not encode the distinction. That result would not automatically show that non-manual signals lack linguistic value.

#### D. Evaluate Specific KSL Distinctions

Paper 01 supplies KSL-specific evidence about prominence. This architecture paper offers a way to represent face and manual signals separately.

Together, they motivate testing selected, linguistically justified KSL cases rather than assuming the German/ASL translation results transfer directly. Focus-sensitive labels or qualified KSL review would be needed for a strong prominence-specific conclusion.

#### E. Keep Timing Claims Testable

The reviewed paper does not establish a controlled hand–face time-shift experiment. We could add such a test while controlling boundaries, padding, missing detections, and sequence length.

Performance changes would indicate timing sensitivity. Connecting them to grammatical understanding would require further linguistic evidence.

### 7. Study Limitations Relevant to Task 3

- The experiments are not on KSL.
- The matched 3D-keypoint manual-plus-face comparison shows a very small reported BLEU-4 gain.
- Some higher results change the feature configuration, preventing a face-only causal attribution.
- Attention-based influence is not equivalent to causal contribution.
- Feature extraction and pretrained motion models introduce additional dependencies and potential errors.
- No complete taxonomy of manual-only translation failures is demonstrated.

### 8. Comparison with Paper 01

| Aspect | Paper 01: KSL visual prosody | Paper 02: Cross-attention influence model |
|---|---|---|
| Evidence type | Linguistic production study | Neural translation experiments and attention analysis |
| Language relevance | Directly studies KSL | German Sign Language and ASL |
| Main contribution to Task 3 | Identifies non-manual signals associated with prominence | Tests separate manual and facial representations |
| Does it prove a large translation benefit from facial input? | No translation comparison | No universal or consistently large benefit established |
| Useful next step | Choose linguistically motivated KSL signals | Build controlled modality and timing comparisons |

### 9. Literature Review Summary

Chaudhary et al. (2024) studied manual and non-manual sign information using separate encoders and parallel decoder cross-attention. The work demonstrates predictive information in facial features and offers a framework for modality analysis. However, the matched 3D-keypoint comparison shows only a small BLEU-4 difference, and attention maps alone do not establish causal influence. For our KSL project, the paper supports controlled testing of omitted facial information, extraction quality, and relative timing rather than assuming that a multimodal model must outperform a manual-only baseline.

---

## Paper 03 — Multi-channel Transformers for Multi-articulatory Sign Language Translation

- **Paper page:** https://arxiv.org/abs/2009.00299
- **Reference for the version reviewed:** Camgoz, N. C., Koller, O., Hadfield, S., & Bowden, R. (2020). *Multi-channel Transformers for Multi-articulatory Sign Language Translation*. arXiv:2009.00299v1.

**Relation to Task 2:** The architecture is reviewed in Task 2. Here, the emphasis is what the experiments establish about a hand-focused translation baseline and what remains uncertain.

### 1. Purpose and Relevance

The authors treat sign language as information conveyed through several articulators, including hands, mouthings, and body pose. These channels can contribute at different times, so a hand-only representation may omit useful observations from the other articulators.

They compare separate channels, early and late fusion, and a multi-channel Transformer that models within-channel and cross-channel context.

**Scope:** This is direct translation evidence from German Sign Language, not a KSL linguistic study. A mouthing channel is also narrower than a complete facial-grammar representation.

### 2. Brief Model Overview

**Hand / mouthing / pose features → channel-specific embeddings → within-channel self-attention → cross-channel encoder attention → multi-channel text decoder.**

Hand and mouthing streams use pretrained CNN features. Pose uses estimated skeletal information. Auxiliary anchoring losses encourage the hand and mouthing representations to preserve predictions from their pretrained classifiers.

The proposed method avoids translation-dataset gloss supervision, but still depends on supervised pretraining and paired sentence translations. It is not an unsupervised system.

### 3. Evidence That Non-Hand Channels Contain Predictive Information

Selected single-channel results from Table 1, using the same listed 128 × 256 hidden/feed-forward configuration:

| Input channel | Test BLEU-4, development-selected run | Test BLEU-4, mean ± std |
|---|---:|---:|
| Hand | 16.76 | 16.02 ± 0.88 |
| Mouthing | 13.77 | 13.50 ± 0.37 |
| Pose | 10.26 | 10.03 ± 0.46 |

The hand channel performs best among these articulator-specific single-channel configurations. However, mouthing and pose also support translation predictions.

**Interpretation:** Non-hand streams contain information correlated with the target sentences. Their standalone performance does not establish how much unique information they add beyond the hands, nor prove specific grammatical understanding.

### 4. Does Adding Channels Improve Translation?

Selected configurations from Tables 1–3:

| System | Anchoring | Listed size | Test BLEU-4, development-selected run | Test BLEU-4, mean ± std |
|---|---|---|---:|---:|
| Hand only | — | 128 × 256 | 16.76 | 16.02 ± 0.88 |
| Hand + mouthing, early fusion | No | 2 × (128 × 256) | 17.37 | 16.73 ± 0.82 |
| Hand + mouthing, late fusion | No | 2 × (128 × 256) | 16.81 | 16.67 ± 0.49 |
| Hand + mouthing, multi-channel Transformer | No | 2 × (128 × 256) | 17.72 | 17.19 ± 0.73 |
| Hand + mouthing, multi-channel Transformer | Yes | 2 × (128 × 256) | 17.93 | 17.76 ± 0.49 |
| Hand + mouthing + pose, multi-channel Transformer | Yes | 3 × (256 × 512) | 18.51 | 18.31 ± 0.57 |

Heterogeneous model sizes and objectives mean these are system comparisons, not a perfectly controlled isolation of facial input alone. The reported standard deviations describe run variability, not a formal significance test between models.

**Findings:** The selected hand-plus-mouthing systems outperform the listed hand-only baseline in mean BLEU-4. The results support investigating complementary channels and appropriate fusion. They do not show that every additional stream improves every model.

For example, Table 2 reports mean test BLEU-4 of 15.19 for early fusion of hands, mouthing, and pose, below the listed 16.02 hand-only mean. More input information is not automatically easier to learn from.

BLEU scores measure reference overlap, not accuracy percentages or percentages of linguistic information retained.

### 5. Limitations of Manual-Only Translation Motivated by This Paper

| Potential limitation | Evidence or motivation | Qualification |
|---|---|---|
| Missing mouthing observations | Mouthing supports standalone translation and selected hand-plus-mouthing systems perform better | Does not establish all facial grammar functions or transfer to KSL |
| Restricted access to other articulators | The model can exploit pose and mouth information alongside hand features | Some information may be redundant with hands or context |
| Limited cross-articulator temporal context | The proposed attention architecture can connect positions across channels | No controlled timing perturbation establishes the causal role of timing here |
| Strong hand cues may dominate learning | The authors motivate preserving channel-specific information with anchoring | Better training objectives and model capacity also affect performance |
| Incomplete representation of the signed signal | A hand-only stream does not observe all the studied channels | It may still produce correct text for many examples |

A careful conclusion is that a hand-only representation can omit potentially useful observations, while actual translation benefit depends on representation, fusion, supervision, and evaluation.

### 6. What Can Be Applied to Our KSL Project?

No implementation is assumed completed. These are proposed experiments.

#### A. Use a Clear Manual Baseline

Define whether manual-only means hands, hands plus arms/torso, or another specific representation. Avoid labelling full-frame RGB as purely manual, since faces may already be visible.

A fair baseline should retain hand motion and use a competent temporal model. Its limitations should be measured rather than created by an artificially weak implementation.

#### B. Distinguish Added Information from Fusion Design

Compare hand-only, hand-plus-face early fusion, and a separate-stream fusion model. Where feasible, include a capacity-matched control so a larger model is not the only explanation for a gain.

This separates two questions:

1. Does the selected facial representation add useful information?
2. Does the chosen interaction mechanism exploit that information effectively?

#### C. Separate Mouthing from Broader Facial Signals

This paper’s appearance channel focuses on mouthing. Our project could investigate mouth, eyebrows, eye configurations, or head orientation separately if extraction quality and annotations permit.

Do not treat improvements from mouth features as proof that every facial signal is beneficial, or describe this paper as directly validating our proposed KSL eyebrow features.

#### D. Test Relative Timing Explicitly

Cross-channel attention can connect different source positions, which motivates our timing question. We could compare original hand–face timing with controlled facial shifts.

Maintain timestamps, masks, sequence lengths, and consistent boundary handling. Degradation after shifting would indicate timing sensitivity; linking that sensitivity to KSL grammar requires additional linguistic evidence.

#### E. Treat Anchoring as Optional

If suitable pretrained channel classifiers exist, auxiliary prediction matching might help preserve channel information. Without them, the paper’s anchoring cannot be copied directly.

An initial baseline can use translation loss alone. Anchoring can be tested later with clear attribution of any improvement.

#### F. Evaluate the Right Outcome

Generic sentence BLEU can test translation overlap but may miss focus or prosody distinctions absent from reference text. KSL-specific, focus-sensitive examples or qualified human assessment could complement automatic metrics if available.

This is an evaluation proposal motivated by Task 3 and Paper 01, not a result established by this multi-channel study.

### 7. Limitations of the Evidence

- The experiments concern German Sign Language weather data, not KSL.
- Mouthing is not a comprehensive facial grammar model.
- Some comparisons change parameter count, fusion, and training objectives simultaneously.
- Reported run variability does not alone establish statistical significance.
- Adding channels can reduce performance under some fusion settings.
- The work does not supply a systematic taxonomy of manual-only semantic failures or a controlled hand–face time-shift experiment.

### 8. Combined Interpretation Across the Three Papers

| Paper | Evidence contributed to Task 3 | What it does not establish |
|---|---|---|
| KSL visual prosody | Non-manual behaviours are associated with prominence in the studied KSL sample | Neural translation gains from adding facial features |
| Cross-attention influence model | Separates manual and facial inputs; reports modality comparisons and attention maps | A large, general improvement or causal influence from attention alone |
| Multi-channel Transformers | Selected combined-channel systems improve on a hand-channel baseline | Guaranteed improvements for all channels, architectures, or KSL data |

Together, the papers justify a testable hypothesis: manual-only representations may omit information relevant to some translation or discourse outcomes. They do not justify claiming that manual-only systems always fail or that our proposed multimodal system will necessarily improve.

### 9. Literature Review Summary

Camgoz et al. (2020) evaluated hand, mouthing, and pose information for sign language translation using channel-specific representations and multi-channel attention. Their selected fusion systems outperform a hand-only channel baseline, while some simple combinations underperform, showing that useful information and effective integration are separate issues. The work motivates controlled KSL experiments on non-manual input and timing, with clear model-capacity, feature-quality, and evaluation controls.

---

## Paper 04 — Visual Grammar as a Theoretical Framework for Sign Language Analysis: A Multimodal Study of Korean Sign Language

- **Reference:** Lee, S., Dai, Z., & Jhang, S.-E. (2025). Visual Grammar as a Theoretical Framework for Sign Language Analysis: A Multimodal Study of Korean Sign Language. *Sign Languages and Linguistics Convergence Research, 2*(2), 137–162.

The supplied PDF does not provide a clearly identified article DOI in its extracted bibliographic text, so no unverified DOI is added here.

### 1. Purpose and Relevance to Task 3

The paper explores how a socio-semiotic framework called Visual Grammar can describe meaning in KSL discourse. It treats meaning as emerging through coordinated hands, facial expressions, gaze, posture, signing space, and temporal organization.

For Task 3, the key implication is that recognizing manual lexical content may not preserve every aspect of engagement, stance, emphasis, or discourse organization.

**Evidence boundary:** This is a qualitative linguistic study, not a neural translation comparison. It does not report BLEU, WER, or a measured improvement from adding facial input.

### 2. What Is Visual Grammar Here?

Visual Grammar refers to Kress and van Leeuwen’s framework for analysing visual meaning. It is not a machine-learning architecture or a complete formal grammar of KSL.

The authors adapt three metafunctions to signed discourse:

| Metafunction | Plain-language question | Resources emphasized in the analysed material |
|---|---|---|
| Representational | What events, entities, and circumstances are depicted? | Handshape, movement, and location |
| Interactive | How does the signer engage the viewer or convey stance? | Gaze, facial expression, and posture |
| Compositional | How is information organized and made salient? | Spatial placement, timing, rhythm, segmentation, and coordinated cues |

These are tendencies with overlap, not exclusive assignments. Hands can contribute to interaction and composition; facial or postural cues can also contribute to representational meaning.

### 3. Data and Method

The study selects **11 video excerpts** from the KSL Nuri Dictionary. Selection favours clear visibility of hands, face, and upper body, stable framing, minimal occlusion, and observable coordination among channels.

Its focal lexical material comprises:

| Lexical item | Reported tokens |
|---|---:|
| CAR | 24 |
| OIL | 2 |
| ENGINE | 2 |
| FOR LONG | 6 |
| CHANGE | 4 |
| DANGER | 11 |
| **Total** | **49** |

The total is the sum of the six counts reported in the paper. These are selected token occurrences, not 49 independently sampled signers or a large translation benchmark.

The authors use ELAN to align annotation tiers on a shared timeline:

- Sign gloss.
- Manual features: handshape, movement, and location.
- Non-manual features: facial expression, gaze, and head/body posture.
- Visual Grammar categories: representational, interactive, and compositional meanings.

This permits qualitative examination of which cues co-occur with lexical and discourse events.

### 4. Main Qualitative Findings

#### A. Manual Features Often Foreground Representational Content

In the selected examples, handshape, movement, and location help depict participants, processes, and circumstances.

This supports the value of manual features. The argument is not that hand-only recognition is useless, but that it captures only part of the observable multimodal organization.

#### B. Non-Manual Features Contribute to Interactive Meaning

The authors interpret gaze, facial expression, and posture as resources for engagement, evaluation, and stance.

For example, direct gaze is discussed through Visual Grammar’s “Demand” category, while gaze away can be interpreted as an “Offer” in context. These are analytical categories, not universal rules such as “direct gaze always requests an answer.”

The examples also discuss eye configurations and combinations of eyebrows and head posture in cautionary or evaluative passages. Those observations should not be converted into fixed feature-to-meaning labels for every KSL video.

#### C. Information Organization Depends on Space and Time

Spatial–temporal organization contributes to salience, segmentation, and information structure. Non-manual shifts, rhythm, and signing-space organization can work together.

The relevant unit is therefore often a configuration unfolding over time rather than one isolated frame or landmark.

### 5. Limitations of Manual-Only Translation Suggested by the Analysis

These are inferred design implications, not machine-translation failures directly measured in the study.

| Potential omission | Why manual-only input may be limited | Qualification |
|---|---|---|
| Interpersonal stance | Facial and postural behaviour may contribute evaluation or engagement | The same stance may also be partly recoverable from lexical content or context |
| Viewer-directed communication | Gaze can help organize interaction | Gaze function is context-dependent and requires reliable observation |
| Emphasis and salience | Coordinated non-manual and temporal cues can foreground information | Manual movement and timing also convey salience |
| Discourse segmentation | Changes in multiple channels may coincide with transitions | The study does not establish a universal facial boundary detector |
| Full multimodal interpretation | Meaning can emerge from combined resources | It does not follow that every target sentence requires explicit translation of every cue |

**Working conclusion:** A hand-only representation can preserve much lexical content while omitting some observed discourse and interpersonal signals. Whether those omissions matter for a particular Korean text target must be evaluated.

### 6. What Can Be Applied to Our KSL Project?

No implementation or annotation is assumed completed. These are candidate applications.

#### A. Organize Features by a Linguistic Question

Instead of adding facial landmarks without a purpose, select signals relevant to the intended analysis: for example, head orientation, eye configurations, or eyebrow movement associated with a particular annotated discourse phenomenon.

Landmarks are geometric measurements, not direct labels for stance or interaction. We should not equate a computed eyebrow distance with a grammatical category without validation.

#### B. Preserve a Shared Timeline

Retain video IDs, timestamps/frame indices, and validity masks for hand and facial streams. If temporal sampling or pooling is used, record how encoded positions map back to the video.

The paper’s ELAN tiers provide a model for organizing a small analysis subset. This does not require annotating the entire corpus before a simple baseline can be built.

#### C. Add Qualitative Error Analysis

For selected translations, inspect whether a model preserves lexical content while missing an annotated focus, stance, or discourse distinction.

Possible analysis categories include:

| Category | Example evaluation question |
|---|---|
| Lexical content | Were the relevant actions and entities translated? |
| Prominence | Was an annotated contrast or emphasis preserved where the target permits it? |
| Stance | Does the text retain an explicitly annotated cautionary or evaluative distinction? |
| Organization | Are relations between discourse units understandable? |

These are proposed evaluation categories. They require clear definitions and qualified KSL interpretation; the paper does not validate an automatic scoring system for them.

#### D. Avoid Circular Labels

Do not label a clip “cautionary” solely because a facial feature appears, then claim that predicting that label proves understanding. Interpretive labels should be grounded independently through discourse context and qualified annotation.

For a feasible first study, a small carefully reviewed subset may be more useful than large quantities of unvalidated automatic labels.

#### E. Test Timing Rather Than Assume It

The paper motivates studying coordinated temporal patterns. Our possible experiment could compare original hand–face timing with controlled shifts or facial masking.

A change in translation performance indicates model sensitivity under those conditions. It does not establish that the model learns the three Visual Grammar metafunctions.

#### F. Check the Reference Text

A plain Korean reference may omit gaze-directed engagement or subtle stance. BLEU may therefore remain unchanged even when a model fails to preserve that distinction.

If those phenomena are central to the project, consider an annotated evaluation subset or qualified human assessment alongside ordinary translation metrics.

### 7. Relation to the KSL Prosody Paper

| Aspect | Paper 01: KSL visual prosody | Paper 04: Visual Grammar |
|---|---|---|
| Approach | Controlled production experiment with statistical analysis | Selected qualitative discourse analysis |
| Primary question | Prominence versus AP position | Representational, interactive, and compositional meaning |
| Shared relevance | Non-manual cues can carry information beyond lexical sign identity | Non-manual and spatial–temporal resources contribute to discourse interpretation |
| Boundary claim | Detailed results show weaker AP-position effects | Discusses transitions and segmentation in selected discourse |
| Generalization limit | Small controlled sample | Small purposively selected corpus |

The boundary discussions should not be presented as identical findings: the studies use different data, definitions, and methods. Their relationship is complementary rather than direct replication.

### 8. Limitations and Source Cautions

- The corpus is small and purposively selected; it cannot establish population-wide frequencies or universal KSL rules.
- The interpretation is exploratory and qualitative; the authors call for larger quantitative validation.
- Functional overlap across channels prevents a rigid “hands = content, face = interaction” division.
- The study does not compare manual-only and multimodal neural systems or test controlled timing shifts.
- Discourse-level meaning categories are broader than the information encoded in ordinary reference sentences.
- The supplied article is labelled 2025 but its end matter lists December 2025 submission/revision/acceptance dates. These source metadata should be verified before preparing a final formal bibliography; the citation above follows the article’s printed bibliographic header.

### 9. Updated Task 3 Synthesis

Across the reviewed papers, manual-only limitations should be separated into three claims:

1. **Linguistic omission:** Hands do not exhaust the observable resources used in KSL discourse; the KSL studies provide motivation for examining non-manual information.
2. **Model benefit:** Some neural experiments show benefits from combined channels, but gains depend on input quality, fusion, capacity, and supervision.
3. **Evaluation coverage:** Standard reference-text metrics may not capture every prosodic or interpersonal distinction.

Our project should test specific, measurable hypotheses rather than claim that manual-only systems always fail. A defensible question is whether selected non-manual signals and their observed timing improve a controlled KSL translation or discourse-sensitive evaluation.

### 10. Literature Review Summary

Lee, Dai, and Jhang (2025) apply Visual Grammar to a small set of KSL discourse excerpts using time-aligned ELAN annotation. Their qualitative analysis associates manual parameters mainly with representational content, non-manual behaviour with interactive meaning, and spatial–temporal organization with compositional meaning, while emphasizing overlap and context dependence. The study motivates examining discourse information omitted by hand-only inputs, but does not establish translation gains or universal facial-to-meaning rules.
