# Week 1 — Literature Review & Baseline Design (KSL Translation)
**Task 5: Choose evaluation metrics (BLEU, chrF, WER where appropriate).**

**Status:** Proposed evaluation design. No model training or experimental scores are assumed completed.

## What Can Be Applied to Our Project?

Our project investigates whether facial information and its timing relative to hand movements improve Korean Sign Language translation. We therefore need an evaluation procedure that supports fair comparisons and distinguishes text similarity from linguistic understanding.

At this Week 1 stage, the following is a proposed evaluation plan.

### 1. Use BLEU-4 and chrF for Sentence Translation

| Metric | Role in our project | Interpretation |
|---|---|---|
| Corpus BLEU-4 | Measure Korean token and phrase overlap with references | Higher is better |
| chrF | Provide complementary character-level precision and recall | Higher is better |
| Optional ROUGE-L | Support comparison with papers reporting sequence overlap | Higher is better |
| Gloss WER | Evaluate a separate gloss recognition output, if implemented | Lower is better |

Our hand-only baseline generates Korean sentences, so BLEU-4 and chrF are appropriate starting measures.

Do not report gloss WER unless the model predicts gloss sequences and corresponding references are available.

### 2. Fix Korean Text Processing

Before comparing models, define one evaluation pipeline:

1. Remove model-specific special tokens.
2. Reconstruct text from generated subwords or other training tokens.
3. Apply consistent Unicode and text normalization.
4. Apply the chosen Korean evaluation tokenization for BLEU.
5. Calculate chrF from the agreed character representation.

Record the tokenizer, software versions, punctuation policy, spacing policy, and metric settings.

Training tokenization and evaluation tokenization do not have to be identical, but their relationship must be documented.

### 3. Report the Exact Metric Configuration

Following Post (2018), the metric name alone is insufficient.

| Measure | Settings to record |
|---|---|
| BLEU | Scorer/version, tokenization, case handling, reference count, smoothing, effective-order settings, and score scale |
| chrF | Scorer/version, character orders, beta, whitespace handling, and whether word n-grams are included |
| WER, if applicable | Gloss normalization, reference vocabulary, and corpus aggregation |
| All metrics | Evaluation sample IDs, reference mapping, and decoding settings |

If using SacreBLEU, save the actual configuration signature produced by the selected version. Document external Korean preprocessing separately because the signature may not describe it.

### 4. Keep Model Comparisons Matched

Use the same test videos, references, preprocessing, and scoring procedure for:

| Experiment | Evaluation question |
|---|---|
| Hand-only baseline | What can manual information support? |
| Hand + face | Does the selected facial representation improve translation? |
| Alternative fusion model | Does the interaction mechanism improve performance? |
| Temporally shifted face | Is translation sensitive to relative hand–face timing? |

Keep decoding settings consistent or explicitly report any differences. Model capacity and training supervision must also be considered when interpreting gains.

### 5. Separate Validation from Final Testing

Use validation data to choose:

- Hyperparameters and checkpoints.
- Decoding settings.
- Tokenization and scoring configuration.

After these decisions are fixed, evaluate the held-out test set.

Do not choose a metric configuration because it produces the most favourable test result.

### 6. Preserve References and Generated Outputs

Save:

- Original reference sentences.
- Video IDs and reference mappings.
- Generated translations.
- Scoring configurations.
- Checkpoint identifiers and random seeds.

This allows us to reproduce scores or investigate errors without retraining.

Keep empty or failed predictions in the evaluation rather than silently removing them.

### 7. Evaluate Non-Manual Meaning Separately

BLEU and chrF measure reference overlap. They do not directly determine whether the model understands facial grammar or hand–face coordination.

A reference sentence may also omit emphasis or stance expressed in the video.

If qualified KSL assistance and suitable examples are available, add a small annotated subset to examine whether translations preserve relevant distinctions, such as focus or emphasis.

Attention visualizations can support analysis, but should not replace controlled experiments or linguistic assessment.

### 8. Interpret Timing Experiments Carefully

For a test-time timing experiment, keep the trained model and manual input fixed while shifting the facial sequence.

Compare the resulting translations using the same references and metrics.

Control padding, boundaries, missing detections, and sequence length. Otherwise, performance could decrease because of processing artifacts rather than meaningful timing differences.

A score decrease shows sensitivity to the perturbation. Further evidence is needed to connect that sensitivity specifically to KSL grammar.

### 9. Report Variability and Meaningful Errors

Where feasible, repeat training with several random seeds and report variability.

Inspect examples involving:

- Negation.
- Missing actions or entities.
- Incorrect quantities.
- Repetition or incomplete generation.
- Annotated non-manual distinctions.

A small BLEU improvement is not automatically reliable, and a high overlap score can coexist with an important meaning error.

### Proposed Results Table

| Model | BLEU-4 ↑ | chrF ↑ | Gloss WER ↓ | Qualitative observations |
|---|---|---|---|---|
| Hand-only baseline | Not run | Not run | N/A | To be analysed |
| Hand + face | Not run | Not run | N/A unless recognition is added | To be analysed |
| Hand + shifted face | Not run | Not run | Same applicability rule | To be analysed |

Attach the exact evaluation settings to this table. Do not describe BLEU or chrF as accuracy percentages.

### Main Application

The reviewed papers support using complementary metrics with a reproducible scoring procedure. We can apply this by evaluating every model on matched Korean outputs and references, reserving WER for recognition, and supplementing automatic scores with targeted analysis of the non-manual information central to our project.

---
## Paper 01 — chrF: Character n-gram F-score for Automatic MT Evaluation

### Paper Identification and Sources

- **Paper page:** https://aclanthology.org/W15-3049/
- **Reference:** Popović, M. (2015). chrF: character n-gram F-score for automatic MT evaluation. In *Proceedings of the Tenth Workshop on Statistical Machine Translation* (pp. 392–395).

### 1. Purpose

The paper proposes chrF, a reference-based translation metric built from character n-gram precision and recall. It investigates whether this simple measure correlates with human translation rankings.

Unlike metrics requiring word segmentation or external linguistic analysis, chrF operates on character sequences. This makes it a useful candidate when word boundaries or morphological variation complicate word-level matching.

**Scope:** The paper evaluates ordinary machine-translation outputs, not sign-language models. It does not establish which metric best measures KSL translation or facial-grammar preservation.

### 2. How chrF Works

A character n-gram is a contiguous sequence of n characters. For example, the bigrams of `hello` are `he`, `el`, `ll`, and `lo`.

For each character order, calculate clipped overlap between the generated translation and a reference. Repeated n-grams contribute only up to their reference count.

| Quantity | Meaning |
|---|---|
| Precision | How much of the generated character n-gram content matches the reference? |
| Recall | How much of the reference character n-gram content appears in the generated text? |
| chrF | Combines character precision and recall into an F-score |

The method averages precision across the selected character orders and does the same for recall, then combines those averages:

`chrF_beta = (1 + beta^2) × P × R / (beta^2 × P + R)`

- `beta = 1`: equal balance between precision and recall.
- `beta > 1`: greater emphasis on recall.
- The formula uses `beta^2`; beta should not be read as a simple linear percentage weight.

The selected six-order configuration uses character n-grams of orders 1 through 6, not only strings of exactly six characters.

### 3. Variants Studied in This Paper

| Setting | Paper’s configuration |
|---|---|
| Character orders investigated | Maximum orders 4, 6, 10, and a dynamic alternative |
| Selected maximum order | 6, based on correlations in the investigated data |
| Space handling | Spaces excluded in the selected setup |
| Balanced variant | chrF with beta = 1 |
| Recall-oriented variant | chrF3 with beta = 3 |

The beta = 3 choice was preliminary, not demonstrated to be universally optimal. It should not be confused with later software defaults or later chrF variants combining word n-grams.

This report starts from the original character-only metric. If another implementation or variant is adopted, its exact settings must be documented.

### 4. Study and Findings

The paper evaluates outputs from WMT12, WMT13, and WMT14. It compares automatic scores with human system rankings and, for WMT14, segment-level comparisons.

The investigated target languages include English, Spanish, French, German, Czech, Russian, and Hindi. **Korean is not evaluated.**

Main findings:

- Character-based F-scores correlate promisingly with human rankings in the investigated translation settings.
- Maximum character order 6 performs best among the tested order choices in the reported exploration.
- Including spaces does not improve the investigated correlations, so the selected setup excludes them.
- The recall-oriented chrF3 variant is particularly promising in WMT14, including strong segment-level results for translation from English.

These findings motivate chrF as a complementary metric. They do not imply that chrF always outperforms BLEU, measures all semantic distinctions, or is already validated for Korean sign-language translation.

### 5. Why chrF Could Help Our Korean Text Evaluation

Korean text contains morphological variation and spacing choices that can affect word-level matching. Character overlap can recognize partial similarity when two strings differ in a suffix or word segmentation.

This is a project rationale, not a Korean-specific result from this paper.

A character score can still reward superficially similar but meaningfully different sentences. Negation, tense, or argument changes may alter only a small part of a string. chrF does not directly understand meaning.

## 6. Proposed Metric Set for Our Project

The following metric plan is a project proposal. BLEU and WER details are background design decisions, not new findings of Popović (2015). Separate foundational sources can be added as later paper reviews.

| Metric | Use in our project | Direction | Main limitation |
|---|---|---|---|
| BLEU-4 | Reference overlap for generated Korean sentences; supports comparison with SLT literature | Higher is better | Sensitive to tokenization and limited references; not direct semantic accuracy |
| chrF | Complementary character-level evaluation of the same Korean outputs | Higher is better | String overlap does not guarantee semantic or grammatical correctness |
| Gloss WER | Only if we explicitly predict gloss sequences and have gloss references | Lower is better | Measures gloss recognition, not natural-language translation |
| Qualitative / qualified human review | Inspect meaning, omissions, non-manual distinctions, and timing-related cases | Defined by rubric | Requires clear criteria and appropriate language expertise |

**Initial decision:** Report BLEU-4 and character-only chrF for the hand-only sentence-translation baseline. Do not report gloss WER unless a gloss recognition output is added.

### 6.1. Proposed chrF Configuration

For a reproducible starting point tied to the supplied paper:

- Character n-gram orders 1–6.
- Beta = 1 as the primary original-paper-style configuration.
- Spaces excluded.
- Case and punctuation handling explicitly documented.
- Korean Unicode normalization fixed consistently, such as NFC.
- Report score scale explicitly: 0–1 or 0–100.

Optionally report beta = 3 as a labelled secondary metric, using the same generated outputs. Do not choose beta based on which setting makes the final test comparison look strongest.

If a chosen library uses another beta by default, set the desired value explicitly or rename/document the reported configuration. Do not silently call different settings the same metric across runs.

Korean characters in this pipeline should have a stated representation: for example, NFC-composed Hangul syllable code points. Switching to decomposed jamo changes the character units and therefore changes the measurement.

### 6.2. BLEU-4 Configuration

Use one documented Korean-compatible tokenization pipeline for references and generated text. State whether tokens are whitespace words, morphemes, or another agreed unit. Scores from different token units are not interchangeable.

Record the implementation, version, case policy, punctuation policy, smoothing/effective-order settings where relevant, reference count, and corpus aggregation method.

Use corpus BLEU for the headline result. Do not substitute the arithmetic average of sentence BLEU scores and describe it as corpus BLEU.

A subword tokenizer used for training need not define evaluation units. Detokenize model outputs first, then apply the chosen evaluation pipeline consistently.

### 6.3. When Is WER Appropriate?

For a gloss recognizer:

`WER = (substitutions + deletions + insertions) / number of reference gloss tokens`

Use WER only with the corresponding output and reference sequence. A sentence decoder generating Korean is not a gloss recognizer.

Text WER can be calculated as a separately defined edit metric if justified, but valid paraphrases and target-language word-order differences make it unsuitable as our main translation score. Label it explicitly rather than confusing it with gloss WER.

WER is not guaranteed to stay below 100% because insertions can exceed the reference length. Do not interpret `100 − WER` as general translation accuracy.

## 7. Shared Evaluation Procedure

1. Freeze the data split and reference mapping.
2. Generate translations without reference-prefix assistance.
3. Remove model-only special tokens and detokenize outputs.
4. Apply the fixed text normalization policy.
5. Compute BLEU-4 and chrF on identical sample IDs and reference sets.
6. Inspect selected outputs and record error categories.
7. Select models using validation data only; evaluate the held-out test set after decisions are fixed.

Do not silently remove failed or empty predictions. Retain them in evaluation and report failure counts. Keep test examples untouched by training or augmentation.

For multiple references, use a documented implementation that supports them and record its matching/aggregation behaviour. Do not compare a multi-reference model evaluation with a single-reference one without explaining the difference.

Corpus chrF aggregation also depends on implementation details. Record the scorer/version and use the same procedure throughout; do not assume averaging individual sentence scores equals the chosen corpus score.

## 8. What Can Be Applied to Our Project?

### A. Evaluate Both Word-Level and Character-Level Similarity

Use BLEU-4 and chrF together. If they disagree, inspect examples rather than declaring one result wrong. Their disagreement may reflect tokenization, short sequences, morphology, or genuine content differences.

Neither score is an accuracy percentage. Scores on different metric scales should not be averaged into an arbitrary “overall accuracy.”

### B. Compare the Same Outputs and Samples

For hand-only, hand-plus-face, and timing-shift experiments, use the same evaluation IDs, references, text processing, and decoder settings.

Report absolute changes in metric points. Where feasible, repeat training across seeds and use a paired uncertainty analysis over matched test examples. Do not infer a reliable improvement from a tiny score difference alone.

### C. Add Focus-Sensitive Analysis if Needed

Our broader project concerns non-manual signals and their timing. Ordinary references may omit emphasis or stance distinctions, so even combined BLEU and chrF can miss the phenomenon of interest.

If suitable labels and qualified KSL assistance are available, create a small evaluation subset with independently annotated distinctions. Compare semantic preservation and specific errors alongside automatic scores.

Do not use facial measurements themselves as unquestioned ground truth for the linguistic distinction being tested.

### D. Inspect Meaning-Changing Small Edits

Pay particular attention to negation, tense/aspect, participants, quantities, and omitted predicates. A high character overlap score can coexist with an important meaning error.

These checks supplement the metrics; they are not evidence that the original chrF study evaluated KSL grammar.

## 9. Reporting Template

| Model | Split / seeds | BLEU-4 ↑ | chrF, beta=1, char 1–6 ↑ | Gloss WER ↓ |
|---|---|---|---|---|
| Hand-only baseline | To be defined | Not run | Not run | N/A unless gloss prediction is added |
| Hand + face | Same evaluation protocol | Not run | Not run | Same applicability rule |
| Hand + shifted face | Same evaluation protocol | Not run | Not run | Same applicability rule |

Attach the exact evaluation configuration and a few representative generated/reference pairs. Distinguish seed variability from uncertainty due to the test sample.

## 10. Limitations of the Paper and Our Metric Plan

- The original study is not on Korean or sign-language translation.
- The beta = 3 setting is exploratory in this paper.
- Character matching does not resolve semantic equivalence or all paraphrases.
- Word-level BLEU depends on the selected Korean evaluation units.
- All reference-overlap metrics depend on the coverage and quality of reference text.
- None of these metrics directly measures whether the model understands hand–face coordination.

## 11. Literature Review Summary and Initial Decision

Popović (2015) introduced character n-gram precision/recall F-scores and showed promising correlations with human rankings on WMT translation data. The paper motivates adding chrF alongside BLEU rather than relying on one word-level metric. For our proposed KSL sentence translator, we will begin with documented BLEU-4 and character-only chrF settings, reserve gloss WER for an explicit recognition task, and use targeted qualitative evaluation for non-manual distinctions that ordinary references may not encode.

---

## Paper 02 — Neural Sign Language Translation

### Paper Identification and Sources

- **Paper page:** https://openaccess.thecvf.com/content_cvpr_2018/html/Camgoz_Neural_Sign_Language_CVPR_2018_paper.html
- **Reference:** Camgoz, N. C., Hadfield, S., Koller, O., Ney, H., & Bowden, R. (2018). Neural Sign Language Translation. In *Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition* (pp. 7784–7793).

### 1. Why This Paper Matters for Evaluation

The paper distinguishes recognizing an ordered sign-gloss sequence from producing a natural target-language sentence. These tasks require different references and evaluation interpretations.

It provides an early sign-language translation benchmark using established text-overlap metrics. This supports including BLEU in our report, while the chrF paper supplies a complementary character-level measure.

It does not validate these metrics specifically for Korean, facial grammar, or hand–face timing.

### 2. Metrics Actually Reported

| Metric | Used for the paper’s translation results? | Meaning |
|---|---|---|
| BLEU-1, BLEU-2, BLEU-3, BLEU-4 | Yes | Reference overlap using word n-gram precision at increasing maximum orders, with brevity penalty |
| ROUGE-L F1 | Yes | Precision/recall balance based on a longest common subsequence |
| chrF | No | Proposed supplementary measure in our project, supported by Paper 01 |
| Gloss WER | Not the translation metric in the reported tables | Appropriate for a separately evaluated gloss recognition output |

Do not describe this paper as introducing BLEU or chrF. It applies established translation metrics; its BLEU reference is Papineni et al. (2002).

### 3. Understanding BLEU-1 Through BLEU-4

An n-gram is a contiguous sequence of n tokens. BLEU uses clipped matching counts so repeating a reference token does not earn unlimited credit.

For maximum order N, standard BLEU combines modified precisions up to N using a geometric mean, then applies a brevity penalty:

`BLEU_N = brevity_penalty × exp(sum_n(w_n × log(p_n)))`

Here `p_n` is modified precision at order n and weights are usually uniform across the included orders. BLEU-4 generally combines orders 1–4; it is not simply the proportion of matching four-word sequences.

| Reported variant | Included orders under the usual cumulative definition | Interpretation |
|---|---|---|
| BLEU-1 | 1 | Individual-token overlap |
| BLEU-2 | 1–2 | Adds short local phrase overlap |
| BLEU-3 | 1–3 | Adds longer local sequences |
| BLEU-4 | 1–4 | Adds four-token phrase overlap |

BLEU captures local sequence agreement, not a full syntactic or semantic analysis. Short examples and zero higher-order matches require careful handling; record smoothing and effective-order settings rather than assuming all implementations agree.

Use corpus-level evaluation for headline scores. Averaging sentence BLEU values is not equivalent to corpus BLEU.

### 4. Selected Translation Results and Their Interpretation

The paper reports the following test BLEU-4 values:

| Protocol | Input → output | Test BLEU-4 ↑ |
|---|---|---:|
| Gloss2Text | Ground-truth gloss sequence → German sentence | 19.26 |
| Sign2Text | Video → German sentence | 9.58 |
| Sign2Gloss2Text | Video → predicted gloss representation → German sentence | 18.13 |

These are translation scores against sentence references. A result involving glosses as input is still evaluated on generated sentence text here.

**What the scores show:** The protocols differ substantially in this experimental setting. The gloss-assisted system improves over the direct video-to-text system.

**What they do not show:** 18.13 is not 18.13% sentence accuracy, and 19.26 is not a universal upper bound for future systems. Nor should these German benchmark results be numerical targets for our Korean hand-landmark baseline.

Input representation, supervision, dataset, reference count, and evaluation processing must be specified before comparing systems.

### 5. Why ROUGE-L Is Complementary

ROUGE-L uses a longest common subsequence: tokens can match in order without being adjacent. Its F1 version balances the precision and recall of this subsequence overlap.

It offers another view of sentence overlap but does not guarantee semantic equivalence or detect every negation, argument, or focus error.

For our project, it is an optional additional reported metric. BLEU-4 and chrF remain the proposed core pair; ROUGE-L can support comparison with papers that report it.

### 6. Where WER Fits

Recognition compares a predicted gloss sequence with a reference gloss sequence. In that setting:

`Gloss WER = (substitutions + deletions + insertions) / reference gloss count`

Translation compares generated Korean text with Korean sentence references. A valid translation may use a different order or phrasing, so gloss WER is not a substitute for sentence translation evaluation.

| Model output | Reference | Recommended role |
|---|---|---|
| Korean sentence | Korean sentence(s) | BLEU-4 + chrF; optional ROUGE-L |
| Gloss sequence | Gloss sequence | Gloss WER |
| Both sentence and gloss sequence | Both corresponding reference types | Report translation and recognition separately |

The same distinction applies if a future model uses CTC: adding a recognition loss does not make translation BLEU and recognition WER interchangeable.

### 7. What Can Be Applied to Our KSL Project?

#### A. Evaluate the Actual Output Task

Our planned hand-only baseline generates Korean sentences. Therefore, evaluate those sentences with BLEU-4 and chrF rather than reporting gloss WER without a gloss output.

If gloss recognition is later added, keep its evaluation in a separate column and identify the supervision and references used.

#### B. Make BLEU Token Units Explicit

The paper evaluates German text. Our Korean evaluation must define its own reproducible tokenization policy.

A whitespace-token BLEU, morpheme-token BLEU, and subword BLEU do not measure exactly the same overlap. Do not compare them as though they were identical scores.

Detokenize generated model output first, then apply the agreed evaluation pipeline consistently. Learn any data-dependent tokenizer using training text only.

#### C. Use chrF as a Complement, Not a Replacement for Meaning Checks

BLEU can emphasize word-token and local phrase overlap; chrF provides character overlap and may be useful for Korean morphology and segmentation variation. That Korean rationale still requires empirical validation rather than being a conclusion of either paper.

Inspect disagreement between the metrics. Neither directly measures whether non-manual information or its timing was understood.

#### D. Keep Comparisons Matched

For hand-only, hand-plus-face, and shifted-face models, keep test samples, references, text normalization, scoring versions, and decoding settings fixed.

If additional facial input increases model capacity, document that difference. Repeat runs where feasible and avoid strong claims based on a tiny single-run improvement.

#### E. Include Meaning-Sensitive Examples

A model can preserve many tokens while getting negation, entities, or quantities wrong. Conversely, a valid paraphrase may have low overlap with a limited reference set.

For our non-manual research question, add qualified review or an annotated subset if references do not encode the relevant focus or discourse contrast.

### 8. Limitations for Task 5

- This is an application of metrics to SLT, not a comprehensive validation of metric-human agreement.
- The language is German, not Korean.
- It does not evaluate chrF.
- Its translation tables do not establish WER as a sentence-quality metric.
- Reference-overlap scores do not directly establish semantic correctness or sensitivity to facial grammar.
- Reproducing a metric name alone is insufficient; preprocessing and scoring configuration matter.

### 9. Updated Evaluation Decision

| Purpose | Proposed metric / method | Justification |
|---|---|---|
| Main sentence translation reporting | Corpus BLEU-4 | Established SLT evaluation precedent in Camgoz et al. (2018) |
| Complementary string-overlap reporting | Character-only chrF, explicit beta/order settings | Popović (2015) motivates a precision/recall character measure |
| Optional literature comparison | ROUGE-L F1 | Also reported in Camgoz et al. (2018) |
| Gloss recognition, only if implemented | Gloss WER | Measures edit errors in ordered gloss sequences |
| Specific non-manual/timing interpretation | Controlled perturbations and qualified qualitative review | Automatic text overlap does not isolate the target phenomenon |

These are proposed choices, not completed experimental results. Final software versions and metric settings must be recorded before comparing systems.

### 10. Literature Review Summary

Camgoz et al. (2018) evaluated sign language translation with BLEU-1 through BLEU-4 and ROUGE-L F1 on PHOENIX14T. The paper provides a task-specific precedent for sentence-level text-overlap evaluation and illustrates why input protocols must be distinguished. Together with the chrF paper, it motivates BLEU-4 plus character-level chrF for our Korean sentence outputs, while reserving gloss WER for a separate recognition task and retaining targeted qualitative evaluation for meaning not fully captured in references.

---

## Paper 03 — Neural Sign Language Translation based on Human Keypoint Estimation

### Paper Identification and Sources

- **Paper page:** https://arxiv.org/abs/1811.11436
- **Reference for the version reviewed:** Ko, S.-K., Kim, C. J., Jung, H., & Cho, C. (2019). *Neural Sign Language Translation based on Human Keypoint Estimation*. arXiv:1811.11436v2.

### 1. Why This Paper Matters for Our Evaluation

This paper evaluates keypoint-based KSL translation and discusses the practical difficulty of tokenizing Korean and scoring outputs with several valid reference sentences.

It is therefore closer to our target language and input representation than a German benchmark. Nevertheless, its restricted emergency-domain dataset and specific annotation protocol differ from our eventual corpus.

Its model is not a hand-only system: it uses facial, hand, and body landmarks. Evaluation lessons can be adopted without describing the entire architecture as our baseline.

### 2. Metrics Reported

| Measure | Role in the paper | Caution for our project |
|---|---|---|
| BLEU | Reference-based translation comparison | The tables label it BLEU; do not silently rename every value BLEU-4 without confirming implementation details |
| ROUGE-L | Sequence overlap with reference annotations | Not direct semantic accuracy |
| METEOR | Additional reference-based translation evaluation | Record implementation and language resources before reuse |
| CIDEr | Additional multi-reference evaluation, including Table 3 | It is not required merely because this paper reports it |
| Accuracy | Restricted sentence-level versus gloss-level annotation comparison in Table 4 | Do not conflate it with BLEU or infer a universal accuracy definition |
| chrF | Not reported | Our complementary choice is motivated by Paper 01 |
| Gloss WER | Not the measure used in the reviewed translation comparisons | Reserve for a separately defined gloss recognition output |

The prose refers to “three types” of translation metrics but lists four. This review follows the named metrics and actual tables rather than the count in that sentence.

### 3. Korean Tokenization

The authors use the **Kkma POS tagger in KoNLPy** to tokenize Korean sentences at a morphological/POS level. Their motivation is Korean’s agglutinative structure: whitespace-only segmentation can yield a large vocabulary of surface word forms.

For our project, distinguish:

1. **Training tokenization:** Units predicted by the model.
2. **Evaluation tokenization:** Units used by a text-overlap scorer.

These need not be identical. Generated subword sequences should normally be detokenized before the agreed evaluation pipeline is applied.

Do not assume another tokenizer reproduces these scores. Record the exact analysis output used, software/version, punctuation and spacing handling, and how tokens are reconstructed for character-level scoring.

**Important qualification:** This paper’s use of Kkma is a reproducibility precedent, not proof that Kkma is the only valid or best choice for our corpus. Our tokenization policy should be fixed using training/validation work, then applied consistently.

### 4. Multiple Valid References and Accuracy

Each of the 105 emergency sentence items has five Korean reference sentences. Several wordings can therefore be valid for a video.

A strict single-reference match may reject a legitimate paraphrase. The paper consequently restricts its accuracy comparison to the annotation experiment in Table 4, where one target sentence or gloss sequence is used for training.

The description says accuracy concerns correctly translated words and sentences, but does not justify treating its reported value as interchangeable with a fully specified exact-sentence-match implementation for our project.

**Lesson:** If we report accuracy, define its denominator, match rule, reference policy, normalization, and task. Do not borrow a percentage without that definition.

### 5. Example Results: Why Metric Labels Matter

Table 4 reports the following test values:

| Output annotation | Reported accuracy | ROUGE-L | METEOR | BLEU |
|---|---:|---:|---:|---:|
| Sentence-level | 45.56 | 66.10 | 41.09 | 57.37 |
| Gloss-level | 55.28 | 63.53 | 38.10 | 52.63 |

These columns measure different things. The gloss-level condition has higher reported accuracy, while the sentence-level condition has higher values for the listed overlap metrics.

Do not summarize this as a universal statement that one condition is “better” on every measure. The output representation and reference structure differ.

**Specific citation caution:** The abstract’s 93.28 validation and 55.28 test accuracy values correspond to the gloss-level row in Table 4. They should not be presented as unrestricted natural-sentence translation accuracy.

The reported BLEU values are not accuracy percentages and should not be directly compared with scores from another dataset, split, tokenizer, or output protocol.

### 6. Signer Generalization Changes the Evaluation Question

The KETI setup uses ten signers for training/validation and four other signers for testing. Thus, test performance concerns unfamiliar signers under this dataset design.

When reporting our future results, specify whether the split is signer-independent, session-independent, or a random video split. A high score on familiar signers does not establish the same capability as a held-out-signer score.

Keep alternate camera views and related recordings grouped appropriately. Report sentence-inventory overlap separately from signer overlap: held-out signers do not automatically mean unseen sentence content.

### 7. What Can Be Applied to Our Project?

No scores or implementation are assumed completed. The following are proposed choices.

#### A. Keep BLEU and chrF as the Core Pair

Use a documented corpus BLEU-4 configuration for comparison with SLT literature and character-only chrF for a complementary text-overlap view.

This paper supports the need to think carefully about Korean tokenization. It does not directly validate chrF for Korean; that remains a motivated addition based on Paper 01 and our evaluation needs.

#### B. Record Reference Coverage

Before scoring, count how many references exist for each video and verify video-to-reference mapping.

Use the same reference set for every model. If multi-reference scoring is supported, document its exact behaviour. Do not manually select whichever reference makes each system look best under an undocumented policy.

If the corpus provides only one reference, acknowledge that valid paraphrases may be penalized. Do not invent additional references by automatically rewriting test targets and treat them as validated ground truth.

#### C. Separate Translation from Recognition

Our proposed hand-only baseline generates Korean sentences. Its primary results should therefore be translation scores.

If an auxiliary gloss recognizer is implemented later, report gloss WER separately. The fact that this paper compares gloss outputs does not make its reported “accuracy” the same as WER.

#### D. Avoid an Undefined Accuracy Column

An optional exact-match score can be informative for a restricted sentence inventory, but label it explicitly and state whether a prediction may match any reference after fixed normalization.

It should supplement, not replace, translation metrics and qualitative review. For open-ended translation, exact match is particularly restrictive.

#### E. Keep Future Modality Comparisons Fair

For hand-only, hand-plus-face, and shifted-face experiments, keep signer splits, reference count, text processing, scorer versions, and decoding policies consistent.

Report variability across seeds when feasible. A change in metric should not be attributed to facial input if reference processing or evaluation subsets also changed.

#### F. Add Targeted Meaning Review

Inspect omitted actions, negation, entities, quantities, and non-manual distinctions relevant to the research question. Multiple reference sentences improve wording coverage but do not guarantee that reference text preserves focus or prosody.

If evaluating focus-sensitive KSL cases, use independent linguistic annotation or qualified review rather than interpreting a high overlap score as evidence of grammatical understanding.

### 8. What We Should Not Copy Automatically

- The paper’s numerical scores as target values for our dataset.
- Its reported accuracy percentages without an explicit local definition.
- All four overlap metrics simply to increase the number of columns.
- Kkma settings without checking their compatibility and output on our corpus.
- A restricted emergency-domain interpretation as a claim about unrestricted KSL translation.

### 9. Updated Metric Plan Across the Three Papers

| Evaluation item | Proposed decision | Supporting lesson |
|---|---|---|
| Sentence translation | BLEU-4 + chrF | Camgoz et al. supplies SLT precedent; Popović supplies character-level evaluation |
| Korean text processing | Fixed documented normalization/tokenization | Ko et al. highlights morphological tokenization |
| Additional overlap metric | Optional ROUGE-L | Reported in both SLT papers |
| Gloss recognition | WER only if gloss predictions and references exist | Match the metric to the output task |
| Exact match | Optional, explicitly defined for the target inventory | Ko et al.’s accuracy discussion warns against ambiguity |
| Multiple references | Fixed reference mapping and documented aggregation | Ko et al. demonstrates multiple valid Korean targets |
| Generalization | Explicit signer/session/sentence split description | KETI tests on held-out signers |
| Non-manual meaning | Targeted qualitative or qualified human review | Overlap metrics do not isolate the project’s timing question |

### 10. Literature Review Summary

Ko et al. (2019) evaluated landmark-based KSL translation using Korean morphological tokenization and several reference-based metrics. Their multi-reference annotations and restricted accuracy experiment illustrate why output type, tokenizer, reference policy, and split design must be documented. For our project, the paper supports reproducible Korean evaluation and cautious interpretation of accuracy, while our core plan remains BLEU-4 plus chrF for sentence translation and WER only for a separately defined gloss recognition task.

---

## Paper 04 — Sign Language Transformers: Joint End-to-end Sign Language Recognition and Translation

### Paper Identification and Sources

- **Paper page:** https://arxiv.org/abs/2003.13830
- **Reference:** Camgoz, N. C., Koller, O., Hadfield, S., & Bowden, R. (2020). *Sign Language Transformers: Joint End-to-end Sign Language Recognition and Translation*. CVPR.

### 1. Why This Paper Matters

The model can predict a gloss sequence and a written sentence from shared video representations. This makes it a clear example of why recognition and translation require separate evaluation.

The authors use **WER for gloss recognition** and **BLEU-1 through BLEU-4 for translation**. chrF is not evaluated in this paper; its inclusion in our plan comes from Paper 01.

### 2. Match Metrics to Output Protocols

| Protocol | Output / input distinction | Appropriate interpretation |
|---|---|---|
| Sign2Gloss | Video → gloss sequence | Recognition WER |
| Sign2Text | Video → written sentence | Translation BLEU; chrF can be added in our project |
| Sign2(Gloss+Text) | Joint gloss and sentence outputs | Report gloss WER and sentence metrics separately |
| Gloss2Text | Ground-truth glosses → sentence | Text-to-text translation metrics, not end-to-end video translation |
| Sign2Gloss2Text | Predicted glosses support sentence translation | Label the pipeline and report its sentence quality separately from recognition |

Ground-truth-gloss input differs from predicted-gloss input. Also, direct sentence generation does not necessarily imply gloss-free training: the joint model receives gloss supervision even though its sentence decoder accesses continuous encoder representations.

### 3. Understanding Gloss WER

`WER = (S + D + I) / N`

- **S:** Substitutions.
- **D:** Deletions.
- **I:** Insertions.
- **N:** Number of reference gloss tokens.

Lower is better. Report a fraction or percentage consistently. A value of 24.49 in the paper’s percentage convention means 24.49 edits per 100 reference glosses under the minimum-edit alignment, not 24.49% sentence errors.

For a conceptual example, reference `A B C` and prediction `A D C E` require one substitution and one insertion: WER = 2/3, approximately 66.7%.

These example tokens are illustrative. WER does not account for the different consequences of particular meaning errors, and it can exceed 100% when insertions are numerous.

For headline corpus WER, sum edits and reference lengths over the corpus before division. Do not silently substitute the unweighted mean of per-video WERs.

### 4. Selected Results: Recognition and Translation Can Trade Off

Values below are from Table 1 of the supplied manuscript.

| System | Dev WER ↓ | Dev BLEU-4 ↑ | Test WER ↓ | Test BLEU-4 ↑ |
|---|---:|---:|---:|---:|
| Sign2Gloss | 24.88 | — | 24.59 | — |
| Sign2Text | — | 20.69 | — | 20.17 |
| Joint model labelled “Best Recog.” | 24.61 | 22.12 | 24.49 | 21.80 |
| Joint model labelled “Best Trans.” | 24.98 | 22.38 | 26.16 | 21.32 |

The “Best Trans.” configuration has better development translation BLEU, but the “Best Recog.” configuration has better test BLEU in this table. Names reflect model-selection conditions; they do not guarantee the same ranking on held-out data.

**Specific reporting caution:** 22.38 is a development BLEU-4 score, not a test score. The corresponding test BLEU-4 is 21.32.

These results also show why one combined “accuracy” is inappropriate: recognition and translation are different outputs and need not improve together.

### 5. Loss Is Not an Evaluation Metric

The paper jointly trains recognition with CTC and translation with a sentence-generation objective. Those training losses guide parameter learning.

| Quantity | Purpose |
|---|---|
| CTC loss | Train recognition without manual frame-level sign boundaries |
| Translation training loss | Train target-token prediction |
| Gloss WER | Evaluate decoded gloss sequences |
| BLEU / proposed chrF | Evaluate generated written sentences |

A lower CTC loss is not the same as a lower decoded WER. A lower teacher-forced translation loss is not the same as better free-generated sentence quality.

Our evaluation must use actual decoded outputs and corresponding references.

### 6. Decoding Settings Affect Reported Scores

The authors use greedy decoding during training/validation steps and explore beam-search settings for final inference. Beam width and length penalty are selected on the development set and then used for test evaluation.

For our project:

- Define how candidates are generated and when generation stops.
- Record beam width, length penalty, and maximum output length.
- Choose these settings with validation data only.
- Use a consistent decoding policy for controlled modality comparisons, or explicitly report differences.
- Do not compare systems while silently giving only one a more extensively tuned decoder.

Greedy decoding is a reasonable first baseline choice. Beam search is an optional, separately documented extension.

### 7. What Can Be Applied to Our KSL Project?

No implementation or scores are assumed completed.

#### A. Keep Sentence Evaluation Primary

Our proposed hand-only baseline generates Korean text. Use BLEU-4 and chrF as the core reported sentence metrics, with optional ROUGE-L for literature comparison.

WER is **N/A** unless we add a gloss output and have gloss references. Facial-input experiments do not themselves require a recognition head.

#### B. Report Two Tasks Separately if CTC Is Added

If suitable gloss annotations are available and a joint model is implemented, report recognition WER and sentence BLEU/chrF in different columns.

Do not infer that an improvement in gloss WER necessarily preserves facial grammar or improves every sentence translation.

#### C. Fix Model-Selection Rules Before Test Evaluation

For a translation-focused project, a defensible initial rule is checkpoint selection by validation corpus BLEU-4, while also monitoring chrF and examples diagnostically.

If selecting a recognition checkpoint separately, label it clearly. Do not choose whichever checkpoint achieves the best test result after inspecting the test set.

#### D. Label Supervision and Protocol

Report whether each model uses sentence-only supervision, auxiliary gloss supervision, or pretrained gloss-related visual features.

This matters when comparing hand-only and multimodal systems. An apparent modality gain may instead reflect different supervision, model capacity, preprocessing, or decoding.

#### E. Keep Timing Evaluation Distinct

A shifted-face experiment should evaluate generated sentences on matched examples using the same metrics and decoding settings. Where applicable, recognition changes can be reported separately.

Neither improved WER nor improved BLEU alone proves understanding of non-manual timing. Targeted examples or qualified KSL review remain necessary for that interpretation.

### 8. Recommended Results Table for Our Project

| Model | Training supervision | Selection rule | Test BLEU-4 ↑ | Test chrF ↑ | Test gloss WER ↓ |
|---|---|---|---|---|---|
| Hand-only sentence baseline | Korean sentence pairs | Validation translation metric | Not run | Not run | N/A |
| Hand + face sentence model | Same sentence pairs | Same rule | Not run | Not run | N/A |
| Timing-shift condition | Same trained model or clearly specified retraining | Fixed protocol | Not run | Not run | N/A |
| Optional joint recognition–translation model | Gloss + sentence pairs | Explicitly defined | Not run | Not run | Not run |

For a timing-shift study, explicitly distinguish test-time input perturbation from retraining on shifted data. They answer different questions.

Attach the metric configuration, normalization/tokenization policy, reference count, signer split, random seeds, and decoding settings to the table.

### 9. Limitations of This Evaluation Evidence

- Experiments use German Sign Language and German text, not KSL and Korean.
- chrF is not assessed here.
- WER assumes a defined gloss vocabulary and ordered gloss references; annotation variants can affect scores.
- BLEU evaluates text overlap, not all semantic or prosodic distinctions.
- Joint supervision and architecture choices complicate causal attribution of gains.
- The paper does not directly validate a metric for controlled hand–face timing analysis.

### 10. Final Metric Plan Across the Reviewed Papers

| Evaluation need | Proposed measure | Main supporting lesson |
|---|---|---|
| Korean sentence translation | Corpus BLEU-4 | Both Camgoz papers provide SLT precedent |
| Complementary character overlap | chrF with explicit beta/order settings | Popović (2015) |
| Korean text processing | Documented tokenizer and Unicode/text normalization | Ko et al. (2019) |
| Optional additional overlap | ROUGE-L F1 | Camgoz (2018) and Ko (2019) |
| Explicit gloss recognition | Corpus gloss WER | Camgoz et al. (2020) separates recognition from translation |
| Non-manual meaning and timing | Controlled experiments plus targeted qualitative/qualified assessment | Automatic overlap/edit metrics do not isolate the phenomenon |

These are proposed choices. No automatic score should be called general “translation accuracy” or treated as direct proof of grammatical understanding.

### 11. Literature Review Summary

Camgoz et al. (2020) use WER for gloss recognition and BLEU for sentence translation in a joint Transformer framework. Their results illustrate task-specific evaluation, possible recognition/translation trade-offs, and the importance of distinguishing development selection from test reporting. For our project, the key application is to report BLEU-4 and chrF for sentence outputs, add WER only for an explicit gloss task, and document supervision, checkpoint selection, and decoding consistently.

---

## Paper 05 — BLEU: a Method for Automatic Evaluation of Machine Translation

### Paper Identification and Sources

- **Paper page:** https://aclanthology.org/P02-1040/
- **Reference:** Papineni, K., Roukos, S., Ward, T., & Zhu, W.-J. (2002). BLEU: a Method for Automatic Evaluation of Machine Translation. In *Proceedings of the 40th Annual Meeting of the Association for Computational Linguistics* (pp. 311–318).

### 1. Purpose

The paper introduces a fast, reusable automatic measure for comparing machine translations with one or more human reference translations. Its intended use is frequent system evaluation when repeated human assessment would be expensive.

BLEU measures reference similarity, not meaning directly. The authors examine correlation with human judgments in their experiments; this does not establish universal reliability for every language, dataset, or individual sentence.

### 2. Modified N-Gram Precision

An n-gram is a contiguous sequence of n tokens. BLEU measures candidate n-grams that also appear in a reference, but clips repeated counts to prevent repetition from inflating the score.

For each candidate n-gram:

`matched_count = min(candidate_count, maximum_count_in_any_reference)`

The maximum reference count is determined separately for each n-gram. Matching does not require one complete reference to supply every credited n-gram.

At corpus level:

`p_n = sum of clipped matched counts / sum of candidate n-gram counts`

Clipping is performed within each example/reference set before counts are summed over the corpus.

**Illustrative example:**

- Reference: `the cat is here`
- Candidate: `the the the the`

The reference contains `the` once. Only one of the candidate’s four occurrences receives unigram credit, giving unigram modified precision of 1/4. This example explains clipping; it is not a complete BLEU-4 calculation.

### 3. Combine Several N-Gram Orders

The paper’s baseline uses maximum order N = 4 and uniform weights:

`BLEU = BP × exp((log(p_1) + log(p_2) + log(p_3) + log(p_4)) / 4)`

Thus, BLEU-4 combines orders 1–4 rather than counting only exact four-token matches.

- Lower orders measure shorter token overlap.
- Higher orders reward longer matching local sequences.
- The geometric mean strongly penalizes a zero modified precision.

Sentence smoothing and effective-order options are implementation choices that must be documented. They should not be silently assumed to be the same as the original corpus formula.

### 4. Brevity Penalty

Precision alone can reward an output that contains only a small correct fragment. BLEU therefore penalizes overly short candidate corpora.

Let `c` be total candidate length and `r` the effective reference length:

`BP = 1`, if `c > r`

`BP = exp(1 - r/c)`, otherwise, for `c > 0`

For each example, the paper selects a reference length closest to the candidate length, then sums the selected lengths to obtain corpus `r`. Record the chosen scorer’s tie-breaking behaviour and handling of empty outputs.

**Illustrative calculation:** If `c = 5` and `r = 10`, then `BP = exp(-1)`, approximately 0.368.

BLEU is not recall, and the brevity penalty does not turn it into a full recall-based semantic measure.

### 5. Why Corpus BLEU Matters

The original formulation accumulates clipped counts across a test corpus and applies a corpus-level brevity penalty. It does not simply average sentence BLEU values.

For our headline results:

- Score the complete agreed evaluation set with one corpus procedure.
- Do not remove empty or failed predictions to improve the score.
- Keep the same sample IDs and references for every model.
- Use sentence-level scores, if computed, only as clearly labelled diagnostic measures.

A short sentence may have no four-token matches despite being partly correct. One sentence’s BLEU should not be treated as a reliable complete judgment of translation quality.

### 6. Multiple References

Multiple human references can cover legitimate wording alternatives. More references can also increase matching opportunities, so scores from different reference counts are not directly interchangeable.

For our KSL corpus:

1. Verify the reference sentences paired with each video.
2. Keep that mapping identical across systems.
3. Document whether scoring is single-reference or multi-reference.
4. Use a documented scorer rather than constructing an ad hoc best-reference score.

BLEU’s n-gram matching and its effective reference length use different operations. Do not assume it selects one globally “best” reference and computes the entire score only against that sentence.

### 7. Findings and Scope

The authors report strong system-level relationships between BLEU and human judgments in the investigated machine-translation experiments. Their results support BLEU as a practical way to track system differences over a corpus.

Important limits for our review:

- The paper is not a KSL translation evaluation study.
- Correlation at system level does not guarantee correct ranking of every individual example.
- Reference similarity is not equivalent to grammatical correctness or meaning preservation.
- The original 0–1 convention is often displayed as 0–100 by software. State the scale; neither convention is an accuracy percentage.

### 8. What Can Be Applied to Our Project?

#### A. Use Corpus BLEU-4 as an Established Translation Metric

Report corpus BLEU-4 for the generated Korean sentences, alongside chrF. The original BLEU paper explains the measure; the reviewed SLT papers provide task-specific precedent for using it.

Do not substitute gloss WER or an undefined accuracy value for sentence evaluation.

#### B. Fix Korean Evaluation Units

BLEU depends on tokens. Specify whether our evaluation uses whitespace words, morphemes, or another defined unit, and record the tokenizer/version.

For comparisons with published work, matching the metric name is insufficient if tokenization differs. If we use morpheme tokens, identify the result as such rather than implying direct comparability with whitespace-token scores.

Detokenize model output first, normalize text consistently, and then apply the evaluation tokenizer. Keep these choices fixed across hand-only and multimodal experiments.

#### C. Pair BLEU with chrF and Meaning Checks

BLEU supplies token/phrase overlap; chrF supplies character-level precision/recall overlap. Both can miss important meaning changes or penalize legitimate paraphrases.

Inspect examples involving negation, entities, quantities, omissions, and the non-manual distinctions relevant to our project. High overlap alone does not demonstrate understanding of facial grammar.

#### D. Keep Timing Experiments Matched

When testing shifted facial inputs, generate outputs for the same test videos with the same decoder and references. Report the change in BLEU and chrF, together with qualitative analysis.

A decrease indicates changed reference similarity under the perturbation. Further evidence is needed to attribute it specifically to grammatical timing rather than masking, boundaries, extraction failures, or other artifacts.

#### E. Report Uncertainty, Not Only the Best Run

Where feasible, repeat training over several seeds and report variability. A paired analysis over matched test examples can additionally assess sensitivity to the sampled evaluation corpus.

These are uncertainty sources with different meanings. Do not treat a tiny single-run BLEU change as automatically reliable or call a few BLEU points an equivalent percentage increase in correctly translated sentences.

### 9. Recommended BLEU Configuration Record

| Item | What to record before final comparisons |
|---|---|
| Scorer | Library/tool, version, and signature if available |
| Maximum order | 4 |
| Weights | Uniform unless explicitly changed |
| Tokenization | Exact Korean evaluation pipeline |
| Text handling | Case, punctuation, spacing, and Unicode normalization |
| References | Number per video and mapping policy |
| Special cases | Smoothing, effective order, empty-output handling, reference-length tie rule |
| Aggregation | Corpus clipped counts and corpus brevity penalty |
| Decoding | Greedy/beam, length penalty, maximum length |
| Scale | 0–1 or 0–100 |
| Evaluation set | Split definition, sample count, excluded samples and reasons |

Do not invent software settings in the report before choosing an implementation. Fill this record when the scorer is configured and preserve it with experimental results.

### 10. Updated Metric Rationale

| Metric / assessment | Why include it? | What it cannot establish alone |
|---|---|---|
| Corpus BLEU-4 | Established token/phrase overlap measure with SLT precedent | Full semantic correctness or facial-grammar understanding |
| Character-only chrF | Complementary character precision/recall measure | Meaning equivalence despite superficially similar strings |
| Optional ROUGE-L | Additional sequence overlap for literature comparison | Correctness of every argument, tense, or negation |
| Gloss WER, if applicable | Recognition edit errors against gloss references | Natural-language sentence translation quality |
| Targeted qualified review | Examine distinctions missing from plain references | Broad generalization without a suitable sample and rubric |

The initial decision remains: **BLEU-4 and chrF for our sentence translator; WER only for an explicit gloss recognition task.**

### 11. Literature Review Summary

Papineni et al. (2002) introduced BLEU using clipped n-gram precision, a geometric mean across n-gram orders, and a corpus-level brevity penalty. For our KSL project, the main applications are reproducible corpus BLEU-4, clearly defined Korean tokenization, consistent references, and cautious interpretation of score changes. BLEU should complement chrF and targeted meaning analysis rather than serve as a general translation-accuracy percentage.

---

## Paper 06 — A Call for Clarity in Reporting BLEU Scores

- **Paper page:** https://aclanthology.org/W18-6319/
- **Reference:** Post, M. (2018). A Call for Clarity in Reporting BLEU Scores. In *Proceedings of the Third Conference on Machine Translation: Research Papers* (pp. 186–191).

### 1. Purpose

The paper argues that “BLEU” is not a fully specified experimental procedure. Tokenization, case handling, reference processing, and other settings can change the score even when model predictions are unchanged.

Its main concern is reproducibility and comparability, rather than proposing a new semantic metric or claiming BLEU has no weaknesses.

### 2. Main Evidence

The paper compares commonly used preprocessing configurations on WMT17 language directions. It reports differences as large as **1.8 BLEU points** between tested configurations.

That is a result from the examined settings, not a universal maximum. It means that some published-looking gains could be smaller than a preprocessing-induced difference.

The underlying generated translations need not improve for the score to change.

| Source of variation | Why it matters |
|---|---|
| Tokenization | Changes token boundaries and n-gram counts |
| Case policy | Changes which surface forms match |
| Compound splitting | Alters the units being compared |
| Reference normalization | Can change the benchmark rather than only the model output |
| Reference count | Changes available matching opportunities |
| Implementation/settings | Different BLEU procedures can differ in their details |

Thus, two numbers both labelled BLEU-4 are not automatically directly comparable.

### 3. User-Supplied Versus Metric-Supplied Processing

The paper distinguishes:

- **User-supplied processing:** Researchers alter reference text using their own preprocessing pipelines.
- **Metric-supplied processing:** A defined evaluation procedure applies its documented processing consistently.

For shared scores, the author recommends standardized metric-side processing and explicit reporting of the BLEU parameterization. System outputs should be detokenized before this processing.

“Detokenized BLEU” does not mean no tokenization occurs: tokenization is performed by the scoring procedure rather than left to an undocumented model-specific pipeline.

### 4. SacreBLEU’s Role

The paper introduces SacreBLEU to facilitate consistent reference handling, scoring, and reporting. It includes a descriptive version/configuration string to identify important settings.

This is an infrastructure contribution: it helps specify how the score was obtained. It does not make BLEU understand meaning, guarantee appropriate tokenization for every language, or validate hand–face timing analysis.

The supplied paper documents its 2018 tool. Any present implementation options, default values, command syntax, or signature format must be checked against the installed version before implementation. No current-version commands or fabricated signatures are provided here.

### 5. What Can Be Applied to Our KSL Project?

#### A. Freeze One Scoring Procedure

Choose a documented scoring implementation and Korean text-processing policy before final model comparisons.

Use the same procedure for:

1. Hand-only baseline.
2. Hand-plus-face model.
3. Alternative fusion architecture.
4. Facial timing-shift conditions.

A higher number under a different evaluation tokenizer is not evidence that a better translation model was learned.

#### B. Keep Raw References Immutable

Preserve the original Korean reference sentences and stable sample IDs. If a normalized evaluation copy is needed, generate it with a versioned transformation and retain the original.

Do not remove difficult test samples, alter reference wording, replace rare words, or change punctuation selectively for one model.

Any legitimate correction should be documented and applied equally to all compared outputs, with scores recomputed consistently.

#### C. Separate Training Tokens from Evaluation Text

A model may predict subwords or morphemes during training. Reconstruct text before applying the agreed evaluation processing.

Do not score one model’s raw subwords against another model’s detokenized words and present their BLEU as equivalent.

chrF should receive the intended text representation as well. Computing character overlap on strings containing subword boundary markers would measure an avoidable processing artifact.

#### D. Handle Korean Tokenization Explicitly

The paper recommends WMT’s metric-side convention for its setting. That does not establish that an English-oriented tokenizer is the best linguistic analysis for Korean.

For our corpus, define the Korean evaluation units, verify the scorer’s behaviour on Korean examples, and document the complete procedure. If reporting an additional morpheme-token BLEU, label it separately from another tokenization convention.

A configuration signature is helpful, but external Korean preprocessing may not be fully encoded in it. Record the external tokenizer and normalization rules separately.

#### E. Save Outputs, References, and Settings

For each experiment, retain generated text, sample order/IDs, reference mapping, and a machine-readable scoring configuration. This permits rescoring without retraining the model.

Store the actual scorer signature produced by the implementation, where available. Do not invent a signature by copying an example from another project.

#### F. Interpret Small Differences Carefully

If a model gains 0.5 BLEU points, first verify identical references, normalization, tokenization, decoding, and sample sets. Then examine run variability or paired uncertainty as appropriate.

The paper’s 1.8-point example is not a significance threshold. Gains smaller than 1.8 are not automatically meaningless, and gains larger than 1.8 are not automatically reliable.

### 6. Proposed Evaluation Record

| Field | What our project should record |
|---|---|
| Dataset | Version, split, video IDs, signer/session grouping |
| References | Original files, reference count, mapping policy |
| Outputs | Detokenized hypotheses and exact sample order |
| BLEU | Implementation/version, signature, tokenization, case, smoothing/effective-order settings |
| Korean preprocessing | Tokenizer/version, morphology policy if used, Unicode, punctuation, spacing |
| chrF | Implementation/version, character orders, beta, whitespace handling, word-order setting if supported |
| Optional WER | Gloss vocabulary, normalization, edit aggregation, relevant reference set |
| Decoding | Greedy/beam, length penalty, maximum length |
| Selection | Validation criterion and selected checkpoint |
| Repetition | Training seeds and uncertainty reporting |

Only record settings supported by the selected implementation. Explicitly distinguish original character-only chrF from any later word-augmented variant.

### 7. Reproducibility Example

A suitable report structure is:

> We report corpus BLEU-4 and character-only chrF on the same held-out Korean sentence set. Outputs are detokenized before scoring. The scorer version and generated configuration signature, reference count, Korean tokenization, Unicode normalization, and decoding settings are recorded with the results. Gloss WER is reported only for models producing gloss sequences.

This is a template, not a completed experimental claim. Fill in actual settings after choosing and running the scorer.

### 8. How This Changes Our Metric Plan

The metric choices remain BLEU-4 and chrF for sentence translation, with WER reserved for an explicit gloss task. This paper adds a reproducibility requirement:

**A reported score must identify the evaluation procedure, not only the metric name.**

Our final results should therefore include a configuration record and reproducible text artifacts, rather than a table containing unexplained scores alone.

### 9. Limitations

- The examples are from general machine translation, not KSL.
- Standardized scoring does not resolve all paraphrase or semantic evaluation problems.
- Tool defaults can change over versions; the 2018 paper is not current software documentation.
- A signature cannot describe unrecorded external preprocessing or guarantee correct reference pairing.
- Identical scoring makes comparisons clearer but does not control differences in data, supervision, capacity, or training quality.

### 10. Final Synthesis Across the Metric Papers

| Evidence source | Contribution to our plan |
|---|---|
| Popović (2015), chrF | Character-level precision/recall complement |
| Camgoz et al. (2018) | SLT precedent for BLEU and ROUGE-L |
| Ko et al. (2019) | Korean tokenization, multiple references, and accuracy caution |
| Camgoz et al. (2020) | Separate gloss WER and sentence BLEU reporting |
| Papineni et al. (2002) | Original corpus BLEU computation and reference matching |
| Post (2018) | Explicit, consistent preprocessing and score parameterization |

**Proposed decision:** Use documented corpus BLEU-4 plus character-only chrF for generated Korean sentences; optionally add ROUGE-L for comparison. Use gloss WER only when recognition is explicitly evaluated. Supplement overlap metrics with targeted review for non-manual meaning and timing, and retain the settings and outputs required to reproduce every score.

### 11. Literature Review Summary

Post (2018) shows that BLEU varies with hidden preprocessing and configuration choices, reporting differences up to 1.8 points among the examined conventions. The paper introduces SacreBLEU and advocates standardized, explicit scoring. For our KSL project, its central application is to keep references and processing consistent, record actual scorer settings and any external Korean preprocessing, and avoid attributing configuration-induced score differences to model improvements.
