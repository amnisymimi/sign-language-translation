# Week 5 — Final Dataset Quality Check & Analysis

**Project:** Korean Sign Language → Korean Translation (NIKL Korean–Korean Sign Language Parallel Corpus 2022)  
**Dataset:** Fixed **b8 / x8** multimodal aligned dataset, `sp_3` through `sp_10`  
**Audit date:** 3 December 2026  
**Overall structural-integrity verdict:** **PASS**  
**Model-input preprocessing status:** **REVIEW REQUIRED** — the audit marks all aligned hand streams as pixel-scale-like; normalization in the final model must be documented separately.

## Executive summary

The final read-only quality audit matched and successfully validated **22,194 of 22,194** samples in the fixed x8 split, with **zero missing NPZ files and zero structural validation errors**. The dataset contains **17,887 training**, **1,928 validation**, and **2,379 test** videos. The source `Temporal Aligned` folders hold 23,240 NPZ files across eight NIKL parts; **1,046 are deliberately outside the fixed split** and were not evaluated. Dataset completeness and structural integrity are therefore **100% for the selected 22,194-sample population**, not a claim that every NPZ in the source folders belongs in the experiment.

Across the completed audit, the typical aligned video has approximately **143.92 frames on average**. The mean per-video unavailable-hand-joint rate is approximately **1.679%**, and mean per-video missing-face-detection rate approximately **0.273%**. These overall values are weighted combinations of per-split **rounded means** in `by_split.csv`, so their final digits are approximate, not recomputations from a refreshed individual-row export.

**All 22,194 NPZs were flagged for pixel-scale-like hand coordinates.** This does *not* mean all files are corrupt: it identifies an input-representation/provenance issue requiring confirmation of where hand normalization occurs in the model training pipeline. A previous per-sample export also identified **seven high-missingness videos** and **one additional facial-feature edge case** for human review. These should not be removed automatically.

## 1. Dataset scope and fixed split

The fixed x8 split uses signer-disjoint training, validation, and test sets:

| Split | Source count | Valid NPZs | Coverage | Mean frames | Median frames | Mean unavailable hand joints | Mean missing face frames |
|---|---:|---:|---:|---:|---:|---:|---:|
| Train | 17,887 | 17,887 | 100.0% | 142.27 | 133 | 1.711% | 0.213% |
| Validation | 1,928 | 1,928 | 100.0% | 150.21 | 138 | 1.891% | 0.901% |
| Test | 2,379 | 2,379 | 100.0% | 151.21 | 137 | 1.262% | 0.213% |
| **Total** | **22,194** | **22,194** | **100.0%** | **≈143.92** | — | **≈1.679%** | **≈0.273%** |

**Signer assignments:** Train = J, JHJ, LSH, PHS, YJ; validation = MK, MY; test = SJ. The split is constructed to exclude shared conversation slots and exact repeated Korean sentences across splits. The **canonical conversation-slot ID** is computed from the numeric part of the video ID by adding `(10 - part_number) × 10`, rather than by dropping the final two digits. The corrected metadata checker reported **zero cross-split ID, signer, conversation-slot, and exact-sentence overlaps**.

### Coverage by NIKL part

| Part | Labeled / selected | Valid NPZs | Mean frames | Mean missing hand joints | Mean missing face frames |
|---|---:|---:|---:|---:|---:|
| sp_3 | 2,729 | 2,729 | 143.96 | 1.676% | 0.267% |
| sp_4 | 2,749 | 2,749 | 143.09 | 1.674% | 0.267% |
| sp_5 | 2,750 | 2,750 | 145.29 | 1.672% | 0.293% |
| sp_6 | 2,753 | 2,753 | 143.59 | 1.656% | 0.302% |
| sp_7 | 2,771 | 2,771 | 144.28 | 1.694% | 0.301% |
| sp_8 | 2,769 | 2,769 | 142.05 | 1.675% | 0.222% |
| sp_9 | 2,768 | 2,768 | 142.72 | 1.704% | 0.283% |
| sp_10 | 2,905 | 2,905 | 146.24 | 1.675% | 0.248% |

The fixed split is version-specific. Counts and performance numbers from the earlier four-part x4 split must **not** be compared directly with this eight-part split unless the underlying validation/test population is identical.

![Fixed split counts by part](figures/split_part_counts.png)

*Figure 1. Fixed split composition from JSONL labels. The 22,194 selected samples are distinct from the 23,240 NPZ paths present in the source folders.*

## 2. Integrity and temporal-alignment validation

The audit checked the expected sample IDs against available NPZ filenames and loaded the aligned streams. Its structural checks covered video ID correspondence, increasing frame indices and timestamps, expected tensor dimensions (**hand: 126, face: 29, concatenated: 155 features per frame**), concatenation consistency, validity masks, and handling of invalid values.

| Integrity measure | Final result |
|---|---:|
| Expected labeled samples | **22,194** |
| Matching aligned NPZs found | **22,194** |
| Successfully validated NPZs | **22,194** |
| Structurally invalid NPZs | **0** |
| Missing NPZs | **0** |
| Source NPZs outside this split | **1,046** |
| Audit status | **PASS / COMPLETE** |

An earlier pass temporarily failed to read one `sp_5` file (`SXPAKOKS220993100.npz`, OS error `[Errno 22] Invalid argument`) from the Google Drive virtual filesystem. That single file was successfully read on retry, bringing the structural error count to **zero**. The first full scan took approximately **5 h 23 min**; the successful resumed pass reused **22,193 cached sample results** and finished in approximately **5 seconds**. This is a recovery detail, **not a persistent dataset defect**.

These checks establish **structural and metadata consistency**. They do not verify whether the original video semantics match the Korean sentence, whether every individual facial landmark was detected, or whether the final model normalization is applied correctly.

## 3. Sequence length analysis

Across the completed x8 split, mean aligned sequence length is approximately **143.92 frames**. Split means range from **142.27** in train to **151.21** in test, indicating a modest variation across partitions. The length histogram is right-skewed, with most videos concentrated in a substantially shorter range than the longest clips; variable-length batch padding and attention masks therefore remain necessary.

![Aligned sequence-length histogram](figures/sequence_length_histogram.png)

*Figure 2. Number of aligned frames per sample, using the full 22,194-NPZ audit. A previously exported 22,193-row per-sample snapshot had a median of 134, IQR of 102–174 and a range of 30–687 frames; these exact per-sample percentiles should be refreshed from the final export before citation as final-run statistics.*

## 4. Manual and facial feature availability

![Missingness summary](figures/missingness_summary.png)

*Figure 3. Unweighted means of per-video missingness percentages. Hand missingness refers to the 42 hand joints/frame; face missingness is frame-level detection; joint hand–face missingness follows the alignment mask.*

- **Hand stream:** Approximate mean unavailable joint rate **1.679%**. The availability measure reflects `hand_joint_available_mask`, including its interpolation policy; an unavailable joint is not necessarily a missing entire frame.
- **Face stream:** Approximate mean missing-detection-frame rate **0.273%**. Validation has higher face-detection missingness (**0.901%**) than train/test (**0.213%** each), warranting monitoring without implying serious systematic failure.
- **Aligned hand–face frames:** The aggregate alignment-missingness figure is likewise approximately **0.273%**, based on the available alignment mask.
- **Granularity limitation:** Standard aligned NPZs do not supply a complete per-point validity mask for all **478 facial landmarks**; consequently, **facial landmark-level missingness cannot be quantified** from these files. If required, use Person 2's original face extraction outputs rather than claiming frame-level detection is equivalent to 478-point availability.

Missingness values are descriptive statistics, not evidence that the model fully handles masked values: masking and NaN replacement in the actual training loader must still be checked.

## 5. Korean label and split consistency

The JSONL labels and their associated NPZ video IDs were matched for all **22,194** selected samples. The corrected split checker found **no cross-split duplicates** in sample IDs, signer identities, canonical conversation slots, or exact sentence strings. Validation of the annotation's *semantic correctness* was outside scope.

| Split | Mean Korean sentence length | Median |
|---|---:|---:|
| Train | 27.25 characters | 26 |
| Validation | 28.38 characters | 27 |
| Test | 28.02 characters | 27 |

![Korean label length distribution](figures/label_length_histogram.png)

*Figure 4. Korean sentence-length histograms from the complete JSONL label metadata. Absolute bar heights differ partly because train is much larger than validation/test.*

## 6. Low-quality sample screening and prioritization

The final audit flagged **22,194/22,194** structurally valid NPZs because its coordinate-scale heuristic detected **pixel-scale-like hand input** in every aligned hand stream. Thus, `flagged_npz_count = 22,194` is a **universal preprocessing warning**, **not** a count of 22,194 broken files or 22,194 severe landmark failures.

In the **previous 22,193-valid-sample per-video CSV export**, seven videos met at least one configured high-missingness threshold (**>20% missing hand joints, >20% missing face-detection/alignment frames, or <15 frames**). One further video was an edge case with **20.388% invalid facial feature values**, although face detection was missing for exactly **20.000%** of frames and therefore did not trigger the strict `>20%` frame threshold.

| Video ID (from previous per-video export) | Split | Part | Frames | Unavailable hand joints | Missing face frames | Reason to review |
|---|---|---|---:|---:|---:|---|
| `SXPAKOKS220767080` | train | sp_3 | 78 | 0.763% | 20.513% | Face detection >20% |
| `SXPAKOKS220779820` | train | sp_7 | 160 | 0.655% | 20.000% | Face-feature invalidity >20% (edge) |
| `SXPAKOKS220835740` | train | sp_9 | 62 | 2.995% | 20.968% | Face detection >20% |
| `SXPAKOKS220899020` | train | sp_7 | 78 | 3.144% | 21.795% | Face detection >20% |
| `SXPAKOKS220977410` | val | sp_6 | 86 | 0.221% | 22.093% | Face detection >20% |
| `SXPAKOKS221002080` | train | sp_3 | 169 | 23.190% | 3.550% | Hand joints >20% |
| `SXPAKOKS221003620` | train | sp_7 | 411 | 22.466% | 4.380% | Hand joints >20% |
| `SXPAKOKS221039490` | val | sp_4 | 88 | 0.649% | 28.409% | Face detection >20% |

**Status of this candidate table:** These are verified records from the **earlier** `sample_quality.csv` (22,193 rows), **not a refreshed list generated after the final 22,194-file PASS**. The final aggregate coverage and means in this report come instead from the updated `summary.json`, `by_split.csv`, and `by_part.csv`. The extra successfully retried sample has not yet been incorporated into the provided individual-row export; refresh `sample_quality.csv`/`flagged_samples.csv` before claiming this candidate list is exhaustive for the final run. See `tables/review_candidates_previous_run.csv`.

All eight entries are **review candidates**, not automatic exclusions. Any removal, trimming change, or reassignment should be approved by the team and versioned without contaminating held-out evaluation sets.

## 7. Interpretation of the pixel-coordinate warning

All 22,194 aligned NPZs triggered the audit's pixel-coordinate magnitude heuristic. This indicates that `X_manual_hand` likely contains unnormalized pixel-space x/y values even though the facial stream uses normalized features. The audit's **PASS** confirms structural integrity, **not** a normalized model-ready representation.

Because the team's final model may normalize hands **inside its data loader**, this flag alone does not establish a faulty model or invalidate existing translation scores. Before the final handoff, confirm and record:

1. Whether `hand_model_input_normalized` or a specified per-frame/per-clip transformation is used at model input.
2. Whether that transformation is identical during train, validation and test inference.
3. Whether mask and padding semantics are preserved; whether invalid facial values are masked or replaced safely.
4. Whether any new normalized aligned export would be separately versioned instead of modifying the original Drive files in place.

Do **not** silently rename the existing aligned files as normalized or treat all pixel warnings as low-quality videos.

## 8. Reproducibility, evidence, and limitations

**Inputs:** fixed `train_x8.jsonl`, `val.jsonl`, and `test.jsonl`; Person 2's `Temporal Aligned/align_sp3` to `align_sp10` NPZ exports.  
**Audit code:** `features/quality/run_week5_quality_audit.py`, with canonical conversation-slot check and progress/resume functionality.  
**Method:** read-only scan of a Google Drive mounted filesystem; report files were saved separately.  
**Version and date:** final completed integrity audit 3 December 2026.  
**Per-sample provenance:** the previously uploaded per-sample CSV snapshot has 22,193 rows, while the final report has 22,194; do not merge them without regenerating the CSV.

Source artifacts retained alongside this report:

- `tables/summary.json` — final PASS, source population and completion checks.
- `tables/by_split.csv` — final split-level quality summary.
- `tables/by_part.csv` — final part-level quality summary.
- `tables/review_candidates_previous_run.csv` — provisional low-quality candidates from the earlier per-video export.
- `figures/*.png` — four visualizations from the latest completed run (converted from the provided WEBP previews for Markdown compatibility).

**Limitations:** per-point face landmark missingness is unavailable; label correctness is only structurally checked; the final model normalization route has not been independently inspected; quality thresholds are heuristics; older individual-row CSVs omit the single successfully retried file.

## 9. Week 5 checklist and conclusion

| Official Week 5 task | Evidence / status |
|---|---|
| Validate final dataset integrity | **PASS:** 22,194 valid; 0 missing, 0 structurally invalid |
| Check missing hand and facial landmarks | Hand-joint and face-frame/feature availability analyzed; **478-point face landmark check unavailable** |
| Analyze sequence length distribution | Completed; histogram and split means |
| Check label consistency | Completed for metadata keys, split rules, ID joins and exact strings; semantics not audited |
| Identify problematic or low-quality samples | Automated flags produced; previous-run eight-candidate review list retained, pending refreshed per-video export |
| Summarize dataset statistics | Completed at split/part level |
| Prepare dataset analysis tables and figures | Completed: three final summary tables and four figures |

**Conclusion.** The fixed eight-part, 22,194-sample aligned dataset has **complete path coverage and passes the final structural and split-consistency audit**. Remaining research-hand-off items concern **normalization provenance**, targeted manual review of unusual masking patterns, and an optional refreshed per-video CSV export—not any identified missing or structurally invalid NPZs.
