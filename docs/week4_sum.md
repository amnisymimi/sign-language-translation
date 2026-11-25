# Week 4: Cross-Attention Fusion Module

## 1. Objective

The objective of Week 4 was to implement a cross-attention fusion module that combines manual and non-manual features for Korean Sign Language (KSL) translation.

The module receives two temporally aligned feature streams from Week 3:

- **Manual stream:** 126 features per frame, representing hand-related information.
- **Non-manual stream:** 29 features per frame, representing facial expressions and head-related information.

The main goal is to allow both streams to exchange contextual information through bidirectional cross-attention and combine them into a shared feature representation for the downstream translation decoder.

## 2. Fusion Architecture

The implemented architecture consists of four main components:

1. Feature Projection
2. Temporal Information Integration
3. Bidirectional Cross-Attention
4. Residual Gated Fusion

The overall pipeline is:

```text
Aligned Manual Features (126D)
             |
             v
      Feature Projection
             |
          128D
             |
             +--------------------+
                                  |
                                  v
                         Temporal Information
                                  |
                                  v
Aligned Facial Features (29D)     |
             |                    |
             v                    |
      Feature Projection          |
             |                    |
          128D                    |
             |                    |
             +--------------------+
                                  |
                                  v
                     Bidirectional Cross-Attention
                                  |
                                  v
                       Residual Gated Fusion
                                  |
                                  v
                      Fused Features (128D)
                                  |
                                  v
                       Translation Decoder
```

### 2.1 Feature Projection

The manual and facial streams have different input dimensions. Therefore, separate linear projection layers were implemented to map both streams into a common 128-dimensional representation.

| Feature Stream | Input Dimension | Output Dimension |
|---|---:|---:|
| Manual | 126 | 128 |
| Facial | 29 | 128 |

Layer normalization is applied after each projection to normalize the projected representations.

### 2.2 Temporal Information Integration

Temporal information is important because sign-language meaning can depend on the order and timing of movements.

The module incorporates the 16-dimensional temporal encoding generated during Week 3 alignment.

A linear projection maps the temporal encoding from 16 dimensions to 128 dimensions. The resulting temporal representation is added to both the manual and facial streams.

When temporal encoding is unavailable, the model uses sinusoidal positional encoding as a fallback.

This allows both streams to retain temporal information before cross-attention.

### 2.3 Bidirectional Cross-Attention

A bidirectional cross-attention mechanism was implemented using PyTorch `MultiheadAttention`.

It consists of two attention operations:

- **Manual-to-Facial Attention:** Manual features act as queries, while facial features provide keys and values. This allows the manual stream to obtain contextual information from the facial stream.
- **Facial-to-Manual Attention:** Facial features act as queries, while manual features provide keys and values. This allows the facial stream to obtain contextual information from the manual stream.

The attention configuration uses:

| Parameter | Value |
|---|---:|
| Shared dimension | 128 |
| Number of attention heads | 4 |
| Dimension per head | 32 |
| Dropout | 0.1 |

This enables information exchange between the two modalities rather than processing them independently.

### 2.4 Attention Masking

Validity masks are used to identify valid and missing frames in both feature streams.

The module uses the following convention:

- `True`: Valid frame
- `False`: Missing or invalid frame

Since PyTorch's `key_padding_mask` uses the opposite convention, the validity masks are inverted before being passed to the attention layer.

A safe attention mechanism was also implemented to handle cases where an entire sequence has no valid key frames. It temporarily unmasks a zero-valued key to avoid an all-masked attention operation and explicitly zeros the resulting context.

Invalid query positions are also zeroed.

### 2.5 Residual Gated Fusion

After cross-attention, the original stream representations are combined with their respective attention contexts through residual connections.

Layer normalization is applied to the enhanced representations.

A learnable sigmoid gate then determines the contribution of each modality to the final fused representation.

The fusion operation is:

\[
F = G \odot M + (1-G)\odot N
\]

Where:

- \(F\): Fused representation
- \(G\): Learnable fusion gate
- \(M\): Enhanced manual representation
- \(N\): Enhanced non-manual representation
- \(\odot\): Element-wise multiplication

The gate produces feature-wise weights between 0 and 1.

Missing modalities are handled through mask-based fallback behavior:

- If facial information is invalid, the gate is forced to 1, relying on manual information.
- If manual information is invalid, the gate is forced to 0, relying on facial information.
- If both streams are invalid, the fused output is zeroed.

A feed-forward network with GELU activation, dropout, residual connection, and layer normalization is applied to further transform the fused representation.

## 3. Complete Fusion Model

All components were integrated into a single `CrossAttentionFusion` class.

The model accepts:

| Input | Shape | Description |
|---|---|---|
| Manual features | `(B, T, 126)` | Manual feature sequence |
| Facial features | `(B, T, 29)` | Facial feature sequence |
| Manual validity mask | `(B, T)` | Manual frame validity |
| Facial validity mask | `(B, T)` | Facial frame validity |
| Temporal encoding | `(B, T, 16)` | Week 3 temporal information |

The model returns three outputs:

| Output | Shape | Description |
|---|---|---|
| Fused features | `(B, T, 128)` | Combined manual and facial representation |
| Output validity mask | `(B, T)` | Indicates whether at least one stream is valid |
| Fusion gate | `(B, T, 128)` | Feature-wise modality weighting |

The fused feature sequence is designed to serve as the input to the downstream translation decoder.

## 4. Implementation and Testing

### 4.1 Dummy Feature Testing

The module was initially tested using randomly generated dummy inputs to verify the individual components and the complete forward pass.

The dummy configuration used:

| Parameter | Value |
|---|---:|
| Batch size | 2 |
| Sequence length | 195 |
| Manual dimension | 126 |
| Facial dimension | 29 |
| Fused dimension | 128 |

The tests checked:

- Feature projection dimensions.
- Temporal positional encoding.
- Bidirectional cross-attention.
- Attention masking.
- Missing-frame handling.
- Gated fusion.
- Final output dimensions.

The dummy tests completed successfully, including tests involving missing facial information.

### 4.2 Real Feature Testing

The module was then tested using an actual temporally aligned SP8 sample from Week 3.

**Sample video:** `SXPAKOKS220760930`

The loaded feature dimensions were:

| Feature | Shape |
|---|---|
| Manual features | `(33, 126)` |
| Facial features | `(33, 29)` |
| Temporal encoding | `(33, 16)` |
| Frame indices | `(33,)` |

Both streams contained 33 valid frames in this sample.

After adding a batch dimension, the model produced:

| Output | Shape |
|---|---|
| Fused features | `(1, 33, 128)` |
| Output validity mask | `(1, 33)` |
| Fusion gate | `(1, 33, 128)` |

No NaN values were detected in the fused output.

This confirmed that the fusion model could process real aligned features successfully.

### 4.3 Full-Dataset Validation

The fusion module was evaluated across all aligned videos in the SP8 dataset.

The model processed each NPZ file independently while preserving its original sequence length.

The validation checked:

- Expected fused output dimensions.
- Numerical stability.
- NaN and infinity values.
- Successful processing of variable-length sequences.

**Results:**

| Evaluation | Result |
|---|---:|
| Total videos tested | 2,905 |
| Successful | 2,905 |
| Failed | 0 |
| Success rate | 100% |

All 2,905 videos passed the forward-pass validation.

The module consistently generated fused representations with shape `(1, T, 128)`, where \(T\) represents the number of aligned frames in each video.

No runtime or tensor-shape failures occurred during the full-dataset test.

## 5. Fusion-to-Decoder Interface

A wrapper function named `prepare_decoder_input` was implemented to provide a consistent interface for downstream decoder integration.

It accepts:

- Manual feature tensors.
- Facial feature tensors.
- Manual validity masks.
- Facial validity masks.
- Temporal encoding.
- The fusion model.

It returns:

- Fused feature sequence: `(B, T, 128)`
- Output validity mask: `(B, T)`

The output validity mask uses `True` to indicate a valid frame. The downstream decoder must convert the mask if it expects the opposite padding-mask convention.

The interface was tested using the real SP8 sample.

**Test results:**

```text
Decoder input shape: torch.Size([1, 33, 128])
Decoder mask shape: torch.Size([1, 33])
Valid frames: 33
Feature dimension: 128
```

The interface successfully generated the expected output format.

## 6. SP8 Fused Feature Export

A per-video feature export procedure was implemented for the SP8 dataset.

Each aligned NPZ file is processed independently, and the resulting fused representation is saved as a separate compressed NPZ file using its original video ID.

Each output file contains:

| Key | Description |
|---|---|
| `video_id` | Original video identifier |
| `fused_features` | Fused feature sequence `(T, 128)` |
| `output_valid_mask` | Output frame validity mask |
| `fusion_gate` | Feature-wise fusion weights |
| `frame_indices` | Original aligned frame indices |
| `timestamps_ms` | Frame timestamps |
| `manual_valid_mask` | Manual frame validity |
| `facial_valid_mask` | Facial frame validity |
| `feature_dim` | Fused feature dimension (128) |
| `training_status` | Model training status |

The export procedure also generates a processing report and saves the fusion configuration and model checkpoint under the SP8 output directory.

The intended directory structure is:

```text
Cross Attention Fusion/
└── sp8/
    ├── fused_features/
    │   ├── video_id_1.npz
    │   ├── video_id_2.npz
    │   └── ...
    ├── fusion_config.json
    ├── fusion_test_results.csv
    └── fusion_checkpoint_untrained.pth
```

## 7. Model Configuration and Checkpoint

The fusion configuration and model parameters were saved for reproducibility.

| Parameter | Value |
|---|---:|
| Manual dimension | 126 |
| Facial dimension | 29 |
| Temporal dimension | 16 |
| Shared dimension | 128 |
| Attention heads | 4 |
| Dropout | 0.1 |

The checkpoint stores the model state dictionary and configuration metadata.

**Important:** The checkpoint is labelled `untrained`. It preserves the current model initialization and is intended for development and pipeline validation, not as a trained model.

## 8. Limitations and Next Steps

Although the implementation and forward-pass validation were successful, the fusion model has not yet undergone training.

Therefore, the current fused outputs represent randomly initialized model transformations rather than learned sign-language representations.

The current results demonstrate implementation correctness and compatibility with the aligned SP8 dataset, but they do not establish improved recognition or translation performance.

The next steps are:

1. Integrate the fusion module with the translation decoder.
2. Train the fusion and decoder components using the available Korean sentence targets.
3. Evaluate translation performance.
4. Compare manual-only and manual-plus-non-manual configurations.
5. Investigate the contribution of non-manual features to translation performance.

## 9. Conclusion

Week 4 successfully implemented the Cross-Attention Fusion module for combining manual and non-manual features in the KSL translation project.

The implementation includes feature projection, temporal information integration, bidirectional cross-attention, attention masking, missing-modality handling, and residual gated fusion.

The module passed dummy feature tests, real aligned feature tests, and full-dataset validation across all 2,905 SP8 videos, with zero failures.

The decoder interface was also implemented and tested, producing the expected fused feature representation of `(B, T, 128)`.

The main deliverable, a working Cross-Attention Fusion module, has therefore been implemented and validated. Training and translation evaluation remain future integration tasks.
