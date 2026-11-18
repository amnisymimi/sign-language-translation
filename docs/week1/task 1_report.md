# Week 1 — Literature Review & Baseline Design (KSL Translation)
**Task 1: Study CNN, RNN/LSTM, and Transformer approaches.**

### What Can Be Applied to Our Project?

Our project aims to investigate how hand movements and facial information contribute to Korean Sign Language translation. At this Week 1 stage, the following are possible design ideas, not completed implementations.

#### 1. Separate Spatial and Temporal Modelling

The paper separates learning what a sign looks like from learning how it develops over time.

- **Spatial modelling:** Represent hand shapes, positions, and facial information in individual frames.
- **Temporal modelling:** Learn how those representations change across a sequence.

We could investigate either of these input approaches:

| Candidate approach | Frame representation | Temporal model |
|---|---|---|
| Image-based | CNN features from hand and face crops | LSTM, BLSTM, or Transformer |
| Keypoint-based | Projected hand landmarks and facial features | LSTM, BLSTM, or Transformer |

The keypoint-based option would be our adaptation; this paper evaluates dominant-hand image crops.

#### 2. Consider a BLSTM as a Temporal Baseline

A BLSTM processes a sequence in both forward and backward directions. This lets a frame’s representation incorporate information from earlier and later frames.

For a recorded sign-language video, this could help interpret movements whose meaning becomes clearer from surrounding context.

A possible translation baseline is:

**Hand and face representations → BLSTM encoder → attention-based text decoder → Korean sentence**

The text decoder is an addition for our project. The paper itself predicts gloss sequences rather than natural-language sentences.

Because a BLSTM uses future frames, this baseline would suit offline video translation. A strictly live system would need a different approach or limited look-ahead.

#### 3. Explore Temporal Convolution for Local Movement

The paper combines temporal convolution with recurrent modelling:

- **Temporal convolution:** Captures short movement patterns across neighbouring frames.
- **BLSTM:** Models broader sequence context.

We could test whether temporal convolution before the encoder helps represent short hand movements or changes in facial features.

However, temporal pooling reduces time resolution. Excessive pooling could remove brief facial cues or obscure the timing differences we want to investigate.

#### 4. Use CTC Only When Suitable Gloss Labels Are Available

If our chosen dataset provides ordered gloss sequences, CTC could support a recognition baseline without requiring exact sign timestamps.

**Visual features → temporal encoder → gloss probabilities → CTC training**

This could help us evaluate whether the model learns useful sign representations before attempting full translation.

CTC alone would not generate a grammatically reordered Korean sentence. A translation decoder would still be needed.

If the dataset contains only sentence translations, we cannot directly apply this paper’s gloss-supervised training procedure without obtaining suitable gloss annotations.

#### 5. Consider Staged Training if End-to-End Learning Is Difficult

The paper suggests a possible training strategy:

1. Train an initial recognition model.
2. Generate approximate video-to-gloss alignment distributions.
3. Use these distributions to improve the visual feature extractor.
4. Refine the sequence model using the improved features.

This may be useful if a future image-based model struggles to learn visual features from limited data.

However, staged training adds complexity and can propagate errors from the initial alignment estimates. We should first establish a simple baseline and consider this strategy only if experiments justify it.

#### 6. Adapt the Ideas to Our Hand–Face Timing Question

The paper studies alignment between video segments and gloss labels. Our project would investigate a different relationship: the timing between hand movements and facial information.

A possible controlled experiment is:

| Experiment | Input | Question |
|---|---|---|
| Hand-only baseline | Hand features | How well can the model translate using manual information? |
| Aligned hand + face | Hand and face features from matching timestamps | Does adding facial information improve translation? |
| Temporally shifted face | Hand features with facial features shifted earlier or later | Does correct relative timing affect translation quality? |

These experiments are proposed extensions, not experiments conducted in Cui et al. (2017).

We should keep the data split, model settings, and evaluation procedure consistent. Shifting must also handle sequence boundaries and missing detections carefully.

Improvement from adding facial features would show that facial information is useful. Additional degradation after shifting facial features would provide evidence that the model benefits from their temporal alignment, although it would not by itself prove understanding of facial grammar.

#### Main Takeaway for Our Project

This paper provides ideas for combining spatial features with temporal modelling and learning recognition from weak temporal supervision. We could use these ideas to design a baseline, then add a sentence decoder and controlled hand–face experiments to address our translation research question.

---

## Paper 01 — Neural Sign Language Translation (Camgoz et al., 2018)

### Paper identification and sources

- **Paper page:** https://openaccess.thecvf.com/content_cvpr_2018/html/Camgoz_Neural_Sign_Language_CVPR_2018_paper.html
- **Reference:** Camgoz, N. C., Hadfield, S., Koller, O., Ney, H., & Bowden, R. (2018). Neural Sign Language Translation. In *Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition* (pp. 7784–7793).

### 1. Brief Model Background

This section explains general concepts; it is not a list of models all evaluated in this paper.

| Model | How it works | Role in sign-language translation |
|---|---|---|
| CNN — Convolutional Neural Network | Learns spatial patterns through convolutional filters | Converts frames into visual feature vectors |
| RNN — Recurrent Neural Network | Processes a sequence step by step, updating a hidden state | Models changes across frames |
| LSTM — Long Short-Term Memory | An RNN variant with a memory cell and input, forget, and output gates | Preserves useful information over longer sequences |
| GRU — Gated Recurrent Unit | An RNN variant with reset and update gates | Models sequences with a simpler gated structure than an LSTM |
| Transformer | Uses attention to combine information across sequence positions, together with positional information | Can encode visual sequences and decode translated text |

A standard 2D CNN processes spatial information in individual frames; temporal modelling requires an additional mechanism. RNNs process sequences recurrently. Transformers do not depend on recurrent hidden-state updates; encoder positions can be processed in parallel, while autoregressive text generation still proceeds word by word.

CNNs can be combined with either recurrent models or Transformers. LSTM and GRU are types of RNN.

### 2. Purpose and Problem

This paper studies translating continuous sign-language videos into natural written sentences, rather than only recognizing individual signs.

Sign languages have their own grammar and word order. Replacing each recognized sign with a spoken-language word does not necessarily produce a correct sentence.

Simplified illustration:

- **Recognized sign labels:** YESTERDAY / I / SHOP / GO
- **Natural translation:** I went to the shop yesterday.

This is an illustrative example, not a quotation from the paper or an exact KSL grammar example.

### 3. Architecture and Figure

![Figure 2: CNN spatial embeddings, tokenization, RNN encoder, attention, and RNN decoder.](assets/camgoz_2018_figure2.png)

*Figure 2 from Camgoz et al. (2018), Neural Sign Language Translation, p. 7786. Diagram supplied from the paper. Source: the paper linked above.*

**Frame-level overview:** Video → CNN features → RNN encoder → attention + RNN decoder → translated sentence.

The full figure also includes a tokenization layer: the paper investigates frame-level and gloss-level input tokenization. This is an attention-based CNN–RNN system, not a Transformer. The authors compare LSTM and GRU recurrent units.

| Component | Function | How it works |
|---|---|---|
| CNN / spatial embedding | Extract visual information | Converts each frame into a learned numerical feature vector |
| Tokenization layer | Define the sequence units | Uses frame-level representations or gloss-level units; gloss-level tokenization exploits recognition alignment |
| RNN encoder | Model temporal context | Processes input vectors and produces hidden states containing sequence information |
| Attention | Provide relevant source information for each output word | Computes weights over encoder outputs and forms a weighted context vector |
| Word embedding | Represent input words for the decoder | Projects word representations into learned dense vectors |
| RNN decoder | Generate the target sentence | Uses its state, the previous word, and attention context to predict the next word |

### How to Read the Figure

1. **Bottom left — spatial embedding:** Each video frame passes through a CNN to produce a feature vector.
2. **Tokenization layer:** The visual feature sequence is represented using the chosen input units.
3. **Left — encoder:** Stacked RNN layers process the input sequence. The figure shows the reversed input order used in this paper.
4. **Bottom right — word embedding:** The decoder receives a beginning-of-sentence token (`<bos>`) and then previous words as embedded vectors.
5. **Right — decoder:** Recurrent layers maintain information about the generated sentence.
6. **Top right — attention and FC:** Attention provides source context; fully connected output layers produce word scores, which are converted into probabilities. Decoding continues until an end-of-sentence token (`<eos>`) is generated.

The arrows show information flow. They do not mean each frame corresponds to exactly one output word. Input videos typically contain many more frames than output words.

### Step-by-Step Example

1. Split a video into frames.
2. Extract a visual feature vector from each frame using the CNN.
3. Encode the feature sequence using the RNN encoder.
4. For each output word, calculate attention over the encoder outputs.
5. Use the resulting context and decoder state to predict a word.
6. Feed the previous word into the next decoding step and repeat until `<eos>`.

An illustrative output is: `<bos> → I → went → to → the → shop → yesterday → <eos>`.

During training, reference sentences provide supervision. Prediction loss is backpropagated to update the trainable components. Attention weights are learned rather than manually assigned frame-to-word matches.

### 4. Experimental Approaches and Results

A **gloss** is a written label representing a sign. A gloss sequence is not yet a natural target-language sentence.

| Approach | Input → output | Test BLEU-4 ↑ |
|---|---|---:|
| Gloss2Text | Ground-truth glosses → sentence | 19.26 |
| Sign2Text | Video → sentence directly | 9.58 |
| Sign2Gloss2Text | Video → predicted glosses → sentence | 18.13 |

BLEU-4 measures n-gram overlap with reference translations, including sequences of up to four words. These scores are not accuracy percentages.

**Finding:** Predicted glosses substantially improved translation compared with direct video-to-text translation in these experiments. Ground-truth glosses provide a reference without recognition errors, not a universal upper bound for future translation models.

### 5. Dataset Contribution

The paper introduces **RWTH-PHOENIX-Weather 2014T**, with German Sign Language weather videos, gloss annotations, and German sentence translations.

The dataset and reported scores concern German Sign Language, not Korean Sign Language.

### 6. Relevance to Our KSL Hand-and-Face Project

This paper supports the distinction between recognition and translation, the need to model temporal sequences, and the use of an attention-based encoder–decoder baseline.

One possible baseline is to first extract hand keypoints and facial features, then use a learned projection to adapt those features for the temporal encoder instead of using the original raw-frame CNN input stage:

**Aligned hand and face features → feature projection → temporal encoder → attention-based decoder → Korean sentence.**

This is a proposed adaptation, not the architecture evaluated in the paper. Features must be aligned by video and frame before combining them.

#### What Does “Replace the Raw-Frame CNN Stage” Mean?

In the original frame-level approach, a CNN converts image pixels into a feature vector for the temporal encoder. If we choose a keypoint-based approach, we would first build or adopt an extraction pipeline that produces numerical hand landmarks and facial measurements. The translation model could then take those features as input instead of processing image pixels with that CNN.

- **Original input stage:** RGB frame → CNN → visual feature vector.
- **Possible project input stage:** Proposed aligned hand and face features → learned linear projection → input vector for the temporal encoder.

For illustration, if we choose 21 landmarks per hand with three values per landmark, flattening both hands would give 126 values per frame. If we also choose 24 facial features, concatenation would give a 150-value vector. These feature counts are hypothetical design choices, not completed extraction results or requirements. A trainable linear layer could map that vector into 256 values: `Linear(150, 256)`. The size 256 is an illustrative design choice, not a requirement from the paper.

For frame t, the projection computes `e_t = W x_t + b`. The weights W and bias b are learned through the translation training loss. Across T frames, this changes the shape from `(T, 150)` to `(T, 256)` while preserving the time dimension.

The projection mixes and reweights the input features into a representation the encoder can use. It does not extract landmarks from images, create additional observations, or model movement across frames by itself. A GRU, LSTM, or Transformer encoder performs the temporal modelling afterward.

A learned projection is an optional input adapter. Some recurrent encoders can directly accept the 150-dimensional feature vectors. Any extraction tool we select may also use neural networks internally; this proposal changes the input stage of the translation model, not necessarily every CNN used anywhere in preprocessing.


The paper does not specifically evaluate the timing relationship between hand movements and facial expressions. Additional literature is needed for that research question.

### 7. Literature Review Summary

Camgoz et al. (2018) formulated sign language translation as a sequence-to-sequence problem using CNN visual features and attention-based recurrent encoder–decoder networks. They introduced PHOENIX14T and demonstrated the benefit of gloss-based intermediate representations in their experiments. This work provides a foundation for translation baseline design, while leaving explicit hand–face temporal modelling outside its experimental scope.


---

## Paper 02 — Neural Sign Language Translation based on Human Keypoint Estimation (Ko et al.)

- **Paper page:** https://arxiv.org/abs/1811.11436
- **Reference:** Ko, S.-K., Kim, C. J., Jung, H., & Cho, C. (2019). *Neural Sign Language Translation based on Human Keypoint Estimation*. arXiv:1811.11436v2.

### 1. Purpose and Problem

The paper investigates translating sign-language videos using human keypoint coordinates rather than learning the translation directly from raw image pixels.

Sign-language datasets are difficult to collect. With limited training data, differences in background, signer appearance, position, and scale can make learning difficult. Extracted landmarks provide a compact representation focused on the signer’s movements and configuration.

The authors introduce a Korean Sign Language dataset for emergency situations and evaluate keypoint-based translation models.

### 2. Model Pipeline

![Figure 4: Human keypoint extraction, normalization, GRU encoder, and GRU decoder.](assets/ko_keypoint_figure4.png)

*Figure 4 from Ko et al., Neural Sign Language Translation based on Human Keypoint Estimation, supplied arXiv manuscript, p. 5. Diagram supplied from the paper linked above.*

**Reading the figure:** The left side extracts and normalizes landmarks before passing them through stacked encoder GRUs. The right side uses stacked decoder GRUs, token embeddings, and softmax outputs to generate a sentence. The example English words illustrate decoding; the dataset annotations are Korean. Attention variants and a Transformer are evaluated separately in the paper, but are not explicitly drawn in this simplified GRU diagram.

**Video → OpenPose keypoints → coordinate normalization → sampled frame sequence → sequence-to-sequence model → Korean sentence**

| Component | Function | How it works |
|---|---|---|
| OpenPose | Extract visual landmarks | Estimates 2D coordinates for face, hand, and body landmarks in each frame |
| Coordinate normalization | Reduce position and scale variation | Standardizes x and y coordinates separately using their respective means and standard deviations within the frame’s keypoint vector |
| Frame sampling | Control sequence length and augment training data | Samples frames distributed across a video; repeated sampling creates different training sequences |
| GRU encoder | Model movement over time | Reads keypoint feature vectors and produces hidden states containing temporal information |
| Attention, where used | Provide relevant source context | Weights encoder outputs differently for each output step |
| GRU decoder | Generate translated text | Uses its state, previous token, and source context to predict the next token |
| Transformer alternative | Translate using attention without recurrence | Uses positional information and attention to encode the input and generate the target sequence |

OpenPose itself is a learned visual detector. The distinction is that the translation model receives landmark coordinates rather than raw frames or CNN appearance features.

### 3. How the Model Works

1. **Extract landmarks:** Run OpenPose on video frames. The paper reports using 124 keypoints, each with x and y coordinates.
2. **Build frame vectors:** Flatten each frame’s coordinates into 248 values: `124 × 2 = 248`.
3. **Normalize coordinates:** For each frame, collect all x coordinates and all y coordinates separately. Subtract each coordinate vector’s mean and divide by its standard deviation, then concatenate the normalized vectors.
4. **Sample frames:** The experiments consider 10, 20, 30, 40, or 50 frames. The default configuration uses 50 sampled frames and repeated sampling for augmentation.
5. **Encode the sequence:** A recurrent encoder learns information about how the landmarks change over time. Alternatively, the Transformer encodes the sequence using attention.
6. **Generate text:** The decoder predicts target tokens sequentially until an end-of-sequence token is produced. Attention-based models access relevant source information during generation.
7. **Train against references:** Predicted token probabilities are compared with reference Korean annotations to update the translation model.

For 50 sampled frames, the input can be arranged as **`(50, 248)`**, with one feature vector per row. This is an equivalent sequence-first representation of the paper’s feature dimensions.

The authors use Korean morphological analysis with the Kkma tagger in KoNLPy to tokenize the target sentences. Consequently, generated tokens should not always be interpreted as whitespace-separated words.

### 4. Models and Results

The recurrent architecture illustrated in the paper uses GRU cells. The experiments compare a recurrent baseline, two attention-based recurrent variants, and a Transformer.

| Model | Main characteristic | Reported test BLEU |
|---|---|---:|
| Vanilla seq2seq | Recurrent encoder–decoder without attention | 50.80 |
| Bahdanau attention | Recurrent model using additive attention | 63.38 |
| Luong attention | Recurrent model using Luong attention | 65.26 |
| Transformer | Attention-based model without recurrent cells | 66.58 |

**Main finding:** Attention improves BLEU over the vanilla recurrent baseline in these experiments. The Transformer obtains the highest test BLEU in this table, while other metrics do not all rank the models identically.

These are the paper’s reported BLEU scores, not accuracy percentages. Do not directly compare them with Camgoz et al.’s results: the datasets, languages, reference annotations, and evaluation settings differ.

### 5. KETI Dataset

- **14,672 videos**, recorded at 30 frames per second from front and side camera views.
- **14 signers**.
- **419 word items and 105 sentence items** related to emergencies.
- Gloss annotations and Korean natural-language annotations.
- Five natural-language reference sentences for each of the 105 sentence items.
- Training and validation use ten signers; testing uses four different signers.

The test split evaluates generalization to unfamiliar signers. The dataset has a restricted emergency-domain sentence inventory, so these results do not establish unrestricted KSL translation ability.

### 6. Relevance to Our Hand-and-Face Project

This paper is a direct precedent for translating structured landmark features into Korean text. A future feature-extraction pipeline could play a similar role to its OpenPose stage. We would need to choose the landmark detector, coordinate representation, facial features, and missing-detection handling before implementation.

The following formats are illustrative candidates, not agreed specifications or existing outputs. Here, T is the number of frames.

| Feature | Candidate format | Possible per-frame representation |
|---|---|---|
| Hand landmarks | `(T, 2, 21, 3)` | Flatten to `(T, 126)` if retaining all three values |
| Facial features | `(T, 24)` | Keep as `(T, 24)` |
| Combined input | Features aligned by video ID and frame | Concatenate to `(T, 150)` |

**Possible adapted pipeline:** Aligned hand and face features → normalization / feature projection → GRU or Transformer encoder → decoder → Korean text.

This is a proposed adaptation, not the paper’s exact architecture. We must handle missing detections using validity masks and choose normalization suitable for our specific feature types. Facial measurements should not automatically be normalized as though they were raw coordinate vectors.

Using hands and face together does not itself prove that their temporal relationship improves translation. To examine our research question, compare:

1. Hand-only input.
2. Aligned hand-and-face input.
3. Hand-and-face input with the facial sequence shifted in time.

Use the same data splits, training settings, and evaluation procedure across these comparisons. When shifting features, control sequence boundaries and masks to avoid introducing unrelated artifacts. These are proposed project experiments, not experiments reported in this paper.

### 7. Limitations for Our Research Question

- The paper does not isolate the effect of hand–face temporal alignment.
- Landmark coordinates may miss appearance details, and detector errors affect the translation input.
- Performance in a limited emergency domain may not transfer to broader KSL datasets.
- Its 2D landmark inputs may differ from the hand coordinates and facial measurements we eventually choose.

### 8. Literature Review Summary

Ko et al. investigated Korean Sign Language translation using normalized human keypoints extracted from the face, hands, and body. They evaluated recurrent encoder–decoder models and a Transformer on the KETI emergency-domain dataset. Their results support keypoint-based translation as a practical approach, although the study does not isolate the contribution of hand–face temporal alignment.

---

## Paper 03 — Sign Language Transformers (Camgoz et al., 2020)

- **Paper page:** https://arxiv.org/abs/2003.13830
- **Reference:** Camgoz, N. C., Koller, O., Hadfield, S., & Bowden, R. (2020). *Sign Language Transformers: Joint End-to-end Sign Language Recognition and Translation*. CVPR.

### 1. Purpose and Problem

The authors aim to improve video-to-sentence translation by training sign recognition and translation together. Earlier work showed that gloss representations help translation, but a separate recognition-then-translation pipeline can make translation depend heavily on recognition errors.

Their solution is a shared Transformer encoder that learns useful video representations under two training signals: recognition of gloss sequences and generation of written sentences.

**Central idea:** Use gloss supervision to help the encoder learn, while letting the translation decoder access the encoder’s continuous representations directly.

### 2. Architecture and Figure

![Figure 2: Sign Language Recognition Transformer and Sign Language Translation Transformer with CTC supervision.](assets/camgoz_2020_figure2.png)

*Figure 2 from the supplied Camgoz et al. (2020) manuscript. A detailed overview of a single-layered Sign Language Transformer. Source: the paper linked above.*

**Main translation path:** Video frames → CNN spatial embeddings + positional encoding → Transformer encoder → Transformer decoder → translated sentence.

**Auxiliary recognition branch:** Transformer encoder outputs → linear layer + softmax → gloss probabilities → CTC recognition objective.

The diagram shows one encoder layer and one decoder layer for clarity. It does not imply that every experiment uses only one layer.

| Component | Function | How it works |
|---|---|---|
| CNN / spatial embedding (SE) | Represent visual content | Converts frames into numerical features |
| Positional encoding (PE) | Supply sequence-order information | Adds temporal position information to input embeddings |
| Encoder self-attention | Model relationships across video frames | Each frame representation attends to relevant frame representations |
| Feed-forward network (FF) | Transform representations | Applies learned nonlinear transformations at each sequence position |
| Add & Normalize | Support stable training | Combines residual connections with layer normalization |
| Recognition output head | Predict gloss probabilities | Maps encoder outputs to probabilities over gloss labels |
| CTC objective | Train sequence-level sign recognition | Sums over valid frame-to-gloss alignments without requiring manually labelled sign timings |
| Word embedding (WE) | Represent target tokens | Converts previous target words into numerical vectors |
| Masked decoder self-attention | Model the generated sentence prefix | Prevents access to future target words |
| Encoder–decoder attention | Connect output words with visual context | Lets the decoder attend to the encoder’s representations |
| Linear + softmax output | Predict the next word | Converts decoder outputs into target-vocabulary probabilities |

### 3. How to Read the Figure

1. **Bottom left:** Each frame passes through the CNN, and positional encoding is added.
2. **Left green block (SLRT):** Self-attention and feed-forward layers form the Sign Language Recognition Transformer encoder.
3. **Top left:** A gloss prediction head and CTC provide recognition supervision during training.
4. **Bottom right:** A beginning token and previous words are embedded and supplied with positional information.
5. **Right orange block (SLTT):** Masked self-attention reads the sentence prefix; encoder–decoder attention accesses video representations; the feed-forward layer transforms the result.
6. **Top right:** Linear and softmax layers predict the next word. Decoding continues until `<eos>`.

**Important distinction:** CTC is a training objective, not an extra temporal encoder layer. The translation decoder attends to encoder outputs; it does not need to receive a hard, decoded gloss sequence first.

### 4. Joint Training and CTC

The training objective combines recognition and translation losses:

`L = λ_R × L_recognition + λ_T × L_translation`

- **Recognition loss:** Encourages the encoder to predict the correct gloss sequence using CTC.
- **Translation loss:** Encourages the decoder to generate the reference sentence.
- **Loss weights:** Control the relative influence of the two tasks.

CTC permits repeated frame-level labels and a blank symbol. Collapsing repeats and removing blanks maps a frame-level prediction path to a gloss sequence. Training sums over valid paths rather than requiring exact frame boundaries for every sign.

CTC preserves input order, which suits frame-to-gloss recognition. The translation decoder handles differences between sign order and target-language word order.

**Annotation requirement:** The joint approach requires gloss sequences and sentence translations during training, but not frame-level gloss timestamps. Ground-truth glosses are not required as translation inputs at inference time. This is gloss-supervised training, even though translation does not pass through a discrete gloss bottleneck.

### 5. Results on PHOENIX14T

The following values are from Table 1 of the uploaded manuscript.

| Video-to-text system | Development BLEU-4 ↑ | Test BLEU-4 ↑ | Test WER ↓ |
|---|---:|---:|---:|
| Earlier Sign2Text baseline (2018) | 9.94 | 9.58 | — |
| Transformer Sign2Text without joint recognition loss | 20.69 | 20.17 | — |
| Joint model labelled “Best Recog.” | 22.12 | 21.80 | 24.49 |
| Joint model labelled “Best Trans.” | 22.38 | 21.32 | 26.16 |

BLEU-4 evaluates translation overlap with references; WER evaluates errors in recognized gloss sequences. Neither is a sentence-accuracy percentage. Lower WER and higher BLEU are better.

The paper’s “Best Trans.” configuration has higher development BLEU but lower test BLEU than its “Best Recog.” configuration. **22.38 is a development score, not a test score.**

**Findings:** The Transformer Sign2Text system improves substantially over the earlier recurrent video-to-text baseline. Joint gloss supervision improves translation further in the reported experiments. These comparisons involve complete systems and training choices, so they do not isolate self-attention as the sole cause of every gain.

The paper also reports 24.54 test BLEU-4 for its ground-truth Gloss2Text Transformer. That is a different input protocol and should not be presented as a video-to-text result.

### 6. Relevance to Our Week 1 Baseline Design

No implementation is assumed completed. This paper suggests two candidate directions:

1. **Translation-only baseline:** Choose visual features, add positional information, and train a Transformer encoder–decoder with sentence supervision.
2. **Joint recognition–translation extension:** Add a gloss prediction head and CTC loss if our chosen KSL dataset has suitable gloss sequences as well as sentence translations.

For a future landmark-based approach, we could investigate replacing the frame CNN input with projected hand and facial features. This would be our adaptation, not the input representation evaluated in this paper.

Before choosing the joint model, we should check available annotations, dataset size, sequence lengths, and computational budget. CTC requires enough encoder time steps to align the target gloss sequence, including separation of repeated labels; aggressive frame sampling can make an alignment impossible.

### 7. Limitations for Our Research Question

- Experiments use German Sign Language weather data, so transfer to KSL must be tested.
- Joint training relies on gloss annotations.
- Generic self-attention across frame representations does not explicitly isolate the timing relationship between hand movements and facial expressions.
- The paper does not provide a controlled hand-only versus hand-and-face temporal-alignment experiment.

### 8. Literature Review Summary

Camgoz et al. (2020) proposed a Transformer architecture that jointly learns continuous sign language recognition and translation. A shared visual encoder receives CTC gloss supervision, while an autoregressive Transformer decoder generates written sentences from its continuous representations. The work supports Transformer-based baseline design and auxiliary gloss supervision, while leaving explicit hand–face temporal alignment as a separate research question.

---

## Paper 04 — Recurrent Convolutional Neural Networks for Continuous Sign Language Recognition by Staged Optimization (Cui et al., 2017)

### Paper Identification and Sources

- **Paper page:** https://openaccess.thecvf.com/content_cvpr_2017/html/Cui_Recurrent_Convolutional_Neural_CVPR_2017_paper.html
- **Reference:** Cui, R., Liu, H., & Zhang, C. (2017). Recurrent Convolutional Neural Networks for Continuous Sign Language Recognition by Staged Optimization. In *Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition* (pp. 7361–7369).

### 1. Purpose and Problem

This paper recognizes an ordered sequence of signs in continuous video. Training videos have ordered gloss labels but no exact start and end times for each sign.

With limited data, an end-to-end model may learn weak visual representations or overfit. The authors propose three training stages: learn initial alignments, use those alignments to improve the visual feature extractor, then train the sequence model using the improved features.

**Important distinction:** This is a recognition paper, not a full sign-to-written-sentence translation paper. Its output is a gloss sequence. It does not include a target-language sentence decoder.

### 2. Figure 1 — Overview of Staged Optimization

![Figure 1: End-to-end alignment learning, feature learning with alignment proposals, and sequence learning from improved representations.](assets/cui_2017_figure1.png)

*Figure 1 from Cui et al. (2017), p. 7362. Source: the paper linked above.*

All three supplied images are relevant: they are Figures 1, 2, and 3 from this paper. This first figure connects the training stages.

| Stage | Input / supervision | What is learned |
|---|---|---|
| 1. End-to-end learning | Continuous video and ordered gloss labels | Initial recognition model and approximate temporal alignment distributions |
| 2. Feature learning | Video segments and model-generated alignment distributions | A stronger spatio-temporal feature extractor |
| 3. Sequence learning | Improved feature sequences and ordered gloss labels | A refined recurrent recognition model, with a detection objective for regularization |

These are successive training stages. They are not three separate translation passes at inference time.

### 3. Figure 2 — Initial End-to-End Recognition Model

![Figure 2: CNN and temporal convolution/pooling feed a BLSTM to predict a gloss sequence.](assets/cui_2017_figure2.png)

*Figure 2 from Cui et al. (2017), p. 7363. Source: the paper linked above.*

**Pipeline:** Hand image sequence → CNN → temporal convolution/pooling → BLSTM → gloss probabilities → CTC-based sequence learning.

| Component | Function | How it works |
|---|---|---|
| CNN | Extract spatial appearance features | Processes cropped hand images to represent hand appearance |
| Temporal convolution | Learn local motion patterns | Combines features from neighbouring time steps |
| Temporal pooling | Aggregate temporal information | Reduces sequence resolution and increases the effective temporal receptive field |
| BLSTM | Model longer temporal context | Processes the sequence in forward and backward directions |
| Output classifier | Predict gloss probabilities | Produces scores over gloss labels and the CTC blank label |
| CTC loss | Learn from unsegmented sequences | Sums probabilities of valid paths matching the ordered gloss labels without manual frame-level boundaries |

**BLSTM means bidirectional LSTM.** A forward LSTM uses earlier context, while a backward LSTM uses later context. Their representations are combined. This makes the model suitable for processing an available video sequence; an ordinary BLSTM requires future input and cannot directly operate as a strictly causal live recognizer.

The experiments use cropped right (dominant) hand images provided by the dataset. Do not describe this implementation as a hand-and-face model or a full-body landmark model.

### 4. Figure 3 — Feature Learning with Alignment Proposals

![Figure 3: Alignment proposals guide gloss-level segment training of the spatio-temporal feature extractor.](assets/cui_2017_figure3.png)

*Figure 3 from Cui et al. (2017), p. 7365. Source: the paper linked above.*

1. Stage 1 predicts approximate distributions associating temporal locations with gloss labels.
2. These alignment proposals provide supervision for video segments.
3. Segment images pass through the CNN and temporal convolution/pooling layers.
4. A softmax classifier predicts a categorical distribution.
5. The feature extractor is optimized to match the proposed target distribution using KL divergence.

An **alignment proposal** is a model-generated estimate of where signs occur, not a manually verified ground-truth boundary. The targets can be soft probability distributions rather than only hard sign labels.

This stage gives the visual extractor more direct segment-level guidance than the original sequence-only objective. It does not introduce new human frame annotations.

### 5. Final Sequence Learning Stage

The improved feature extractor produces representation sequences. The recurrent sequence model is then trained with CTC on these representations.

The authors also add a weakly supervised temporal detection network. It uses information about which glosses occur in a video to encourage useful temporal localization and regularize the sequence model. This is an auxiliary training component, not a written-language translation decoder.

### 6. Results

The paper evaluates recognition on RWTH-PHOENIX-Weather multi-signer 2014. Its training set contains 5,672 video sentences performed by nine signers.

| Configuration | Development WER ↓ | Test WER ↓ |
|---|---:|---:|
| Initial end-to-end model, with pretraining | 46.2 | 46.9 |
| Sequence stage with improved features and BLSTM | 41.4 | 41.9 |
| BLSTM + detection network | 39.4 | 38.7 |

Values are from Tables 2 and 3. Lower WER is better.

**WER = (substitutions + deletions + insertions) / number of reference glosses.**

The complete staged system reduces test WER from 46.9 to 38.7, an improvement of **8.2 percentage points**. This is recognition error, not BLEU or sentence-translation accuracy. WER should not be converted to a general accuracy claim by simply subtracting it from 100.

The end-to-end-stage comparison also reports test WER of 53.7 for a basic RNN, 51.3 for an LSTM, and 47.3 for a BLSTM under the listed ConvTC configurations. These results support the value of bidirectional temporal context in this experimental setting; they are not universal rankings across all tasks.

### 7. Relevance to Our Week 1 Planning

This paper helps explain how spatial CNN features, local temporal convolutions, and longer-range recurrent modelling can work together. It also illustrates how to learn from ordered sign annotations without exact timing labels.

Possible lessons for a future KSL project:

- Consider a CNN–BLSTM–CTC model as a **recognition baseline** if gloss annotations are available.
- Consider staged training if joint visual and sequence learning proves difficult; it is an option to evaluate, not a required starting point.
- A full translation system would require an additional mechanism to generate Korean sentences from recognized glosses or learned representations.
- For a future keypoint-based model, the raw-image CNN stage would need adaptation. The paper does not directly evaluate that replacement.

No implementation, detector, input dimensions, or training strategy is assumed to have been selected or completed.

### 8. Limitations for Our Research Question

- The task is recognition rather than full sentence translation.
- The reported input is the dominant-hand crop; the system does not explicitly model facial grammatical information.
- Its video-to-gloss alignment differs from our potential question about the relative timing of hand movements and facial expressions.
- Model-generated alignment proposals can contain errors.
- Results on German Sign Language weather videos do not establish performance on KSL.

### 9. Literature Review Summary

Cui et al. (2017) proposed a CNN–temporal convolution–BLSTM architecture for continuous sign language recognition with CTC supervision. Their staged optimization first learns alignment proposals, then improves the feature extractor using segment-level guidance, and finally refines sequence learning with an auxiliary detection objective. The paper supports the study of CNN and recurrent temporal modelling, but does not perform natural-language sentence translation or explicitly investigate hand–face timing.

---

## Cross-Paper Comparison

| Aspect | Paper 01: Camgoz et al. (2018) | Paper 02: Ko et al. (2019 manuscript) | Paper 03: Camgoz et al. (2020) |
|---|---|---|---|
| Visual input | CNN frame features | Normalized human keypoints | CNN frame features |
| Sequence model | Attention-based RNN encoder–decoder | GRU baselines and Transformer | Transformer encoder–decoder |
| Language | German Sign Language → German | Korean Sign Language → Korean | German Sign Language → German |
| Key contribution | Translation formulation and gloss-based baselines | Landmark-based KSL translation | Joint CTC recognition and sentence translation |
| Value for our planning | Establish translation versus recognition | Consider compact landmark representations | Consider Transformer and auxiliary gloss supervision |
| Explicit hand–face timing experiment | Not evaluated | Not evaluated | Not evaluated |

### Paper 04 in Context

| Question | Cui et al. (2017) | Translation papers above |
|---|---|---|
| Output | Ordered gloss sequence | Written target-language sentence |
| Main evaluation here | WER | Translation metrics such as BLEU |
| Main lesson | CNN/BLSTM temporal representation and staged recognition training | Mapping visual or gloss representations into natural language |


