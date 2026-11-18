# Week 1 — Literature Review & Baseline Design (KSL Translation)

## Paper 01 — Neural Sign Language Translation (Camgoz et al., 2018)

### Paper identification and sources

- **Title:** Neural Sign Language Translation
- **Authors:** Necati Cihan Camgoz, Simon Hadfield, Oscar Koller, Hermann Ney, and Richard Bowden
- **Venue / year:** IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR), 2018
- **Pages:** 7784–7793
- **Paper page:** https://openaccess.thecvf.com/content_cvpr_2018/html/Camgoz_Neural_Sign_Language_CVPR_2018_paper.html
- **PDF:** https://openaccess.thecvf.com/content_cvpr_2018/papers/Camgoz_Neural_Sign_Language_CVPR_2018_paper.pdf
- **Citation key:** `Camgoz2018NeuralSLT`
- **Dataset / languages:** PHOENIX14T; German Sign Language videos and German text
- **Model family:** CNN + attention-based RNN encoder–decoder
- **Reading focus:** Recognition versus translation, temporal modelling, attention, and gloss-based baselines

**Reference:** Camgoz, N. C., Hadfield, S., Koller, O., Ney, H., & Bowden, R. (2018). Neural Sign Language Translation. In *Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition* (pp. 7784–7793).

## 1. Brief Model Background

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

## 2. Purpose and Problem

This paper studies translating continuous sign-language videos into natural written sentences, rather than only recognizing individual signs.

Sign languages have their own grammar and word order. Replacing each recognized sign with a spoken-language word does not necessarily produce a correct sentence.

Simplified illustration:

- **Recognized sign labels:** YESTERDAY / I / SHOP / GO
- **Natural translation:** I went to the shop yesterday.

This is an illustrative example, not a quotation from the paper or an exact KSL grammar example.

## 3. Architecture and Figure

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

## 4. Experimental Approaches and Results

A **gloss** is a written label representing a sign. A gloss sequence is not yet a natural target-language sentence.

| Approach | Input → output | Test BLEU-4 ↑ |
|---|---|---:|
| Gloss2Text | Ground-truth glosses → sentence | 19.26 |
| Sign2Text | Video → sentence directly | 9.58 |
| Sign2Gloss2Text | Video → predicted glosses → sentence | 18.13 |

BLEU-4 measures n-gram overlap with reference translations, including sequences of up to four words. These scores are not accuracy percentages.

**Finding:** Predicted glosses substantially improved translation compared with direct video-to-text translation in these experiments. Ground-truth glosses provide a reference without recognition errors, not a universal upper bound for future translation models.

## 5. Dataset Contribution

The paper introduces **RWTH-PHOENIX-Weather 2014T**, with German Sign Language weather videos, gloss annotations, and German sentence translations.

The dataset and reported scores concern German Sign Language, not Korean Sign Language.

## 6. Relevance to Our KSL Hand-and-Face Project

This paper supports the distinction between recognition and translation, the need to model temporal sequences, and the use of an attention-based encoder–decoder baseline.

Because our project already extracts hand keypoints and facial features, we could replace the raw-frame CNN stage with a learned projection of these features:

**Aligned hand and face features → feature projection → temporal encoder → attention-based decoder → Korean sentence.**

This is a proposed adaptation, not the architecture evaluated in the paper. Features must be aligned by video and frame before combining them.

The paper does not specifically evaluate the timing relationship between hand movements and facial expressions. Additional literature is needed for that research question.

## 7. Literature Review Summary

Camgoz et al. (2018) formulated sign language translation as a sequence-to-sequence problem using CNN visual features and attention-based recurrent encoder–decoder networks. They introduced PHOENIX14T and demonstrated the benefit of gloss-based intermediate representations in their experiments. This work provides a foundation for translation baseline design, while leaving explicit hand–face temporal modelling outside its experimental scope.
