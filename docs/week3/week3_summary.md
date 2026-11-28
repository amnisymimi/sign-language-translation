# Week 3 — Translation Decoder (KSL → Korean, NIKL)

**Issue:** #9 [Week 3][Person 3] Translation Decoder

**Status:** Done. Decoder implemented and checked on dummy encoder outputs (13/13 checks, dummy end-to-end BLEU-4 96.4). Trained on the **b8 split** with a 2 × 2 ablation on how to use the gloss annotations, 3 seeds of the chosen setting, a decoding sweep, a fit check, and one extra experiment with hand-trajectory features. All numbers are on **dev** (1,928 clips); test is untouched until Week 5.

**Headline:** hands only, dev **BLEU-4 16.51 / chrF2 24.06** (beam 5), against **10.39 / 17.11** for the GRU baseline on the same dev set (+6.1 BLEU-4, +59% relative). Greedy over 3 seeds: BLEU-4 **15.38 ± 0.19**, chrF2 **22.95 ± 0.18**.

**Code:**

| File | Contents |
|---|---|
| `models/decoder/translation_decoder.py` | Tokenizer, masks, `TranslationDecoder`, loss, greedy + beam search, `SignTranslationModel` (encoder + optional CTC head + decoder) |
| `models/decoder/test_translation_decoder.py` | 13 checks on dummy encoder outputs (`python models/decoder/test_translation_decoder.py`) |
| `models/encoders/hand_encoder.py` | Week 2 `HandEncoder`, unchanged, importable (also for Week 4) |
| `features/manual/hand_features.py` | Week 2 hand features (`norm="frame"`, unchanged), importable; plus the new `norm="frame_traj"` option (Section 5.3) |
| `training/train_translation.py` | Data, training, evaluation (BLEU-4, chrF2, gloss WER, output variety), decoding sweep, dummy data |
| `notebooks/week3/P3_week3_translation_decoder.ipynb` | Everything, in order: A checks → B dummy end-to-end → C real data |
| `notebooks/week3/P3_week3_colab.ipynb` | Same training on Google Colab (NPZs from Drive) |

---

## 1. Summary

```mermaid
flowchart LR
    A["Hand features<br/>(T, 170)"] --> B["HandEncoder (Week 2)<br/>MLP → TConv (T/4) → BiLSTM<br/>initialised from ctc_b8_x8"]
    B --> M["memory (T/4, 256)<br/>+ padding mask"]
    M --> D["Transformer decoder<br/>3 layers, d=256, 4 heads"]
    D --> E["Korean characters<br/>&lt;bos&gt; … &lt;eos&gt;"]
```

**Chosen model (`w3_hand_ctcinit_noctc`):** the Week 2 hand encoder, **initialised from the trained CTC gloss model** `ctc_b8_x8`, followed by a Transformer decoder, trained on **translation only**. Decoding: beam 5, length penalty 1.0.

| Item | Choice |
|---|---|
| Output unit | Korean characters (NFC), 1,006 tokens at x8 (1,002 characters + 4 special) |
| Decoder | Transformer, 3 layers, d_model 256, 4 heads, FF 1024, pre-LayerNorm, dropout 0.3, tied input/output embeddings |
| Encoder | Week 2 `HandEncoder` (my Week 2 CTC encoder, 256-d, 4× shorter), weights initialised from `ctc_b8_x8/best.pt` (epoch 29) |
| Loss | character cross-entropy with label smoothing 0.1 (no CTC loss) |
| Inference | beam 5, length penalty α = 1.0 (chosen on dev) |
| Checkpoint | lowest dev cross-entropy (Week 2 rule) |
| Data | b8 split x8: train 17,887 (sp_3–10) / dev 1,928 / test 2,379; trimmed, `norm="frame"`, augmentation on |
| Size | 5.04M parameters: encoder 1.56M + decoder 3.49M (6.37M when a CTC head is attached) |
| Time | ≈ 155 s/epoch, 60 epochs ≈ 2.6 h (GTX 1650) |

**Main findings:**

1. **Transformer decoder + Week 2 encoder beats the GRU baseline** by +6.1 BLEU-4 and +7.0 chrF2 (best decoding), +5.0 / +5.8 with greedy decoding (seed mean).
2. **The gloss (CTC) loss hurts translation.** Adding it made dev loss worse in both settings: from scratch +0.017, with a pretrained encoder +0.062 (4–17 seed standard deviations).
3. **Gloss knowledge helps as a starting point.** Initialising the encoder from the CTC model and then training on translation only gave the best dev loss (1.253 ± 0.004 over 3 seeds vs 1.268 from scratch). That's about 4 standard deviations, although BLEU is the same within noise.
4. **Beam search adds about +0.9 BLEU-4 / +0.9 chrF2** for free.
5. **No overfitting in the classic sense** (dev loss never rose), but a clear train–dev gap (train BLEU-4 27 vs dev 16). Part of that gap comes from dev being an unseen signer.
6. **Signer-independent hand trajectory** (wrist movement + hand-to-hand position) is slightly better on every metric but within seed noise after one run. Unlike raw hand location in Week 2, it does **not** hurt.

---

## 1.1 Background: how the model works

The model is an **encoder–decoder**, like a human interpreter: first **watch and understand** the signing (encoder), then **speak** the Korean sentence (decoder).

```text
hand keypoints (T frames × 170)  →  ENCODER  →  memory (T/4 × 256)  →  DECODER  →  저희가 어제 …
       what the hands do              understands      summary of the video         writes the sentence
                                      the signing                                   character by character
```

### Encoder: "understand the signing"

- **Input:** for each video frame, 170 numbers describing both hands (21 keypoints per hand: positions, plus their velocity = how much they moved since the previous frame). A clip has about 100–400 frames.
- **What it does** (`HandEncoder`, my Week 2 CTC model's encoder):
  1. a small network reads each frame's hand shape;
  2. **temporal convolutions** combine neighbouring frames into short movements and shorten the sequence 4× (e.g. 120 → 30 steps);
  3. a **BiLSTM** reads the whole sequence forwards and backwards, so each step knows its context.
- **Output: the "memory"**: one 256-number vector per step, describing what happens in that part of the video. No words yet, only a numeric summary of the signing.

### Decoder: "write the sentence"

- **Input:** the memory, plus the characters written so far.
- **What it does** (Transformer decoder, 3 layers), one character at a time:
  1. **self-attention** looks back at its own previous characters (after `저희가 어`, `제` is likely);
  2. **cross-attention** looks into the memory to find which part of the video matters for the next character, like an interpreter glancing back at a sign;
  3. it outputs a probability for each of the 1,006 possible characters, picks one, adds it, and repeats until it writes `<eos>` (end of sentence).
- **Why split into two parts:** the video (≈ 100–400 frames) and the sentence (≈ 28 characters) have different lengths and need different skills (motion vs language). Cross-attention connects them. It also makes the parts swappable: in Week 4 only the encoder side changes (adding the face), and the decoder stays the same.

### Attention

A way for the model to decide **where to look**. For each position it computes a weight for every other position (how relevant is it?) and takes a weighted average.
- **Self-attention:** the decoder's characters looking at each other.
- **Cross-attention:** the decoder's characters looking at the video memory.
- **Heads:** 4 attention "views" in parallel, each free to focus on something different (e.g. one on the verb, one on the object).

### Masks

Masks tell attention which positions to **ignore**.
- **Padding mask:** clips in a batch have different lengths, so shorter ones are filled with padding to the same length. The mask makes the model ignore the padding.
- **Causal mask:** during training the decoder sees the whole correct sentence at once. The causal mask stops character t from looking at characters after t, otherwise it could simply copy the answer.

### Tokens and special tokens

- **Token:** the unit the decoder writes, here one Korean character (syllable), space or punctuation mark.
- **Vocabulary:** all characters seen in the training sentences (1,002) plus 4 special tokens:
  `<pad>` padding · `<bos>` "begin sentence" (first decoder input) · `<eos>` "end of sentence" (the model writes it to stop) · `<unk>` a character never seen in training.

### Training

- **Teacher forcing:** during training, the decoder gets the **correct** previous characters as input (`<bos> 저 희 가`) and must predict the next one (`저 희 가 <eos>`). All positions are trained in one pass.
- **Cross-entropy loss:** for each character, −log(probability the model gave to the correct character). Lower is better: 0 = perfect; 6.91 = random guessing among 1,006 characters. Our best dev CE is 1.25, meaning about 29% probability on the correct character on average.
- **Perplexity = e^CE:** "the model is as unsure as choosing among N characters". Best model ≈ 3.5, GRU ≈ 4.3.
- **Label smoothing (0.1):** during training, 10% of the target probability is spread over all other characters, so the model doesn't become over-confident. That's why the logged `train_ce` stays around 1.9 and can't approach 0.
- **CTC loss (gloss loss):** an optional extra output on the encoder that must name the signs in order (`가입/하다/원하다`), using Connectionist Temporal Classification, which doesn't need to know which frame each sign starts at. Tested in Section 5, not used in the final model.
- **Pretraining / initialisation:** instead of random weights, the encoder starts from my trained Week 2 CTC model (`ctc_b8_x8`), so it already recognises signs at the start.
- **Epoch:** one pass over all 17,887 training clips. **Checkpoint:** the saved model from the epoch with the lowest dev loss.
- **Dropout, weight decay, augmentation:** regularisation that keeps the model from memorising training clips (randomly switching off parts of the network, keeping weights small, and slightly rotating/zooming the hand keypoints).

### Inference and evaluation

- **Inference / generation:** writing a sentence without the reference, using the model's own previous characters (greedy or beam search, see Section 7.1).
- **BLEU-4:** how many 1- to 4-word sequences (Korean morphemes, `ko-mecab`) of the output also appear in the reference. 0–100, higher is better.
- **chrF2:** the same idea on character sequences, which is more forgiving of Korean spelling and spacing variants. 0–100, higher is better.
- **Gloss WER:** word error rate of the CTC gloss output (lower is better). Only for runs with a CTC head.
- **Dev vs test:** all choices (model, decoding) are made on dev (1,928 clips, unseen signers). Test (2,379 clips, another unseen signer) is scored once, in Week 5.

---

## 2. What each Week 3 task meant, and how it was done

| Issue #9 item | What it means | What I did |
|---|---|---|
| Select tokenization method for Korean text | Decide the unit the decoder writes | Characters, chosen by measuring coverage on dev (Section 3.1) |
| Implement translation decoder | The network that writes the sentence, looking at the sign features | `TranslationDecoder` (Section 3.2) |
| Define vocabulary and special tokens | Which tokens exist, and the control tokens | Train characters + `<pad>`=0, `<bos>`=1, `<eos>`=2, `<unk>`=3 (same ids as Week 1) |
| Implement attention and padding masks | Stop the model looking at padding or at future characters | Memory padding mask, target padding mask, causal mask (Section 3.3) |
| Implement training loss | What the model is trained to minimise | Character cross-entropy, padding ignored; CTC gloss loss as an option, tested in Section 5 |
| Implement inference / text generation | Produce a sentence without the reference | Greedy and beam search (Section 3.5) |
| Test decoder using dummy encoder outputs | Prove the code is right before trusting real results | 12 checks + dummy end-to-end run (Section 4) |
| Validate output shapes and generated tokens | Check every tensor shape and every generated id | In the checks + notebook B1 |

---

## 3. Design choices and why

### 3.1 Tokenization: characters

Measured on the b8 split: vocabulary from **train x8** (17,887 sentences), coverage on **dev** (1,928). "Unseen" means the token would become `<unk>`, so the model *cannot* write it.

| Unit | Vocabulary | Seen once in train | Dev tokens unseen | Dev sentences with an unseen token | Mean length (tokens) |
|---|---|---|---|---|---|
| **Character** | **1,002** | 10.6% | **0.03%** | **0.8%** | 28.3 |
| Jamo (ㄱ, ㅏ, …) | 100 | 5.0% | 0.00% | 0.1% | 57.8 |
| Word (eojeol, space-separated) | 18,813 | 59.4% | 10.1% | 47.2% | 7.9 |

*Why characters:*

- **Words are impossible here.** Korean attaches particles and endings to words (고객님, 고객님께서, 고객님의 are three different "words"), so 47% of dev sentences contain at least one word never seen in training, even with 8 parts. The model would be wrong on those before it starts. 59% of word types appear only once, so the output layer would be mostly untrained classes.
- **Jamo cover a little more, but double the length** (58 vs 28 steps). Every extra step is another chance to make an error that later steps build on. The gain (0.03% → 0.00% unseen) is not worth it.
- **Characters are the middle ground:** 1,002 classes, each seen on average about 490 times, and 99.2% of dev sentences can be written completely.
- **Same unit as the GRU baseline**: fitting the character vocabulary on train x8 gives exactly the 1,006 tokens of `gru_b8_x8_aug_do3`, so the two are compared on the same outputs.
- **Subword (BPE / SentencePiece) was not used:** with 18,000 sentences, a learned subword vocabulary would be small and close to characters anyway, and it adds a tool and a hyperparameter (vocabulary size) to justify. A possible later ablation.
- Scoring does not depend on this choice: BLEU-4 is computed on the detokenised sentence with `ko-mecab` morphemes, as in Weeks 1–2.

From x1 to x8 the character view improves (dev sentences with an unseen character 5.8% → 0.8%), while the word view stays poor (78% → 47%).

**Length limit:** the longest train sentence is 97 characters (+ `<eos>`), the 99th percentile 48, dev max 68. Generation stops at 120.

### 3.2 Decoder

| Choice | Why |
|---|---|
| **Transformer decoder, not GRU** | The GRU reads the sign features through one attention vector per step. A Transformer decoder has 4 heads × 3 layers of cross-attention, so it can look at several parts of the video at once (e.g. the verb and its object). Its self-attention sees every earlier character directly instead of through one hidden state, which helps with Korean endings that depend on the start of the sentence. |
| **Why did `transformer_v1` fail in Week 1 then?** | That model also replaced the *encoder* with a Transformer on raw features, and it gave the same sentence for almost every clip. Here the encoder is the tested Week 2 `HandEncoder`. Result: about 1,890 different outputs for 1,928 dev clips, no collapse. |
| **3 layers, d_model 256, 4 heads, FF 1024** | Same depth as Camgoz et al. (2020) on PHOENIX14T (≈ 7,000 training sentences; we have 17,887), narrower (256 instead of 512) because our encoder outputs 256. 4 heads × 64 dimensions each. |
| **Memory projection (Linear + LayerNorm) + positions** | The decoder accepts any memory width: 256 from `HandEncoder`, 128 from Person 2's fusion module. Adding positions makes it independent of whether the encoder is recurrent (BiLSTM) or attention-based (fusion). |
| **Pre-LayerNorm** | More stable to train from scratch on small data than the original post-LN layout (Xiong et al., 2020). |
| **Tied input and output embeddings** | The same matrix turns characters into vectors and vectors back into characters: 258k fewer parameters and a standard regulariser on small data (Press & Wolf, 2017). |
| **Dropout 0.3** | Same as the final baselines (`gru_b8_x8_aug_do3`, `ctc_b8_x8`). Section 6 checks whether it fits this model. |

### 3.3 Masks

| Mask | Shape | Blocks | Check that proves it |
|---|---|---|---|
| Memory padding | (B, S) | padded sign frames (clips have different lengths) | filling padded frames with noise ×100 changes nothing |
| Causal | (L, L) | future characters (no peeking at the answer during training) | changing the last character leaves all earlier predictions unchanged |
| Target padding | (B, L) | `<pad>` in shorter sentences | adding extra `<pad>` columns leaves the loss unchanged |
| From Person 2's validity mask | (B, T) | `validity_to_padding_mask` flips True = valid → True = ignore | fusion-style input test |

### 3.4 Loss

`loss = CE(characters, label smoothing 0.1)`, optionally `+ λ × CTC(glosses)`

| Choice | Why |
|---|---|
| **Teacher forcing** | Decoder input `<bos> c1 … cn`, target `c1 … cn <eos>`: one forward pass trains every position. |
| **Padding ignored, averaged per character** | Long sentences count in proportion to their length; padding counts zero. |
| **Label smoothing 0.1 (training only)** | Stops the model becoming over-confident in stock phrases (the Week 1 collapse). **Dev loss is plain cross-entropy**, so it is comparable with the GRU dev loss and is a true per-character perplexity. |
| **CTC gloss loss (λ = 1) as a tested option, not used in the final model** | Planned from Camgoz et al. (2020): glosses describe the hands more directly than Korean sentences, so a gloss loss might teach the encoder to separate signs. **The experiments in Section 5 show it hurts translation here**, so the final model uses λ = 0 and uses the glosses only to pretrain the encoder. |

### 3.5 Inference

| Choice | Why |
|---|---|
| **Greedy during training** | Fast and deterministic, used for the per-epoch dev scores. |
| **Beam search for the final model** | Keeps the K best partial sentences instead of committing to one character at a time. Batched over clips. |
| **Length penalty ((5 + len) / 6)^α** | Without it, beam search prefers short sentences, because each extra character multiplies in a probability < 1. α chosen on dev (Section 7). |
| **Optional n-gram blocking (4 characters)** | Removes repetition loops without retraining. Not 2–3 characters: Korean legitimately repeats short endings (…니다 … 니다). |
| **All decoding choices on dev only** | Test is scored once, in Week 5, with the setting fixed here. |

### 3.6 Training

| Choice | Why |
|---|---|
| **Same data and setting as the final baselines** | b8 split x8, trimmed clips, `norm="frame"`, augmentation on, dropout 0.3, max 400 frames: only the model changes. |
| **AdamW, LR 5e-4, 1 epoch linear warm-up** | Transformer layers are unstable with a full learning rate at step 1 (Vaswani et al., 2017). |
| **LR halved after 3 epochs without dev-loss gain, stop after 8, max 60 epochs** | Same logic as Weeks 1–2 (follow dev loss, which moves smoothly from epoch 1). |
| **Gradient clipping 1.0** | Standard for Transformers; Week 1 also used 1.0. |
| **Checkpoint = lowest dev cross-entropy** | Decided in Week 2: dev BLEU jumps between epochs (±0.5 here) and can pick a collapsed checkpoint. |
| **Encoder initialised from `ctc_b8_x8/best.pt` (chosen model)** | That model is trained on the same 17,887 train clips and was selected on dev, never test, so there is no leak. Its gloss vocabulary (5,165) is exactly the one built here, so the CTC head can also be loaded when needed. |

---

## 4. Checks

### 4.1 Dummy encoder outputs (`test_translation_decoder.py`): **13/13 passed**

Each sentence gets its own random "video" pattern; clips have different lengths; padded frames are filled with large noise so any leak through the mask shows up.

| Check | Passes if |
|---|---|
| tokenizer | round trip exact; ids 0–3 = `<pad> <bos> <eos> <unk>`; unseen character → `<unk>`; jamo input normalised to the syllable |
| masks | padding / causal / validity masks have True exactly where expected |
| shapes | logits (B, L, V); CTC logits (B, ⌈T/4⌉, G); memory lengths = ⌈T/4⌉ |
| memory padding | noise in padded frames, or 7 extra padded frames, changes no output |
| causality | changing a later character changes no earlier output |
| loss padding | extra `<pad>` columns leave the loss unchanged; token count = characters + `<eos>` |
| generation | ids valid; every output ends in `<eos>` or hits the limit; no `<pad>`/`<bos>` inside |
| beam = greedy | beam search with K = 1 gives the greedy output exactly |
| n-gram blocking | no repeated n-gram when blocking is on |
| overfit | decoder memorises 8 sentences from 8 dummy videos, greedy **and** beam (250 steps) |
| hand encoder | real `HandEncoder` → decoder + CTC; gradients reach the encoder; generation runs |
| fusion-style memory | (B, T, 128) with Person 2's validity mask decodes |
| widened CTC init (added with Section 5.3) | `frame_traj` features (176) = the 170 `frame` features + 6; a 176-input encoder started from a 170-input CTC checkpoint copies the old weights, starts the 6 new ones at 0, and gives exactly the old outputs |

**Bug found by the overfit check:** beam search first stopped too early. It collected *every* hypothesis ending in `<eos>`, including very unlikely ones, and stopped once it had K of them, before the correct ending was reached (`회원 가입 하시겠어요` without the `?`). Fixed: only an `<eos>` ranked among the K best candidates finishes a hypothesis, and the search stops only when no open hypothesis scores better.

### 4.2 Dummy end-to-end (notebook Part B)

Synthetic hand NPZs (Week 2 generator), text = glosses joined by spaces, signer split S00–S07 / S08 / S09, CPU, 30 epochs.

| Dev BLEU-4 | Dev chrF2 | Gloss WER | Different outputs | Loops | Length ratio |
|---|---|---|---|---|---|
| **96.40** | **95.43** | 0.7 | 40 / 40 | 0 | 0.99 |

Generated token ids end in `<eos>` (2) and contain no `<pad>`/`<bos>` (B1). The whole pipeline works: features → encoder → masks → decoder → generation → scoring.

---

## 5. Experiments: how to use the gloss annotations (2 × 2)

NIKL gives a gloss sequence per clip. Two independent questions:
- **Initialisation:** start the encoder from random weights, or from the trained CTC gloss model `ctc_b8_x8`?
- **Loss:** train on translation only, or translation + CTC gloss loss (λ = 1)?

Everything else is identical (60 epochs, same data, same decoder, seed 42).

| Run | Encoder start | Loss | Best epoch | Dev CE ↓ | Dev BLEU-4 ↑ | Dev chrF2 ↑ | Gloss WER ↓ | Outputs | Loops |
|---|---|---|---|---|---|---|---|---|---|
| `gru_b8_x8_aug_do3` (reference) | random | CE | 43 / 45 | 1.466 | 10.39 | 17.11 | – | – | – |
| `ctc_b8_x8` (reference, 3 seeds) | random | CTC | 29 / 30 | – | – | – | 47.91 ± 0.79 | – | – |
| `w3_hand_noctc` | random | CE | 55 / 60 | 1.268 | 15.42 | 22.98 | – | 1,887 | 4 |
| `w3_hand_v1` | random | CE + CTC | 60 / 60 | 1.285 | 13.23 | 20.51 | **45.6** | 1,879 | 3 |
| **`w3_hand_ctcinit_noctc`** | **`ctc_b8_x8`** | **CE** | 60 / 60 | **1.252** | **15.60** | **23.14** | – | 1,895 | 3 |
| `w3_hand_ctcinit` | `ctc_b8_x8` | CE + CTC | 60 / 60 | 1.315 | 12.17 | 19.26 | 48.5 | 1,872 | 17 |

Greedy decoding, best checkpoint of each run.

**The same results as a 2 × 2 (dev cross-entropy):**

| | Translation only | Translation + gloss loss | Effect of the gloss loss |
|---|---|---|---|
| **Encoder from scratch** | 1.268 | 1.285 | +0.017 (worse) |
| **Encoder from `ctc_b8_x8`** | **1.252** (1.253 ± 0.004, 3 seeds) | 1.315 | +0.062 (worse) |
| **Effect of pretraining** | −0.015 (better) | +0.030 (worse) | |

The seed standard deviation of the chosen setting is 0.0037 dev CE (Section 8). Measured in that unit: the gloss loss costs 4.6 SD (from scratch) and 16.5 SD (pretrained), and pretraining gains 3.9 SD without the gloss loss. Only the chosen setting has seeds, so these are approximate.

### 5.1 Why the gloss loss hurts

1. **It pulls the encoder towards a different goal.** In epoch 1 the CTC loss was 10.7 against a translation loss of 4.2, so the small encoder (1.56M parameters) first learned to separate 5,165 glosses. But the Korean sentence needs things no gloss carries (endings, particles, politeness), and "recognise every sign" is not the same as "give the decoder what it needs to write the sentence".
2. **It acts as a strong constraint: both train and dev fit get worse** (Section 6). The gloss-loss runs reach train BLEU-4 ≈ 20 vs ≈ 27 without it. So the model is held back, rather than protected from overfitting.
3. **It slows learning.** Both gloss-loss runs had their best epoch at 60/60 with only one (or no) LR halving, while the translation-only runs had their LR halved 2–3 times and were close to converged. Part of the gap is therefore "not finished yet". But at every epoch the translation-only run was ahead (e.g. dev CE at epoch 33: 1.304 vs 1.358 from scratch).
4. **Combined with pretraining it is worst.** Starting from the CTC solution *and* keeping the CTC loss kept the encoder stuck near that solution: gloss WER stayed at 48–49% for all 60 epochs, no better than `ctc_b8_x8` itself.
5. Camgoz et al. (2020) found the opposite on PHOENIX14T (German weather forecasts, cleaner glosses, far fewer gloss types). That result doesn't carry over to KSL/NIKL here.

**Side finding:** learning to translate makes gloss recognition *better*. `w3_hand_v1` reached gloss WER 45.6 against 47.91 ± 0.79 for the CTC-only model (about 3 SD). Translation is a useful extra signal for recognition, but not the other way round.

### 5.2 Why pretraining helps (only) without the gloss loss

- The CTC encoder already separates signs, so translation training starts from a useful representation: at epoch 1, dev CE 2.34 vs 2.46 and BLEU-4 4.45 vs 2.48.
- With translation as the only goal, the encoder is free to move away from the gloss solution towards what the decoder needs. The head start shrinks (0.12 → 0.01 dev CE by epoch 30), but the end result is still slightly better (1.253 ± 0.004 vs 1.268).
- BLEU-4 is the same within noise (15.38 ± 0.19 vs 15.42), so the gain is in how well the model predicts the reference characters, not yet in BLEU.

**Conclusion:** the best way to use the gloss annotations is to **pretrain the encoder on them, then train only on translation**.

### 5.3 Extra experiment: signer-independent hand trajectory (`norm="frame_traj"`)

**Problem.** `norm="frame"` centres each hand on its wrist and scales it to the same size in every frame. The model therefore sees handshape and finger movement, but **not** where the hands are, how the whole hand moves through space, or where the hands are relative to each other. The velocity features don't recover this either, because they are computed after normalisation. A test with a hand sliding 8 px per frame gave frame-feature velocity ≈ 0.0000008. In Week 2, adding raw location made gloss WER worse (68.60 → 73.72–75.85), because with only 5 training signers the model couldn't separate "where this signer holds their hands" from "where this sign is made". b8 x8 still has the same 5 training signers (YJ 7,649 · J 7,357 · PHS 1,465 · JHJ 1,389 · LSH 27 clips).

**Idea.** Add the missing information in a form that doesn't depend on the signer: 6 values per frame (170 → 176), in units of the clip's median hand size (wrist → middle-finger base):

| Values | Captures | Why signer-independent |
|---|---|---|
| wrist velocity, x and y, per hand (4) | whole-hand movement: forward, left–right, directional verbs (e.g. 말해주다) | a velocity doesn't depend on where the signer stands; hand-size units cancel body and camera size |
| hand-1 wrist − hand-0 wrist (2) | hands touching, above, apart (two-handed signs) | relative position, same units |

Checked (NumPy): first 170 values identical to `frame`; shifting the signer or scaling them 1.5× gives identical values; 0 when a hand is missing; rotation/zoom augmentation turns the vectors consistently. On 200 real dev clips: usable in 92–94% of frames, velocities ≈ 0.06–0.16 hand sizes per frame (95th percentile 0.2–0.55), wrists ≈ 2.5–3 hand sizes apart, 0% clipped.

**Fair comparison.** Same setting as the chosen run (`ctc_b8_x8` start, translation only, 60 epochs, seed 42). The 6 new input weights start at 0, so training begins exactly from the CTC encoder.

| | Dev CE ↓ | BLEU-4 ↑ | chrF2 ↑ |
|---|---|---|---|
| Shape only, 3 seeds | 1.2530 ± 0.0037 | 15.38 ± 0.19 | 22.95 ± 0.18 |
| Shape only, same seed (42) | 1.2524 | 15.60 | 23.14 |
| **Shape + trajectory (`w3_hand_traj`)** | **1.2485** | **15.62** | **23.25** |
| Difference from the 3-seed mean | −0.0045 (1.2 SD) | +0.24 (1.3 SD) | +0.30 (1.7 SD) |

**Result: no clear effect yet, slight positive trend.** All three metrics improve, but each by only 1.2–1.7 seed standard deviations, which one run can't separate from noise. Epoch by epoch the trajectory run is mostly slightly ahead (dev CE at epoch 30: 1.307 vs 1.324). Cost: +1,536 parameters, ≈ 164 vs 158 s/epoch.

**What it does show:** location-type information in a signer-independent form does **not** hurt, unlike raw location in Week 2. So the Week 2 problem was signer-specific position, not location information as such.

**Decision:** the reference stays `norm="frame"`, which has 3 seeds, the decoding sweep and the fit check, and keeps Week 4 a clean comparison. `norm="frame_traj"` needs 2 more seeds to confirm a gain (3-seed mean ≈ 1.248 or lower). Body-relative location (hand vs face) is left to the Week 4 fusion.

---

## 6. Fit check: training clips vs dev

Same checkpoint, 1,928 random training clips (same size as dev), no augmentation, plain cross-entropy.

| Run | Train CE | Dev CE | Gap | Train BLEU-4 | Dev BLEU-4 | Train chrF2 | Dev chrF2 |
|---|---|---|---|---|---|---|---|
| `w3_hand_noctc` | 0.716 | 1.268 | 0.552 | 27.91 | 15.42 | 34.82 | 22.98 |
| `w3_hand_v1` | 0.891 | 1.285 | 0.394 | 20.43 | 13.23 | 27.47 | 20.51 |
| `w3_hand_ctcinit` | 0.911 | 1.315 | 0.403 | 19.87 | 12.17 | 26.82 | 19.26 |
| **`w3_hand_ctcinit_noctc`** | **0.714** | **1.252** | 0.538 | 26.87 | **15.60** | 34.12 | **23.14** |

**Reading:**

- **No classic overfitting.** In no run did dev loss go down and then back up. The best checkpoints are at epochs 55–60.
- **There is a generalisation gap** (train BLEU-4 ≈ 27 vs dev ≈ 16). Two causes, which we can't separate yet: (a) the model fits training sentences better than new ones; (b) **dev is a different signer**, so some gap is expected even without overfitting.
- **The model does not memorise the training set**: train BLEU-4 is only ≈ 27. Even on clips it has seen, hands alone don't let it reproduce the sentence. This points to **missing information** (no face, no hand location; see Limitations) rather than too little capacity alone.
- **The gloss loss behaves like a strong regulariser**: smaller gap (0.39–0.40) but worse on **both** train and dev, i.e. the model underfits the translation task.
- **Regularisation:** dropout 0.3, weight decay 1e-4, label smoothing 0.1 and augmentation (all from Weeks 1–2) are kept. With a moderate gap and no rising dev loss, there's no sign they are too weak. Lower dropout might raise the train fit, but would likely widen the gap. Not tested.

---

## 7. Decoding (chosen run, dev)

### 7.1 Decoding terms

The trained model gives, at each step, a probability for every possible next character. **Decoding** is how the sentence is built from those probabilities. It only happens when generating (dev/test). Training always uses the correct previous characters (teacher forcing), so the decoding choice needs **no retraining**.

**Greedy decoding (beam 1).** At every step, take the single most likely next character and never look back. Fast, but one early choice that looks good can lead to a bad sentence.

**Beam search (beam K).** At every step, keep the **K best partial sentences** instead of one, extend each, and again keep the K best overall. At the end, pick the best complete sentence (the one that ended with `<eos>`). The score of a sentence is the sum of the log-probabilities of its characters.

Example (beam 2):

| Step 1 | Step 2 | Sentence probability |
|---|---|---|
| `네` (0.5) | `네 고객님` (0.3) | 0.5 × 0.3 = 0.15 |
| `저희` (0.4) | `저희가 확인` (0.9) | 0.4 × 0.9 = **0.36** |

Greedy commits to `네` (0.5 > 0.4) and ends at 0.15. Beam 2 keeps both starts and finds the better sentence (0.36). A larger beam searches more but is slower: beam 5 keeps 5 candidates per clip.

**Length penalty (α).** Every extra character multiplies in a probability below 1, so longer sentences always score lower, and plain beam search prefers short sentences. The score is therefore divided by a length factor (Wu et al., 2016):

score = log P(sentence) / ((5 + length) / 6)^α

- α = 0: no correction (shortest sentences win);
- α = 0.6: weak correction;
- α = 1.0: stronger correction (favours longer sentences more).

**Repetition loops and n-gram blocking.** A known failure of character-level decoders: the model gets stuck repeating a phrase, e.g. `기사님이 방문하셔서 전화번호 전화번호 전화번호 전화번호 …` (a real output of `w3_hand_ctcinit`). An output counts as a **loop** when a unit of 2 or more characters is repeated 3 or more times in a row.

**N-gram blocking** prevents this during generation. An **n-gram** is a sequence of n consecutive characters (including spaces), and blocking forbids any character that would create an n-gram already present in the output. With **4-gram blocking**, once `전화번호` has been written, it cannot be written again in the same sentence.

**Why 4 characters, not 2 or 3:** Korean legitimately repeats short pieces within one sentence, such as endings (`…습니다 … 습니다`) or particles. Blocking 2–3 characters would forbid correct sentences; 4 characters blocks real loops while rarely blocking normal Korean.

**Settings tested** (all on dev): greedy vs beam 3 / beam 5, α = 0.6 / 1.0, and blocking off / on (`ng0` / `ng4`). The chosen setting is used once on test in Week 5.

### 7.2 Results

| Decoding | BLEU-4 | chrF2 | Loops | Length ratio |
|---|---|---|---|---|
| greedy | 15.60 | 23.14 | 3 | 0.91 |
| greedy + block repeated 4-grams | 15.46 | 23.02 | 0 | 0.91 |
| beam 3, α 0.6 | 16.27 | 23.92 | 2 | 0.88 |
| beam 3, α 0.6 + blocking | 16.22 | 23.94 | 0 | 0.88 |
| beam 3, α 1.0 | 16.50 | 24.06 | 2 | 0.89 |
| beam 3, α 1.0 + blocking | 16.39 | 24.05 | 0 | 0.89 |
| beam 5, α 0.6 | 16.27 | 23.90 | 0 | 0.87 |
| beam 5, α 0.6 + blocking | 16.24 | 23.93 | 0 | 0.86 |
| **beam 5, α 1.0** | **16.51** | **24.06** | **0** | 0.89 |
| beam 5, α 1.0 + blocking | 16.43 | 24.07 | 0 | 0.89 |

**Chosen for Week 5 test: beam 5, α = 1.0, no blocking.**

- **Beam search: +0.9 BLEU-4 and +0.9 chrF2** over greedy, with no retraining.
- **α = 1.0 beats 0.6** in every case. Beam search makes sentences shorter (length ratio 0.91 → 0.87), and the stronger length penalty partly corrects that (0.89).
- **Blocking is not needed with beam 5**: beam 5 already has 0 loops, and blocking costs about 0.1 BLEU-4.
- Beam 3 and beam 5 differ by only 0.01 BLEU-4 at α = 1.0. Beam 5 is chosen by the dev rule; beam 3 is a faster equal alternative.
- Remaining output problem: sentences are about 11% shorter than the references.

---

## 8. Seeds (chosen setting, greedy)

| Run | Seed | Best epoch | Dev CE | BLEU-4 | chrF2 | Outputs | Loops |
|---|---|---|---|---|---|---|---|
| `w3_hand_ctcinit_noctc` | 42 | 60 / 60 | 1.2524 | 15.60 | 23.14 | 1,895 | 3 |
| `w3_hand_ctcinit_noctc_s1` | 1 | 58 / 60 | 1.2496 | 15.29 | 22.78 | 1,890 | 8 |
| `w3_hand_ctcinit_noctc_s2` | 2 | 59 / 60 | 1.2570 | 15.25 | 22.92 | 1,891 | 3 |
| **Mean ± SD** | | | **1.2530 ± 0.0037** | **15.38 ± 0.19** | **22.95 ± 0.18** | | |

Stable across seeds. All three have their best epoch at 58–60, so slightly longer training might still help a little.

---

## 9. Example outputs (dev, chosen run, greedy)

| Reference | Output |
|---|---|
| 저희가 어제부터 밀린 그 고객님들 순차적으로 연락을 드리다 보니까요 | 저희 어제 마음에 드는 분들이 있습니다 |
| 비용적인 부분은 정확한 안내가 어려워서 기사가 방문 전(시간) 연락을 드리도록 전달하겠습니다 | 사용 비용이 안내해 드리겠습니다 기사님이 방문 전화 드리고 있습니다 |
| 보통은 전원 켜보시고 나서 전원 버튼 옆에 본체에서 그냥 외부입력 버튼 눌렀을 때 | 일반 말씀하시고 저희 쪽에 이용하시면 됩니다 |

The output is fluent, in the right customer-service register, and often has the right topic and key words (어제, 비용, 기사, 방문). Specific content (what, which device, which action) is often wrong: the same pattern as Week 2, but less severe.

---

## 10. Limitations

| Item | Note |
|---|---|
| Hands only, shape only | No face (Week 4). No hand location either: `norm="frame"` centres each hand on its wrist and scales it to the same size in every frame, so the model sees handshape and finger movement, but not where the hands are, how they move through space, or where they are relative to each other (velocity is computed after normalisation). Chosen in Week 2 because keeping raw location hurt gloss WER with only 5 training signers (68.60 vs 75.85). A signer-independent trajectory version doesn't hurt (Section 5.3). The fit check suggests this missing information limits even training-set accuracy. |
| Seeds | Only the chosen setting has 3 seeds; the other runs (including `w3_hand_traj`) have one each. |
| 60-epoch budget | The gloss-loss runs and the chosen run were still improving slightly at epoch 60; all runs used the same budget. |
| Model size | 5.0M parameters (6.4M with CTC head) vs 1.9M for the GRU. The comparison with the GRU changes both encoder and decoder, so it shows the combined effect. |
| CTC checkpoint | All pretrained runs loaded `ctc_b8_x8/best.pt` from a backup folder; its SHA-256 (`10BE75D5…570E44`) is identical to the repository copy. |
| Test set | Not scored. Week 5, once, with the chosen model and decoding. |
| One test signer | SJ only (2,379 clips): more precise with 8 parts, not more general. |

---

## 11. Next steps (Week 4, #12)

1. **Hands-only reference for fusion:** `w3_hand_ctcinit_noctc`, dev BLEU-4 15.38 ± 0.19 / chrF2 22.95 ± 0.18 (greedy), 16.51 / 24.06 (beam 5).
2. **Same setting for fusion:** hand encoder initialised from `ctc_b8_x8`, translation loss only, same decoder, 60 epochs, same decoding, so the **face is the only difference**.
3. Fusion uses the decoder unchanged: `TranslationDecoder(vocab, memory_dim=128, ...)` on fused features, with `validity_to_padding_mask(valid)`.
4. The fusion module must be **trained together with the decoder** (Person 2's exported fused features come from an untrained fusion model).
5. Face features are needed for all 8 parts (sp_3–10), cut to the same trimmed frames as `hand_trimmed`, on the same b8 split (Person 1, #10).
6. Glosses are not needed as a training target in Week 4, only for the encoder pretraining already done.

---

## 12. References

1. Camgoz, N. C., Koller, O., Hadfield, S., & Bowden, R. (2020). Sign Language Transformers: Joint End-to-end Sign Language Recognition and Translation. *CVPR*.
2. Vaswani, A., et al. (2017). Attention Is All You Need. *NeurIPS*.
3. Xiong, R., et al. (2020). On Layer Normalization in the Transformer Architecture. *ICML*.
4. Press, O., & Wolf, L. (2017). Using the Output Embedding to Improve Language Models. *EACL*.
5. Wu, Y., et al. (2016). Google's Neural Machine Translation System. arXiv:1609.08144 (length penalty).
6. Graves, A., et al. (2006). Connectionist Temporal Classification. *ICML*.
