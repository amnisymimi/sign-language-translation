# Formulas used in the project (Weeks 1–5)

Every formula behind the features, models, losses, training, decoding and scores, in the order the data flows through the pipeline. Where possible, each one comes with an example from our own runs.

**Notation:** $`T`$ = number of video frames · $`t`$ = frame (or step) index · $`B`$ = batch size · $`V`$ = vocabulary size (1,006 characters) · $`G`$ = gloss vocabulary (5,165) · $`d`$ = model width (256) · $`\mathbf{p}`$ = a 2-D keypoint $`(x, y)`$ in pixels · $`\log`$ = natural logarithm · $`\sigma(z) = 1/(1+e^{-z})`$ = sigmoid · $`\odot`$ = element-wise product.

Sections 1–8: Weeks 1–3 (hands-only models). Section 9: Week 4 (face features and fusion). Section 10: Week 5 (final evaluation, timing test, signer-identity probe).

---

## 1. Hand features

Each frame has 2 hands × 21 keypoints × $`(x, y, \text{confidence})`$ (Person 1's repaired NPZs).

### 1.1 Usable hand

A hand counts as usable in a frame only if its wrist (joint 0) and middle-finger base (joint 9) are valid and at least half its joints are valid:

```math
\text{usable}_{t,h} = \text{valid}_{t,h,0} \wedge \text{valid}_{t,h,9} \wedge \Big(\sum_{j=1}^{21} \text{valid}_{t,h,j} \ge 10\Big)
```

Invalid joints, and all joints of an unusable hand, are set to 0.

### 1.2 Hand size

The distance from the wrist to the middle-finger base, used as the unit of length (≈ 8–10 cm on a real hand):

```math
s_{t,h} = \lVert \mathbf{p}_{t,h,9} - \mathbf{p}_{t,h,0} \rVert_2
```

### 1.3 Per-frame normalisation (`norm="frame"`, the setting used everywhere)

Each hand is centred on its own wrist and divided by its own size, in every frame:

```math
\mathbf{p}'_{t,h,j} = \frac{\mathbf{p}_{t,h,j} - \mathbf{p}_{t,h,0}}{s_{t,h}}
```

**Effect:** the wrist is always at $`(0, 0)`$ and the hand always has size 1, so only the **handshape** remains: not where the hand is, not how big the signer appears. 2 hands × 21 joints × 2 coordinates = **84 values**.

### 1.4 Per-video normalisation (`norm="video"`, tested in Week 2)

One centre and one scale for the whole clip, so the hand **location** is kept:

```math
\mathbf{c} = \mathrm{mean}_{t,h\,\text{usable}}\ \mathbf{p}_{t,h,0} \qquad \bar{s} = \mathrm{median}_{t,h\,\text{usable}}\ s_{t,h} \qquad \mathbf{p}'_{t,h,j} = \frac{\mathbf{p}_{t,h,j} - \mathbf{c}}{\bar{s}}
```

`norm="both"` concatenates the two (168 position values). Week 2 result (gloss WER, old split): frame 68.60 < both 73.72 < video 75.85.

### 1.5 Velocity

The change of each normalised keypoint since the previous frame, set to 0 if the hand is missing in either frame (no fake jump when a hand appears):

```math
\mathbf{v}_{t,h,j} = \big(\mathbf{p}'_{t,h,j} - \mathbf{p}'_{t-1,h,j}\big)\cdot \text{usable}_{t,h}\cdot \text{usable}_{t-1,h}, \qquad \mathbf{v}_{0} = \mathbf{0}
```

**Feature vector per frame:** 84 positions + 2 usable flags + 84 velocities = **170 values**.

Because velocity is computed **after** per-frame normalisation, it only describes finger movement relative to the wrist. A hand sliding 8 px per frame with an unchanged shape gives $`\mathbf{v} \approx 0`$ (measured: $`7.7 \times 10^{-7}`$).

### 1.6 Trajectory features (`norm="frame_traj"`, Week 3 experiment)

Six extra values per frame (170 → 176), in units of the clip's median hand size $`\bar{s}`$:

```math
\mathbf{u}_{t,h} = \frac{\mathbf{p}_{t,h,0} - \mathbf{p}_{t-1,h,0}}{\bar{s}}\ \ (\text{wrist velocity, 4 values}) \qquad \mathbf{r}_t = \frac{\mathbf{p}_{t,1,0} - \mathbf{p}_{t,0,0}}{\bar{s}}\ \ (\text{hand-to-hand position, 2 values})
```

Both are 0 when a hand needed for them is missing, and clipped to $`[-10, 10]`$.

**Why signer-independent:** moving the whole signer by $`\mathbf{a}`$ and scaling by $`k`$ changes $`\mathbf{p} \to k\mathbf{p} + \mathbf{a}`$ and $`\bar{s} \to k\bar{s}`$. Differences of positions remove $`\mathbf{a}`$, and dividing by $`\bar{s}`$ removes $`k`$, so $`\mathbf{u}`$ and $`\mathbf{r}`$ stay the same.

*Example (200 dev clips):* wrist velocity ≈ 0.06–0.16 hand sizes/frame on average; wrists ≈ 2.5–3 hand sizes apart.

### 1.7 Augmentation (training only)

**Rotation and zoom**, applied to the normalised positions (and to the trajectory vectors), with $`\theta \sim U(-0.15, 0.15)`$ rad and $`z \sim U(0.9, 1.1)`$:

```math
\mathbf{p}'' = z \begin{pmatrix} \cos\theta & -\sin\theta \\ \sin\theta & \cos\theta \end{pmatrix} \mathbf{p}'
```

Applied **after** normalisation, because per-frame scaling would otherwise cancel the zoom.

**Speed change:** the clip is resampled to $`T' = \max(4, \lfloor T \cdot f \rfloor)`$ frames with $`f \sim U(0.8, 1.2)`$, taking frames at evenly spaced indices $`\mathrm{round}\big(\text{linspace}(0, T-1, T')\big)`$.

### 1.8 Length limit

Clips longer than 400 frames are subsampled the same way: indices $`\mathrm{round}(\text{linspace}(0, T-1, 400))`$.

---

## 2. Text and tokens

### 2.1 Normalisation

Each sentence is converted to Unicode **NFC** (jamo combined into syllable blocks, e.g. ㄱ + ㅏ → 가), and runs of whitespace are collapsed to single spaces.

### 2.2 Vocabulary and coverage

Vocabulary = special tokens + every character in the **training** sentences:

```math
\mathcal{V} = \lbrace \langle\mathrm{pad}\rangle{=}0,\ \langle\mathrm{bos}\rangle{=}1,\ \langle\mathrm{eos}\rangle{=}2,\ \langle\mathrm{unk}\rangle{=}3\rbrace  \cup \lbrace \text{characters in train}\rbrace  \qquad |\mathcal{V}| = 4 + 1{,}002 = 1{,}006
```

**Unseen-token rate** (used to choose characters over words):

```math
\text{unseen rate} = \frac{\#\lbrace \text{dev tokens not in the train vocabulary}\rbrace }{\#\lbrace \text{dev tokens}\rbrace }
```

*Example:* characters 0.03%, jamo 0.00%, words 10.05%. Share of dev sentences with at least one unseen token: 0.8% / 0.1% / 47.2%.

### 2.3 Target sequence (teacher forcing)

A sentence $`c_1 \dots c_n`$ becomes $`[\langle\mathrm{bos}\rangle, c_1, \dots, c_n, \langle\mathrm{eos}\rangle]`$, split into

```math
\text{decoder input} = [\langle\mathrm{bos}\rangle, c_1, \dots, c_n] \qquad \text{target} = [c_1, \dots, c_n, \langle\mathrm{eos}\rangle]
```

so position $`i`$ is trained to predict $`c_{i+1}`$ from the correct characters before it.

---

## 3. Model building blocks

### 3.1 Linear layer, ReLU, dropout

```math
\text{Linear}(\mathbf{x}) = W\mathbf{x} + \mathbf{b} \qquad \text{ReLU}(x) = \max(0, x)
```

**Dropout** ($`p = 0.3`$), training only: each value is set to 0 with probability $`p`$, and the rest are multiplied by $`\frac{1}{1-p}`$ so the expected value stays the same.

### 3.2 Layer normalisation and batch normalisation

**LayerNorm** (per position, over its $`d`$ features), with learned $`\gamma, \beta`$:

```math
\text{LN}(\mathbf{x}) = \gamma \odot \frac{\mathbf{x} - \mu}{\sqrt{\sigma^2 + \epsilon}} + \beta, \qquad \mu = \frac{1}{d}\sum_i x_i,\quad \sigma^2 = \frac{1}{d}\sum_i (x_i - \mu)^2
```

**BatchNorm** (temporal convolution): the same formula, but $`\mu`$ and $`\sigma^2`$ are taken over the batch and time for each channel during training, and a running average is used at evaluation.

### 3.3 Temporal convolution: sequence length

Two blocks of [1-D convolution, kernel 5 → max-pooling, stride 2, rounding up]:

```math
T_1 = \Big\lceil \frac{T}{2} \Big\rceil, \qquad T_{\text{out}} = \Big\lceil \frac{T_1}{2} \Big\rceil \approx \Big\lceil \frac{T}{4} \Big\rceil
```

*Example:* 50 frames → 25 → 13; 37 → 19 → 10.

### 3.4 LSTM (BiLSTM encoder)

At each step, with input $`\mathbf{x}_t`$ and previous hidden state $`\mathbf{h}_{t-1}`$ ($`\sigma`$ = logistic sigmoid, $`\odot`$ = element-wise product):

```math
\begin{aligned}
\mathbf{i}_t &= \sigma(W_i\mathbf{x}_t + U_i\mathbf{h}_{t-1} + \mathbf{b}_i) &&\text{input gate}\\
\mathbf{f}_t &= \sigma(W_f\mathbf{x}_t + U_f\mathbf{h}_{t-1} + \mathbf{b}_f) &&\text{forget gate}\\
\mathbf{o}_t &= \sigma(W_o\mathbf{x}_t + U_o\mathbf{h}_{t-1} + \mathbf{b}_o) &&\text{output gate}\\
\tilde{\mathbf{c}}_t &= \tanh(W_c\mathbf{x}_t + U_c\mathbf{h}_{t-1} + \mathbf{b}_c) &&\text{candidate memory}\\
\mathbf{c}_t &= \mathbf{f}_t \odot \mathbf{c}_{t-1} + \mathbf{i}_t \odot \tilde{\mathbf{c}}_t, \qquad \mathbf{h}_t = \mathbf{o}_t \odot \tanh(\mathbf{c}_t)
\end{aligned}
```

**Bidirectional:** one LSTM reads forwards, one backwards; their outputs are concatenated, $`\mathbf{h}_t = [\overrightarrow{\mathbf{h}}_t;\ \overleftarrow{\mathbf{h}}_t]`$ (128 + 128 = 256).

### 3.5 Scaled dot-product attention (Transformer decoder)

Queries $`Q`$, keys $`K`$, values $`V`$ (each a linear projection of the inputs), key dimension $`d_k = d/h = 64`$:

```math
\text{Attention}(Q, K, V) = \mathrm{softmax}\!\Big(\frac{QK^\top}{\sqrt{d_k}} + M\Big) V, \qquad \mathrm{softmax}(\mathbf{z})_i = \frac{e^{z_i}}{\sum_j e^{z_j}}
```

- **Self-attention:** $`Q, K, V`$ all come from the decoder's characters.
- **Cross-attention:** $`Q`$ from the characters, $`K`$ and $`V`$ from the video memory.
- Dividing by $`\sqrt{d_k}`$ keeps the dot products from growing with the dimension, which would make the softmax too sharp.

**Multi-head attention** ($`h = 4`$ heads, each with its own projections):

```math
\text{MultiHead}(Q, K, V) = [\text{head}_1; \dots; \text{head}_4]\, W^O, \qquad \text{head}_k = \text{Attention}(QW_k^Q,\ KW_k^K,\ VW_k^V)
```

### 3.6 Masks

The mask $`M`$ is added before the softmax. Since $`e^{-\infty} = 0`$, a masked position gets exactly zero attention:

```math
M_{ij} = \begin{cases} 0 & \text{position } j \text{ may be used by } i \\ -\infty & \text{otherwise} \end{cases}
```

- **Padding mask:** $`M_{ij} = -\infty`$ if position $`j`$ is padding (clip or sentence shorter than the batch's longest).
- **Causal mask:** $`M_{ij} = -\infty`$ if $`j \gt  i`$ (character $`i`$ may not look at later characters).
- Memory padding comes from the encoder lengths: position $`j`$ is padding if $`j \ge \lceil T/4 \rceil`$.

### 3.7 Positional encoding

Attention by itself ignores order, so a fixed position signal is added to each position $`\text{pos}`$ (for $`i = 0, \dots, d/2 - 1`$):

```math
PE_{\text{pos},\,2i} = \sin\!\Big(\frac{\text{pos}}{10000^{2i/d}}\Big), \qquad PE_{\text{pos},\,2i+1} = \cos\!\Big(\frac{\text{pos}}{10000^{2i/d}}\Big)
```

Added to the character embeddings and to the projected video memory.

### 3.8 Embeddings, output layer and tied weights

Character $`c`$ → vector, scaled so it has a similar size to the positional encoding:

```math
\mathbf{e}_c = \sqrt{d}\ E[c] \qquad (E \in \mathbb{R}^{V \times d},\ \text{initialised } \sim \mathcal{N}(0,\ d^{-1}))
```

**Output (tied weights):** the same matrix $`E`$ turns the decoder's output vector $`\mathbf{h}`$ back into a score per character:

```math
\mathbf{z} = E\,\mathbf{h} + \mathbf{b} \in \mathbb{R}^{V}, \qquad P(c \mid \cdot) = \mathrm{softmax}(\mathbf{z})_c
```

Saves $`V \times d = 1{,}006 \times 256 = 257{,}536`$ parameters.

### 3.9 Transformer decoder layer (pre-LayerNorm)

Each of the 3 layers applies three sub-layers, each with LayerNorm **before** it and a residual connection around it:

```math
\begin{aligned}
\mathbf{x} &\leftarrow \mathbf{x} + \text{Dropout}\big(\text{SelfAttn}(\text{LN}(\mathbf{x}))\big)\\
\mathbf{x} &\leftarrow \mathbf{x} + \text{Dropout}\big(\text{CrossAttn}(\text{LN}(\mathbf{x}),\ \text{memory})\big)\\
\mathbf{x} &\leftarrow \mathbf{x} + \text{Dropout}\big(\text{FFN}(\text{LN}(\mathbf{x}))\big), \qquad \text{FFN}(\mathbf{x}) = W_2\,\text{ReLU}(W_1\mathbf{x} + \mathbf{b}_1) + \mathbf{b}_2
\end{aligned}
```

with $`W_1 \in \mathbb{R}^{1024 \times 256}`$, $`W_2 \in \mathbb{R}^{256 \times 1024}`$, and a final LayerNorm after the last layer.

**Memory projection:** $`\text{memory} = \text{LN}(W_m \mathbf{h}^{\text{enc}} + \mathbf{b}_m) + PE`$, which lets the decoder accept any memory width (256 from `HandEncoder`, 128 from the fusion module).

### 3.10 Bahdanau attention (GRU baseline, Weeks 1–2)

Standard additive attention: at decoder step $`i`$ with state $`\mathbf{s}_{i-1}`$ and encoder outputs $`\mathbf{h}_j`$:

```math
e_{ij} = \mathbf{w}^\top \tanh(W\mathbf{s}_{i-1} + U\mathbf{h}_j), \qquad \alpha_{ij} = \frac{e^{e_{ij}}}{\sum_k e^{e_{ik}}}, \qquad \mathbf{ctx}_i = \sum_j \alpha_{ij}\mathbf{h}_j
```

One context vector per step, compared with 4 heads × 3 layers of scaled dot-product cross-attention in the Week 3 decoder.

### 3.11 Parameter counts (examples)

| Part | Formula | Count |
|---|---|---|
| Linear layer $`n_{\text{in}} \to n_{\text{out}}`$ | $`n_{\text{in}} n_{\text{out}} + n_{\text{out}}`$ | $`256 \to 1024`$: 263,168 |
| Multi-head attention (width $`d`$) | $`4(d^2 + d)`$ | 263,168 |
| One decoder layer | 2 attentions + FFN + 3 LayerNorms | 1,053,440 |
| Week 3 decoder (3 layers, $`V = 1{,}006`$) | | 3,485,678 |
| Week 3 model (encoder + decoder, no CTC head) | | 5,043,694 |
| CTC head ($`256 \to 5{,}165`$) | $`256 \cdot 5{,}165 + 5{,}165`$ | 1,327,405 |

---

## 4. Losses

### 4.1 Cross-entropy (translation loss)

For each target character $`y_i`$, the negative log of the probability the model gave it, averaged over all **non-padding** characters $`N`$ in the batch:

```math
\mathcal{L}_{\text{CE}} = -\frac{1}{N} \sum_{i:\ y_i \ne \langle\mathrm{pad}\rangle} \log P(y_i \mid y_{\lt i}, \mathbf{x})
```

| Probability on the correct character | $`-\log p`$ |
|---|---|
| 1 | 0 (perfect) |
| 0.5 | 0.69 |
| 0.29 | 1.25 (our best dev CE) |
| $`1/1{,}006`$ (random guessing) | 6.91 |

### 4.2 Perplexity

```math
\text{PPL} = e^{\mathcal{L}_{\text{CE}}}
```

"As unsure as choosing among PPL characters." *Example:* best model $`e^{1.253} \approx 3.5`$; GRU $`e^{1.466} \approx 4.3`$.

### 4.3 Label smoothing (training only, $`\varepsilon = 0.1`$)

The target is no longer 100% on the correct character; $`\varepsilon`$ is spread evenly over all $`V`$ characters:

```math
q_c = (1 - \varepsilon)\,\mathbf{1}[c = y] + \frac{\varepsilon}{V}, \qquad \mathcal{L}_{\text{LS}} = -\sum_{c=1}^{V} q_c \log P(c)
```

Even a perfect model can't reach $`\mathcal{L}_{\text{LS}} = 0`$, which is why the logged `train_ce` stays around 1.9. **Dev loss always uses plain cross-entropy (4.1)**, so it stays comparable between models.

### 4.4 CTC loss (gloss recognition, Week 2; optional in Week 3)

The encoder outputs a probability for each gloss or a special **blank** at each of its $`T' = \lceil T/4 \rceil`$ steps. A **path** $`\pi = (\pi_1, \dots, \pi_{T'})`$ picks one symbol per step; the collapse function $`\mathcal{B}`$ merges repeated symbols, then removes blanks (e.g. `가 가 – 하 – – 하` → `가 하 하`). The probability of a gloss sequence $`\mathbf{g}`$ sums over **all** paths that collapse to it:

```math
P(\mathbf{g} \mid \mathbf{x}) = \sum_{\pi \in \mathcal{B}^{-1}(\mathbf{g})}\ \prod_{t=1}^{T'} P(\pi_t \mid \mathbf{x}), \qquad \mathcal{L}_{\text{CTC}} = -\log P(\mathbf{g} \mid \mathbf{x})
```

The sum is computed efficiently with the forward–backward algorithm. CTC doesn't need to know where each sign starts and ends. With PyTorch's `reduction="mean"`, each clip's loss is divided by its number of glosses, then averaged over the batch.

### 4.5 Joint loss (Week 3 ablation)

```math
\mathcal{L} = \mathcal{L}_{\text{CE/LS}} + \lambda\,\mathcal{L}_{\text{CTC}}
```

$`\lambda = 1`$ for `w3_hand_v1` and `w3_hand_ctcinit`; $`\lambda = 0`$ (translation only) in the chosen model. *Example (epoch 1 of `w3_hand_v1`):* $`\mathcal{L}_{\text{CTC}} = 10.7`$ vs $`\mathcal{L}_{\text{CE}} = 4.2`$, so the gloss loss dominated early training.

---

## 5. Optimisation

### 5.1 AdamW

With gradient $`\mathbf{g}_t`$, learning rate $`\eta`$, $`\beta_1 = 0.9`$, $`\beta_2 = 0.999`$, weight decay $`\lambda_{\text{wd}} = 10^{-4}`$:

```math
\begin{aligned}
\mathbf{m}_t &= \beta_1\mathbf{m}_{t-1} + (1-\beta_1)\mathbf{g}_t, \qquad \mathbf{v}_t = \beta_2\mathbf{v}_{t-1} + (1-\beta_2)\mathbf{g}_t^2\\
\hat{\mathbf{m}}_t &= \frac{\mathbf{m}_t}{1-\beta_1^t}, \qquad \hat{\mathbf{v}}_t = \frac{\mathbf{v}_t}{1-\beta_2^t}\\
\theta_t &= \theta_{t-1} - \eta\Big(\frac{\hat{\mathbf{m}}_t}{\sqrt{\hat{\mathbf{v}}_t} + \epsilon} + \lambda_{\text{wd}}\,\theta_{t-1}\Big)
\end{aligned}
```

The weight-decay term pulls weights towards 0 (regularisation), separately from the gradient step. (The GRU uses plain Adam without the decay term.)

### 5.2 Learning-rate schedule (Week 3)

**Linear warm-up** over the first $`W`$ steps (1 epoch = 1,118 steps at batch 16):

```math
\eta_t = \eta_{\max} \cdot \min\!\Big(1, \frac{t}{W}\Big), \qquad \eta_{\max} = 5 \times 10^{-4}
```

**Halving on plateau:** after 3 epochs without a new lowest dev loss, $`\eta \leftarrow \eta / 2`$ (e.g. $`5 \times 10^{-4} \to 2.5 \times 10^{-4} \to 1.25 \times 10^{-4}`$). **Early stopping** after 8 epochs without improvement, or at 60 epochs.

### 5.3 Gradient clipping

If the total gradient norm is above $`c`$ (1.0 in Week 3, 5.0 for CTC), the gradient is scaled down:

```math
\mathbf{g} \leftarrow \mathbf{g} \cdot \min\!\Big(1, \frac{c}{\lVert \mathbf{g} \rVert_2}\Big)
```

### 5.4 Widened initialisation (`frame_traj`)

The first encoder layer $`W \in \mathbb{R}^{256 \times 170}`$ from `ctc_b8_x8` becomes $`W' \in \mathbb{R}^{256 \times 176}`$:

```math
W' = [\,W \;\; \mathbf{0}_{256 \times 6}\,] \quad\Rightarrow\quad W'\,[\mathbf{x};\ \mathbf{x}_{\text{traj}}] = W\mathbf{x}
```

so training starts exactly from the CTC encoder's outputs, and only the 6 new columns are learned from 0.

---

## 6. Decoding

### 6.1 Greedy decoding

```math
\hat{y}_i = \arg\max_{c}\ P(c \mid \hat{y}_{\lt i}, \mathbf{x}), \qquad \text{until } \hat{y}_i = \langle\mathrm{eos}\rangle \text{ or } i = 120
```

### 6.2 Beam search

A partial sentence $`\mathbf{y}`$ is scored by its log-probability:

```math
\log P(\mathbf{y} \mid \mathbf{x}) = \sum_{i=1}^{|\mathbf{y}|} \log P(y_i \mid y_{\lt i}, \mathbf{x})
```

At each step, every one of the $`K`$ kept sentences is extended by every character, and the $`K`$ best of the $`K \times V`$ candidates are kept. A sentence is finished when it adds `<eos>` while ranked among the $`K`$ best candidates. The search stops when $`K`$ sentences are finished and no open sentence scores better.

### 6.3 Length penalty (GNMT, Wu et al. 2016)

Finished sentences are compared using

```math
\text{score}(\mathbf{y}) = \frac{\log P(\mathbf{y} \mid \mathbf{x})}{\text{lp}(\mathbf{y})}, \qquad \text{lp}(\mathbf{y}) = \Big(\frac{5 + |\mathbf{y}|}{6}\Big)^{\alpha}
```

Log-probabilities are negative and get more negative with every character, so without this, short sentences always win. Dividing by a factor that grows with length makes longer sentences competitive. *Example:* $`\alpha = 0.6`$ → length ratio 0.87, $`\alpha = 1.0`$ → 0.89 and +0.24 BLEU-4 (beam 5).

### 6.4 N-gram blocking

With $`n = 4`$, a character $`c`$ is forbidden at step $`i`$ if the last $`n - 1`$ characters plus $`c`$ already occur in the output:

```math
P(c) \leftarrow 0 \quad \text{if} \quad (\hat{y}_{i-3}, \hat{y}_{i-2}, \hat{y}_{i-1}, c) \in \lbrace (\hat{y}_{k}, \dots, \hat{y}_{k+3}) : k \lt  i - 3\rbrace 
```

### 6.5 Greedy CTC decoding (glosses)

```math
\hat{\mathbf{g}} = \mathcal{B}\big(\arg\max_s P(s \mid \mathbf{x})_1,\ \dots,\ \arg\max_s P(s \mid \mathbf{x})_{T'}\big)
```

i.e. take the most likely symbol at each step, merge repeats, drop blanks.

---

## 7. Evaluation metrics

### 7.1 BLEU-4 (translation)

Computed by sacreBLEU on the whole dev set at once (corpus level), after splitting the Korean sentences into morphemes (`tokenize=ko-mecab`).

**Modified n-gram precision** ($`n = 1, \dots, 4`$): the share of the output's n-grams that also appear in the reference, each reference n-gram counted at most as often as it appears there:

```math
p_n = \frac{\sum_{\text{n-gram}} \min\big(\text{count}_{\text{output}},\ \text{count}_{\text{reference}}\big)}{\sum_{\text{n-gram}} \text{count}_{\text{output}}}
```

**Brevity penalty**, with $`c`$ = total output length and $`r`$ = total reference length (in morphemes):

```math
\text{BP} = \begin{cases} 1 & c \gt  r \\ e^{\,1 - r/c} & c \le r \end{cases}
```

```math
\text{BLEU-4} = 100 \cdot \text{BP} \cdot \exp\!\Big(\frac{1}{4}\sum_{n=1}^{4} \log p_n\Big)
```

The geometric mean of the four precisions, penalised if the outputs are too short. "Exponential smoothing" (`smooth_method="exp"`) replaces a zero $`p_n`$ by a small value so one missing n-gram order doesn't make the score 0.

### 7.2 chrF2 (translation)

The same idea on **character** n-grams ($`n = 1, \dots, 6`$; spaces ignored), averaging precision and recall over the 6 orders:

```math
\text{chrP} = \frac{1}{6}\sum_{n=1}^{6} \text{precision}_n, \qquad \text{chrR} = \frac{1}{6}\sum_{n=1}^{6} \text{recall}_n
```

```math
\text{chrF}_\beta = 100 \cdot \frac{(1 + \beta^2)\ \text{chrP} \cdot \text{chrR}}{\beta^2\ \text{chrP} + \text{chrR}}, \qquad \beta = 2
```

$`\beta = 2`$ weighs recall twice as much as precision. Because it works on characters, it gives partial credit for partly correct Korean words (e.g. a correct stem with a wrong ending).

### 7.3 Word error rate (gloss recognition)

The minimum number of substitutions $`S`$, deletions $`D`$ and insertions $`I`$ to turn the output into the reference (Levenshtein edit distance, computed by dynamic programming), divided by the number of reference glosses $`N`$, summed over the whole dev set:

```math
\text{WER} = 100 \cdot \frac{\sum (S + D + I)}{\sum N}
```

Edit-distance recursion between reference $`r_{1..m}`$ and output $`h_{1..n}`$:

```math
d_{i,j} = \min\big(d_{i-1,j} + 1,\ \ d_{i,j-1} + 1,\ \ d_{i-1,j-1} + \mathbf{1}[r_i \ne h_j]\big), \qquad d_{i,0} = i,\ d_{0,j} = j
```

WER can exceed 100 (many insertions). Lower is better.

### 7.4 Output-quality checks

| Measure | Formula | Example (chosen run, greedy) |
|---|---|---|
| Different outputs | number of distinct output sentences | 1,895 of 1,928 |
| Repetition loops | outputs matching the pattern `(.{2,}?)\1{2,}`: a unit of ≥ 2 characters repeated ≥ 3 times in a row | 3 |
| Length ratio | $`\dfrac{\sum \text{output length}}{\sum \text{reference length}}`$ (characters) | 0.91 |
| Hit length limit | outputs that never wrote `<eos>` | |

---

## 8. Statistics used to compare runs

### 8.1 Mean and standard deviation over seeds

For results $`x_1, \dots, x_n`$ from $`n`$ seeds (sample standard deviation, $`n - 1`$ in the denominator):

```math
\bar{x} = \frac{1}{n}\sum_{k=1}^{n} x_k, \qquad s = \sqrt{\frac{1}{n-1}\sum_{k=1}^{n} (x_k - \bar{x})^2}
```

*Example (chosen setting, dev CE):* 1.2524, 1.2496, 1.2570 → $`\bar{x} = 1.2530`$, $`s = 0.0037`$.

### 8.2 Difference in seed standard deviations

How many "seed-noise units" a run differs from the reference mean:

```math
z = \frac{x - \bar{x}}{s}
```

*Examples (dev CE):* gloss loss from scratch $`\frac{1.2851 - 1.2530}{0.0037} \approx 8.6`$ above the chosen setting; `w3_hand_traj` $`\frac{1.2485 - 1.2530}{0.0037} \approx -1.2`$. Rule of thumb used in the reports: about 2 or more = a real difference; below that, within what a different seed could produce. With only 3 seeds this is a rough guide, not a formal test.

### 8.3 Generalisation gap (fit check)

```math
\text{gap} = \mathcal{L}_{\text{CE}}^{\text{dev}} - \mathcal{L}_{\text{CE}}^{\text{train}}
```

measured on 1,928 training clips without augmentation or label smoothing. *Example:* chosen run $`1.252 - 0.714 = 0.538`$.

### 8.4 Relative improvement

```math
\Delta_{\mathrm{rel}} = 100 \cdot \frac{x_{\text{new}} - x_{\text{old}}}{x_{\text{old}}}
```

*Example:* BLEU-4 $`\frac{16.51 - 10.39}{10.39} \times 100 \approx 59`$, i.e. +59% over the GRU.

---

## 9. Face features and fusion (Week 4)

### 9.1 Face input per frame

Person 2's `X_face_normalized`: 29 values per frame on a fixed scale (blendshapes 0..1, head angles ÷ 90°, head rates ÷ 180°/s), plus one flag:

```math
\mathbf{f}_t = \big[\,x_{t,1}, \dots, x_{t,29},\ u_t\,\big] \in \mathbb{R}^{30}, \qquad u_t = \mathbf{1}[\text{face usable on frame } t]
```

Values that are missing or invalid are set to 0, and a clip with no face file gets $`\mathbf{f}_t = \mathbf{0}`$ for all $`t`$. Frame $`t`$ of the face is the same video frame as frame $`t`$ of the hands (trimmed to the same frames).

### 9.2 Per-clip face normalisation (`face_norm="clip"`, Week 4 fix)

For each feature $`k`$ except the 3 head-rate columns, subtract its mean over the clip's usable frames $`\mathcal{U}_k = \{t : x_{t,k}\ \text{valid}\}`$:

```math
\tilde{x}_{t,k} = x_{t,k} - \frac{1}{|\mathcal{U}_k|}\sum_{t' \in \mathcal{U}_k} x_{t',k} \qquad (k \notin \text{rate columns})
```

**Effect:** what stays constant in a clip (resting face, usual head angle, camera angle) becomes 0; what moves (a brow raise, mouth opening, head tilt) is kept. The head rates are already changes, so they are not shifted.

### 9.3 Face dropout (training only, $`q = 0.5`$)

For each training clip, with probability $`q`$ the whole face is hidden:

```math
\mathbf{f}_t \leftarrow \delta\,\mathbf{f}_t \quad \forall t, \qquad \delta \sim \text{Bernoulli}(1 - q)
```

Flag $`u_t = 0`$ then marks the face as missing, so the model must also translate from the hands alone and can't lean on the face as a shortcut.

### 9.4 Face mask after downsampling

Both encoders shorten the sequence 4× (two max-pools of size 2), so $`S = \lceil\lceil T/2\rceil/2\rceil`$ steps. A step counts as having a face if any of its frames does:

```math
v^{\text{face}}_s = \max_{t \in \text{step } s} u_t
```

### 9.5 Concatenation fusion (final model `w4_concat_fix`)

With $`\mathbf{h}_s \in \mathbb{R}^{256}`$ from the hand encoder and $`\mathbf{g}_s \in \mathbb{R}^{128}`$ from the face encoder (same architecture as the hand encoder, smaller width):

```math
\mathbf{z}_s = \text{Dropout}\Big(\text{GELU}\big(\text{LN}\big(W\,[\,\mathbf{h}_s\ ;\ v^{\text{face}}_s\,\mathbf{g}_s\,] + \mathbf{b}\big)\big)\Big) \in \mathbb{R}^{256}
```

A step without a face contributes zeros on the face side. The decoder gets the same width (256) as the hands-only model, so the face is the only difference.

### 9.6 Cross-attention fusion with gate (Person 2's module)

Both streams are projected to $`d = 256`$ (Linear + LayerNorm) and given sinusoidal positions: $`\mathbf{m}_s`$ (hands), $`\mathbf{n}_s`$ (face). Each attends to the other (multi-head attention, Section 3.5; invalid steps masked):

```math
\mathbf{c}^{m}_s = \text{Attn}(\mathbf{m}_s;\ \mathbf{n}, \mathbf{n}), \qquad \mathbf{c}^{n}_s = \text{Attn}(\mathbf{n}_s;\ \mathbf{m}, \mathbf{m})
```

```math
\mathbf{M}_s = \text{LN}(\mathbf{m}_s + \mathbf{c}^{m}_s), \qquad \mathbf{N}_s = \text{LN}(\mathbf{n}_s + \mathbf{c}^{n}_s)
```

**Gate** (per step and per dimension), forced to 1 where the face is missing and 0 where the hands are missing:

```math
\mathbf{G}_s = \sigma\big(W_g[\,\mathbf{M}_s\ ;\ \mathbf{N}_s\,] + \mathbf{b}_g\big), \qquad \mathbf{F}_s = \mathbf{G}_s \odot \mathbf{M}_s + (1 - \mathbf{G}_s)\odot \mathbf{N}_s
```

```math
\mathbf{z}_s = \text{LN}\big(\mathbf{F}_s + \text{FFN}(\mathbf{F}_s)\big)
```

$`\mathbf{G} = 1`$ means "hands only". Week 4 fix `gate_bias = 2`: the gate starts at $`\sigma(2) \approx 0.88`$ (mostly hands), so the face has to earn its share. *Example:* mean gate of `w4_xattn_fix` on dev = 0.92.

### 9.7 Face masked at test time (control)

The same trained model, with $`v^{\text{face}}_s = 0`$ for every step (so the face side is 0 in concatenation, and $`\mathbf{G} = 1`$ in cross-attention). Nothing is retrained, so any change in score comes from the face input alone.

---

## 10. Final evaluation and analysis (Week 5)

### 10.1 Corpus scores from sentence statistics

BLEU and chrF are not averages of sentence scores: they are computed from **sums** of counts over all sentences. For sentence $`i`$, store its counts $`\mathbf{a}_i`$:
- BLEU: output length, reference length, matched and total n-grams for $`n = 1..4`$ (10 numbers);
- chrF: output n-grams, reference n-grams and matches for $`n = 1..6`$ (18 numbers).

Then

```math
\text{score}(\text{set } I) = f\Big(\sum_{i \in I} \mathbf{a}_i\Big)
```

with $`f`$ the formulas of Sections 7.1 / 7.2. This gives exactly sacreBLEU's corpus score (checked on every run, difference < $`10^{-6}`$) and makes resampling fast.

### 10.2 Paired bootstrap (Koehn 2004)

Systems A and B are scored on the **same** $`N = 2{,}379`$ test clips. Repeat $`R = 1{,}000`$ times: draw $`N`$ clip indices with replacement, $`I^{*}_r`$, and compute

```math
\Delta^{*}_r = \text{score}_B(I^{*}_r) - \text{score}_A(I^{*}_r)
```

```math
\text{95\% CI} = \big[\,Q_{2.5\%}(\Delta^{*}),\ Q_{97.5\%}(\Delta^{*})\,\big], \qquad p = \frac{1 + \#\{r : \Delta^{*}_r \le 0\}}{1 + R}
```

$`p`$ = how often B is not better when the test set is redrawn (one-sided). *Example (seed 1, BLEU-4, face vs hands):* $`\Delta = +0.53`$, CI $`[0.07, 1.05]`$, $`p = 0.015`$.

### 10.3 Welch's t (3 seeds vs 3 seeds)

```math
t = \frac{\bar{x}_B - \bar{x}_A}{\sqrt{s_A^2/n_A + s_B^2/n_B}}
```

with $`\bar{x}`$, $`s`$ from Section 8.1 and $`n_A = n_B = 3`$. Degrees of freedom (Welch–Satterthwaite):

```math
\nu = \frac{\big(s_A^2/n_A + s_B^2/n_B\big)^2}{\dfrac{(s_A^2/n_A)^2}{n_A - 1} + \dfrac{(s_B^2/n_B)^2}{n_B - 1}} \approx 4
```

Two-sided $`p < 0.05`$ needs $`|t| > 2.78`$ at $`\nu = 4`$. *Example (test BLEU-4, beam 5):* hands 18.05 ± 0.27, face 18.20 ± 0.26 → $`t = \frac{0.15}{0.215} \approx 0.70`$: no difference.

### 10.4 Marker precision, recall and F1

For a marker (question = sentence ends with `?`; negation = contains 안 / 않 / 못 / 없 / 아니 / 말고 / 마세요), with TP / FP / FN counted per clip (marker in reference and output / only output / only reference):

```math
P = \frac{\text{TP}}{\text{TP} + \text{FP}}, \qquad R = \frac{\text{TP}}{\text{TP} + \text{FN}}, \qquad F_1 = \frac{2PR}{P + R}
```

*Example (question, test, mean of 3 seeds):* face 0.622, face masked 0.595, hands only 0.584.

### 10.5 Exact McNemar test

Compare two systems clip by clip (marker right or wrong). Only the clips where they disagree count: $`b`$ = only A right, $`c`$ = only B right, $`n = b + c`$. If the systems were equally good, $`b \sim \text{Binomial}(n, \tfrac12)`$:

```math
p = \min\Big(1,\ 2\sum_{i=0}^{\min(b,c)} \binom{n}{i}\, 2^{-n}\Big)
```

*Example (seed 42, question, face masked vs face):* $`b = 58`$, $`c = 94`$ → $`p = 0.004`$.

### 10.6 Face time shift and edge control

Move the face $`k`$ frames against the hands (test time only; 30 fps, so 1 frame ≈ 33 ms). Frames with no face afterwards get $`\mathbf{0}`$ (flag 0):

```math
\mathbf{f}^{(k)}_t = \begin{cases} \mathbf{f}_{t-k} & 0 \le t - k \lt T \\ \mathbf{0} & \text{otherwise} \end{cases}
```

$`k \gt 0`$: face later (hands early); the face of the last $`k`$ frames is pushed out. $`k \lt 0`$: face earlier (hands late); the last $`|k|`$ positions are empty.

**Edge control** (no move, same number of frames hidden as the shift empties):

```math
\mathbf{f}^{(k,\text{ctrl})}_t = \begin{cases} \mathbf{0} & k \gt 0,\ t \lt k \quad \text{or} \quad k \lt 0,\ t \ge T + k \\ \mathbf{f}_t & \text{otherwise} \end{cases}
```

*Example (question F1, mean of 3 seeds):* normal 0.622 · hide last 1 s (control −32) 0.589 · hide first 1 s (control +32) 0.619 · face 1 s late (+32) 0.577.

### 10.7 Signer-identity probe

**Clip summary** (input features): mean and standard deviation of each feature over the clip's usable frames $`\mathcal{U}`$:

```math
\boldsymbol{\phi} = \Big[\ \frac{1}{|\mathcal{U}|}\sum_{t \in \mathcal{U}} \mathbf{x}_t\ ;\ \ \sqrt{\frac{1}{|\mathcal{U}|}\sum_{t \in \mathcal{U}} (\mathbf{x}_t - \bar{\mathbf{x}})^2}\ \Big]
```

(29 face features → 58 values; 170 hand features → 340). For a trained encoder: the mean of its outputs over the valid steps, $`\boldsymbol{\phi} = \frac{1}{S}\sum_{s} \mathbf{h}_s`$.

**Classifier** (multinomial logistic regression on standardised $`\boldsymbol{\phi}`$, L2 penalty $`C = 1`$), over the $`K = 8`$ signers:

```math
P(\text{signer} = k \mid \boldsymbol{\phi}) = \frac{\exp(\mathbf{w}_k^\top \boldsymbol{\phi} + b_k)}{\sum_{j=1}^{K} \exp(\mathbf{w}_j^\top \boldsymbol{\phi} + b_j)}
```

**Score**: 5-fold cross-validation grouped by sentence (no sentence in both the fitting and the scoring part), then balanced accuracy = mean recall over signers, so a signer with many clips doesn't dominate:

```math
\text{BAcc} = \frac{1}{K}\sum_{k=1}^{K} \frac{\#\{\text{clips of signer } k \text{ predicted as } k\}}{\#\{\text{clips of signer } k\}}, \qquad \text{chance} = \frac{1}{K} = 12.5\%
```

*Examples:* raw face 99.8% · face encoder without fix 92.6% · with fix 71.5% · hand encoder 32.8%.

---

## References

1. Vaswani, A., et al. (2017). Attention Is All You Need. *NeurIPS*. (scaled dot-product and multi-head attention, positional encoding, warm-up)
2. Bahdanau, D., Cho, K., & Bengio, Y. (2015). Neural Machine Translation by Jointly Learning to Align and Translate. *ICLR*. (additive attention)
3. Hochreiter, S., & Schmidhuber, J. (1997). Long Short-Term Memory. *Neural Computation*.
4. Graves, A., et al. (2006). Connectionist Temporal Classification. *ICML*.
5. Ba, J. L., Kiros, J. R., & Hinton, G. E. (2016). Layer Normalization. arXiv:1607.06450.
6. Ioffe, S., & Szegedy, C. (2015). Batch Normalization. *ICML*.
7. Xiong, R., et al. (2020). On Layer Normalization in the Transformer Architecture. *ICML*. (pre-LN)
8. Press, O., & Wolf, L. (2017). Using the Output Embedding to Improve Language Models. *EACL*. (tied embeddings)
9. Szegedy, C., et al. (2016). Rethinking the Inception Architecture for Computer Vision. *CVPR*. (label smoothing)
10. Loshchilov, I., & Hutter, F. (2019). Decoupled Weight Decay Regularization. *ICLR*. (AdamW)
11. Srivastava, N., et al. (2014). Dropout. *JMLR*.
12. Wu, Y., et al. (2016). Google's Neural Machine Translation System. arXiv:1609.08144. (length penalty)
13. Papineni, K., et al. (2002). BLEU: a Method for Automatic Evaluation of Machine Translation. *ACL*.
14. Popović, M. (2015). chrF: character n-gram F-score for automatic MT evaluation. *WMT*.
15. Post, M. (2018). A Call for Clarity in Reporting BLEU Scores. *WMT*. (sacreBLEU)
16. Camgoz, N. C., et al. (2020). Sign Language Transformers. *CVPR*. (joint CTC + translation)
17. Koehn, P. (2004). Statistical Significance Tests for Machine Translation Evaluation. *EMNLP*. (paired bootstrap)
18. Welch, B. L. (1947). The Generalization of "Student's" Problem when Several Different Population Variances are Involved. *Biometrika*.
19. McNemar, Q. (1947). Note on the Sampling Error of the Difference Between Correlated Proportions or Percentages. *Psychometrika*.
20. Efron, B., & Tibshirani, R. J. (1993). *An Introduction to the Bootstrap*. Chapman & Hall.
21. Alain, G., & Bengio, Y. (2017). Understanding Intermediate Layers Using Linear Classifier Probes. *ICLR Workshop*. (probing)
