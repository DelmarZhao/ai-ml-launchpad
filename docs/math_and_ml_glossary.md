# Math, ML & Inference Quick Reference Glossary

A topic-organized cheat sheet of core equations, PyTorch/NumPy primitives, and when to use each—built for fast lookup long after you finish the notebooks.

> **Need the deeper *"why does this work?"* intuition?** See **[concepts_and_faq.md](concepts_and_faq.md)**.

**Quick Navigation:**
- [1. Linear Algebra, Tensors & Similarity](#1-linear-algebra-tensors--similarity)
- [2. Activations, Logits & Probabilities](#2-activations-logits--probabilities)
- [3. Loss Functions & Metrics](#3-loss-functions--metrics)
- [4. Training, Optimization & Failure Modes](#4-training-optimization--failure-modes)
- [5. Hardware, Precision & Systems](#5-hardware-precision--systems)

---

## 1. Linear Algebra, Tensors & Similarity

| Term & API | Equation / Rule | What It Means & When Used |
| :--- | :--- | :--- |
| **Tensor Shapes & Broadcasting**<br>`.shape`, `.squeeze(-1)` | Align dims from the **right**; dims match if equal, `1`, or missing | `(N,)` is 1D; `(N, 1)` is a 2D column. Broadcasting virtually stretches size-`1` axes during `+`, `-`, `*`. Use `.squeeze(-1)` to turn `(B, 1)` -> `(B,)` so `(B, 1) - (B,)` doesn't accidentally expand into `(B, B)`. |
| **Tensor Ranks & `keepdim=True`**<br>`.sum(dim, keepdim=True)`, `.item()` | `0D ()` -> `1D (N,)` -> `2D (N, D)` -> `3D (B, T, C)` | `0D` is a scalar tensor (`tensor(0.5)`; `.item()` unwraps to Python float). Always pass `keepdim=True` when reducing rows to divide back into a 2D matrix: `(27, 27) / (27, 1)` divides each row by its sum, whereas `(27, 27) / (27,)` silently broadcasts across columns! |
| **One-Hot Encoding**<br>`F.one_hot(idx, num_classes).float()` | Index `i` -> `[0, ..., 1, ..., 0]` | Turns integer token IDs (`int64`) into binary vectors so they can multiply a float weight matrix `W`. Mathematically identical to plucking rows `W[idx]`, though real LLMs use direct lookup (`C[idx]`) to avoid multiplying by thousands of zeros. |
| **Embedding Lookup & `.view(...)`**<br>`C[X]`, `C[X].view(-1, K)` | `X.shape + C.shape[1:]` | Integer-tensor indexing replaces every token ID in `X` with its row vector from embedding table `C` `(V, D)`. Call `.view(-1, block_size * D)` to flatten context-window embeddings into 2D rows for a linear layer. |
| **Dot Product**<br>`np.dot(u, v)`, `a @ b` | $u \cdot v = \sum_i u_i v_i$ | Multiplies matching positions and sums them. Captures **both alignment and magnitude**. Building block of linear layers and attention scores. |
| **L2 / Euclidean Norm**<br>`np.linalg.norm(u)` | $\|u\|_2 = \sqrt{\sum_i u_i^2}$ | Geometric (Pythagorean) length/magnitude of a vector—distinct from `len(u)` (element count). |
| **Cosine Similarity**<br>`dot(u, v) / (norm(u) * norm(v))` | $\cos\theta = \dfrac{u \cdot v}{\|u\|_2 \|v\|_2} \in [-1, 1]$ | Normalizes both vectors to length `1` first, measuring **pure direction/proportion** regardless of scale. Use when ratios/vibe matter more than volume (e.g., text topics, audio style embeddings). |
| **Euclidean (L2) Distance**<br>`np.linalg.norm(u - v)` | $\|u - v\|_2 = \sqrt{\sum_i (u_i - v_i)^2}$ | Straight-line distance between two vector tips. Use when **absolute scale/magnitudes** matter (`[500, 100]` != `[5, 1]`). |
| **Linear Layer & Bias (`b`)**<br>`X @ W + b`, `nn.Linear(in, out)` | $Y = XW + b$ | Each column of `W` acts like an independent learned "judge" dotting every row of `X` (`(B, D_in) @ (D_in, D_out) -> (B, D_out)`). **`W`** sets input weights/scaling; **`b`** sets each neuron's baseline offset/threshold when all inputs are `0`. |

---

## 2. Activations, Logits & Probabilities

| Term & API | Equation / Rule | What It Means & When Used |
| :--- | :--- | :--- |
| **Logits** | Raw scores $\in (-\infty, +\infty)$ | Unbounded outputs of a final `Linear` layer *before* converting to probabilities (`sigmoid` or `softmax`). |
| **ReLU**<br>`nn.ReLU()`, `torch.relu()` | $\text{ReLU}(x) = \max(0, x)$ | **Rectified Linear Unit.** Zeroes negatives, passes positives linearly. Gives each neuron a "hinge" so stacked layers can fit curves, while keeping slope `1.0` for `x > 0` (cheap in hardware, avoids vanishing gradients). |
| **`tanh` Activation**<br>`torch.tanh(x)` | $\tanh(x) = \dfrac{e^{2x}-1}{e^{2x}+1} \in (-1, 1)$ | Smooth S-curve zero-centered activation with derivative `1 - t^2`. Saturates flat near `±1`, causing vanishing gradients when pre-activations are too large. |
| **Sigmoid ($\sigma$)**<br>`torch.sigmoid(z)` | $\sigma(z) = \dfrac{1}{1 + e^{-z}} \in (0, 1)$ | Squashes each logit **independently** into a `(0, 1)` probability (2-class Softmax on `[z, 0]`). Use for binary / multi-label outputs like independent per-ad `pCTR`. |
| **Softmax**<br>`F.softmax(z, dim=-1)` | $\dfrac{e^{z_i - \max(z)}}{\sum_j e^{z_j - \max(z)}}$ | Turns $K$ logits for **one item** into mutually exclusive probabilities summing to `1.0`. Subtracting `max(z)` prevents both `+inf` overflow and `0/0` underflow without changing the result. |
| **Log-Probabilities & LogSumExp**<br>`F.log_softmax(z, dim=-1)` | $\log p_i = z_i - \text{logsumexp}(z)$ | Computes `log(p)` directly in log-space by factoring out `max(z)`—avoiding `exp -> divide -> log` underflow (`log(0) = -inf`). Lets you score multi-token sequences by adding instead of multiplying. |
| **Bernoulli Distribution**<br>`torch.bernoulli(probs)` | $P(Y{=}1)=p,\ P(Y{=}0)=1{-}p$ | Single biased coin flip. Models binary real-world outcomes (clicked `1` vs. skipped `0`) given latent probability `p`. |
| **Multinomial Sampling**<br>`torch.multinomial(p, num_samples, replacement=True)` | Draws indices with prob `p[i]` | Generalized weighted die roll over $K$ classes. Used in autoregressive generation (bigram/LLM decoding) to sample the next token from a probability row. |

---

## 3. Loss Functions & Metrics

| Term & API | Equation / Rule | What It Means & When Used |
| :--- | :--- | :--- |
| **MSE (L2 Loss)**<br>`nn.MSELoss()` | $\frac{1}{N}\sum_{i=1}^N (\hat{y}_i - y_i)^2$ | Smooth U-bowl `>= 0` punishing large misses quadratically with slope shrinking smoothly near `0`. Standard loss for **continuous numerical predictions** (price, latency). |
| **MAE (L1 Loss)**<br>`nn.L1Loss()` | $\frac{1}{N}\sum_{i=1}^N \|\hat{y}_i - y_i\|$ | V-shaped absolute error. Less sensitive to extreme outliers than MSE, **but** has a sharp kink at `0` and constant `±1` slope. |
| **Binary Cross-Entropy / Log-Loss**<br>`nn.BCEWithLogitsLoss()` | $-\frac{1}{N}\sum [y_i \ln p_i + (1{-}y_i)\ln(1{-}p_i)]$ | Standard loss for **binary `0/1` targets** (`p = sigmoid(logit)`). Heavily penalizes overconfident wrong guesses, forcing calibrated probabilities. Always pass **raw logits** to `BCEWithLogitsLoss` for numerical stability. |
| **Multi-Class Cross-Entropy**<br>`nn.CrossEntropyLoss()` | $-\frac{1}{N}\sum_{i=1}^N \ln p_{i,\, y_i}$ | Fuses **Softmax + `-ln(prob of true class)`**. Standard loss for picking 1 winner out of $K$ classes (classification, LLM next-token prediction). |
| **Negative Log-Likelihood (NLL)**<br>`-probs[arange(N), y].log().mean()` | $-\frac{1}{N}\sum_{i=1}^N \log p(y_i \mid x_i)$ | Average negative log probability assigned to the true observed outcomes. Converts underflowing probability products into safe sums, shares the exact same optimum as raw likelihood, and is equivalent to Cross-Entropy when `p` comes from Softmax. |
| **`InfoNCE` & LogQ Debiasing**<br>`F.cross_entropy((z_u @ z_a.T) / tau - alpha * log_p, arange(B))` | In-batch contrastive Cross-Entropy | Treats the other `B - 1` items in a mini-batch as automatic negatives. Temperature `tau` sharpens logits; subtracting `alpha * log(p_item)` (**LogQ correction**) counteracts mainstream popularity bias. |
| **Accuracy vs. Log-Loss vs. ROC-AUC** | Threshold accuracy vs. calibration vs. ranking | Accuracy (`p >= 0.5`) maximizes 0/1 match on balanced labels, **but** misleads on imbalanced events (e.g., 2% CTR -> predicting all `0` gets 98% accuracy). Use **Log-Loss** for probability calibration and **ROC-AUC** for ranking quality. |
| **Bayes Error Ceiling** | Irreducible noise limit | Maximum theoretical accuracy achievable even by an oracle knowing the true probabilities—imposed by stochastic `0/1` outcomes in the real world. |
| **`Recall@K`** | $\|{\text{preds}[:k]} \cap {\text{targets}}\| / \|{\text{targets}}\|$ | Fraction of true targets retrieved anywhere in Top-`K` (ignores rank order). |
| **`MRR@K` (Mean Reciprocal Rank)** | $\text{mean}(1 / \text{rank}_{\text{first hit}})$ | Rewards putting the **first** hit near #1 (`1.0` at #1, `0.5` at #2, `0.25` at #4, `0` on miss); ignores subsequent hits. Standard in Search & RAG. |
| **`NDCG@K` (`DCG / IDCG`)** | $\frac{\sum_{r=1}^{k} \text{hit}_r / \log_2(r+1)}{\text{IDCG@K}}$ | **Normalized Discounted Cumulative Gain** (`∈ [0, 1]`). Position-weighted credit across **all** hits in Top-`K`, normalized by ideal top placement (`IDCG`). Gold-standard ranking metric in RecSys & Search. |
| **`Catalog Coverage`** | $\|\bigcup \text{preds}[:k]\| / \|\text{catalog}\|$ | Fraction of all catalog items ever recommended across users; exposes popularity bias when a model recycles the same few head items. |

---

## 4. Training, Optimization & Failure Modes

| Term & API | Equation / Rule | What It Means & When Used |
| :--- | :--- | :--- |
| **Backpropagation & Autograd**<br>`requires_grad`, `loss.backward()`, `zero_grad()`, `torch.no_grad()` | Reverse-mode Chain Rule over DAG | Forward pass computes scalar `loss` (altitude) and records ops touching `requires_grad=True` tensors. `.backward()` **only fills `.grad`** (slopes)—it does not update weights. Call `zero_grad()` each step so gradients don't accumulate; wrap eval/inference in `with torch.no_grad():`. |
| **Epoch vs. Mini-Batch (SGD)** | 1 full pass vs. 1 batch step | One **mini-batch** averages loss over $B$ samples and takes 1 weight step (**Stochastic** Gradient Descent). One **epoch** = iterating once through the entire training dataset. |
| **Gradient ($\nabla L$) & Learning Rate ($\eta$)**<br>`w = w - lr * grad` | $\nabla_W L = [\partial L / \partial W_{ij}]$ | `W.grad` has the **same shape as `W`**, giving each weight's uphill slope. **`lr`** translates slope into a safe step size: too small = stalls; too large = overshoots / explodes to `NaN`. |
| **LR Range Test & LR Decay**<br>`torch.linspace(-3, 0, 1000)` | Sweep `lr = 10 ** lre`, then decay late | Exploratory sweep across orders of magnitude to spot the steepest descent valley before exploding; discard swept weights afterward. During full training, start high for speed and decay `lr` (e.g., `0.1 -> 0.01`) to settle cleanly. |
| **Uniform Baseline Loss & Init Variance** | $-\ln(1/V) = \ln V$ | Initial Cross-Entropy loss when guessing uniformly over $V$ classes (e.g., `ln(27) ≈ 3.30`). Unscaled `torch.randn` weights inflate logit variance (`std = sqrt(fan_in)`), causing huge confident step-0 loss (`~20`). |
| **AdamW & Weight Decay**<br>`torch.optim.AdamW(params, lr)` | Momentum + per-weight scaling + decay | Default modern optimizer. Smooths noisy gradients via momentum, scales step size per weight using gradient variance, and gently shrinks huge weights (**W** = decoupled weight decay) to reduce overfitting. |
| **L2 Regularization**<br>`reg * (W ** 2).mean()` | $L_{\text{total}} = L_{\text{data}} + \lambda \cdot \text{mean}(W^2)$ | Adds a squared-weight penalty pulling `W` gently toward `0.0`. In log-count models (`exp(W)`), `W -> 0` yields uniform probabilities—acting like additive count smoothing (`N + k`) and curbing overfitting. |
| **Train / Val / Test Split** | Seen vs. tuning vs. final exam | **`train`** updates weights; **`val`** measures generalization & catches overfitting (never backpropagated on); **`test`** is held locked until final evaluation. Pair `model.eval()` (layer modes like Dropout) with `torch.no_grad()`. |
| **Temporal Split & Sliding Windows** | `train.max() <= val.min() <= val.max() <= test.min()` | Chronological split for time-ordered user logs: `train` = past (trains via length-`K` sliding windows and supplies eval seed histories), `val` = near future, `test` = far future. |
| **`k`-Core Filtering & Seen-Item Masking**<br>`scores[seen] = -inf` | Iterative pruning + discovery mask | `k`-core pruning drops unlearnable 1-listener noise while preserving the learnable long tail. Seen-Item Masking hides already-played `train` items before Top-`K` so metrics strictly measure new-item discovery. |
| **Overfitting vs. Underfitting & Early Stopping** | Memorizing noise vs. too little capacity | **Underfitting:** `Train` and `Val` loss both stay high (increase capacity / train longer). **Overfitting:** `Train Loss` falls while `Val Loss` climbs back up as the model memorizes training noise with overconfident predictions—stop at the `Val Loss` minimum (**Early Stopping**), add Weight Decay/Dropout, or add data. |
| **Vanishing / Exploding Gradients & Saddle Points** | Flat plateaus vs. steep canyons | **Vanishing / Dead ReLU:** `loss` high, `grad ≈ 0` -> learning stalls (fix: ReLU/GELU, LayerNorm, residual skips). **Exploding:** `loss` modest, `grad` spikes -> `NaN` (fix: gradient clipping). **Saddle points:** `grad == 0` on flat passes (fix: Adam momentum). |

---

## 5. Hardware, Precision & Systems

| Term & API | Equation / Rule | What It Means & When Used |
| :--- | :--- | :--- |
| **`FP32` / `FP16` / `BF16`** | `1\|8\|23` vs `1\|5\|10` vs `1\|8\|7` bits | Bit width (`32` = 4B, `16` = 2B). **`FP16`** halves VRAM but its 5-bit exponent overflows easily (`> 65,504`). **`BF16`** keeps `FP32`'s 8-bit exponent range in 2 bytes, making it the modern AI default. |
| **Quantization (`FP8`, `INT8`, `INT4`)** | Fewer bits per weight/activation | Rounds trained weights onto a coarser grid (`1B` or `0.5B`). Cuts VRAM footprint (fitting bigger models on 16 GB GPUs) and speeds up memory-bandwidth-bound inference, trading minor precision. |
| **CUDA, Tensor Cores & Async Sync**<br>`torch.cuda.synchronize()` | `sm_120` = Blackwell (`cu128`) | CUDA dispatches parallel kernels onto GPU cores **asynchronously**. Tensor Cores accelerate `BF16`/`FP16` matrix tiles far beyond `FP32` cores. Always call `torch.cuda.synchronize()` before stopping GPU timers. |
| **Compute-Bound vs. Memory-Bandwidth-Bound** | Arithmetic intensity bottleneck | **Compute-bound:** Big dense matmuls (e.g., `4096×4096`, LLM Prefill) saturate Tensor Core TFLOPS. **Memory-bandwidth-bound:** Small-batch / 1-token-at-a-time Decode waits on bytes streaming from `VRAM -> on-chip SRAM/registers -> compute cores`. |
