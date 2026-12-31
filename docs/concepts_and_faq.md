# Concepts & FAQ (Plain-English Deep Dives)

A companion reference to the notebooks, capturing the *"Wait, why does that actually work?"* questions that come up along the way—without cluttering the notebooks themselves.

> **Tip:** Click any question to expand the explanation. New sections are added as you progress through the curriculum.  
> **Need a fast formula / API lookup instead?** See **[math_and_ml_glossary.md](math_and_ml_glossary.md)**.

---

## Notebook 00: Environment, GPU & Precision
*Source: [notebooks/00_environment_and_gpu_check.ipynb](../notebooks/00_environment_and_gpu_check.ipynb)*

<details>
<summary><strong>1. What are <code>torch</code>, <code>CUDA</code>, <code>cu128</code>, and <code>sm_120</code>?</strong></summary>

- **`torch` (PyTorch):** The standard Python library for deep learning. Its core data type is a `Tensor`—an N-dimensional array (1D vector, 2D matrix, 3D+ batch) like a multi-dimensional Go `[]float32`, except a `Tensor` can live in either **CPU RAM** or **GPU VRAM**.
- **`CUDA`:** NVIDIA's hardware/driver platform that turns Python/PyTorch matrix ops (`a @ b`) into parallel machine instructions running across thousands of GPU cores.
- **`cu128`:** Indicates PyTorch was compiled against **CUDA 12.8**.
- **`sm_120`:** NVIDIA's internal hardware architecture code for **Blackwell** (RTX 5070 Ti). Like CPU instruction targets (`amd64` / `AVX-512`), older CUDA builds don't ship compiled kernels for `sm_120`, which is why your `.venv` requires `cu128`.

</details>

<details>
<summary><strong>2. What do <code>FP32</code>, <code>FP16</code>, and <code>BF16</code> mean (and why "16")?</strong></summary>

The number is the **bit width** (`16` = 16 bits = **2 bytes**; `32` = 32 bits = **4 bytes**). Every floating-point number splits its bits into **Sign** (`+`/`-`), **Exponent** (**range** — how huge/tiny numbers can get), and **Mantissa** (**precision** — decimal detail):

| Format | Bytes | Layout (`Sign \| Exp \| Mantissa`) | Plain-English Tradeoff |
| :--- | :---: | :--- | :--- |
| **`FP32`** | 4 | `1 \| 8 \| 23` | Same as Go `float32`. High precision & wide range, but heavy on memory and bandwidth. |
| **`FP16`** | 2 | `1 \| 5 \| 10` | Half the VRAM, **but** only 5 exponent bits (max ~`65,504`)—gradients easily overflow to `NaN` during training. |
| **`BF16`** (*Brain Float 16*) | 2 | `1 \| 8 \| 7` | **Modern AI sweet spot.** Half the VRAM, **same 8-bit exponent range as `FP32`**, just fewer decimal digits. Neural nets tolerate slight rounding noise far better than overflow. |

</details>

<details>
<summary><strong>3. Why is <code>BF16</code> faster even after matrices are already in GPU VRAM?</strong></summary>

Two hardware reasons stack together:
1. **Memory hierarchy inside the GPU (`VRAM -> on-chip SRAM/registers -> compute cores`):** VRAM sits off-die next to the GPU chip. To multiply `A @ B`, the chip must stream tiles from VRAM into tiny on-chip caches/registers. At **2 bytes** (`BF16`) instead of **4 bytes** (`FP32`), each trip moves **half as many bytes** over the VRAM bus (and fits twice as many numbers in fast on-chip SRAM).
2. **Dedicated Tensor Cores:** Modern NVIDIA GPUs include specialized Tensor Core circuits built specifically for `BF16`/`FP16` matrix-tile math, delivering multiples higher TFLOPS than general-purpose `FP32` cores.

*(Also remember `torch.cuda.synchronize()` in benchmarks: GPU kernel launches are **async**—Python queues work onto the GPU and returns immediately, so without synchronizing you only time Python dispatch overhead!)*

</details>

<details>
<summary><strong>4. What does "quantization" mean?</strong></summary>

**Quantization** means representing model weights (and sometimes activations/KV cache) with **fewer bits**—rounding `BF16`/`FP32` floats onto a coarser grid like **`FP8` / `INT8`** (1 byte) or **`INT4`** (0.5 bytes, two weights packed per byte).

On a 16 GB GPU (RTX 5070 Ti), this gives two big wins during inference:
1. **Fits larger models in VRAM:** A 14B-parameter model in `BF16` takes ~28 GB (won't fit); in `INT4` it shrinks to ~7 GB.
2. **Faster token generation (Decode):** Because Decode generates 1 token at a time and is **memory-bandwidth-bound** (streaming weights from VRAM to compute cores), halving or quartering weight bytes speeds up tokens/sec directly—at the cost of a small accuracy tradeoff.

</details>

---

## Notebook 01: Python, NumPy & Math Intuition
*Source: [notebooks/01_python_numpy_and_math_intuition.ipynb](../notebooks/01_python_numpy_and_math_intuition.ipynb)*

<details>
<summary><strong>5. Why does Cosine Similarity always land in <code>[-1, 1]</code>, even for huge numbers?</strong></summary>

Don't confuse `len(u)` (number of array slots) with `||u||` (**Euclidean / L2 norm**, the Pythagorean arrow length $\sqrt{u_0^2 + u_1^2 + \dots}$).

Dividing by `||u|| * ||v||` is algebraically identical to **rescaling both vectors to length `1.0` first**:
$$\frac{u \cdot v}{\|u\| \, \|v\|} = \left(\frac{u}{\|u\|}\right) \cdot \left(\frac{v}{\|v\|}\right)$$
For example, `[300, 400]` has Pythagorean length `500`, so `u / 500 = [0.6, 0.8]` (length `1.0`). Once both vectors are unit-length arrows, their dot product equals $\cos(\theta)$ and is locked between `-1` (opposite) and `+1` (same direction)—regardless of how huge the original numbers were.

</details>

<details>
<summary><strong>6. Why does the dot product of two unit vectors equal <code>cos(θ)</code>—even beyond 2D?</strong></summary>

Even in 768D or 4,096D, **any two vectors starting at the origin still lie on a single flat 2D sheet (plane)**—just like two skewers poking out of `(0, 0, 0)` in 3D can always rest on one flat piece of cardboard.

Rotate your coordinate view onto that 2D plane so unit vector `u` points along the first axis (`[1, 0, 0, ..., 0]`) and unit vector `v` sits at angle $\theta$ (`[cos(θ), sin(θ), 0, ..., 0]` by right-triangle trig, since hypotenuse = `1`). Rotation preserves lengths and dot products, and all extra `0` dimensions contribute `0 × 0 = 0`, leaving:
$$u \cdot v = (1)(\cos\theta) + (0)(\sin\theta) = \cos(\theta)$$

</details>

<details>
<summary><strong>7. When does Cosine Similarity lose useful information (e.g., <code>[500, 100]</code> vs. <code>[5, 1]</code>)?</strong></summary>

Cosine similarity **deliberately throws away vector magnitude** and compares pure **proportions/direction**. Because `[500, 100]` and `[5, 1]` share the same `5 : 1` ratio, cosine similarity scores both `[500, 100]` vs `[500, 100]` and `[500, 100]` vs `[5, 1]` as **`1.0`**.

- **Feature (use Cosine Similarity):** When scale/volume shouldn't matter—e.g., matching a quiet 10-second rock clip against a loud 5-minute rock track, or matching document topics regardless of word count.
- **Bug (use Euclidean Distance <code>||u - v||</code> or Dot Product):** When absolute quantities matter—e.g., `[500 kills, 100 deaths]` vs `[5 kills, 1 death]` or `[$500 price, 100 reviews]` vs `[$5 price, 1 review]`.

</details>

<details>
<summary><strong>8. How should I picture <code>X @ W + b</code>, and what is <code>b</code> doing?</strong></summary>

Read `W` (`4 × 2`) **column by column**:
- Each row of `X` (`5 × 4`) is 1 match's 4 raw stats.
- Each **column** of `W` is an independent **"judge"** (a 4-element weight recipe). `X @ W` dots every match row with Judge 0 (Column 0) and Judge 1 (Column 1), collapsing 4 stats down to **2 judge scores per match** -> shape `(5, 2)`.
- **`W` decides what inputs matter and how strongly they're weighted; `b` (bias) sets each judge's baseline starting score / trigger threshold when all inputs are zero** (since `0 * anything` is stuck at `0`, scaling `W` alone can never shift the zero-point).

</details>

<details>
<summary><strong>9. How do loss functions work <em>without</em> hardcoding the answer (like <code>3</code> in <code>(w - 3)^2</code>)?</strong></summary>

In Notebook 01 Exercise 3, `(w - 3)^2` is just the single-point shortcut (`x = 1, y_true = 3`) so the 2D bowl plot stays simple. In real ML, you never hardcode the hidden rule—you pass observed training pairs `(xs, ys_true)` and measure **Mean Squared Error** between predictions `w * xs` and observed labels `ys_true`:
$$L(w) = \text{mean}\Big((w \cdot x - y_{\text{true}})^2\Big), \qquad \frac{dL}{dw} = \text{mean}\Big(2(w \cdot x - y_{\text{true}})\cdot x\Big)$$
Notice **`3` never appears in the code**—only `w` and the data `(xs, ys_true)`.

*(And because real training averages loss across mini-batches, a single weight step lowers the **batch average**—it is completely normal for error on one individual sample to tick up slightly while most samples improve. Each mini-batch defines a slightly shifted loss bowl, which is why **Stochastic** Gradient Descent curves wiggle noisily downward.)*

</details>

<details>
<summary><strong>10. Why pick squared error <code>(ŷ - y)^2</code>, and what do <code>grad</code> and <code>lr</code> each do?</strong></summary>

- **Why `(ŷ - y)^2`?** A loss function is a chosen scorecard balancing **what mistakes to penalize** and **friendly calculus slopes**. Plain `(ŷ - y)` lets `+5` and `-5` cancel out; `|ŷ - y|` has a sharp kink at `0` and constant `±1` slope; `(ŷ - y)^2` forms a smooth U-bowl `>= 0` whose slope `2 * error` punishes big misses hard and shrinks toward `0` near the bottom. *(For probabilities/classification, you swap MSE for Softmax + Cross-Entropy `-ln(p)`.)*
- **`grad` vs. `lr`:** With 1 weight, `grad` is its 1D derivative; with a multi-weight matrix `W`, `W.grad` is a **same-shaped tensor of partial derivatives** (each weight's personal slope). **`lr` (learning rate)** is the unit-converter / safety throttle translating slope (`Δloss / Δweight`) into a safe weight step (`-lr * grad`) so you don't overshoot the valley.

</details>

<details>
<summary><strong>11. Why Softmax (<code>e^z / sum(e^z)</code>), why <code>e</code>, and why <code>z - max(z)</code> unconditionally?</strong></summary>

- **Concrete example (`z = [2.0, 1.0, 0.0]`):**
  1. $e^{2.0} \approx 7.389,\ e^{1.0} \approx 2.718,\ e^{0.0} = 1.000$
  2. Sum = `11.107`
  3. Divide by sum -> **`[0.665, 0.245, 0.090]`** (all `> 0`, summing to `1.0`).
- **Why are we "allowed" to do this?** Raw logits from `X @ W + b` don't start out calibrated; **Softmax is a chosen differentiable interface contract**. Because training runs *through* Softmax (paired with Cross-Entropy `-ln(p)`), gradient descent tunes `W` and `b` so post-Softmax probabilities match real-world frequencies!
- **Why `e^z`?** Always strictly positive, strictly increasing, shift-invariant ($e^{z-c}$ cancels $e^{-c}$ top and bottom), and $e^x$ is the exact inverse of `ln` in Cross-Entropy—canceling nicely into the clean gradient `predicted_prob - true_prob`.
- **Why `z - max(z)` ALWAYS runs in production:** It re-centers scores as **"gap behind the leader"** (`leader = 0.0`, all others `<= 0`).
  - Huge positive logits (`[1000, 1001, 999]`) shift to `[-1, 0, -2]` -> **prevents `+inf` overflow**.
  - Huge negative logits (`[-1000, -1001, -999]`) shift up to `[-1, -2, 0]` (since `max = -999`) -> **prevents `0/0` underflow**.
  - Mixed extremes (`[2, -5000]`) give `[0, -5002]` -> `exp` is `[1.0, 0.0]`, sum is `>= 1.0` -> **`[1.0, 0.0]`, safe against `NaN`!**

</details>

<details>
<summary><strong>12. NumPy elementwise ops vs. reductions (<code>np.max</code>, <code>np.sum</code>) &amp; immutability</strong></summary>

- **No mutation:** Standard NumPy math (`+`, `-`, `/`, `np.exp`) always returns a **new** array without modifying inputs in place. *(In PyTorch, in-place mutating methods exist and end with `_`, like `w.zero_()`.)*
- **Elementwise ops (`np.exp`, `+`, `/`):** Apply element-by-element across *any* shape (1D, 2D, 3D+).
- **Reductions (`np.max`, `np.sum`, `np.mean`):** Collapse the **entire** array into 1 scalar by default. Once you work on 2D+ batches `(batch, classes)`, pass `axis=-1` in NumPy (or `dim=-1` in PyTorch) to reduce *per row* instead of smashing the whole batch together.

</details>

---

## Notebook 02: PyTorch Autograd & MLP
*Source: [notebooks/02_pytorch_autograd_and_mlp.ipynb](../notebooks/02_pytorch_autograd_and_mlp.ipynb)*

<details>
<summary><strong>13. How does <code>requires_grad=True</code> work, and how do 2D weights still funnel to a scalar <code>loss</code>?</strong></summary>

- Any tensor computed from a `requires_grad=True` tensor automatically inherits `requires_grad=True` so PyTorch can wire up the computation DAG during the forward pass. *(During inference/eval, wrap code in `with torch.no_grad():` to turn graph tracking off and save VRAM.)*
- Even when `W` has shape `(2, 1)` or `(512, 512)` and runs across a batch of `B` items, your final loss (like `torch.mean(...)` or `CrossEntropyLoss`) averages all batch errors down into **one single scalar `()`**:
  - `X (3, 2) @ W (2, 1)` -> `y_pred (3, 1)` -> `sq_errors (3, 1)` -> `mean()` -> `loss ()`
- Calling `loss.backward()` computes $\partial \text{loss} / \partial W_{ij}$ for every entry and writes `W.grad` with the **exact same shape** as `W`.

</details>

<details>
<summary><strong>14. Forward vs. Backward vs. Optimizer Step (Altitude vs. Steepness)</strong></summary>

Keep the three training-loop stages strictly separate:
1. **Forward pass (`y_pred = ...`, `loss = ...`):** Measures **altitude** (*"How wrong are my current weights?"*).
2. **`loss.backward()`:** Walks the computation DAG in reverse (backpropagation) to measure **tilt/steepness** (`W.grad`). It does **not** multiply by `lr`, does **not** edit `W`, and does **not** change `loss`.
3. **`optimizer.step()` (or `W -= lr * W.grad`):** Actually updates the weights—followed by `zero_grad()` so gradients from the next batch don't add onto old ones.

</details>

<details>
<summary><strong>15. Practical traps where <code>steepness != altitude</code> during training</strong></summary>

- **High loss, near-zero slope (Flat Plateau / Vanishing Gradients):** e.g., Dead ReLUs stuck `< 0` (`grad = 0`) or saturated Sigmoids—the loss dashboard is terrible, yet the optimizer gets no directional signal. *(Fixed via normalization, skip connections, proper activations/losses.)*
- **Low loss, huge slope (Narrow Steep Canyon / Exploding Gradients):** A normal `lr * huge_grad` step catapults weights out of the ravine, spiking loss to `NaN`. *(Fixed via gradient clipping `clip_grad_norm_`.)*
- **Moderate loss, zero slope (Saddle Points &amp; Potholes):** Vanilla gradient descent freezes where `grad == 0`; momentum-based optimizers like **Adam** carry speed across flat passes.

</details>

<details>
<summary><strong>16. What is <code>ReLU</code>, and how do stacked <code>Linear + ReLU</code> layers model curves?</strong></summary>

- **Name:** **Re**ctified **L**inear **U**nit (`max(0, x)`), borrowed from electrical rectifiers that block negative signal and pass positive signal linearly.
- **How hinges build curves:** Each `Linear -> ReLU` neuron creates **one crease/hinge** in the input space (`0` on one side, tilted ramp on the other). When the next `Linear` layer sums many differently placed hinges together, it approximates smooth curves out of flat facets—just like a 3D mesh builds a sphere from flat triangles.
- **Why stack 2+ hidden layers instead of 1 giant wide layer?** Depth gives **hierarchical composition** (like folding a sheet of paper twice before cutting): Layer 1 learns basic feature combinations, and Layer 2 puts hinges on top of Layer 1's concepts, multiplying expressive power with far fewer parameters.
- **Why ReLU over Sigmoid/Tanh?** ReLU keeps a constant `1.0` slope for all `x > 0` (preventing vanishing gradients) and is just `max(0, x)` in hardware (no `exp()`).

</details>

<details>
<summary><strong>17. <code>(N,)</code> vs. <code>(N, 1)</code>, Broadcasting, and why <code>.squeeze(-1)</code> matters</strong></summary>

- **`(N,)`** is a **1D vector** (one index: `v[i]`); **`(N, 1)`** is a **2D matrix** with `N` rows and `1` column (`m[i, 0]`).
- **Broadcasting** lets NumPy/PyTorch virtually stretch size-`1` or missing leading dimensions (aligned from the **right**) during elementwise math (`+`, `-`, `*`):
  - **Intended:** `(5, 2) + (2,)` aligns as `(5, 2) + (1, 2)` -> `(5, 2)`.
  - **Accidental bug:** `(3200, 1) - (3200,)` right-aligns as `(3200, 1) - (1, 3200)` and silently broadcasts into a `(3200, 3200)` all-pairs grid! Calling `.squeeze(-1)` turns `(B, 1)` into `(B,)` so shapes match cleanly.

</details>

<details>
<summary><strong>18. <code>sigmoid</code> vs. <code>softmax</code>, <code>torch.bernoulli</code>, and <code>BCEWithLogitsLoss</code></strong></summary>

- **`sigmoid(z) = 1 / (1 + e^-z)` vs. `softmax`:** Use **Softmax** when $K$ mutually exclusive classes within *one* item must sum to `1.0`. Use **Sigmoid** when each row in a batch has its own **independent** binary probability in `(0, 1)` (`sigmoid(z)` is actually 2-class Softmax on `[z, 0]`).
- **`torch.bernoulli(probs)`:** Draws one random `0/1` coin flip per probability—simulating real production click logs where you only observe whether a user clicked (`1`) or skipped (`0`), never the hidden latent probability.
- **`BCEWithLogitsLoss`:** Fuses `sigmoid` + Binary Cross-Entropy (`-y*ln(p) - (1-y)*ln(1-p)`) into one numerically stable step. Your model outputs **raw logits**, training calibrates those logits into accurate probabilities through the loss, and at evaluation you apply `torch.sigmoid(...)` to inspect `(0, 1)` probabilities.

</details>

<details>
<summary><strong>19. Hyperparameters &amp; Training Conventions (<code>hidden_dim</code>, <code>X</code>/<code>y</code>, <code>AdamW</code>, <code>train()</code>/<code>eval()</code>, <code>&gt;= 0.5</code>)</strong></summary>

- **`hidden_dim` &amp; interpretability:** A chosen hyperparameter trading capacity against overfitting (`too small` = underfits; `too large` = memorizes training noise). Individual hidden neurons encode blended patterns in superposition, so you evaluate MLPs via validation metrics rather than naming each neuron.
- **`X_train` / `y_train`:** Linear-algebra naming convention—uppercase `X` for a 2D feature matrix `(N, D)`, lowercase `y` for a 1D label vector `(N,)`.
- **`AdamW`:** **Ada**ptive **M**oment Estimation (tracks running gradient momentum + per-weight variance scaling) + **W** (decoupled weight decay, gently shrinking large weights to curb overfitting).
- **`model.train()` / `model.eval()`:** Mode-switch flags (for layers like `Dropout` and `BatchNorm`)—they do **not** run training or evaluation by themselves. Always pair `model.eval()` with `with torch.no_grad():` during validation/serving.
- **Why `probs &gt;= 0.5` beats random sampling for accuracy:** If true click rate is `80%`, always predicting `1` gets **`80%`** expected accuracy, whereas sampling at 80%/20% drops accuracy to `0.8² + 0.2² = 68%`. *(In real Ads/ranking systems, however, continuous probabilities feed `eCPM = pCTR × bid` directly and models are evaluated on Log-Loss and ROC-AUC rather than `0.5` accuracy.)*

</details>

<details>
<summary><strong>20. Why can <code>Val Loss</code> climb while <code>Train Loss</code> keeps dropping?</strong></summary>

Every training dataset mixes **true signal** with **irreducible random noise** (e.g., probabilistic Bernoulli clicks).
1. **Early epochs:** Both `Train Loss` and `Val Loss` fall together as the model learns the true rules.
2. **Later epochs (Overfitting):** With enough parameters, the model begins bending extra ReLU hinges to memorize coincidences in `X_train` and pushes predictions toward overconfident extremes (`98%` / `2%`). On `X_train`, `Train Loss` keeps shrinking; on unseen `X_val`, those overconfident misses get hit hard by `-ln(p)`, driving `Val Loss` up into a U-curve.

*(Standard fixes: **Early Stopping** at the `Val Loss` minimum, **Weight Decay / Dropout**, or **more training data**. Also note that probabilistic `0/1` outcomes impose a **Bayes accuracy ceiling** below 100% that even an oracle cannot beat.)*

</details>

---

## Makemore Part 1: Bigram Language Model (Karpathy Ep. 2)
*Source: [projects/makemore/bigram.py](../projects/makemore/bigram.py) &amp; [projects/makemore/bigram_nn.py](../projects/makemore/bigram_nn.py)*

<details>
<summary><strong>21. Why does <code>plt.text(j, i, ...)</code> swap <code>i</code> and <code>j</code> relative to <code>N[i, j]</code>?</strong></summary>

Matrix indexing and Matplotlib text placement use opposite coordinate orders:
- **Matrix indexing <code>N[i, j]</code> (and <code>plt.imshow(N)</code>):** Uses <code>(row, col) = (y, x)</code>—<code>i</code> moves vertically **down** rows, and <code>j</code> moves horizontally **right** across columns.
- **<code>plt.text(x, y, label)</code>:** Uses Cartesian <code>(x, y)</code>—horizontal position first (<code>j</code>), vertical position second (<code>i</code>).

Passing <code>(i, j)</code> into <code>plt.text</code> transposes all labels across the diagonal (for example, stamping <code>"ab"</code> onto <code>"ba"</code>'s square).

</details>

<details>
<summary><strong>22. Why is <code>keepdim=True</code> critical when normalizing rows (and why did buggy bigram columns still sum to <code>1.0</code>)?</strong></summary>

Suppose <code>P</code> has shape <code>(27, 27)</code> and you normalize each row to sum to <code>1.0</code>:
- **With <code>keepdim=True</code>:** <code>P.sum(1, keepdim=True)</code> has shape <code>(27, 1)</code>. Right-aligned broadcasting stretches the <code>1</code> across columns, so row <code>i</code> is divided by **row <code>i</code>'s own sum**.
- **With <code>keepdim=False</code> (silent bug):** <code>P.sum(1)</code> has shape <code>(27,)</code>. Right-aligned broadcasting treats it as <code>(1, 27)</code> and stretches it **down rows**, dividing **column <code>j</code> by row <code>j</code>'s sum**!

On a general matrix like <code>[[1, 2], [3, 4]]</code> (<code>row_sums = [3, 7]</code>, <code>col_sums = [4, 6]</code>), dividing column 0 by <code>3</code> gives <code>[1/3, 3/3]</code> (sum <code>1.33</code>) and column 1 by <code>7</code> gives <code>[2/7, 4/7]</code> (sum <code>0.86</code>)—**neither** rows nor columns sum to <code>1.0</code>.

**Why did columns still sum to <code>1.0</code> on a bigram count matrix <code>N</code>?**  
Because every word is wrapped with the same boundary token (<code>['.'] + list(word) + ['.']</code>):
- Every interior letter entered as the 2nd char of one bigram is immediately exited as the 1st char of the next bigram.
- The boundary token <code>'.'</code> starts every word once (row 0) and ends every word once (column 0).

That graph-flow balance forces <code>sum(row i) == sum(col i)</code> for every token <code>i</code>, so dividing column <code>j</code> by row <code>j</code>'s sum *coincidentally* normalizes every column to <code>1.0</code>. Always double-check both <code>P[0].sum()</code> and <code>P[:, 0].sum()</code> when normalizing asymmetric matrices.

</details>

<details>
<summary><strong>23. Why minimize Negative Log-Likelihood (<code>-mean(log(p))</code>) instead of maximizing raw Likelihood (<code>prod(p)</code>)?</strong></summary>

1. **Prevents float underflow:** The joint likelihood of <code>N</code> bigrams is the product $p_1 \cdot p_2 \cdots p_N$. Even if every probability were <code>0.5</code>, $0.5^{228,146} \approx 10^{-68,679}$ collapses straight to <code>0.0</code> in floating point. Taking <code>log</code> turns products into sums: $\sum \log(p_i)$, keeping numbers safely centered near <code>-2.45</code>.
2. **Same optimal weights:** Because $\log(x)$ is strictly increasing, maximizing $\log(\text{likelihood})$ yields the exact same optimal parameters as maximizing raw likelihood. Negating it turns *"maximize"* into *"minimize"* for gradient descent.
3. **Cleaner gradients:** The derivative of a sum is simply the sum of per-example derivatives (avoiding a giant product rule), and <code>log</code> cancels cleanly with <code>exp</code> inside Softmax.

</details>

<details>
<summary><strong>24. What is a <code>0D</code> tensor, and why are Python loops over scalar tensors slow?</strong></summary>

<code>0D</code> (zero-dimensional) means a single scalar wrapped in a PyTorch <code>Tensor</code> with shape <code>()</code>—for example, indexing one element <code>P[i, j]</code> returns <code>tensor(0.1376)</code> (use <code>.item()</code> to unwrap a plain Python float).

The tensor rank ladder:
- **<code>0D ()</code>:** scalar (`tensor(0.1376)`)
- **<code>1D (27,)</code>:** vector (one row `P[0]`)
- **<code>2D (27, 27)</code>:** matrix (entire count/probability table)
- **<code>3D (B, T, C)</code>:** batch of sequences (used in Transformers)

Calling <code>torch.log(P[i, j])</code> inside a Python loop over 228,146 bigrams pays a Python-to-C++ dispatch overhead on *every single scalar*. Vectorizing inputs into 1D tensors pays that dispatch cost once and finishes in milliseconds.

</details>

<details>
<summary><strong>25. Why is <code>F.one_hot(xs, V).float() @ W</code> identical to indexing rows <code>W[xs]</code>?</strong></summary>

Consider a 3-token vocabulary (<code>0='.'</code>, <code>1='a'</code>, <code>2='b'</code>) and 2 input indices <code>xs = [2, 0]</code>:

```text
W (3 x 3):
  row 0 ('.'): [10, 20, 30]
  row 1 ('a'): [40, 50, 60]
  row 2 ('b'): [70, 80, 90]

xenc = F.one_hot([2, 0], 3)  ->  shape (2, 3):
  example 0: [0, 0, 1]
  example 1: [1, 0, 0]
```

Multiplying <code>xenc @ W</code> (<code>(2, 3) @ (3, 3) -> (2, 3)</code>):
- Row 0 dots <code>[0, 0, 1]</code> with each column of <code>W</code>: zeros wipe out rows 0 and 1, leaving <code>[70, 80, 90]</code> = **<code>W[2]</code>**.
- Row 1 dots <code>[1, 0, 0]</code> with each column of <code>W</code>: leaving <code>[10, 20, 30]</code> = **<code>W[0]</code>**.

In large-vocabulary models (for example, 50,000 tokens), multiplying by 49,999 zeros wastes massive compute—so neural networks skip <code>F.one_hot</code> and index embedding tables directly via <code>C[X]</code>, producing the exact same math and gradients.

</details>

<details>
<summary><strong>26. How does L2 regularization (<code>reg * (W**2).mean()</code>) act like count smoothing (<code>N + k</code>)?</strong></summary>

When raw logits <code>W</code> are converted to "fake counts" via <code>counts = W.exp()</code>, setting every weight in <code>W</code> to <code>0.0</code> gives <code>exp(0) = 1.0</code> everywhere—which normalizes to a **uniform <code>1/V</code> probability distribution**.

Inside <code>loss = NLL + reg * (W**2).mean()</code>, two forces compete:
- **NLL** pushes weights away from <code>0</code> to match the spiky empirical counts in the training data.
- **<code>reg * (W**2).mean()</code>** acts like a spring pulling every weight back toward <code>0.0</code> (uniform).

| Setting | Count Table: <code>(N + k) / sum</code> | Neural Net: <code>NLL + reg * (W**2).mean()</code> |
| :--- | :--- | :--- |
| **Off** (`k = 0` / `reg = 0`) | Spiky raw counts (unseen bigrams = `0%`) | `W` grows freely (unseen bigrams `-> -∞`) |
| **Small** (`N + 1` / `reg = 0.01`) | Gentle smoothing; unseen bigrams get tiny non-zero prob | Weights stay modest; unseen bigrams stay slightly `> 0` |
| **Huge** (`N + 1e6` / `reg = 100`) | Fake counts drown out data -> **uniform `1/V`** | Springs crush all `W -> 0` -> `exp(0) = 1` -> **uniform `1/V`** |

</details>

<details>
<summary><strong>27. Special tokens in <code>vocab</code> &amp; verifying models across PyTorch versions</strong></summary>

- **Keep special tokens at a fixed index in <code>vocab</code>:** Prepending the start/end boundary token (for example, <code>vocab = ["."] + sorted(chars)</code>) keeps <code>vocab</code> as a single source of truth where <code>vocab[i] == itos[i]</code>, avoiding offset bugs (like forgetting <code>i + 1</code> or appending <code>"."</code> at index 26 while mapping <code>stoi["."] = 0</code>).
- **Verify deterministic math, not random sample strings:** Internal RNG implementations (such as CPU <code>torch.multinomial</code>) can change between PyTorch 1.x and 2.x even with the exact same <code>manual_seed</code>. Always verify correctness using **row sums, tensor shapes, and Negative Log-Likelihood** (for example, the <code>names.txt</code> bigram baseline hits <code>2.4544</code> with <code>N + 1</code> smoothing across PyTorch versions).

</details>

---

## Makemore Part 2: Character MLP (Karpathy Ep. 3)
*Source: [projects/makemore/mlp.py](../projects/makemore/mlp.py)*

<details>
<summary><strong>28. How does integer-tensor indexing <code>C[X]</code> work when <code>X</code> and <code>C</code> have different shapes?</strong></summary>

Think of embedding table <code>C</code> (shape <code>(V, D)</code>, e.g. <code>(27, 2)</code>) as a <strong><code>V</code>-row dictionary</strong> mapping each token ID to a length-<code>D</code> vector, and <code>X</code> as a grid of integer lookup keys (<code>0..V-1</code>).

**The PyTorch rule:** replace **every integer <code>k</code> inside <code>X</code>** with row vector <code>C[k]</code>. The output shape is always <code>X.shape + C.shape[1:]</code>—<code>X</code>'s dimensions do not need to match <code>C</code> at all:
- <code>X</code> shape <code>()</code> (one index <code>5</code>) -> <code>C[X]</code> shape <code>(2,)</code>
- <code>X</code> shape <code>(3,)</code> (one context window) -> <code>C[X]</code> shape <code>(3, 2)</code>
- <code>X</code> shape <code>(2, 3)</code> (batch of 2 windows) -> <code>C[X]</code> shape <code>(2, 3, 2)</code>

```text
X = [[0, 0,  5],     C[X] = [[C[0], C[0],  C[5]],     shape (2, 3, 2)
     [0, 5, 13]]             [C[0], C[5], C[13]]]
```

Then <code>C[X].view(-1, block_size * emb_dim)</code> flattens each window's embeddings side-by-side into shape <code>(2, 6)</code> so the first linear layer can multiply all context characters together.

</details>

<details>
<summary><strong>29. What does <code>dim</code> do in <code>F.softmax(logits, dim=...)</code>, and why use <code>dim=-1</code>?</strong></summary>

<code>dim</code> specifies <strong>which axis must sum to <code>1.0</code></strong>. Picture a batch of <code>3</code> examples predicting <code>4</code> classes (shape <code>(3, 4)</code>):

```text
               class 0   class 1   class 2   class 3
example 0:   [   .         .         .         .    ]  --> dim=1: each ROW sums to 1.0 (RIGHT)
example 1:   [   .         .         .         .    ]
example 2:   [   .         .         .         .    ]
                 |
                 v
         dim=0: each COLUMN sums to 1.0 (WRONG -- mixes separate examples!)
```

On a single-row tensor <code>(1, 27)</code> during sampling, <code>dim=0</code> divides every element by itself and produces all <code>1.0</code>s!

**Shortcut:** In PyTorch, vocabulary/class logits almost always live on the **last axis**. Using <code>F.softmax(logits, dim=-1)</code> works cleanly across <code>1D (27,)</code>, <code>2D (B, 27)</code>, and <code>3D (B, T, V)</code> tensors alike.

</details>

<details>
<summary><strong>30. How does an LR Range Test work, and why can step-0 loss start at <code>~20</code> instead of <code>ln(27) ≈ 3.30</code>?</strong></summary>

An **LR Range Test** sweeps learning rates exponentially (<code>lre = linspace(-3, 0, 1000)</code>, <code>lrs = 10 ** lre</code>, from <code>0.001</code> to <code>1.0</code>), taking 1 mini-batch step per LR and plotting <code>log10(lr)</code> vs. loss:
- Because <code>lre</code> steps linearly, the x-axis is proportional to step count—so the visual slope is literally <strong><code>Δloss / step</code></strong>.
- You look for the **steepest clean downward slope / tightest valley** safely left of where loss spikes upward (typically <code>~0.1</code> for small MLPs).
- **Always discard the swept weights afterward:** by the end (<code>lr = 1.0</code>), the model is diverged/wrecked, so real training starts fresh from newly initialized weights.

**Why step-0 loss can be <code>~20</code> instead of <code>~3.30</code>:**
- Uniform guessing over <code>V = 27</code> tokens gives <code>-ln(1/27) = ln(27) ≈ 3.2958</code>.
- With unscaled <code>W2 = torch.randn((100, 27))</code>, dotting <code>100</code> random terms sums their variances to <code>100</code> (logit std <code>= sqrt(100) = 10</code>), producing wild random logits from <code>-20</code> to <code>+20</code>. Softmax amplifies those wrong extreme guesses into <code>~20</code> cross-entropy loss, making even small LRs drop rapidly early on. *(Scaling down output weights at initialization keeps step-0 loss cleanly near <code>ln(V)</code>.)*

</details>

<details>
<summary><strong>31. How can a model overfit the <code>dev</code> or <code>test</code> split if weights are never updated on them?</strong></summary>

Because gradient descent isn't the only optimizer—**the human tuning loop is an outer optimizer**.

Every time you tweak a hyperparameter (<code>emb_dim</code>, <code>hidden_dim</code>, <code>lr</code>, seed, layer count), evaluate on the same <code>dev</code> set, and keep the change only when <code>dev_loss</code> improves, random luck that happens to favor <code>dev</code> gets selected and baked in. Over many iterations, <code>dev_loss</code> becomes optimistically biased.

- **Train (80%):** Optimized by **SGD** (learns weights).
- **Dev (10%):** Optimized by **you** (selects hyperparameters and architecture).
- **Test (10%):** Checked **once at the very end** for an unbiased estimate of unseen real-world performance.

</details>

<details>
<summary><strong>32. How do <code>logits</code>, <code>Softmax</code>, <code>log_probs</code>, <code>NLL</code>, and <code>F.cross_entropy</code> fit together (plus LogSumExp)?</strong></summary>

```text
raw logits z   --(Softmax)-->   probabilities p   --(NLL: -ln(p_true))-->   loss
      \__________________ F.cross_entropy(logits, y) _____________________/
```

- **<code>logits</code>:** Raw unbounded scores (<code>-∞, +∞</code>) from the final linear layer ("unnormalized log-counts").
- **<code>log_probs</code> (<code>log(p)</code>):** "Surprise scores" (<code>100% -> 0.0</code>, <code>10% -> -2.3</code>, <code>1% -> -4.6</code>). Useful both to score multi-token sequences by *adding* instead of underflowing products, and inside loss functions to skip the wasteful <code>exp -> divide -> log</code> round-trip (where tiny probabilities can round to <code>0.0</code> and crash <code>log(0)</code>).
- **Why Softmax is used:** Training *through* Softmax calibrates the outputs to real probabilities; <code>e^z</code> is strictly positive, smooth, shift-invariant, and cancels with <code>ln</code> in Cross-Entropy into the clean gradient <code>p - y_true</code>. *(Differentiable alternatives like Sparsemax/Entmax exist when exact zeros are wanted.)*
- **Stable <code>log(total)</code> (LogSumExp) by factoring:** To compute <code>log(e^1000 + e^1001)</code> without overflowing <code>e^1001</code>, factor out the max term:
  1. <code>[LOG]</code> Subtract <code>max = 1001</code> -> <code>[-1, 0]</code> (same as dividing normal counts by <code>e^1001</code>).
  2. <code>[NORMAL]</code> Exponentiate and sum -> <code>e^-1 + e^0 = 1.368</code> (guaranteed <code><= 1</code> per term, never overflows).
  3. <code>[LOG]</code> Take <code>log(1.368) = 0.313</code>.
  4. <code>[LOG]</code> Add <code>1001</code> back -> <code>log(total) = 1001.313</code>. Subtracting <code>log(total)</code> from the original logits yields exact <code>log_probs = [-1.313, -0.313]</code>.

</details>

<details>
<summary><strong>33. Why can a small MLP run faster on CPU than on a GPU?</strong></summary>

1. PyTorch keeps tensors on **CPU by default** unless you explicitly call <code>.to("cuda")</code> on both data and parameters.
2. For small models and batches (for example, <code>(32, 6) @ (6, 100)</code> with ~3,500 parameters), CUDA kernel-launch overhead and data transfer cost more time than multiplying directly out of CPU L1 cache. GPUs dominate once matrix dimensions, batch sizes, or layer counts become large (such as Transformers or Audio CNNs).

</details>

---

## Project #1: Long-Tail Music Discovery & RecSys Fundamentals
*Source: [projects/music_discovery/SPEC.md](../projects/music_discovery/SPEC.md) · [GUIDE.md](../projects/music_discovery/GUIDE.md)*

<details>
<summary><strong>34. What is k-core filtering, why doesn't it erase niche ("long-tail") items, and how do real production systems handle rare items?</strong></summary>

**Iterative `k`-core pruning** repeatedly drops users with fewer than `k` interactions and items with fewer than `k` unique users—in a loop until nothing else drops (because removing one rare item can push a user below `k`, and vice versa).

- **Why it does not erase real niche ("long-tail") items:** There is a big gap between **unlearnable 1-listener noise** and **niche discovery items**.
  - An artist played by only **1 person** (typos, random uploads, one-off plays) has zero cross-user overlap, so a behavioral model can never learn who else would like it—its row in `nn.Embedding` is dead weight.
  - A lesser-known or indie artist with **10–80 unique listeners** (compared to 1,000+ for mainstream stars) *does* have cross-user overlap, so a model can genuinely learn *"listeners who like X and Y also discover Z."*
  - Choose `k` proportional to dataset size (e.g., `k = 3` on a 50-user sandbox; `k = 10–15` on a multi-thousand-user dump).
- **Real-world production usage:**
  - *Offline research & benchmarks:* Nearly every recommender-system paper applies 5-core or 10-core filtering before training and evaluating.
  - *Production (Spotify / YouTube / TikTok):* Live platforms enforce a **minimum interaction threshold** before giving an item its own behavioral ID embedding, **but they do not delete brand-new items**. Instead, sub-threshold items fall back to a **content/metadata tower** (audio, tags, titles, thumbnails) and an exploration pool until they collect enough interactions to graduate into the behavioral table.

</details>

<details>
<summary><strong>35. What is Seen-Item Masking (History Filtering) in Top-K retrieval, and why set seen scores to -inf?</strong></summary>

In recommender systems, excluding items a user has already interacted with is commonly called **Seen-Item Masking**, **History Filtering**, or **Novel-Item / Discovery Evaluation**.

**Worked example:** Suppose the catalog has 6 artists: `[BTS, NewJeans, Billlie, tripleS, Coldplay, Radiohead]`.
- User 1's **`train` history (Jan–Oct):** `{BTS, NewJeans}`
- User 1's **`val` listens (Nov):** `{BTS, NewJeans, Billlie}` -> the only **brand-new discovery** is `{Billlie}`.

A model scores all 6 artists for User 1:
```text
Raw scores:    BTS: 0.95 | NewJeans: 0.91 | Billlie: 0.74 | tripleS: 0.68 | Coldplay: 0.20 | Radiohead: 0.15
Masked scores: BTS: -inf | NewJeans: -inf | Billlie: 0.74 | tripleS: 0.68 | Coldplay: 0.20 | Radiohead: 0.15
```
- **Without masking:** Top-2 returns `[BTS, NewJeans]`—telling the user to keep playing artists they already know.
- **With masking (`scores[train_artists] = -inf` before taking Top-K):** Already-seen artists are mathematically impossible to select, so Top-2 returns `[Billlie, tripleS]`, hitting the true discovery `Billlie` at rank #1.

**Real-world production usage:**
- **Discovery surfaces** (*Spotify Discover Weekly*, *YouTube "New to You"*, *e-commerce "Customers Also Bought"*) apply history/inventory filtering before ranking so users don't get spammed with songs they already play daily or items they already own.
- **Repeat-friendly surfaces** (*Spotify Home / Radio*, *food delivery "Order Again"*) intentionally *disable* full masking because users want to re-listen or re-order favorites.

</details>

<details>
<summary><strong>36. What is Hard-Negative Mining, and how can contrastive models train without hand-labeled "bad" pairs?</strong></summary>

Contrastive models learn by pulling **positive pairs** closer together in embedding space and pushing **negative pairs** farther apart—often using **self-supervised** labels generated automatically from data structure rather than manual human annotation:

- **Outfit analogy (no stylist ratings required):** Slice 10,000 photos of real outfits at the waist into `(Shirt_i, Pants_i)`:
  - **Positive (`1`):** Shirt and pants from the **same real outfit**.
  - **Easy negative (`0`):** Random shirt + random pants (e.g., tuxedo shirt + gym shorts)—the model learns lazy shortcuts like matching color brightness.
  - **Hard negative (`0`):** Different outfit's pants of the **same color/style**—forces the model to learn subtle fit, texture, and formality.
- **Audio / mashup equivalent:**
  - **Positive (`1`):** `(Vocal_i, Instrumental_i)` from the same real song.
  - **Hard negative (`0`):** `(Vocal_i, Instrumental_j)` from a different song sharing the **same BPM and musical key** (~90–95%+ still clash rhythmically or harmonically).
- **What about the ~5% that accidentally sound good together?** In `InfoNCE`, these **false negatives** act as mild label noise rather than breaking training—and at inference time (with the song's own instrumental masked out), the cross-song candidates the model scores highest are the best novel matches.
- **Real-world production usage:** Standard across **CLIP** (image–text retrieval), **dense RAG retrievers** (mining BM25 top-K chunks that share exact keywords without answering the question), and **Spotify / YouTube Two-Tower retrieval** (mixing random in-batch negatives with harder near-miss candidates).

</details>

<details>
<summary><strong>37. What is pandas, how does it fit next to SQL and PyTorch, and why use column-name constants?</strong></summary>

Think of **`pandas`** as **in-memory SQL / spreadsheet tables in Python**:
- A **`DataFrame`** is a 2D table with named, typed columns (analogous to a SQL table).
- A **`Series`** is a single named column (analogous to a 1D NumPy/PyTorch vector).
- **Role in an ML pipeline:** `Parquet / CSV -> pandas (filter, sort, group, map IDs to ints) -> PyTorch tensors`.

**Two good habits early on:**
1. **Always reassign or chain:** Almost every `pandas` method (like `.sort_values()` or `.dropna()`) returns a **new** object instead of mutating in place. Wrapping a pipeline in parentheses keeps transformations readable and prevents dropped results:
   ```python
   top_artists = (
       df.groupby(Cols.ARTIST_NAME)[Cols.USER]
       .nunique()
       .sort_values(ascending=False)
   )
   ```
2. **Define column-name constants once (e.g., `class Cols:`):** Instead of scattering raw strings like `"artist_name"` across 6 files, centralizing them gives editor autocomplete, turns typos into immediate `AttributeError`s, and isolates schema differences to `load_raw()` when switching datasets (e.g., from a Last.fm sandbox to a ListenBrainz Parquet dump).

</details>

<details>
<summary><strong>38. What are Recall@K, MRR@K, DCG / IDCG / NDCG@K, and Catalog Coverage?</strong></summary>

These are the core industry **ranking and retrieval metrics** used in Recommender Systems, Search, Ads, and RAG evaluation. In all examples below, `preds[:k]` is the model's ordered Top-`K` recommendation list and `targets` is the unordered set of true relevant items for a user.

- **`Recall@K` — *"What fraction of the true targets did we retrieve in the Top-`K`?"***
  - **Why "Recall":** Same meaning as in classification and search—out of *all* relevant items that exist for this user, what fraction did the model pull back (*recall*)? `@K` restricts evaluation to the first `K` predictions (`preds[:k]`).
  - **Example (`K = 4`):** `targets = {Billlie, PIXY}`, `preds = [TWICE, Billlie, IVE, aespa]` -> caught **1 of 2** -> **`Recall@4 = 0.50`**.
  - **Blind spot:** Ignores **rank order** (hitting at #1 and hitting at #10 earn identical credit).

- **`MRR@K` (*Mean Reciprocal Rank*) — *"How far down did the user scroll to find their first hit?"***
  - Take the 1-indexed **rank** of the **first** hit in `preds[:k]` and compute `1 / rank` (`1.00` at #1, `0.50` at #2, `0.25` at #4, `0.00` on miss), then average across users.
  - Widely used in **Search & RAG** when surfacing *one* right answer near the top matters most.
  - **Blind spot:** Stops after the **first** hit—if a user has 3 true targets, MRR ignores hits #2 and #3.

- **`DCG`, `IDCG`, and `NDCG@K` (*Normalized Discounted Cumulative Gain*) — *"How high did all hits rank?"***
  - **Gain (`G`):** Binary hit score (`1` for a hit in `preds[:k]`, `0` for a miss).
  - **Discounted (`D`):** Hits further down the list are divided by `log2(rank + 1)` (1-indexed):
    - Rank **#1:** `1 / log2(2) = 1.00`
    - Rank **#2:** `1 / log2(3) ≈ 0.63`
    - Rank **#3:** `1 / log2(4) = 0.50`
    - Rank **#4:** `1 / log2(5) ≈ 0.43`
  - **Cumulative (`C`):** Sum the discounted gains across `preds[:k]` -> **`DCG@K`**.
  - **Normalized (`N`):** Divide `DCG@K` by **`IDCG@K` (*Ideal DCG*)**—the maximum possible `DCG` if all `m = min(|targets|, k)` true targets sat at the very top (`ranks 1..m`). This scales every user's score into `[0, 1]`.
  - **Example (`K = 4`, `targets = {Billlie, PIXY}`, `preds = [TWICE, Billlie, IVE, PIXY]`):**
    - Hits at **#2** and **#4** -> `DCG@4 = 1/log2(3) + 1/log2(5) = 0.631 + 0.431 = 1.062`.
    - Ideal (2 targets at **#1** and **#2**) -> `IDCG@4 = 1/log2(2) + 1/log2(3) = 1.000 + 0.631 = 1.631`.
    - **`NDCG@4 = 1.062 / 1.631 = 0.651`**.

- **`Catalog Coverage` — *"What % of the catalog ever gets recommended?"***
  - Count unique items appearing across *all* users' Top-`K` lists divided by total catalog size. Exposes popularity collapse when a model keeps recycling the same small set of mainstream hits.

| Metric | Question It Answers | Cares About Rank Order? | Handles Multiple Hits? |
| :--- | :--- | :---: | :---: |
| **`Recall@K`** | Did we find the targets anywhere in Top-`K`? | No | Yes |
| **`MRR@K`** | How high was the **first** hit? | Yes | No |
| **`NDCG@K`** | How high were **all** the hits? | Yes | Yes |
| **`Catalog Coverage`** | What % of the whole catalog gets recommended? | No | — |

</details>

<details>
<summary><strong>39. How does a temporal split differ from an independent split, and why do we still track <code>user_id</code> if the model only takes artist histories?</strong></summary>

- **Independent splits** (e.g., separate names or images): `train`, `val`, and `test` contain completely disjoint examples.
- **Temporal splits** (time-ordered user listening logs): Time flows forward for the **same** users:
  - **`train` (oldest 80% = past):** Trains model weights using fixed-length **sliding windows** within each user's timeline (`[last K artists] -> next artist`, where `K` is a hyperparameter just like `block_size`), *and* supplies each user's known seed history during evaluation.
  - **`val` (next 10% = near future):** Used for hyperparameter tuning, architecture comparisons, and early stopping—never backpropagated on.
  - **`test` (newest 10% = far future):** Locked until the very end and evaluated once.

**Why track `user_id` if a history-based model never takes `user_id` as an input?**  
Because `user_id` is strictly a **data & evaluation harness join key**—not a model feature. It performs two jobs:
1. Keeps per-user timelines separate when building `train` sliding windows (so Alice's plays don't bleed into Bob's history).
2. Pairs each user's past `train` seed artists (**input `X` + Seen-Item Mask**) with *their own* future `val`/`test` new-artist discoveries (**ground-truth `Y`**).

That is also why `val` and `test` filter to users present in `train`: a brand-new user who only appears in `val` has an empty `train` seed history (`X = {}`), leaving nothing personalized to pass into the recommender during offline evaluation. *(At live inference time, any new person can still manually supply 3–5 seed artists!)*

</details>

<details>
<summary><strong>40. Why do 90%+ of raw artist strings in real listening logs have fewer than 10 listeners (and what if <code>k</code> listeners have zero overlapping taste)?</strong></summary>

Two real-world phenomena stack together in raw music listening logs:
1. **Power-law (Zipf) skew:** A small slice (~4–5%) of artists typically accounts for ~65–70% of all total plays, while tens of thousands of niche names appear only once or twice.
2. **Collaboration / credit-string fragmentation:** Raw track metadata often stores full credit strings like `"Artist A feat. Artist B"` or `"Artist A, Artist B"`. Every unique combination spawns a brand-new string with only 1–3 listeners (over 40% of rare strings in real logs!), splitting plays away from the lead artist unless normalized or parsed via multi-artist ID lists.

**What if an artist has `k` listeners with zero overlapping taste?**  
For example, 10 completely unrelated people playing a movie soundtrack or viral meme. In a behavioral model, that artist's embedding gets pulled in 10 opposite directions and settles near the neutral middle—receiving low similarity scores rather than poisoning genre clusters. True niche music listeners cluster heavily by taste, so `k`-core pruning works well in practice; matching across *zero* behavioral overlap requires **content features** (genre tags, lyrics, or raw audio).

</details>

<details>
<summary><strong>41. What are the key <code>pandas</code> mental models and gotchas for ML data pipelines (<code>Series</code>, <code>.iloc</code>, <code>.reset_index</code>, and <code>NaN -> float64</code> promotion)?</strong></summary>

- **`Series`, boolean masking, and `.isin(...)`:** A `Series` is a 1-column table with row labels (`.index`). For example, `counts = df.groupby("artist")["user_id"].nunique()` is indexed by *artist names*, not `df`'s row numbers. Filter the `Series` directly (`valid = counts[counts >= k].index`), then bridge back to `df` with a row-aligned boolean mask: `df[df["artist"].isin(valid) & df["user_id"].isin(valid_users)]`.
  - *Classic naming quirk:* `len(df)` gives **row count**; `df.size` (property, no `()`) gives `rows * cols`; `df.groupby(...).size()` (method, with `()`) gives **rows per group**.
- **`.iloc` vs. `.loc`:** `.iloc` slices strictly by 0-indexed **integer position** (and requires `int` bounds—passing floats like `len(df) * 0.8` raises `TypeError`). `.loc` selects by index label.
- **`.reset_index(drop=True)`:** Filtering or sorting leaves gaps in row indices (`[0, 4, 19, ...]`). Calling `.reset_index(drop=True)` renumbers cleanly to `0..N-1` without dumping old row numbers into an extra `"index"` column (the default `drop=False`).
- **Silent `NaN -> float64` promotion trap:** NumPy `int64` cannot store `NaN`—only floats can. Calling `Series.map(dict)` *before* filtering out unseen keys inserts `NaN` and silently casts the **entire** ID column to `float64` (`1.0`, `2.0`). Dropping `NaN` rows afterward does **not** cast it back to `int64`, causing `IndexError` later in NumPy/PyTorch indexing. **Always filter unseen keys before calling `.map(...)`.**

</details>
