# Step-by-Step Build Guide — Project #1: Long-Tail ("Nugu") Music Discovery

A plain-English companion to **[SPEC.md](SPEC.md)** for anyone building a multi-file PyTorch recommender project from scratch.  
For worked examples and real-world Spotify/YouTube/TikTok usages (`k`-core, Seen-Item Masking, Hard-Negative Mining, `pandas` patterns, ranking metrics), see **[docs/concepts_and_faq.md (#34–#38)](../../docs/concepts_and_faq.md)**.

---

## 1. Plain-English Glossary of Terms in `SPEC.md`

| Term | Plain-English Meaning |
| :--- | :--- |
| **`k`-core filtering** | Repeatedly drop users with `< k` plays and artists with `< k` unique listeners. One round can push another user below `k`, so you loop until nothing drops. Removes 1-play noise while keeping real lesser-known artists intact. |
| **Chronological split & temporal leakage** | Split data strictly by timestamp (**oldest 80%** = `train`, **next 10%** = `val`, **newest 10%** = `test`). Randomly shuffling listening logs lets the model peek into the future (**temporal leakage**), inflating validation scores artificially. |
| **Zero-repeat discovery eval** | During evaluation, hide/mask any artist a user already played in `train` so repeating a favorite doesn't count as a "hit." Primary goal = **new-artist discovery**. |
| **Head vs. Long-Tail ("Nugu")** | Rank all artists by unique listeners in `train` only. **Top 20%** = **Head** (mainstream stars); **bottom 80%** = **Long-Tail / "Nugu"** (lesser-known artists). |
| **Item-Item Co-Occurrence (Cosine / PMI)** | Classic non-neural recommender: count how often two artists share listeners. Normalize with **cosine similarity** or **PMI** (*Pointwise Mutual Information* — appearing together more often than chance) so mega-stars don't dominate every pairing. |
| **`InfoNCE` (in-batch negatives)** | Given a batch of `B` user histories and their `B` true next artists, compute a `B × B` similarity matrix, divide by temperature `tau` (e.g., `0.07`), and apply standard `F.cross_entropy` with the diagonal `[0, 1, ..., B-1]` as targets. Every other artist in the batch (`B - 1` items) acts as a free negative! |
| **Temperature `tau`** | A positive scaling constant inside `logits = sim / tau`. Smaller `tau` (e.g., `0.05`) sharpens the softmax so the model pushes harder on close/hard negatives; larger `tau` (e.g., `0.2`) softens probabilities. |
| **LogQ popularity debiasing (`alpha`)** | Subtract `alpha * log(p_artist)` from training logits (where `p_artist` is the artist's training frequency). Stops the model from lazily guessing popular hits. `alpha = 0.0` = plain `InfoNCE`; `alpha = 1.0` = full popularity correction. |
| **Recency-weighted pooling** | Summarize a user's last `K` artists into one vector by averaging their embeddings—giving slightly higher weight to the most recent plays. |
| **`Recall@10`** | Out of the new artists a user actually discovers in `val`/`test`, what fraction appeared anywhere in your top 10 recommendations? |
| **`NDCG@10`** | Like `Recall@10`, but **position-weighted**—putting a true hit at rank **#1** earns far more credit than rank **#10**. |
| **`MRR` (Mean Reciprocal Rank)** | Average of `1 / rank` for the first true hit across users (`1.0` if hit at #1, `0.5` at #2, `0.1` at #10, `0.0` if missed). |
| **Catalog Coverage** | Percentage of all artists in the catalog that appear at least once across all users' top-10 lists. Catches recommenders that only recycle the same 50 stars. |

---

## 2. Why We Build in This Exact Order

1. **Data & leak checks first:** A single timestamp leak or repeat-artist bug invalidates every model score you ever run.
2. **Metrics tested on toy inputs second:** You must trust your ruler before measuring anything.
3. **Dumb & classical baselines third:** Gives you an honest non-neural target to beat in minutes—without touching PyTorch.
4. **Tiny 128-row overfit sanity check fourth:** Proves tensor shapes, masking, and gradients work before waiting on long training runs.
5. **Controlled ablations fifth:** Changing one lever at a time tells you *why* a score improved.
6. **Evaluate `test` once at the very end:** Prevents silently tuning hyperparameters to the test set.

---

## 3. Phase 0: Quick Zero-ML Tasks *(Can Start Immediately)*

These take **30–60 minutes total** and need **zero new neural-network theory**—great warm-ups while watching Karpathy Ep. 5–7:

1. **Install `pyarrow`** (so `pandas` can read Parquet files):
   ```bash
   pip install pyarrow
   ```
2. **Download the compact sandbox dataset** (`23.5 MB`) into `projects/music_discovery/data/` (gitignored):
   - Grab `lastfm-dataset-50.snappy.parquet` from [eifuentes/lastfm-dataset-1K Releases](https://github.com/eifuentes/lastfm-dataset-1K/releases) (or test with a ListenBrainz incremental Parquet dump later once the pipeline works).
3. **Run a 15-line inspection script** to print:
   - Row count, column names, dtypes, and missing values
   - Earliest and latest timestamps
   - Top 10 most-played artists vs. 10 random artists with 10–20 plays (gives you an immediate feel for head vs. tail skew!)
4. **Optional extra credit:** Steps 1–4 below (`data.py`, `metrics.py`, `baselines.py`) use only plain Python, `pandas`, and NumPy—so you can build the entire data + baseline half before writing a single line of PyTorch.

---

## 4. Fine-Grained 10-Step Build Walkthrough

### Step 1 — Load & Normalize Schema
- **File:** `data.py`
- **What it does:** Load the Parquet file into a DataFrame, rename columns to a canonical schema (`user_id`, `artist_id`, `artist_name`, `timestamp`), drop rows with null IDs/timestamps, and print raw row/user/artist counts.
- **Why now:** Locks down a single clean contract so switching from the small Last.fm sandbox to a ListenBrainz Parquet dump later is a 1-line change.
- **Done check:** Script prints clean row/user/artist counts and timestamp range with zero NaNs in key columns.

### Step 2 — `k`-Core Filtering, Chronological Split & Head/Tail Tags
- **File:** `data.py`
- **What it does:**
  1. Run iterative `k`-core filtering (e.g., `min_artist_users=10`, `min_user_plays=10`).
  2. Sort by `timestamp` ascending and split **80% / 10% / 10%** into `train`, `val`, `test`.
  3. Map surviving `user_id` and `artist_id` values to contiguous integers (`0` reserved for padding).
  4. Tag each artist as **Head** (top 20% by unique `train` listeners) or **Long-Tail** (bottom 80%), and build a `train_artists_by_user` dict for masking repeats during eval.
- **Why now:** Prevents silent leakage and ensures every downstream module uses the exact same integer IDs and head/tail split.
- **Done check:** Automated assertions pass:
  - `train["timestamp"].max() <= val["timestamp"].min() <= test["timestamp"].min()`
  - Every eval discovery target set excludes all artists seen by that user in `train`.

### Step 3 — Build & Unit-Test Your Grading Harness
- **File:** `metrics.py`
- **What it does:** Write pure-Python/NumPy functions taking `(predicted_topk_ids, ground_truth_new_artists, is_tail_mask)` and returning `Recall@10`, `NDCG@10`, `MRR`, **Tail `Recall@10`**, **Tail `NDCG@10`**, and **Catalog Coverage**.
- **Why now:** Catching a ranking-metric bug after 10 training runs wastes hours. Building metrics first guarantees fair comparisons.
- **Done check:** Hand-calculate scores for 3 fake users (e.g., hit at #1, hit at #4, total miss) and assert your code matches to 4 decimal places.

### Step 4 — Build Non-Neural Baselines (`B0` & `B1`)
- **File:** `baselines.py`
- **What it does:**
  - **`B0` Global Popularity (~10 lines):** Rank artists by `train` listener count, masking each user's `train` artists.
  - **`B1` Item-Item Co-Occurrence (~30 lines):** Build a sparse user–artist binary matrix from `train`, compute artist–artist co-occurrence normalized by cosine similarity (or PMI), and score each user's unseen artists by summing similarities to their `train` artists.
- **Why now:** Sets your real-world non-neural target to beat and immediately exposes popularity bias in numbers.
- **Done check:** Log `B0` and `B1` in `EXPERIMENTS.md`. Confirm `B0` scores near `0.0` on **Long-Tail `Recall@10`** and has low **Catalog Coverage**.

### Step 5 — Sequence Windows & PyTorch `DataLoader`
- **File:** `data.py`
- **What it does:** Walk each user's chronological `train` history, skip consecutive identical plays (`a_t == a_{t-1}`), and emit `(history_window, target_artist)` pairs where `history_window` has length `K` (e.g., `K = 10`, left-padded with `0`). Wrap in a PyTorch `Dataset` and `DataLoader`. Also save `log_artist_freq` (log probability of each artist in `train`) for LogQ debiasing later.
- **Why now:** Connects your clean tables to mini-batch PyTorch tensors (`histories: (B, K)`, `targets: (B,)`).
- **Done check:** Pull 1 batch from `DataLoader` and print shapes, dtypes, min/max IDs, and one decoded human-readable example (`[artist1, artist2, ...] -> target_artist`).

### Step 6 — `MatrixFactorization`, `InfoNCE` Loss & 128-Row Overfit Check
- **File:** `models.py`
- **What it does:**
  - Write `MatrixFactorization` (~15 lines: user + artist `nn.Embedding`).
  - Write `infonce_loss(user_emb, artist_emb, target_log_probs=None, tau=0.07, logq_alpha=0.0)` (~12 lines: L2-normalize -> `(B, B)` similarity matrix `/ tau` -> subtract `logq_alpha * log_probs` if enabled -> `F.cross_entropy` against `torch.arange(B)`).
- **Why now:** Smallest possible neural model to verify your entire PyTorch loss, masking, and backward pass.
- **Done check:** Train on a fixed slice of **128 interactions**—loss must drop smoothly close to `0.0` (if it stalls, fix shapes/LR/normalization before moving on).

### Step 7 — Reusable CLI Training Runner (`E1`)
- **File:** `train.py`
- **What it does:** Add `argparse` CLI flags (`--model`, `--emb-dim`, `--hidden-dim`, `--residual`, `--dropout`, `--weight-decay`, `--lr`, `--tau`, `--logq-alpha`, `--epochs`), a clean train/val loop, **full-catalog eval** (`user_vecs @ all_artist_vecs.T` with `train` artists masked to `-inf`!), early stopping on `val`, and saving the best checkpoint.
- **Why now:** Turning experiments into 1-line CLI commands lets you run clean, reproducible ablations without copy-pasting notebooks.
- **Done check:** Run `E1` (`MatrixFactorization`), verify it beats `B0` Global Popularity, and log it in `EXPERIMENTS.md`.

### Step 8 — Build `HistoryPooledTwoTower` (`E2` & `E3`)
- **File:** `models.py`
- **What it does:** Replace the memorized `user_id` lookup with **recency-weighted pooling** over the last `K` artist embeddings (ignoring `0` padding!), then pass through either a **plain MLP** or a **Residual MLP** (`x + block(x)`, `LayerNorm`, `SiLU`/`GELU`, `Dropout`). Switch to `AdamW` + `CosineAnnealingLR`.
- **Why now:** This is the main neural architecture—and because it encodes *any* list of artists rather than memorizing a `user_id`, it can power `discover.py` for arbitrary seed artists!
- **Done check:** Compare `E2` (plain MLP) vs. `E3` (Residual MLP) in `EXPERIMENTS.md` and pass the same 128-row overfit sanity check first.

### Step 9 — Tuning Lab & Popularity Debiasing Sweep
- **Files:** `train.py`, `EXPERIMENTS.md`
- **What it does:** Run controlled experiments varying:
  - Embedding dim (`32` / `64` / `128`), hidden width/depth, `Dropout` (`0.0` / `0.2` / `0.4`), `weight_decay`
  - Temperature `tau` (e.g., `0.05` / `0.07` / `0.15`)
  - **LogQ debiasing strength** `alpha in {0.0, 0.5, 1.0}`
  - Plot **Overall `Recall@10` vs. Long-Tail `Recall@10`** (`pareto_head_vs_tail.png`) showing the discovery trade-off.
- **Why now:** Turns model tuning from guesswork into systematic bias–variance and objective-tradeoff analysis.
- **Done check:** At least 6–8 controlled runs logged cleanly in `EXPERIMENTS.md`, plus the Pareto plot saved.

### Step 10 — One-Shot Test Eval, Discovery CLI & Post-Mortem
- **Files:** `discover.py`, `RESULTS.md`
- **What it does:**
  1. Freeze your single best classical baseline and single best neural model using `val` only, then evaluate both **once** on `test`.
  2. Build `discover.py`: take 3 seed artist names -> encode with `HistoryPooledTwoTower` -> mask the seed artists and Head artists -> print top 5 **Long-Tail ("nugu")** matches with cosine similarity scores!
  3. Save a **2D artist embedding map** (PCA/UMAP) coloring Head vs. Long-Tail clusters.
  4. Write a 1-page `RESULTS.md`: final test table, biggest winning levers, qualitative examples, failure modes, and next ideas.
- **Done check:** Every box in `SPEC.md` Section 7 ("Done Criteria") is checked off.
