# Assignment Spec — Project #1: Long-Tail ("Nugu") Music Discovery Recommender

> **Track A Context:** Part of **[Track A: Music & Audio AI](../../docs/track_a_music_ai_plan.md)** (Stage 1 build).  
> **New to RecSys terms or multi-file ML projects?** Start with **[GUIDE.md](GUIDE.md)** for a plain-English glossary, Phase 0 warm-up tasks, and a 10-step build walkthrough.  
> **Ground Rule:** Build all modeling, training, evaluation, and baseline code yourself so you own every design choice and can defend it in [Applied MLE interviews](../../docs/interview_prep_tracker.md).

---

## 1. Objective

Given a listener's recent play history, predict **new, previously unheard artists** they will listen to next—strictly excluding repeat artists so *"predict the artist they just played"* cannot inflate your score.

- **Non-neural baselines to beat:** Global Popularity, Item-Item Co-Occurrence (classic cosine / PMI heuristic), and Matrix Factorization.
- **Core twist:** Track ranking performance **overall** *and* specifically on the **long-tail ("nugu") artist slice** (the bottom 80% of artists by training listener count).

---

## 2. Prerequisites & Recommended Reading

- **Minimum Required:** Karpathy *Neural Networks: Zero to Hero* **Ep. 1–4** (`micrograd`, `makemore` Bigram, MLP, BatchNorm & Diagnostics) — autograd, embeddings, MLPs, normalization, cross-entropy, and train/val/test discipline.
- **Recommended Before or Alongside This Project:**
  - Karpathy **Ep. 6 (*Building a WaveNet*)** — clean `torch.nn`-style module composition and multi-dimensional tensor shapes.
  - Karpathy **Ep. 7 (*Let's build GPT from scratch*)** — introduces **`torch.nn.Module`**, **residual connections**, **`LayerNorm`**, **`Dropout`**, and **`AdamW`**.
  - *(Note: **Ep. 5 — Backprop Ninja** is strictly optional for this project.)*
- **Learned While Building:** `DataLoader`, `CosineAnnealingLR`, classical co-occurrence/MF baselines, `InfoNCE` (in-batch negatives), LogQ popularity debiasing, and ranking metrics (`Recall@10`, `NDCG@10`, `MRR`).

---

## 3. Dataset Specification

| Role | Source | Format & Size | Notes |
| :--- | :--- | :--- | :--- |
| **Primary (Modern 2026)** | [ListenBrainz Incremental Spark Dumps](https://data.metabrainz.org/pub/musicbrainz/listenbrainz/incremental/) | Parquet (`~571 MB`/dump, CC0) | Use 1–2 recent dumps; active modern listens including K-pop, indie, and electronic |
| **Fast Sandbox** | `lastfm-dataset-50.snappy.parquet` ([GitHub Releases](https://github.com/eifuentes/lastfm-dataset-1K/releases)) or [`matthewfranglen/lastfm-1k`](https://huggingface.co/datasets/matthewfranglen/lastfm-1k) | Parquet (`23.5 MB`–`348 MB`) | Use for rapid pipeline debugging before scaling up to ListenBrainz |

### Required Data Rules (Preventing Silent Leakage)
1. **`k`-core filtering:** Keep artists with `>= 10–15` unique listeners and users with `>= 10` listens (so tail artists have learnable signal without discarding the long tail).
2. **Chronological split:** Sort interactions by timestamp and split **80% / 10% / 10%** (`train` / `val` / `test`). **Never** randomly shuffle listens across time.
3. **Zero-repeat discovery evaluation:** When scoring `val` and `test` targets for a user, exclude artists that user already listened to in `train` (primary metric = **new-artist discovery**).
4. **Head vs. Long-Tail ("Nugu") definition:** Computed strictly from `train` counts:
   - **Head:** Top 20% of artists by unique training listeners.
   - **Long-Tail ("Nugu"):** Remaining bottom 80% of artists.

---

## 4. Suggested Python File Layout

Organize inside `projects/music_discovery/` as clean, standalone Python modules (no monolithic notebook):

```text
projects/music_discovery/
├── SPEC.md          # This assignment spec
├── GUIDE.md         # Plain-English glossary & 10-step build walkthrough
├── data.py          # Load Parquet, k-core filter, chronological split, head/tail tags, DataLoader
├── baselines.py     # Global Popularity & Item-Item Co-Occurrence (cosine / PMI)
├── models.py        # MatrixFactorization, HistoryPooledTwoTower (plain/residual) + LogQ InfoNCE loss
├── metrics.py       # Recall@10, NDCG@10, MRR (overall + long-tail), Catalog Coverage
├── train.py         # CLI experiment runner (--model, --lr, --logq-alpha, --dropout, --emb-dim, etc.)
├── discover.py      # Interactive CLI: 3 seed artists -> top 5 long-tail recs + 2D taste map
├── EXPERIMENTS.md   # Logged hyperparameter & architecture ablation table
└── RESULTS.md       # Final test-set comparison & concise post-mortem
```

*(Commit code and markdown logs; keep downloaded Parquet files and generated `.png` plots gitignored.)*

---

## 5. Milestones & Grading Rubric

### Milestone 1 — Data Audit & Leak-Free Chronological Pipeline *(15%)*
- Load and cache data in `data.py`; apply `k`-core filtering and 80/10/10 chronological split.
- Add automated assertions verifying:
  - `max(train.timestamp) <= min(val.timestamp) <= min(test.timestamp)` (0% future leakage)
  - Zero overlap between each user's eval discovery targets and their `train` artist history.
- Print summary stats: total users, total artists, interaction count, head vs. long-tail artist counts, and % of `val` interactions falling in the long tail.

### Milestone 2 — Classical Non-Neural Baselines *(15%)*
- Implement **Global Popularity** and **Item-Item Co-Occurrence** (cosine or PMI similarity) in `baselines.py`.
- Evaluate both on `val` using `metrics.py` and record **Overall** and **Long-Tail** `Recall@10`, `NDCG@10`, `MRR`, and **Catalog Coverage**.
- *Checkpoint check:* Global Popularity should score near `0.0` on Long-Tail `Recall@10` and tiny Catalog Coverage—proving why optimizing overall metrics alone hides popularity bias.

### Milestone 3 — PyTorch Two-Tower Neural Net & Sanity Check *(25%)*
- Implement `models.py` with:
  - **`MatrixFactorization`** (~15-line neural baseline: pure dot product of `nn.Embedding` user & artist vectors)
  - **`HistoryPooledTwoTower`** (main model — also powers `discover.py` for arbitrary seed artists: recency-weighted pooling of the user's last `K` artists -> plain or Residual MLP with `LayerNorm` and `Dropout` -> L2-normalized output)
  - **Loss:** `InfoNCE` with in-batch negatives, temperature `tau`, and optional **LogQ popularity debiasing**: subtract `alpha * log(p_artist)` from logits during training.
- **Required sanity check before full training:** Overfit a tiny subset (e.g., 128 interactions) to near-zero loss to prove tensor shapes, masking, and gradients are bug-free.

### Milestone 4 — Architecture & Hyperparameter Optimization Lab *(30%)*
Run and log **at least 6–8 controlled runs** in `EXPERIMENTS.md` (changing one lever at a time where possible):
1. **Architecture:** `MatrixFactorization` vs. `HistoryPooledTwoTower` (plain MLP vs. Residual MLP).
2. **Optimizer & LR schedule:** `SGD` vs. `AdamW`, learning-rate sweep, and `CosineAnnealingLR` + early stopping on `val`.
3. **Capacity & regularization:** embedding dim (`32` / `64` / `128`), hidden width/depth, `Dropout` (`0.0` / `0.2` / `0.4`), and `weight_decay`.
4. **Popularity debiasing sweep:** temperature `tau` and **LogQ strength** `alpha in {0.0, 0.5, 1.0}` — explicitly inspect the **Overall vs. Long-Tail `Recall@10`** trade-off curve (save plot as `pareto_head_vs_tail.png`).

*(Optional stretch goal: inject MusicBrainz artist genre/tag vectors into the Artist Tower and measure lift on the sparsest tail artists.)*

### Milestone 5 — Final Test Eval, Discovery CLI & Post-Mortem *(15%)*
- Freeze hyperparameters using `val` only. Run **once** on `test` for your single best classical baseline and single best neural model.
- Build `discover.py`:
  - Accept 3 seed artists from the command line and return the **top 5 long-tail ("nugu") recommendations** with cosine similarity scores (and verify known genre/scene coherence qualitatively).
  - Save a **2D artist embedding plot** (PCA/UMAP) highlighting head vs. tail clusters.
- Write a crisp `RESULTS.md` (1 page max): final test table, which architectural/tuning levers moved the needle most, where the neural net still loses or hallucinates, and what you would change next.

---

## 6. Experiment Log Template (`EXPERIMENTS.md`)

| Run | Model | Opt / LR / Sched | Emb / Width / Drop | `tau` / LogQ `alpha` | Val `R@10` | Val Tail `R@10` | Val `NDCG@10` | Coverage | Notes |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `B0` | Global Popularity | — | — | — | — | — | — | — | Floor baseline |
| `B1` | Item-Item Co-Occur | — | — | — | — | — | — | — | Classical target |
| `E1` | `MatrixFactorization` | `AdamW 1e-3` | `d=64` | `tau=0.07, a=0.0` | — | — | — | — | Neural baseline |
| `E2` | `HistoryPooledTwoTower` | `AdamW 1e-3 + cos` | `d=64, h=128, drop=0.2` | `tau=0.07, a=0.0` | — | — | — | — | Architecture check |
| `E3` | `HistoryPooledTwoTower` | `AdamW 1e-3 + cos` | `d=64, h=128, drop=0.2` | `tau=0.07, a=0.5` | — | — | — | — | Mild LogQ debias |
| `E4` | `HistoryPooledTwoTower` | `AdamW 1e-3 + cos` | `d=64, h=128, drop=0.2` | `tau=0.07, a=1.0` | — | — | — | — | Full LogQ debias |

---

## 7. Done Criteria
- [ ] All assertions in `data.py` pass (zero temporal leakage, zero repeat targets in eval).
- [ ] Neural model passes 128-row overfit sanity check before full runs.
- [ ] `EXPERIMENTS.md` has at least 6–8 controlled neural runs + both classical baselines.
- [ ] At least one LogQ-debiased neural model beats Item-Item Co-Occurrence on **Long-Tail `Recall@10` / `NDCG@10`**, or `RESULTS.md` clearly diagnoses why.
- [ ] `discover.py` returns sensible long-tail recs from 3 seed artists and saves the 2D taste map.
- [ ] `test` split evaluated **once** at the end and documented in `RESULTS.md`.
