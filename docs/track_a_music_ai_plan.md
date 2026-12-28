# Track A Plan: Music & Audio AI

A high-level, self-contained blueprint connecting **Project #1 (Stage 1)** and the **Capstone Paper (Stage 4)** into one cohesive arc—moving from **behavioral music discovery** to **raw-audio neural mashup compatibility**.

---

## Track Arc at a Glance

```mermaid
flowchart LR
    fnd["Foundations (Karpathy Ep. 1-4)"] --> p1["Project #1: Long-Tail Discovery (Stage 1)"]
    p1 --> s23["Stages 2-3: Transformers & AI Eng (Ep. 6-8)"]
    s23 --> nb6["Audio CNNs & DSP (Notebook 06)"]
    nb6 --> cap["Capstone Paper: Neural Mashup Compatibility (Stage 4)"]
```

- **Project #1 (~1–2 weeks):** Build Two-Tower retrieval and PyTorch architecture/tuning muscle on **modern listening logs**, targeting lesser-known (**"nugu" / long-tail**) artists.
- **Capstone (Stage 4 Paper):** Build a genuinely niche, publishable **raw-audio dual-encoder** that beats classical DJ heuristics (**BPM + Camelot Key + Chroma**) on `Vocal A + Instrumental B` mashup compatibility.

---

## Project #1 (Stage 1): Long-Tail ("Nugu") Music Discovery Recommender

### Goal & Fun Hook
Given a listener's recent play history, predict **new, lesser-known artists** they will discover next—strictly excluding repeat artists so *"predict the artist they just played"* cannot win.

- **Non-neural baselines to beat:** Global Popularity, Item-Item Co-Occurrence (classic 2000s Amazon/Last.fm rule), and Matrix Factorization.
- **Core twist:** Measure performance **overall** *and* specifically on the **long-tail ("nugu") artist slice** (the bottom 80% of artists by play count).

### Modern Verified Datasets *(Free, Zero API Keys)*
| Role | Source | Format & Size | Why It Works |
| :--- | :--- | :--- | :--- |
| **Primary (Modern 2026)** | [ListenBrainz Incremental Spark Dumps](https://data.metabrainz.org/pub/musicbrainz/listenbrainz/incremental/) | Parquet (`~571 MB` per dump, CC0) | Active **2026** listens including modern K-pop, indie, and electronic |
| **Fast Prototype / Fallback** | [`matthewfranglen/lastfm-1k`](https://huggingface.co/datasets/matthewfranglen/lastfm-1k) or `lastfm-dataset-50.snappy.parquet` | Pre-split Parquet (`23.5 MB`–`348 MB`) | Instant setup for debugging pipelines before running on ListenBrainz |

> **Note on "Nugu" Sparsity:** Pure co-occurrence models fail on nugu groups because mainstream hits dominate play counts and sparse artists have very few co-plays. Handle this with three practical levers:
> 1. **`k`-core filtering** (e.g., artists with `>= 10–15` unique listeners) so sparse tail artists still have learnable signal while keeping the bottom 80% tail intact.
> 2. **Popularity-debiased `InfoNCE` (LogQ correction)** — the classic YouTube/Google RecSys trick that subtracts `log(popularity)` from logits during training so the model stops coasting on famous groups.
> 3. **Optional MusicBrainz genre/tag side features** — gives brand-new or ultra-sparse artists a reasonable starting vector even with limited listens.

### Prerequisites & Recommended Resources
- **Minimum Required:** Karpathy *Neural Networks: Zero to Hero* **Ep. 1–4** (`micrograd`, `makemore` Bigram, MLP, BatchNorm & Diagnostics) — covers autograd, embeddings (`nn.Embedding`), MLPs, normalization, cross-entropy, and train/val/test splits.
- **Recommended Before or Alongside Project #1:**
  - Karpathy **Ep. 6 (*Building a WaveNet*)** — clean `torch.nn`-style module composition and multi-dimensional batch/sequence shapes.
  - Karpathy **Ep. 7 (*Let's build GPT from scratch*)** — introduces **`torch.nn.Module`**, **residual connections**, **`LayerNorm`**, **`Dropout`**, and **`AdamW`** (all used in Project #1's architecture tuning lab; can be watched beforehand or picked up while building).
  - *(Note: **Ep. 5 — Backprop Ninja** is a great math workout but strictly optional and not required for Project #1 or the Capstone.)*
- **Picked Up During the Project:** `DataLoader`, `CosineAnnealingLR`, classical Item-Item Co-Occurrence & Matrix Factorization baselines, `InfoNCE` (in-batch negatives) + LogQ popularity debiasing, and ranking metrics (`Recall@10`, `NDCG@10`, `MRR`).

### Neural Architecture Overview

```mermaid
flowchart LR
    hist["Recent Artists (last K plays)"] --> uemb["Artist Embeddings (recency-weighted pool)"]
    uemb --> umlp["User Tower (Residual MLP + LayerNorm + Dropout)"]
    ul2["User Vector z_u (L2-norm)"]
    umlp --> ul2

    cand["Candidate Artist (+ optional tags)"] --> aemb["Artist Tower (nn.Embedding + projection)"]
    al2["Artist Vector z_a (L2-norm)"]
    aemb --> al2

    ul2 --> sim["Scaled Cosine Similarity"]
    al2 --> sim
    sim --> loss["LogQ-Debiased InfoNCE Loss"]
```

**Architecture & Hyperparameter Tuning Lab:**
- Compare **Matrix Factorization** (dot product baseline) vs. **History-Pooled Two-Tower** (plain MLP vs. Residual MLP).
- Tune in order of impact: optimizer & LR (`SGD` vs. `AdamW` + `CosineAnnealingLR`), tower width/depth & embedding dim, regularization (`Dropout`, `weight_decay`), and **temperature / LogQ debiasing strength** (trading off overall accuracy vs. long-tail discovery).

### Evaluation & Baselines
- **Split:** Strict **chronological split** (train on earlier days/weeks, evaluate on future listens) — zero repeat artists allowed in target hits.
- **Metrics:** Overall & **Long-Tail ("Nugu")** `Recall@10`, `NDCG@10`, `MRR`, and **Catalog Coverage** (% of artists the model ever recommends).

### Fun Inference Applications
- **Interactive Discovery CLI:** Input 3 mainstream or favorite artists (e.g., K-pop groups) -> retrieve **top 5 lesser-known / nugu artists** with a similarity explanation.
- **2D Artist Taste Map:** Plot learned artist embeddings to inspect genre clusters and bridge artists between mainstream and niche scenes.

### 2026 Interview Helpfulness
- **ML System Design (RecSys / Ads / Feed Retrieval):** Directly models production **candidate generation** (the Two-Tower architecture used at Spotify, YouTube, TikTok, and Ads)—explaining why decoupling User and Artist towers enables fast vector search (ANN) instead of scoring every item per request.
- **Applied ML Coding & Debugging:** Clean `nn.Module` + `DataLoader` training loops, implementing `InfoNCE` (in-batch negatives) from scratch, and preventing **chronological leakage** and **repeat-item metric inflation**.
- **ML Fundamentals Deep-Dive:** Explaining **popularity bias** and **LogQ correction** (why naive sampling over-recommends mainstream hits), **cold-start / long-tail sparsity**, and why ranking metrics (`Recall@K`, `NDCG@K`, `MRR`, Catalog Coverage) replace accuracy.
- **Project Deep-Dive & Experiment Rigor:** Defending architecture and hyperparameter decisions (Matrix Factorization vs. plain/Residual History-Pooled Two-Tower) using controlled ablations and a logged experiment table.

---

## Capstone Project (Stage 4 Paper): Neural Mashup Compatibility (`Vocal A + Instrumental B`)

### Goal & Fun Hook
DJs and pop/K-pop mashup creators rely on handcrafted rules (**match BPM + Camelot musical key**), yet two songs with the exact same tempo and key still clash harmonically or rhythmically.

**Thesis:** Train a self-supervised **dual-encoder audio model** on isolated `(Vocal, Instrumental)` pairs to score true musical compatibility—beating classical DJ heuristics **quantitatively** and discovering mashups you can actually listen to.

### How It Trains & Grades Without Manual Mashup Labels
- **Positive (`1`):** `(Vocal_i, Instrumental_i)` from the same real song (guaranteed to lock together in chords, rhythm, and phrasing).
- **Hard Negative (`0`):** `(Vocal_i, Instrumental_j)` from a different song sharing the same **BPM and Camelot key** (~90–95%+ clash rhythmically/harmonically, forcing the model past tempo/key shortcuts).
- **Automated Eval:** On unseen studio multitracks (`MUSDB18` / `MoisesDB`), rank the true `Instrumental_i` against 20–50 same-BPM/same-key distractors (`R@1`, `R@5`, `MRR`).
- **Cross-Song Human Check:** Render 15–20 short `.wav` mashups from the neural net's #1 cross-song pick vs. the classical BPM+Key pick and run a quick blind A/B listening test.

### Plausibility & Scope Audit
**100% plausible on a single consumer GPU (12–16 GB VRAM, e.g., RTX 4070 / 5070 Ti)** with three strict guardrails:

- **Compute budget:** Meta's free open-source **Demucs (`htdemucs`)** separates ~2,000–3,000 thirty-second tracks in **~45–90 minutes once** (cached to disk). Training the compatibility model takes **~10–25 minutes** per run in `BF16`.
- **The #1 scientific risk — "Demucs Bleed Shortcut":** Source separation isn't perfect; faint reverb/bleed of `Instrumental_i` can leak into `Vocal_i`. A naive neural net will cheat by matching separation artifacts instead of music.
  - *Mitigations:*
    1. **Anti-bleed augmentations** during training (EQ filtering, light reverb, micro-pitch/gain jitter, random time-offset slicing).
    2. **Same-BPM / Same-Key hard negatives** (forcing the model to learn harmonic/rhythmic fit beyond tempo and key).
    3. **Clean bleed-free evaluation** on real studio-recorded multitracks (**MUSDB18** / **MoisesDB** — zero Demucs artifacts) plus the blind A/B listening test.
- **Scope guardrail:** Score and retrieve **tempo-aligned 8–10s windows** (+ a simple `librosa` demo `.wav` mixer at the end). Avoid generative audio synthesis.
- **Built-in safety net:** **Playlist Transitions (`Outro(A) -> Intro(B)` vs. 2017 Spotify DSP)** uses the exact same audio/CNN/contrastive stack and serves as a low-risk pivot if needed.

### Datasets *(All Free)*
| Split | Dataset | Size / Access | Purpose |
| :--- | :--- | :--- | :--- |
| **Training** | **FMA-small** (`fma_small.zip`) | `7.15 GB`, HTTP 200 direct download (8,000 CC tracks) | Filter vocal tracks -> run local **Demucs** once to create `(Vocal, Instrumental)` pairs |
| **Clean Eval (No Bleed)** | **MUSDB18** (`4.7 GB` Zenodo) and/or **MoisesDB** (`240` studio songs) | Free for academic/research use (quick form) | Zero-artifact ground-truth test benchmark |
| **Optional Demo** | 20–30 user-supplied pop/K-pop acapellas & instrumentals | Local only (never redistributed) | Listen to real mashups discovered by the model |

### Prerequisites & Recommended Resources
1. **Project #1** — Two-Tower retrieval, `InfoNCE` contrastive loss, hard-negative mining, and ranking metrics.
2. **Karpathy Ep. 6 (*WaveNet*) + Notebook 06 (`AudioCNN`)** — 1D/2D convolutions, Mel spectrograms, and `librosa` DSP basics (BPM, Camelot key, Chroma vectors for the classical baseline).
3. **Karpathy Ep. 7 (*GPT from scratch*)** — Residual blocks, `LayerNorm`, `Dropout`, and Transformer self-attention (enables comparing an Audio Spectrogram Transformer against a 2D AudioCNN).
4. **Karpathy Ep. 8 (*GPT Tokenizer*) + Stage 3 (AI Engineering)** — Completes the LLM/RAG Milestone 1 track before dedicating focus to the Stage 4 research paper.

### Neural Architecture Overview

```mermaid
flowchart LR
    voc["Vocal(A) Mel Spectrogram (+ anti-bleed aug)"] --> vc["Vocal Tower (2D AudioCNN / AST)"]
    vl2["z_v (L2-norm)"]
    vc --> vl2

    inst["Instrumental(B) Mel Spectrogram"] --> ic["Instrumental Tower (2D AudioCNN / AST)"]
    il2["z_i (L2-norm)"]
    ic --> il2

    vl2 --> csim["Cosine Similarity"]
    il2 --> csim
    csim --> iloss["InfoNCE Loss (same-BPM/Key hard negatives)"]
```

### Paper Writability & Publishability Blueprint
**Working Title:** *Beyond Camelot Key: Self-Supervised Neural Compatibility Scoring for Vocal–Instrumental Mashups*

| Method | Scoring Source | Eval Metrics *(Clean Studio Stems)* |
| :--- | :--- | :--- |
| **Random** | Uniform random | Floor (`R@1`, `R@5`, `MRR`) |
| **Classical DJ Heuristic** | BPM diff + Camelot key + Chroma cosine distance | Target to beat |
| **Twin-Tower AudioCNN** | Learned Mel-spectrogram dual encoder | `R@1`, `R@5`, `MRR` + Blind A/B |
| **AudioCNN / AST + Hard Negs + Anti-Bleed** | Hard-negative mining + anti-bleed aug ablation | `R@1`, `R@5`, `MRR` + Blind A/B |

- **Novel empirical story:** Showing *both* the Demucs bleed shortcut (what breaks naive training) *and* how anti-bleed augmentation + hard negatives generalize to clean studio stems (**MUSDB18** / **MoisesDB**).
- **Target venues:** **arXiv (`cs.SD`)**, **ISMIR**, **WASPAA**, or **NeurIPS Creative AI Workshop**.

### Fun Inference Applications
- **Mashup Finder CLI:** Drop any acapella vocal clip -> retrieve the **top 5 compatible instrumentals** -> auto-stretch BPM with `librosa` and export playable `.wav` mashup previews.

### 2026 Interview Helpfulness
- **Dual-Encoder / Multimodal Contrastive Learning:** Mirrors **CLIP-style encoders and dense RAG retrievers**—projecting two distinct inputs (`Vocal` and `Instrumental`) into a shared L2-normalized embedding space with `InfoNCE`.
- **Hard-Negative Mining & Shortcut Debugging (Senior Differentiator):** Diagnosing and defeating the **Demucs bleed shortcut** (and proving generalization on clean studio stems `MUSDB18` / `MoisesDB`) demonstrates real-world ML debugging beyond textbook metrics.
- **Evaluation Design (Automated Proxy + Human Eval):** Directly parallels modern AI/LLM eval design—pairing a deterministic offline retrieval benchmark (`R@1`, `R@5`, `MRR`) with a **blind A/B human listening test** when quality is partly subjective.
- **Classical vs. Neural Tradeoffs & Paper Fluency:** Rigorously benchmarking DSP heuristics vs. 2D CNNs vs. Audio Spectrogram Transformers on one controlled task, showing you can turn open research ideas into working, reproducible experiments.

---

## Execution Checklist
1. **Watch Karpathy Ep. 1–4** *(plus optionally Ep. 6–7 for `torch.nn.Module`, residual connections, `LayerNorm`, `Dropout`, and `AdamW`).*
2. **Build Project #1 (`projects/music_discovery/`)** — ListenBrainz Parquet loader, leak-free chronological split, classical baselines, Two-Tower tuning lab, and interactive discovery CLI.
3. **Complete Stages 2–3 & Notebook 06** — Transformers, AI Engineering RAG/evals (Milestone 1), and `AudioCNN` / Mel-spectrogram DSP basics.
4. **Execute the Capstone & Draft the Paper** — Demucs stem prep, bleed-shortcut ablation, studio-stem evaluation (`MUSDB18` / `MoisesDB`), blind A/B listening test, and arXiv-style write-up.
