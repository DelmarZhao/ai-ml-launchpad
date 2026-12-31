# Curriculum Table of Contents & Progress Tracker

> **How to use this file:** Check off `- [x]` as you finish each stage, external resource, project, or interview drill. When returning after days away, jump straight to **"Current Bookmark"** below.  
> **Concepts & Glossary:** Check **[docs/concepts_and_faq.md](docs/concepts_and_faq.md)** for deeper *"why does this work?"* Q&As and **[docs/math_and_ml_glossary.md](docs/math_and_ml_glossary.md)** for a topic-organized math/API cheat sheet.

> **Track A Plan:** See **[docs/track_a_music_ai_plan.md](docs/track_a_music_ai_plan.md)** for the end-to-end Music & Audio AI blueprint connecting Project #1 and the Stage 4 Capstone.

- **Current Bookmark:** `Stage 1 -> Project #1 Step 4 (data.py & metrics.py done & verified; next: TODO 4.1-4.2 in baselines.py, and/or watch Karpathy Ep. 5-7)`
- **Target Hardware:** Windows + NVIDIA RTX 5070 Ti (16 GB VRAM)
- **Primary Pivot:** AI Engineer / Applied MLE (Milestone 1) -> Music/Audio Capstone Paper (Milestone 2)

---

## Setup Checklist (One-Time)
- [x] Install Python 3.13 or 3.14 (`winget install Python.Python.3.13`)
- [x] Run `./setup_env.sh` (Git Bash) or `.\setup_env.ps1` (PowerShell) to create `.venv`, install PyTorch `cu128`, and register Jupyter kernel **`AI Launchpad (.venv)`**
- [x] Open `C:\Users\delma\Projects\ai-ml-launchpad` as your active workspace

---

## Foundations: Environment, Math & PyTorch Basics *(Done)*
- [x] **Notebook 00:** [00_environment_and_gpu_check.ipynb](notebooks/00_environment_and_gpu_check.ipynb) — Verified CUDA + `sm_120`, CPU vs. GPU (`FP32` / `BF16`) benchmark
- [x] **Notebook 01:** [01_python_numpy_and_math_intuition.ipynb](notebooks/01_python_numpy_and_math_intuition.ipynb) — Completed all 4 `TODO` cells (Cosine similarity, Matrix shapes, Gradient descent, Stable Softmax)
- [x] **Notebook 02:** [02_pytorch_autograd_and_mlp.ipynb](notebooks/02_pytorch_autograd_and_mlp.ipynb) — Completed `forward()` + 5-step training loop (`76.37%` val accuracy)

---

## Stage 1: Python/PyTorch Muscle & Applied Tabular MLE
- [x] **Karpathy Ep. 1 (`micrograd`):** Watch *Neural Networks: Zero to Hero* Ep. 1 -> close video -> rebuild a scalar autograd engine in Python yourself
- [x] **Karpathy Ep. 2 (`makemore` Part 1 — Bigram):** Count-based bigram model (`bigram.py`, NLL `2.4544`) + 1-layer neural-net bigram (`bigram_nn.py`, converged `3.7686 -> 2.4900`)
- [x] **Karpathy Ep. 3 (`makemore` Part 2 — MLP):** Bengio character MLP (`mlp.py`, `block_size=5`, `emb_dim=10`, `200` hidden) — hit **`dev_loss = 2.1138`** (`train = 2.0499`)
- [x] **Karpathy Ep. 4 (`makemore` Part 3 — Diagnostics & BatchNorm):** Manual Kaiming + BatchNorm (`mlp_bn.py`, `val = 2.1067`, `train = 2.0672`) + PyTorch-ified 6-layer MLP (`layers.py`, `mlp_pytorchified.py`) with activation/gradient/update-ratio diagnostics
- [ ] **Optional Warm-Up (`pandas` / PyTorch `nn.Module`):** Skim Kaggle *Pandas* (optional—or learn on the fly during Project #1) + optionally watch Karpathy **Ep. 6 (*WaveNet*)** & **Ep. 7 (*GPT*)** for `torch.nn.Module`, residual connections, `LayerNorm`, `Dropout`, and `AdamW`
- [ ] **Project #1 (Un-spoonfed):** [projects/music_discovery/SPEC.md](projects/music_discovery/SPEC.md) ([GUIDE.md](projects/music_discovery/GUIDE.md)) — Long-Tail ("Nugu") Music Discovery Recommender on ListenBrainz Parquet (chronological split, zero-repeat discovery, classical co-occurrence vs. LogQ-debiased Two-Tower PyTorch net, overall & tail `Recall@10` / `NDCG@10` / `MRR`)
- [ ] **Interview Drill (Stage 1):** Complete Stage 1 items & mock debugging drill in [docs/interview_prep_tracker.md](docs/interview_prep_tracker.md)

---

## Stage 2: Transformer & LLM Internals
- [ ] **Karpathy Ep. 8 (`GPT Tokenizer`):** Understand BPE merges, UTF-8 byte encoding, and why tokenization quirks break LLMs
- [ ] **Karpathy Ep. 7 (`GPT from scratch`):** Build causal self-attention and a Transformer block from spec (use [03](notebooks/03_tokenizers_and_self_attention.ipynb) / [04](notebooks/04_tiny_gpt_and_minimind.ipynb) as reference/GPU training harness without peeking first)
- [ ] **Interview Drill (Stage 2):** Live-code causal self-attention & explain context windows, logits, and sampling

---

## Stage 3: AI Engineering — RAG, Tool-Calling & Automated Evals *(Milestone 1 Target)*
- [ ] **Core Reading:** Anthropic *Building Effective Agents* + Evals guides + selected chapters of Chip Huyen's *AI Engineering* (RAG, Agents, Evals, Latency/Cost)
- [ ] **Compact Serving Intuition:** Complete [05_inference_benchmarking_and_kv_cache.ipynb](notebooks/05_inference_benchmarking_and_kv_cache.ipynb) (Prefill vs. Decode, KV cache VRAM math, quantization—skipping Go gateway)
- [ ] **Project #2 (Un-spoonfed):** Build a Python RAG + tool-calling service (model-agnostic: local Ollama on 5070 Ti or cloud API) with hybrid search, Pydantic structured outputs, and a 50+ case automated eval harness
- [ ] **Milestone 1 Check:** Complete Track A & mock AI Engineer system design in [docs/interview_prep_tracker.md](docs/interview_prep_tracker.md)

---

## Stage 4: Music & Audio AI Capstone *(Milestone 2 Target)*
- [ ] **Audio Foundations:** Build `AudioCNN` in [06_audio_spectrograms_and_music_classifier.ipynb](notebooks/06_audio_spectrograms_and_music_classifier.ipynb) and train on a real music dataset (`FMA-small` / `GTZAN` / `ESC-50`)
- [ ] **Review Capstone Pitch:** [docs/capstone_paper_pitch.md](docs/capstone_paper_pitch.md)
- [ ] **Independent Capstone:** Build **Neural Mashup Compatibility (`Vocal A + Instrumental B`)** per [docs/capstone_paper_pitch.md](docs/capstone_paper_pitch.md) (`FMA-small` + local Demucs + anti-bleed augs, classical BPM/Camelot-key/Chroma baseline, `MUSDB18`/`MoisesDB` clean-stem eval + blind A/B test; Playlist Transitions in `07` as fallback)
- [ ] **Write-Up & Mock Interviews:** Draft arXiv-style paper & complete Track B mocks in [docs/interview_prep_tracker.md](docs/interview_prep_tracker.md)

---

## Session Log
| Date | Session Focus | Notes / Next Step |
| :--- | :--- | :--- |
| 2026-12-09 | Repo initialized in `/c/Users/delma/Projects/ai-ml-launchpad` | Next: install Python 3.12, run `./setup_env.sh`, open Notebook 00 |
| 2026-12-09 | Completed Notebook 00 (`CPU 259.17 ms`, `5070 Ti FP32 4.06 ms`, `BF16 1.55 ms`, 167.6x speedup); covered `torch`, CUDA, `FP32`/`FP16`/`BF16`, VRAM bandwidth & quantization | Next: Notebook 01 (4 `TODO` exercises) |
| 2026-12-09 | Completed Notebook 01 (all 4 `TODO`s: cosine similarity, `X @ W + b` batch shapes, gradient descent, stable softmax) | Next: Phase 1 -> Notebook 02 (`02_pytorch_autograd_and_mlp.ipynb`) |
| 2026-12-10 | Completed Notebook 02 (`76.37%` val accuracy, `0.513` log-loss); created `docs/concepts_and_faq.md` & `docs/math_and_ml_glossary.md` | Restructured curriculum around Karpathy *Zero to Hero*, tabular `pandas`/ML, un-spoonfed AI Engineering (RAG + Evals), and Audio Capstone; Next: Stage 1 (Karpathy Ep. 1 `micrograd`) |
| 2026-12-20 | Completed Karpathy Ep. 1 (`micrograd`: `engine.py` verified `<1e-9` vs PyTorch, `nn.py`, 200-step `train.py` loss `0.0018`); pushed public GitHub repo; initialized `projects/makemore/` | Next: Karpathy Ep. 2 (`projects/makemore/bigram.py`) |
| 2026-12-23 | Completed Karpathy Ep. 2 (`makemore` Part 1: `bigram.py` NLL `2.4544`, `bigram_nn.py` converged `3.7686 -> 2.4900`); updated `docs/concepts_and_faq.md` (#21–27) & `docs/math_and_ml_glossary.md` | Next: Karpathy Ep. 3 (`makemore` Part 2: MLP) |
| 2026-12-25 | Completed Karpathy Ep. 3 (`makemore` Part 2: `mlp.py` hit `dev_loss 2.1138`, `train_loss 2.0499`, names e.g. `azria`, `danilo`, `sailor`, `zayden`, `rylen`); updated `docs/concepts_and_faq.md` (#28–33) & `docs/math_and_ml_glossary.md` | Next: Karpathy Ep. 4 (`makemore` Part 3: Activations, Gradients & BatchNorm) |
| 2026-12-27 | Completed Karpathy Ep. 4 (`makemore` Part 3: `mlp_bn.py` hit `val 2.1067` / `train 2.0672`; PyTorch-ified `layers.py` + `mlp_pytorchified.py` + `viz.py` layer diagnostics) | Next: Stage 1 -> Project #1 (`projects/music_discovery/SPEC.md`) |
| 2026-12-27 | Locked in **Track A (Music & Audio AI)**: wrote `docs/track_a_music_ai_plan.md`, `projects/music_discovery/SPEC.md`, and updated `docs/capstone_paper_pitch.md` (Neural Mashup Compatibility) | Next: Optionally watch Karpathy Ep. 6–7, then start Milestone 1 of Project #1 |
| 2026-12-28 | Project #1 Phase 0 + Step 3 (`metrics.py` done & passing toy tests); `data.py`/`baselines.py` starter TODOs ready; 2026 ListenBrainz dump cached (`14.9M` listens, `33,985` users, strong K-pop/nugu coverage); added `docs/concepts_and_faq.md` (#34–38) & `docs/math_and_ml_glossary.md` ranking metrics | Next: Implement `TODO 2.1–2.4` in `data.py` -> `TODO 4.1–4.2` in `baselines.py`, and/or watch Karpathy Ep. 5–7 |
| 2026-12-30 | Completed Project #1 Step 2 (`data.py`: `clean_and_normalize`, `k_core_filter`, `chronological_split`, `prepare_data` verified on sandbox: `train=379,632`, `val=39,353`, `test=30,821`, `40` users, `2,860` artists, `2,288` tail = `80.0%`, all `int64`, zero temporal/repeat leakage) | Next: Implement `TODO 4.1–4.2` in `baselines.py` (Global Popularity & Item-Item Co-Occurrence), and/or watch Karpathy Ep. 5–7 |
