# AI & Machine Learning Launchpad

A practical, project-first curriculum designed for an **SDE 2** pivoting into **AI Engineer** / **Applied Machine Learning Engineer** (Milestone 1) and **Audio AI + Capstone Research Paper** (Milestone 2).

Calibrated for **Windows + NVIDIA RTX 5070 Ti (16 GB VRAM)**.

> **Tracking Progress Over Time:** Use **[PROGRESS.md](PROGRESS.md)** as your single Table of Contents, bookmark, and checkable progress log across all stages.  
> **Track A Blueprint:** See **[docs/track_a_music_ai_plan.md](docs/track_a_music_ai_plan.md)** for the Music & Audio AI plan connecting Project #1 and the Stage 4 Capstone paper.  
> **Deep-Dive Q&A & Glossary:** See **[docs/concepts_and_faq.md](docs/concepts_and_faq.md)** for plain-English mental models and **[docs/math_and_ml_glossary.md](docs/math_and_ml_glossary.md)** for a topic-organized equation & API cheat sheet.

---

## Ground Rules (How to Get Real Value Out of This Repo)

1. **Write all Python yourself (no blind AI code generation).** A core goal is rebuilding independent Python/PyTorch fluency so you own every line you ship and can code live in interviews.
2. **Published mastery + un-spoonfed projects.** Learn core concepts from world-class public resources (Andrej Karpathy *Zero to Hero*, Kaggle/`pandas`, Anthropic/Chip Huyen *AI Engineering*), then build real projects from scratch from clean specs—not 3-line fill-in-the-blank stubs.
3. **Focus on shapes, data flow, and evaluation.** Know your tensor shapes (`(B, D)`), prevent data leakage, and validate everything with baselines and automated evals.

---

## Quick Setup (Windows Terminal / Git Bash + RTX 5070 Ti)

> **Important GPU Note:** Your RTX 5070 Ti uses NVIDIA's **Blackwell (`sm_120`)** architecture, so PyTorch needs **CUDA 12.8 (`cu128`)** wheels.

### 1. Install Python 3.13 or 3.14
*(PyTorch `cu128` supports 3.12–3.14 on Windows; **3.15** is still too new for prebuilt PyTorch CUDA wheels.)*
```bash
winget install Python.Python.3.13
```

### 2. Create `.venv` & Install Packages
From `/c/Users/delma/Projects/ai-ml-launchpad` in **Git Bash** (`./setup_env.sh`) or **PowerShell** (`.\setup_env.ps1`).

### 3. Launch JupyterLab
- **Git Bash:**
  ```bash
  source .venv/Scripts/activate
  jupyter lab
  ```
- **PowerShell:**
  ```powershell
  .\.venv\Scripts\Activate.ps1
  jupyter lab
  ```
Pick kernel **`AI Launchpad (.venv)`** when opening notebooks.

---

## Curriculum Roadmap

| Stage | External Learning Resources | Hands-On Build / Repo Files | Goal |
| :--- | :--- | :--- | :--- |
| **Foundations** *(Done)* | Intuition-first warmup | [00](notebooks/00_environment_and_gpu_check.ipynb), [01](notebooks/01_python_numpy_and_math_intuition.ipynb), [02](notebooks/02_pytorch_autograd_and_mlp.ipynb) | GPU verification, NumPy math, PyTorch autograd & 2-layer MLP |
| **Stage 1: Python/PyTorch & RecSys / MLE** | Karpathy *Zero to Hero* Ep. 1–4 (`micrograd` -> `makemore` MLP/gradients)<br>Optional: Ep. 6–7 (`WaveNet`, `GPT`) & Kaggle *Pandas* | **Un-spoonfed Project #1:** [projects/music_discovery/SPEC.md](projects/music_discovery/SPEC.md) — ListenBrainz Long-Tail ("Nugu") Music Discovery (chronological split, co-occurrence vs. LogQ-debiased Two-Tower NN, `Recall@10` / `NDCG@10` / `MRR`) | Rebuild Python/PyTorch muscle + production Two-Tower RecSys workflow |
| **Stage 2: Transformer & LLM Internals** | Karpathy *Zero to Hero* Ep. 7 (*GPT from scratch*) & Ep. 8 (*GPT Tokenizer*) | Rebuild BPE + causal self-attention from spec; GPU harness in [03](notebooks/03_tokenizers_and_self_attention.ipynb) & [04](notebooks/04_tiny_gpt_and_minimind.ipynb) | First-principles LLM understanding (required for both AI Eng & MLE) |
| **Stage 3: AI Engineering** *(Milestone 1)* | Anthropic *Building Effective Agents* + Evals guides<br>Chip Huyen *AI Engineering* (RAG, Evals, Latency/Cost) | **Un-spoonfed Project #2:** Python RAG + tool-calling service (local Ollama on 5070 Ti or cloud API) + 50-case automated eval harness<br>Compact serving intuition in [05](notebooks/05_inference_benchmarking_and_kv_cache.ipynb) | Production-grade AI Engineer portfolio project & interview readiness |
| **Stage 4: Audio AI & Capstone** *(Milestone 2)* | Demucs source separation + Mel spectrogram/DSP basics (`librosa`) | Independent build: [06](notebooks/06_audio_spectrograms_and_music_classifier.ipynb) -> [docs/capstone_paper_pitch.md](docs/capstone_paper_pitch.md) (**Neural Mashup Compatibility** vs. classical BPM/Camelot-Key/Chroma DSP; Playlist Transitions [07](notebooks/07_capstone_neural_playlist_transitions.ipynb) as fallback) | Self-supervised dual-encoder audio paper (`MUSDB18`/`MoisesDB` + blind A/B eval) |

*(Note: Legacy files [serving/worker.py](serving/worker.py) and [serving/gateway.go](serving/gateway.go) remain in the repo as optional reference if you ever explore Go/Python serving later.)*
