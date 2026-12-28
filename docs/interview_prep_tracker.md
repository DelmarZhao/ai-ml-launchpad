# AI Engineer & Applied MLE Interview Prep Tracker

This tracker mirrors **2025–2026 AI Engineer & Applied MLE interview loops**. Real interviews don't test textbook trivia in isolation—they probe these ideas inside **live Python coding/debugging**, **ML fundamentals screens**, and **open-ended system design**.

---

## What a Typical 2025–2026 Interview Loop Looks Like
1. **Technical Screen (45–60 min):** 1 SWE coding problem (Python data structures/algorithms) + 10–15 min of practical AI/ML questions.
2. **Applied ML / AI Coding or Debugging (45–60 min):** Write a clean Python/PyTorch/NumPy component from scratch (e.g., attention, cross-entropy, chunking/retrieval, training loop) **or** debug a broken pipeline (missing `zero_grad`, silent data leakage, exploding loss, broken eval).
3. **ML / AI Fundamentals Deep-Dive (45 min):** Explain *why* techniques work, tradeoffs, metrics, and failure modes.
4. **AI / ML Systems Design (45–60 min — the deciding round for SDE 2+):** Design an end-to-end RAG/agent pipeline or ranking/recommendation system with latency, cost, and evaluation guarantees.
5. **Behavioral & Project Deep-Dive (45 min):** Walk through architecture, edge cases, incidents, and trade-offs on projects you built and own.

---

## Track A: AI Engineer *(Milestone 1 Target)*

### After Stage 2 (LLM Internals)
- [ ] **How an LLM Generates Text:** Explain BPE subword tokenization (and why character/spacing bugs happen), embeddings, causal self-attention, logits, Softmax, and sampling (`temperature`, `top-k`, `top-p`).
- [ ] **Context Windows & Agent Failure Modes:** Explain what eats context budget (system prompt + history + tool schemas + retrieved chunks) and why long/noisy contexts degrade accuracy and cost.

### After Stage 3 (RAG, Tool-Calling, Evals & Serving Intuition)
- [ ] **Retrieval & RAG Design:** Compare chunking strategies (fixed vs. semantic/recursive), dense vector embeddings vs. BM25 keyword search, hybrid retrieval + reranking, and how to debug *"the model hallucinated even though the doc was in the DB."*
- [ ] **Structured Outputs & Tool-Calling Agents:** Design reliable JSON schema enforcement (Pydantic/validation + retries), idempotent tool execution, loop guards/max-steps, and graceful fallbacks when a tool or model fails.
- [ ] **Automated Evals (The #1 Differentiator):** Build and explain a golden test suite separating **retrieval metrics** (Recall@K, MRR) from **generation metrics** (faithfulness, correctness, schema validity), including deterministic assertions vs. LLM-as-a-judge pitfalls.
- [ ] **API vs. Local Serving Tradeoffs:** Explain **TTFT** vs. **throughput (TPS)**, why **KV cache** and **Prefill vs. Decode** drive prompt vs. output pricing/latency, prompt/prefix caching, and quantization (`BF16` vs. `INT4`/`FP8`) tradeoffs.

### Track A Mock Prompts (Practice Out Loud)
- [ ] **System Design:** *"Design a customer-support or internal-docs RAG + tool-calling assistant that handles 50 QPS, enforces grounded citations, and blocks regressions before prompt/model deploys."*
- [ ] **Debugging:** *"Users complain our RAG bot misses exact error codes/IDs and gets slower every chat turn—diagnose and fix it."*

---

## Track B: Applied Machine Learning Engineer *(Milestone 1.5 / Milestone 2 Target)*

### After Stage 1 (Python/PyTorch Muscle, RecSys & Applied MLE)
- [ ] **Training Loop Mechanics:** Write a PyTorch training loop from scratch (`zero_grad`, forward pass, loss, `backward`, `step`), explain what breaks if you forget `zero_grad()`, and when `model.eval()` + `torch.no_grad()` are required.
- [ ] **Loss Functions & Retrieval/Imbalanced Metrics:** Explain MSE vs. BCE vs. Cross-Entropy vs. `InfoNCE` (in-batch negatives), why accuracy fails on imbalanced/long-tail data, and how **ROC-AUC**, **PR-AUC**, **calibration**, **`Recall@K`**, **`NDCG@K`**, **`MRR`**, and **Catalog Coverage** work.
- [ ] **Two-Tower Retrieval & Leakage Prevention:** Explain why decoupled User/Item towers enable fast ANN candidate generation, how **popularity bias & LogQ correction** work, why classical baselines (co-occurrence / GBDT) must be beaten honestly, and how to prevent **temporal data leakage** and **repeat-item inflation**.
- [ ] **Debugging a Failing Training Run:** Diagnose overfitting vs. underfitting (`Train Loss` vs. `Val Loss` curves), dead ReLUs/vanishing gradients, exploding gradients, and learning-rate issues.

### After Stage 2 & Stage 4 (Live ML Coding & Capstone)
- [ ] **From-Scratch Live Coding:** Implement scaled dot-product / causal self-attention, stable Softmax + Cross-Entropy, or cosine similarity / InfoNCE contrastive loss in NumPy/PyTorch without external helpers.
- [ ] **Representations & Contrastive Learning:** Explain how twin-tower encoders map raw signals (text, audio Mel spectrograms) into embedding spaces where dot products/cosine similarity measure compatibility, and why **hard-negative mining** matters.
- [ ] **Offline vs. Online Evaluation:** Contrast offline ranking/retrieval metrics (`R@1`, `R@5`, `MRR`, `ROC-AUC`) with online A/B tests (power, novelty effects, training-serving skew).

### Track B Mock Prompts (Practice Out Loud)
- [ ] **ML System Design:** *"Design a long-tail music discovery or vocal–instrumental mashup retrieval pipeline—cover candidate generation (Two-Tower / ANN), negative sampling & popularity debiasing (`LogQ`), offline evals (`R@K`, `NDCG@K`, `MRR`), human A/B checks, and online A/B testing."*
- [ ] **Code Review / Debugging:** *"Read this 25-line PyTorch training script and find the 3 silent bugs (leakage / artifact shortcut, missing `zero_grad`, wrong loss/activation pairing)."*

---

## Framing Your Background Credibly (Zero Overclaiming)

### 1. Your Ads SDE 2 Experience
- **Don't overclaim:** Never claim you owned auction math, ranking models, or Go internals if you didn't.
- **Do highlight accurately:** *"I worked on the app-facing ad-delivery layer—so I understand end-to-end digital ads request lifecycles (impressions, click logging, latency budgets, telemetry/SLAs) and how backend delivery services integrate with upstream ranking/decisioning systems."*

### 2. Talking About AI-Assisted Coding Credibly
- **Weak answer:** *"I let an AI coding agent write my services."*
- **Strong SDE 2 / AI-literate answer:** *"I own the system boundaries, data contracts, concurrency/error-handling design, and edge cases upfront—and because I understand LLM context limits and silent failure modes, I scope tasks tightly and verify everything with deterministic tests and evals."*
