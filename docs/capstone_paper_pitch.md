# Capstone Paper Pitch: Neural Audio Transition Embeddings for Playlist Sequencing

## Core Thesis
Classical playlist sequencing papers such as **Bittner et al. (Spotify, ISMIR 2017 — *Automatic Playlist Sequencing and Transitions*)** frame track ordering as a **Shortest Hamiltonian Path (TSP)** problem over a graph whose edge weights are computed from **handcrafted acoustic heuristics** (tempo/BPM, musical key, loudness, timbral MFCCs).

**Research Question:**  
Can a **self-supervised neural transition encoder**—trained directly on Mel spectrograms to score directional continuity (`Outro(A) -> Intro(B)`)—learn richer compatibility signals (rhythm, energy trajectory, instrumentation, phrasing) and outperform handcrafted DSP heuristics on transition retrieval and playlist sequencing?

---

## Why This Is a Great Paper & Portfolio Project
1. **Clear Classical Baseline vs. Learned AI Comparison:** Every reviewer immediately understands the thesis (*heuristics vs. learned representations* inside a classic graph framework).
2. **Zero Manual Labeling Required to Start:** Any continuous music track (`FMA-small`) provides natural positive pairs at internal phrase boundaries (`[t - 8s : t]` -> `[t : t + 8s]`), and other tracks (especially same-BPM/same-genre hard negatives) serve as negatives.
3. **Combines Your SDE + New MLE Skills:**
   - **ML side:** Twin-tower CNN / Audio Spectrogram Transformer, InfoNCE contrastive loss, hard-negative mining, strict artist/track train-val-test splits (zero data leakage).
   - **CS / Systems side:** Graph construction + 2-opt / *HAM-2*-style approximate Hamiltonian path solver, plus fast batched embedding inference on RTX 5070 Ti.

---

## Experiment Matrix (For the Paper)
| Method | Edge Weight Source | Ordering Solver | Primary Metrics |
| :--- | :--- | :--- | :--- |
| **Random** | Uniform random | Random shuffle | Baseline |
| **DSP Heuristic (2017-style)** | BPM diff + Chroma key + MFCC distance | 2-opt / Greedy TSP | R@1, R@5, MRR, Blind Listening |
| **Neural (Outro -> Intro CNN)** | Learned twin-tower cosine score | 2-opt / Greedy TSP | R@1, R@5, MRR, Blind Listening |
| **Hybrid (Neural + Tempo Constraint)** | Learned score + beat-match penalty | 2-opt / Greedy TSP | R@1, R@5, MRR, Blind Listening |

---

## Open Questions to Resolve in Phase 5
- Does training *only* on intra-song cuts bias the encoder toward matching identical instrumentation rather than cross-song DJ transitions? *(Mitigation: evaluate on real DJ mix tracklists/cue-points or cross-song same-genre retrieval + blind A/B listening.)*
- How much does adding an **Audio Transformer** over time frames improve over global-average-pooled CNNs?
