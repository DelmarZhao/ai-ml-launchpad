# Capstone Paper Pitch: Neural Compatibility Scoring for Vocal–Instrumental Mashups

## Core Thesis
Classical DJ and mashup workflows rely on **handcrafted DSP heuristics**—matching tempo (**BPM**), **Camelot musical key**, and timbral/chroma similarity. In practice, two tracks with the exact same BPM and key still clash frequently due to incompatible chord progressions, rhythmic phrasing, and arrangement density.

**Research Question:**  
Can a **self-supervised dual-encoder audio model**—trained directly on Mel spectrograms of isolated `(Vocal, Instrumental)` stems with **same-BPM/same-key hard negatives** and **anti-bleed augmentations**—learn deeper harmonic and rhythmic compatibility and outperform classical DJ heuristics on **clean studio multitracks** (`MUSDB18` / `MoisesDB`) and blind human A/B listening?

---

## Why This Is a Strong Paper & Portfolio Project
1. **Clear Classical Baseline vs. Learned AI Comparison:** Easy for any reviewer to grasp—*BPM + Camelot Key + Chroma heuristics vs. learned dual-encoder audio representations*.
2. **Zero Manual Training Labels Required:** Every real track provides a natural positive pair `(Vocal_i, Instrumental_i)`, while different tracks sharing the same BPM and Camelot key serve as hard negatives (~90–95%+ clash harmonically/rhythmically).
3. **Real Scientific Pitfall & Ablation Story:** Source-separated training stems (`Demucs` on `FMA-small`) contain subtle separation bleed that lets naive models cheat. Diagnosing this **Demucs bleed shortcut**, mitigating it with anti-bleed augmentations + hard negatives, and proving generalization on **bleed-free studio multitracks** (`MUSDB18` / `MoisesDB`) is a genuinely publishable empirical story.
4. **High 2026 Interview Value:** Combines CLIP-style dual-encoder contrastive learning (`InfoNCE`), hard-negative mining, shortcut/leakage debugging, and pairing automated retrieval metrics with blind human A/B evaluation.

---

## Experiment Matrix (For the Paper)
| Method | Scoring Source | Primary Metrics *(Clean Studio Stems)* |
| :--- | :--- | :--- |
| **Random** | Uniform random | Floor (`R@1`, `R@5`, `MRR`) |
| **Classical DJ Heuristic** | BPM diff + Camelot key + Chroma cosine distance | Target to beat (`R@1`, `R@5`, `MRR`, Blind A/B) |
| **Twin-Tower 2D AudioCNN** | Learned Mel-spectrogram dual encoder (naive) | `R@1`, `R@5`, `MRR` + Bleed-shortcut ablation |
| **AudioCNN / AST + Hard Negs + Anti-Bleed** | Same-BPM/key hard negatives + EQ/reverb/pitch jitter | `R@1`, `R@5`, `MRR` + Blind Human A/B Win Rate |

---

## Target Venues & Playable Demo
- **Venues:** **arXiv (`cs.SD`)**, **ISMIR**, **WASPAA**, or **NeurIPS Creative AI Workshop**.
- **Inference Demo:** Drop an acapella vocal clip -> retrieve top-5 compatible instrumentals -> time-stretch with `librosa` and export playable `.wav` mashup previews.

---

## Open Questions & Built-In Fallback
- **Demucs bleed gap:** How much does anti-bleed augmentation narrow the gap between Demucs-separated validation stems and clean studio multitracks (`MUSDB18` / `MoisesDB`)?
- **Architecture:** How much does an **Audio Spectrogram Transformer (AST)** improve over a 2D `AudioCNN` on 8–10s vs. 16s tempo-aligned windows?
- **Built-in Fallback:** The original **Neural Audio Playlist Transitions** thesis (`Outro(A) -> Intro(B)` vs. Bittner et al., Spotify ISMIR 2017 DSP + 2-opt TSP sequencing) uses the exact same audio/CNN/contrastive stack and remains a low-risk pivot if stem bleed proves too severe.
