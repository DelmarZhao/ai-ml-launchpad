# `makemore` From Scratch

**Goal:** Rebuild Andrej Karpathy's character-level language models (*Neural Networks: Zero to Hero*, Ep. 2–5) in PyTorch using the repo-root `.venv` (`torch 2.11.0+cu128`, `matplotlib 3.11.2`).

## File Layout
- `names.txt` — Dataset (32,033 names, already downloaded).
- `viz.py` — `plot_bigram_counts(N, itos)` helper that saves `bigram_counts.png` for viewing in VS Code.
- `bigram.py` — *(Your file for Ep. 2 Part 1)* Count-based bigram model: build `stoi`/`itos` and count matrix `N`, plot with `viz.py`, normalize to `P`, sample with `torch.multinomial`, and compute NLL (`~2.4544`).
- `bigram_nn.py` — *(Your file for Ep. 2 Part 2)* Neural-network bigram model trained via gradient descent with `F.one_hot` and vectorized NLL loss.
- *(Later episodes: `mlp.py`, `wavenet.py`, etc. in this same folder.)*

## Suggested Imports for `bigram.py`
```python
from pathlib import Path

import torch

from viz import plot_bigram_counts
```

Load `names.txt` relative to the script so running from either the repo root or inside `projects/makemore/` works:
```python
names_path = Path(__file__).parent / "names.txt"
words = names_path.read_text().splitlines()
```

## Run & View Plots (Using Repo-Root `.venv`)
```bash
source .venv/Scripts/activate
python projects/makemore/bigram.py
```
Then open `projects/makemore/bigram_counts.png` in a VS Code split tab—it auto-refreshes each time you call `plot_bigram_counts(N, itos)`.
