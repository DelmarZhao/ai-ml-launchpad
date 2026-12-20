# `micrograd` From Scratch

**Goal:** Rebuild Andrej Karpathy's scalar autograd engine and tiny MLP in pure Python (no PyTorch!) to lock in Python OOP fluency and backpropagation from first principles.

## Suggested Files (Write Yourself — No AI Codegen!)
1. `engine.py` — A `Value` class supporting `+`, `*`, `**`, `-`, `/`, `tanh` / `relu`, and `.backward()` (topological sort + reverse-mode Chain Rule).
2. `nn.py` — `Neuron`, `Layer`, and `MLP` classes built on top of `Value`, plus `.parameters()`.
3. `train.py` — Train your pure-Python `MLP` on a tiny toy binary dataset (e.g., `make_moons` from `scikit-learn`) and watch loss drop.
4. `test_engine.py` — `pytest` checks comparing your `.grad` values numerically against PyTorch.

## Quick Commands (from repo root)
```powershell
.\.venv\Scripts\Activate.ps1
python projects/micrograd/train.py
pytest projects/micrograd/test_engine.py
```
