#!/usr/bin/env bash
# Git Bash (Windows Terminal) setup script for AI & Inference Engineering Launchpad
# Target GPU: NVIDIA RTX 5070 Ti (Blackwell / sm_120 requires CUDA 12.8+ PyTorch wheels)
set -euo pipefail

PY_CMD=()
if command -v py >/dev/null 2>&1; then
  for ver in 3.14 3.13 3.12; do
    if py -"$ver" -c "import sys" >/dev/null 2>&1; then
      PY_CMD=(py -"$ver")
      break
    fi
  done
fi

if [ ${#PY_CMD[@]} -eq 0 ]; then
  if command -v python >/dev/null 2>&1 && python -c "import sys" >/dev/null 2>&1; then
    PY_CMD=(python)
  else
    echo "Compatible Python (3.12–3.14) not found. Install Python 3.13 or 3.14 first: winget install Python.Python.3.13"
    exit 1
  fi
fi

echo "Using Python command: ${PY_CMD[*]}"

if [ ! -d ".venv" ]; then
  echo "Creating virtual environment in .venv..."
  "${PY_CMD[@]}" -m venv .venv
fi

VENV_PY="./.venv/Scripts/python.exe"

echo "Upgrading pip..."
"$VENV_PY" -m pip install --upgrade pip

echo "Installing PyTorch with CUDA 12.8 (cu128) for RTX 5070 Ti..."
"$VENV_PY" -m pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128

echo "Installing notebook and scientific packages..."
"$VENV_PY" -m pip install -r requirements.txt

echo "Registering Jupyter kernel..."
"$VENV_PY" -m ipykernel install --user --name ai-ml-launchpad --display-name "AI Launchpad (.venv)"

echo "Setup complete! Open notebooks/00_environment_and_gpu_check.ipynb and pick kernel 'AI Launchpad (.venv)'."
