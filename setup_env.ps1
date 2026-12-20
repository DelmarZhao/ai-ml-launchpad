# Windows PowerShell setup script for AI & Inference Engineering Launchpad
# Target GPU: NVIDIA RTX 5070 Ti (Blackwell / sm_120 requires CUDA 12.8+ PyTorch wheels)

$ErrorActionPreference = "Stop"

Write-Host "Checking for compatible Python (3.12 - 3.14)..." -ForegroundColor Cyan
$pyCmd = Get-Command py -ErrorAction SilentlyContinue
$pyExe = $null
$pyArgs = @()

if ($pyCmd) {
    $ErrorActionPreference = "Continue"
    foreach ($ver in @("-3.14", "-3.13", "-3.12")) {
        & py $ver -c "import sys" >$null 2>$null
        if ($LASTEXITCODE -eq 0) {
            $pyExe = "py"
            $pyArgs = @($ver)
            break
        }
    }
    $ErrorActionPreference = "Stop"
}

if (-not $pyExe) {
    $pythonCmd = Get-Command python -ErrorAction SilentlyContinue
    if (-not $pythonCmd) {
        Write-Error "Compatible Python (3.12 - 3.14) not found. Install Python 3.13 first: winget install Python.Python.3.13"
    }
    $pyExe = "python"
    $pyArgs = @()
}

Write-Host "Using: $pyExe $($pyArgs -join ' ')" -ForegroundColor Cyan

if (-not (Test-Path ".venv")) {
    Write-Host "Creating virtual environment in .venv..." -ForegroundColor Cyan
    & $pyExe @pyArgs -m venv .venv
}

$venvPython = ".\.venv\Scripts\python.exe"

Write-Host "Upgrading pip..." -ForegroundColor Cyan
& $venvPython -m pip install --upgrade pip

Write-Host "Installing PyTorch with CUDA 12.8 (cu128) for RTX 5070 Ti..." -ForegroundColor Cyan
& $venvPython -m pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128

Write-Host "Installing notebook and scientific packages..." -ForegroundColor Cyan
& $venvPython -m pip install -r requirements.txt

Write-Host "Registering Jupyter kernel..." -ForegroundColor Cyan
& $venvPython -m ipykernel install --user --name ai-ml-launchpad --display-name "AI Launchpad (.venv)"

Write-Host "`nSetup complete! Open notebooks/00_environment_and_gpu_check.ipynb and pick kernel 'AI Launchpad (.venv)'." -ForegroundColor Green
