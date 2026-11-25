param([switch]$Cuda, [switch]$UseLock)
$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
Push-Location -LiteralPath $projectRoot
try {
    $trainingPython = Join-Path $projectRoot '.venv-train\Scripts\python.exe'
    if (!(Test-Path -LiteralPath $trainingPython)) {
        py -3.11 -m venv (Join-Path $projectRoot '.venv-train')
        if ($LASTEXITCODE -ne 0) { throw 'Training environment creation failed' }
    }
    $requirementsPath = if ($UseLock) { 'requirements/train-cpu.lock.txt' } else { 'requirements/train.txt' }
    & $trainingPython -m pip install -r $requirementsPath
    if ($LASTEXITCODE -ne 0) { throw 'Training dependencies failed' }
    if ($Cuda) {
        & $trainingPython -m pip install --force-reinstall 'torch==2.8.0' --index-url 'https://download.pytorch.org/whl/cu128'
        if ($LASTEXITCODE -ne 0) { throw 'CUDA PyTorch installation failed' }
        & $trainingPython -c 'import torch; assert torch.cuda.is_available(), "CUDA execution unavailable"; print(torch.ones(1, device="cuda") + 1)'
        if ($LASTEXITCODE -ne 0) { throw 'CUDA execution check failed' }
    }
    & $trainingPython -m pip check
    if ($LASTEXITCODE -ne 0) { throw 'Training dependency consistency failed' }
} finally { Pop-Location }
