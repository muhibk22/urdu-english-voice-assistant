$ErrorActionPreference='Stop'
Set-Location -LiteralPath $PSScriptRoot
if ($CheckOnly -and $TestOnly) {throw 'Choose either -CheckOnly or -TestOnly.'}
$env:PYTHONUTF8='1'
$env:HF_HUB_DISABLE_XET='1'
$env:HF_HUB_DOWNLOAD_TIMEOUT='100'
$env:TOKENIZERS_PARALLELISM='false'
$python=Join-Path $PSScriptRoot '.venv-train\Scripts\python.exe'
if (!(Test-Path $python)) {
    py -3.11 -m venv .venv-train
    if ($LASTEXITCODE) {throw 'Install Python 3.11 x64 with the Python launcher.'}
}
& $python -c "import torch,transformers,jiwer,accelerate,librosa; assert torch.__version__=='2.8.0+cu128' and transformers.__version__=='4.57.1'"
if ($LASTEXITCODE) {
    & $python -m pip install 'torch==2.8.0+cu128' --index-url https://download.pytorch.org/whl/cu128
    if ($LASTEXITCODE) {throw 'CUDA torch installation failed.'}
    & $python -m pip install -r requirements/train-cuda.lock.txt
    if ($LASTEXITCODE) {
        & $python -m pip install -r requirements/train.txt
        if ($LASTEXITCODE) {throw 'Dependency installation failed.'}
    }
}
if (!(Test-Path 'data/local/overnight-v1/manifest.json')) { throw 'Missing the frozen snapshot. Extract the complete bundle.' }
$folder="runs/awaaz-night/$machine"
New-Item -ItemType Directory -Force -Path $folder | Out-Null
$lock=[System.IO.File]::Open((Join-Path (Get-Location) "$folder/runner.lock"),'OpenOrCreate','ReadWrite','None')
try {
    $flags=@()
    if ($CheckOnly) { $flags+='--check' }
    if ($TestOnly) { $flags+='--test-only' }
    if (!$CheckOnly) {
        Write-Host 'Automatic final test on completed selections. Testing can run beyond the training budget.'
        Add-Type -TypeDefinition 'using System.Runtime.InteropServices;public static class NightAwake { [DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint flags); }' -ErrorAction SilentlyContinue
        [NightAwake]::SetThreadExecutionState([uint32]2147483649) | Out-Null
    }
    & $python -u -m training.night_final $machine --hours $Hours --epochs $Epochs --batch $EvalBatch @flags
    if ($LASTEXITCODE) {throw 'Runner stopped. Inspect the terminal and run folder. Re-run this launcher to resume.'}
} finally {
    if (!$CheckOnly -and ('NightAwake' -as [type])) {[NightAwake]::SetThreadExecutionState([uint32]2147483648) | Out-Null}
    $lock.Dispose()
}