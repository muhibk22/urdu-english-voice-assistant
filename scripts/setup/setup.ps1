param([switch]$UseLock)
$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
Push-Location -LiteralPath $projectRoot
try {
    $pythonPath = Join-Path $projectRoot '.venv\Scripts\python.exe'
    if (!(Test-Path -LiteralPath $pythonPath)) {
        py -3.11 -m venv (Join-Path $projectRoot '.venv')
        if ($LASTEXITCODE -ne 0) { throw 'Python 3.11 environment creation failed' }
    }
    & $pythonPath -c 'import sys; assert sys.version_info[:2] == (3, 11), "Python 3.11 is required"'
    if ($LASTEXITCODE -ne 0) { throw 'Unexpected Python version' }
    $requirementsPath = if ($UseLock) { 'requirements/app.lock.txt' } else { 'requirements/app.txt' }
    & $pythonPath -m pip install -r $requirementsPath
    if ($LASTEXITCODE -ne 0) { throw 'Dependency installation failed' }
    & $pythonPath -m pip check
    if ($LASTEXITCODE -ne 0) { throw 'Dependency consistency check failed' }
    Write-Output 'Semester environment ready. See docs/SETUP.md.'
} finally { Pop-Location }
