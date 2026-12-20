[CmdletBinding()]
param([switch]$Smoke, [switch]$PrepareOnly)
$ErrorActionPreference = 'Stop'
Push-Location -LiteralPath (Split-Path -Parent $PSScriptRoot)
try {
    $name = if ($Smoke) { 'A3-001-smoke' } else { 'A3-001' }
    $folder = Join-Path 'runs' $name
    New-Item -ItemType Directory -Path $folder -Force | Out-Null
    $log = Join-Path $folder ("console-{0}.txt" -f (Get-Date -Format 'yyyyMMdd-HHmmss-fff'))
    $options = @('-B','-u','-m','training.run_a3')
    if ($Smoke) { $options += '--smoke' }
    if ($PrepareOnly) { $options += '--prepare-only' }
    foreach ($python in @('.\.venv-train\Scripts\python.exe','.\.venv\Scripts\python.exe')) {
        if (!(Test-Path -LiteralPath $python)) { throw "Missing $python. See docs/SETUP.md" }
    }
    Start-Transcript -Path $log -NoClobber | Out-Null
    try {
        & .\.venv-train\Scripts\python.exe @options | Out-Host
        if ($LASTEXITCODE -ne 0) { throw "A3 stopped. See $folder\status.json and $log. Rerun to resume." }
        if ($PrepareOnly) { Write-Host "Preparation finished. See $folder\protocol.json" }
        else { Write-Host "Report available at reports\$name\RESULTS.md" }
    } finally {
        Stop-Transcript | Out-Null
    }
} finally {
    Pop-Location
}
