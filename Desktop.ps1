param(
 [ValidateRange(0.01,72)][double]$Hours=8,
 [ValidateRange(1,5)][int]$Epochs=3,
 [ValidateSet(1,2,4)][int]$EvalBatch=2,
 [switch]$CheckOnly,
 [switch]$TestOnly
)
$machine='desktop'
Write-Host 'Desktop queue: A3 full -> A4 full -> A5 LoRA -> A7 matched -> A3-LoRA -> F6 LoRA -> A6 LoRA'
. (Join-Path $PSScriptRoot 'NightCommon.ps1')
