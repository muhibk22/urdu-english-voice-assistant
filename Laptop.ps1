param(
 [ValidateRange(0.01,72)][double]$Hours=8,
 [ValidateRange(1,5)][int]$Epochs=3,
 [ValidateSet(1,2,4)][int]$EvalBatch=2,
 [switch]$CheckOnly,
 [switch]$TestOnly
)
$machine='laptop'
. (Join-Path $PSScriptRoot 'NightCommon.ps1')
