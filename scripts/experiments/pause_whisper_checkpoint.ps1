param(
    [Parameter(Mandatory=$true)][string]$Config,
    [Parameter(Mandatory=$true)][string]$RunId,
    [Parameter(Mandatory=$true)][int]$CheckpointStep,
    [int[]]$ProcessIds,
    [string]$ProcessIdList
)
$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
Set-Location -LiteralPath $projectRoot
$configPath = (Resolve-Path -LiteralPath $Config).Path
$runConfig = Get-Content -LiteralPath $configPath -Raw | ConvertFrom-Json
$jobDirectory = Join-Path $projectRoot ('runs\' + $RunId)
$statusPath = Join-Path $jobDirectory 'status.json'
$status = Get-Content -LiteralPath $statusPath -Raw | ConvertFrom-Json
if ($ProcessIdList) { $ProcessIds = @($ProcessIdList.Split(',') | ForEach-Object { [int]$_ }) }
if ($status.stage -notin @('clean_fine_tuning','pause_pending_checkpoint')) { throw 'Expected an active or pending-pause clean fine-tuning stage' }
if ($status.stage -eq 'pause_pending_checkpoint' -and $status.pause_target_step -ne $CheckpointStep) { throw 'A different pause checkpoint was already requested' }
if ((Get-FileHash -LiteralPath $configPath -Algorithm SHA256).Hash.ToLowerInvariant() -ne $status.config_sha256) { throw 'Run configuration changed' }
$targets = @()
foreach ($processId in $ProcessIds) {
    $target = Get-CimInstance Win32_Process -Filter "ProcessId=$processId"
    if (!$target -or $target.Name -ne 'python.exe' -or $target.CommandLine -notmatch ' -m training\.(run_fleurs_clean|train_whisper) ' -or !$target.CommandLine.Contains("--config $Config")) { throw "Unrecognized training process $processId" }
    $targets += $target
}
if ($targets.Count -ne 4 -or $targets[1].ParentProcessId -ne $targets[0].ProcessId -or $targets[2].ParentProcessId -ne $targets[1].ProcessId -or $targets[3].ParentProcessId -ne $targets[2].ProcessId -or !$targets[0].CommandLine.Contains($projectRoot)) { throw 'Process ancestry does not match this DL project worker' }
$output = Join-Path $projectRoot $runConfig.output
$checkpoint = Join-Path $output "checkpoint-$CheckpointStep"
$eventsPath = Join-Path $output 'training_events.jsonl'
function Save-Json($destination, $value) {
    $temporary = $destination + '.tmp'
    $value | ConvertTo-Json -Depth 30 | Set-Content -LiteralPath $temporary -Encoding utf8
    Move-Item -LiteralPath $temporary -Destination $destination -Force
}
function Update-Report {
    & (Join-Path $projectRoot '.venv\Scripts\python.exe') -c 'import json,sys; from pathlib import Path; from training.run_fleurs_clean import report_directory,write_report; s=json.loads(Path(sys.argv[1]).read_text(encoding="utf-8-sig")); b=json.loads((report_directory(s)/"FLEURS_BASELINE_DEV.json").read_text()); write_report(s,b)' $statusPath
    if ($LASTEXITCODE -ne 0) { throw 'Could not update run report' }
}
if (!$status.pause_requested_at) { $status | Add-Member -NotePropertyName pause_requested_at -NotePropertyValue ([DateTimeOffset]::UtcNow.ToOffset([TimeSpan]::FromHours(5)).ToString('o')) }
$status | Add-Member -NotePropertyName pause_target_step -NotePropertyValue $CheckpointStep -Force
$status.stage = 'pause_pending_checkpoint'
Save-Json $statusPath $status
Update-Report
Write-Output "Waiting for completed checkpoint $CheckpointStep; training remains active until its development evaluation and save finish."
while ($true) {
    $event = @(Get-Content -LiteralPath $eventsPath | Where-Object { $_.Trim() } | ForEach-Object { $_ | ConvertFrom-Json } | Where-Object { $_.event -eq 'checkpoint' -and $_.step -eq $CheckpointStep })
    if ($event.Count -gt 0) { break }
    $current = Get-CimInstance Win32_Process -Filter "ProcessId=$($targets[3].ProcessId)"
    if (!$current -or $current.CreationDate -ne $targets[3].CreationDate) { throw 'Trainer exited before the requested checkpoint completed; inspect logs' }
    Start-Sleep -Seconds 1
}
$required = @('model.safetensors','optimizer.pt','scheduler.pt','rng_state.pth','trainer_state.json','training_args.bin','config.json','generation_config.json','preprocessor_config.json','tokenizer_config.json','vocab.json','merges.txt')
foreach ($name in $required) {
    $file = Get-Item -LiteralPath (Join-Path $checkpoint $name)
    if ($file.Length -le 0) { throw "Empty checkpoint file: $name" }
}
$trainerState = Get-Content -LiteralPath (Join-Path $checkpoint 'trainer_state.json') -Raw | ConvertFrom-Json
if ($trainerState.global_step -ne $CheckpointStep -or $trainerState.max_steps -ne $runConfig.max_steps) { throw 'Checkpoint Trainer state mismatch' }
# Stop only the exact snapshotted worker ancestry, parent first, preventing later stages.
foreach ($target in $targets) {
    $current = Get-CimInstance Win32_Process -Filter "ProcessId=$($target.ProcessId)"
    if ($current) {
        if ($current.CreationDate -ne $target.CreationDate -or $current.CommandLine -ne $target.CommandLine) { throw 'Process identity changed; refusing to stop it' }
        Stop-Process -Id $target.ProcessId -Force
    }
}
foreach ($target in $targets) {
    if (Get-Process -Id $target.ProcessId -ErrorAction SilentlyContinue) { throw 'A training process is still active' }
}
$pausedAt = [DateTimeOffset]::UtcNow.ToOffset([TimeSpan]::FromHours(5)).ToString('o')
$checkpointRelative = $runConfig.output + "/checkpoint-$CheckpointStep"
$files = @(Get-ChildItem -LiteralPath $checkpoint -File | ForEach-Object { @{ name=$_.Name; bytes=$_.Length; sha256=(Get-FileHash -LiteralPath $_.FullName -Algorithm SHA256).Hash.ToLowerInvariant() } })
$pause = @{ event='paused'; step=$CheckpointStep; max_steps=$runConfig.max_steps; paused_at=$pausedAt; checkpoint=$checkpointRelative; checkpoint_files=$files; stopped_process_ids=$ProcessIds; worker_stopped=$true; method='Stopped verified worker processes after Trainer on_save confirmed a complete checkpoint'; config_sha256=$status.config_sha256 }
Save-Json (Join-Path $output 'pause.json') $pause
Save-Json (Join-Path $output 'progress.json') $pause
$status.stage = 'paused'
$status.updated = $pausedAt
$status | Add-Member -NotePropertyName resume_checkpoint -NotePropertyValue $checkpointRelative -Force
$status | Add-Member -NotePropertyName paused_at -NotePropertyValue $pausedAt -Force
Save-Json $statusPath $status
Update-Report
& (Join-Path $projectRoot '.venv\Scripts\python.exe') -u -m training.verify_pause --config $Config --run-id $RunId
if ($LASTEXITCODE -ne 0) {
    $status.stage = 'pause_verification_failed'
    Save-Json $statusPath $status
    Update-Report
    throw 'Worker stopped but checkpoint verification failed; inspect pause logs before shutdown'
}
Write-Output "PAUSED AND VERIFIED at durable checkpoint $CheckpointStep. Optimizer, scheduler, RNG and Trainer state are preserved."
