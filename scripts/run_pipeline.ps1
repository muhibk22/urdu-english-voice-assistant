<#
Runs every remaining compute step of the semester project in order, unattended.

Usage (from any PowerShell window):
  powershell -ExecutionPolicy Bypass -File scripts\run_pipeline.ps1   (from the repository root)

Re-running is safe: completed stages are skipped (markers in runs\pipeline). A failed stage is
logged and its dependants are skipped; independent stages still run. Held-out decoding runs only
after the freeze record exists and only for frozen models. Expect roughly 7 to 9 hours on the RTX 4070. Ollama installs and downloads
$LlmModel in the background while the GPU stages run; its GPU smoke test runs after them.
Options:
  -Only <stage>[,<stage>]   run selected stages only (still respecting completion markers)
  -LlmModel <ollama tag>    default qwen2.5:7b
#>
param([string[]]$Only = @(), [string]$LlmModel = 'qwen2.5:7b')

$ErrorActionPreference = 'Continue'
$root = Split-Path -Parent $PSScriptRoot
Set-Location -LiteralPath $root
$py = Join-Path $root '.venv\Scripts\python.exe'
$pyTrain = Join-Path $root '.venv-train\Scripts\python.exe'
$state = Join-Path $root 'runs\pipeline'
New-Item -ItemType Directory -Force -Path $state | Out-Null
$env:PYTHONUTF8 = '1'
$env:PYTHONIOENCODING = 'utf-8'
$env:TOKENIZERS_PARALLELISM = 'false'
$failed = @{}

$A0 = 'models/training/openai--whisper-small/973afd24965f72e36ca33b3055d56a652f456b4d'
$A1 = 'checkpoints/fleurs-a1-clean-run-002/selected'
$A1b = 'checkpoints/fleurs-a1-clean-run-003/selected'
$A2 = 'checkpoints/fleurs-a2-augmented-run-001/selected'
$CTL = 'configs/fleurs-a1-run-002.json'
$FREEZE = 'reports/asr/FINAL_FREEZE.json'
$NOISY = 'data/noisy-test-001/manifest.jsonl'
$MIXT = 'data/derived/codeswitch-test/manifest.jsonl'
$MIXD = 'data/derived/codeswitch-dev/manifest.jsonl'

function Log([string]$text) {
    $line = "[{0}] {1}" -f (Get-Date -Format 'yyyy-MM-dd HH:mm:ss'), $text
    Write-Host $line
    Add-Content -LiteralPath (Join-Path $state 'pipeline.log') -Value $line -Encoding UTF8
}

function Invoke-Logged([string]$name, [string]$exe, [string[]]$arguments) {
    $log = Join-Path $state "$name.log"
    Log "  > $exe $($arguments -join ' ')"
    & $exe @arguments 2>&1 | ForEach-Object { "$_" } | Tee-Object -FilePath $log -Append | Out-Host
    return $LASTEXITCODE
}

function Stage([string]$name, [string[]]$after, [scriptblock]$body) {
    if ($Only.Count -gt 0 -and $Only -notcontains $name) { return }
    $done = Join-Path $state "$name.done"
    if (Test-Path -LiteralPath $done) { Log "SKIP $name (already complete)"; return }
    foreach ($dependency in $after) {
        if ($failed.ContainsKey($dependency)) { Log "SKIP $name (dependency $dependency failed)"; $failed[$name] = $true; return }
    }
    Log "START $name"
    $script:stageOk = $true
    try { & $body } catch { Log "ERROR in ${name}: $_"; $script:stageOk = $false }
    if ($script:stageOk) { Set-Content -LiteralPath $done -Value (Get-Date -Format o); Log "DONE $name" }
    else { $failed[$name] = $true; Log "FAILED $name (see runs\pipeline\$name.log)" }
}

function Run([string]$name, [string]$exe, [string[]]$arguments) {
    $code = Invoke-Logged $name $exe $arguments
    if ($code -ne 0) { $script:stageOk = $false; throw "exit code $code" }
}

function Decode([string]$name, [string[]]$arguments, [string]$output) {
    # Skip complete outputs; move an interrupted output aside so the decode can restart cleanly.
    $summary = Join-Path $root "$output\summary.json"
    if (Test-Path -LiteralPath $summary) {
        $status = (Get-Content -LiteralPath $summary -Raw -Encoding UTF8 | ConvertFrom-Json).status
        if ($status -eq 'complete') { Log "  reuse complete $output"; return }
    }
    if (Test-Path -LiteralPath (Join-Path $root $output)) {
        Rename-Item -LiteralPath (Join-Path $root $output) -NewName ((Split-Path $output -Leaf) + '.incomplete-' + (Get-Date -Format 'yyyyMMddHHmmss'))
    }
    Run $name $pyTrain (@('-B', '-u', '-m', 'evaluation.asr.evaluate_whisper_transformers') + $arguments + @('--output', $output))
}

Log "=== run_pipeline.ps1 started in $root ==="
foreach ($p in @($py, $pyTrain)) { if (!(Test-Path -LiteralPath $p)) { Log "Missing environment $p. Run scripts\setup\setup.ps1 and scripts\setup\setup_training.ps1 first."; exit 1 } }

# Ollama install and model download only need the network and disk, not the GPU, so they run as a
# background job while the GPU stages train and decode. The GPU smoke test waits until after those stages.
$fetchOllama = {
    param([string]$model, [string]$state)
    $log = Join-Path $state 'ollama_fetch.log'
    if (-not (Get-Command ollama -ErrorAction SilentlyContinue)) {
        "installing Ollama with winget" | Add-Content -LiteralPath $log -Encoding UTF8
        winget install --id Ollama.Ollama -e --accept-source-agreements --accept-package-agreements --silent *>> $log
        $env:Path = [Environment]::GetEnvironmentVariable('Path', 'Machine') + ';' + [Environment]::GetEnvironmentVariable('Path', 'User')
    }
    $command = Get-Command ollama -CommandType Application -ErrorAction SilentlyContinue | Select-Object -First 1
    $exe = if ($command) { $command.Source } else { Join-Path $env:LOCALAPPDATA 'Programs\Ollama\ollama.exe' }
    if (!(Test-Path -LiteralPath $exe)) { throw 'Ollama not available after install; install it from https://ollama.com/download and re-run' }
    try { Invoke-RestMethod -Uri 'http://127.0.0.1:11434/api/version' -TimeoutSec 5 -ErrorAction Stop | Out-Null }
    catch { Start-Process -WindowStyle Hidden -FilePath $exe -ArgumentList 'serve'; Start-Sleep -Seconds 10 }
    & $exe pull $model *>> $log
    if ($LASTEXITCODE -ne 0) { throw "ollama pull $model failed with exit code $LASTEXITCODE (see $log)" }
    $exe
}
$ollamaJob = $null
if (!(Test-Path -LiteralPath (Join-Path $state 'ollama.done')) -and ($Only.Count -eq 0 -or $Only -contains 'ollama')) {
    $ollamaJob = Start-Job -Name 'ollama_fetch' -ScriptBlock $fetchOllama -ArgumentList $LlmModel, $state
    Log "Started background Ollama install and download of $LlmModel (log: runs\pipeline\ollama_fetch.log)"
}

Stage 'tests' @() {
    $out = Join-Path $root ("reports\TEST_RUN_{0}.txt" -f (Get-Date -Format 'yyyyMMdd'))
    & $py -B -m unittest discover -s tests -v *> $out
    $a = $LASTEXITCODE
    & $pyTrain -B -m unittest discover -s tests_training -v *>> $out
    $b = $LASTEXITCODE
    Log "  unit tests: app env exit $a, training env exit $b -> $out"
    if ($a -ne 0 -or $b -ne 0) { $script:stageOk = $false }
}

Stage 'noise' @() { Run 'noise' $pyTrain @('-B', 'scripts/data/fetch_noise.py') }

Stage 'a2_data' @('noise') {
    if (!(Test-Path 'data/a2-fleurs-001/manifest.jsonl')) {
        if (Test-Path 'data/a2-fleurs-001') { Rename-Item 'data/a2-fleurs-001' ('a2-fleurs-001.incomplete-' + (Get-Date -Format 'yyyyMMddHHmmss')) }
        Run 'a2_data' $pyTrain @('-B', '-m', 'training.prepare_data', '--manifest', 'data/public/fleurs/pcm16-v1/manifest.jsonl', '--output', 'data/a2-fleurs-001', '--noise', 'data/noise/train-demand.wav', '--seed', '42')
    }
    Run 'a2_data' $pyTrain @('-B', 'scripts/experiments/make_a2_config.py')
}

Stage 'a2_train' @('a2_data') {
    $job = 'runs/fleurs-a2-001/status.json'
    if (Test-Path $job) {
        $status = (Get-Content $job -Raw -Encoding UTF8 | ConvertFrom-Json).stage
        if ($status -eq 'complete') { Log '  A2 already complete'; return }
        throw "A previous A2 job exists with stage '$status'. Inspect runs/fleurs-a2-001 and checkpoints/fleurs-a2-augmented-run-001 before retrying."
    }
    Run 'a2_train' $pyTrain @('-B', '-u', '-m', 'training.run_fleurs_clean', '--config', 'configs/fleurs-a2-run-001.json', '--run-id', 'fleurs-a2-001', '--baseline-from', 'reports/raw/asr/fleurs-clean-002-a0-dev')
}

$env:HF_HUB_OFFLINE = '1'
$env:TRANSFORMERS_OFFLINE = '1'

Stage 'a0_hint_dev' @() { Decode 'a0_hint_dev' @('--config', $CTL, '--model', $A0, '--split', 'dev', '--language-policy', 'hint') 'reports/raw/asr/a0-hint-dev' }

Stage 'codeswitch_sets' @() {
    foreach ($split in @('dev', 'test')) {
        if (!(Test-Path "data/derived/codeswitch-$split/manifest.jsonl")) {
            Run 'codeswitch_sets' $pyTrain @('-B', '-m', 'evaluation.asr.derived_sets', '--split', $split, '--output', "data/derived/codeswitch-$split")
        }
    }
}

Stage 'codeswitch_dev' @('codeswitch_sets', 'a2_train') {
    Decode 'codeswitch_dev' @('--config', $CTL, '--model', $A0, '--split', 'dev', '--manifest', $MIXD) 'reports/raw/asr/mixed-dev-a0'
    Decode 'codeswitch_dev' @('--config', $CTL, '--model', $A1, '--split', 'dev', '--manifest', $MIXD) 'reports/raw/asr/mixed-dev-a1-run002'
    Decode 'codeswitch_dev' @('--config', $CTL, '--model', $A1b, '--split', 'dev', '--manifest', $MIXD) 'reports/raw/asr/mixed-dev-a1-run003'
    Decode 'codeswitch_dev' @('--config', $CTL, '--model', $A2, '--split', 'dev', '--manifest', $MIXD) 'reports/raw/asr/mixed-dev-a2'
}

Stage 'select' @('a2_train') {
    if (!(Test-Path 'reports/asr/DEPLOYMENT_SELECTION.json')) { Run 'select' $pyTrain @('-B', '-m', 'evaluation.asr.select_deployment') }
}

Stage 'export' @('select') {
    $sel = Get-Content 'reports/asr/DEPLOYMENT_SELECTION.json' -Raw -Encoding UTF8 | ConvertFrom-Json
    $ct2 = "models/asr-deploy/$($sel.selected)-ct2-fp16"
    if (!(Test-Path "$ct2/model.bin")) { Run 'export' $py @('-B', '-m', 'training.export_whisper', '--model', $sel.checkpoint, '--output', $ct2, '--quantization', 'float16') }
    if (!(Test-Path 'reports/raw/asr/parity-ct2-dev-100/summary.json')) {
        Run 'export' $py @('-B', '-m', 'evaluation.asr.evaluate_asr', '--manifest', 'data/public/fleurs/pcm16-v1/manifest.jsonl', '--split', 'dev', '--model', $ct2, '--device', 'cpu', '--compute-type', 'int8', '--limit', '100', '--run-id', 'parity-ct2-dev-100')
    }
    Decode 'export' @('--config', $CTL, '--model', $sel.checkpoint, '--split', 'dev', '--limit', '100') 'reports/raw/asr/parity-hf-dev-100'
    if (!(Test-Path 'reports/asr/EXPORT_PARITY.json')) {
        Run 'export' $pyTrain @('-B', '-m', 'evaluation.asr.compare_asr_runs', '--run', 'transformers_bf16=reports/raw/asr/parity-hf-dev-100', '--run', 'ct2_int8_cpu=reports/raw/asr/parity-ct2-dev-100', '--parity', 'transformers_bf16,ct2_int8_cpu', '--output', 'reports/asr/EXPORT_PARITY.json')
    }
    Run 'export' $py @('-B', '-m', 'evaluation.asr.select_deployment', '--record-export', $ct2, 'reports/asr/EXPORT_PARITY.json')
}

Stage 'noisy_test_set' @('noise') {
    if (!(Test-Path $NOISY)) { Run 'noisy_test_set' $pyTrain @('-B', '-m', 'evaluation.asr.make_noisy', '--manifest', 'data/public/fleurs/pcm16-v1/manifest.jsonl', '--noise', 'data/noise/test-demand.wav', '--training-noise', 'data/noise/train-demand.wav', '--output', 'data/noisy-test-001') }
}

Stage 'freeze' @('a2_train', 'select', 'noisy_test_set', 'codeswitch_sets') {
    if (!(Test-Path $FREEZE)) {
        Run 'freeze' $pyTrain @('-B', '-m', 'evaluation.asr.freeze', '--output', $FREEZE,
            '--model', "A0=$A0=auto,hint", '--model', "A1-run002=$A1=auto", '--model', "A1-run003=$A1b=auto", '--model', "A2-run001=$A2=auto",
            '--test-manifest', 'clean=data/public/fleurs/pcm16-v1/manifest.jsonl', '--test-manifest', "noisy=$NOISY", '--test-manifest', "mixed=$MIXT",
            '--selection-note', 'Deployment chosen on dev by configs/selection_rule.json (reports/asr/DEPLOYMENT_SELECTION.json). All listed models are reported on test; none is re-selected on test.')
    }
}

Stage 'heldout_asr' @('freeze') {
    $models = [ordered]@{ 'a0' = @($A0, 'auto'); 'a0-hint' = @($A0, 'hint'); 'a1-run002' = @($A1, 'auto'); 'a1-run003' = @($A1b, 'auto'); 'a2' = @($A2, 'auto') }
    foreach ($name in $models.Keys) {
        $dir, $policy = $models[$name]
        Decode 'heldout_asr' @('--config', $CTL, '--model', $dir, '--split', 'test', '--manifest', $NOISY, '--language-policy', $policy, '--freeze', $FREEZE) "reports/raw/asr/test-noisy-$name"
        if ($policy -eq 'auto') {
            Decode 'heldout_asr' @('--config', $CTL, '--model', $dir, '--split', 'test', '--manifest', $MIXT, '--freeze', $FREEZE) "reports/raw/asr/test-mixed-$name"
        }
    }
}

Stage 'asr_reports' @('heldout_asr', 'codeswitch_dev', 'a0_hint_dev') {
    $jobs = @(
        @('reports/asr/ASR_DEV_COMPARISON.json', @('A0=reports/raw/asr/fleurs-clean-002-a0-dev', 'A0-hint=reports/raw/asr/a0-hint-dev', 'A1-run002=reports/raw/asr/fleurs-clean-002-a1-dev', 'A1-run003=reports/raw/asr/fleurs-clean-003-a1-dev', 'A2=reports/raw/asr/fleurs-a2-001-a1-dev'), 'A0'),
        @('reports/asr/ASR_DEV_A1_VS_A2.json', @('A1-run002=reports/raw/asr/fleurs-clean-002-a1-dev', 'A2=reports/raw/asr/fleurs-a2-001-a1-dev'), 'A1-run002'),
        @('reports/asr/ASR_DEV_MIXED.json', @('A0=reports/raw/asr/mixed-dev-a0', 'A1-run002=reports/raw/asr/mixed-dev-a1-run002', 'A1-run003=reports/raw/asr/mixed-dev-a1-run003', 'A2=reports/raw/asr/mixed-dev-a2'), 'A0'),
        @('reports/asr/ASR_TEST_NOISY.json', @('A0=reports/raw/asr/test-noisy-a0', 'A0-hint=reports/raw/asr/test-noisy-a0-hint', 'A1-run002=reports/raw/asr/test-noisy-a1-run002', 'A1-run003=reports/raw/asr/test-noisy-a1-run003', 'A2=reports/raw/asr/test-noisy-a2'), 'A0'),
        @('reports/asr/ASR_TEST_A1_VS_A2.json', @('A1-run002=reports/raw/asr/test-noisy-a1-run002', 'A2=reports/raw/asr/test-noisy-a2'), 'A1-run002'),
        @('reports/asr/ASR_TEST_MIXED.json', @('A0=reports/raw/asr/test-mixed-a0', 'A1-run002=reports/raw/asr/test-mixed-a1-run002', 'A1-run003=reports/raw/asr/test-mixed-a1-run003', 'A2=reports/raw/asr/test-mixed-a2'), 'A0'))
    foreach ($job in $jobs) {
        if (Test-Path $job[0]) { continue }
        $arguments = @('-B', '-m', 'evaluation.asr.compare_asr_runs', '--output', $job[0], '--reference', $job[2])
        foreach ($run in $job[1]) { $arguments += @('--run', $run) }
        Run 'asr_reports' $pyTrain $arguments
    }
}

Stage 'ollama' @() {
    if ($ollamaJob) {
        if ($ollamaJob.State -eq 'Running') { Log '  waiting for the background Ollama download to finish' }
        Wait-Job $ollamaJob | Out-Null
        $result = Receive-Job $ollamaJob -ErrorAction SilentlyContinue -ErrorVariable jobErrors
        $jobState = $ollamaJob.State
        Remove-Job $ollamaJob
        if ($jobState -ne 'Completed' -or $jobErrors) { throw "background Ollama fetch failed: $jobErrors (see runs\pipeline\ollama_fetch.log)" }
        $ollamaExe = @($result)[-1]
    } else {
        $ollamaExe = @(& $fetchOllama $LlmModel $state)[-1]
    }
    Log "  Ollama ready at $ollamaExe"
    Run 'ollama' $py @('scripts/setup/configure_env.py')
    $reply = Invoke-RestMethod -Uri 'http://127.0.0.1:11434/api/chat' -Method Post -ContentType 'application/json' -TimeoutSec 300 -ErrorAction Stop `
        -Body (@{ model = $LlmModel; stream = $false; messages = @(@{ role = 'user'; content = 'Reply with the single word: ready' }) } | ConvertTo-Json -Depth 4)
    Log "  Ollama smoke reply: $($reply.message.content)"
}

Stage 'retrieval_test' @() {
    if (!(Test-Path 'reports/rag/RETRIEVAL_TEST_RESULT.json')) {
        Run 'retrieval_test' $py @('-B', '-m', 'evaluation.rag.evaluate_retrieval', '--questions', 'knowledge/questions.test.jsonl', '--output', 'reports/rag/RETRIEVAL_TEST_RESULT.json')
    }
}

Stage 'rag_dev' @('ollama') {
    if (!(Test-Path 'reports/raw/rag/rag-dev-ollama-001/run.json')) { Invoke-Logged 'rag_dev' $py @('-B', '-m', 'evaluation.rag.evaluate_answers', '--questions', 'knowledge/questions.dev.jsonl', '--output', 'reports/raw/rag/rag-dev-ollama-001', '--seed', '42') | Out-Null }
    if (!(Test-Path 'reports/rag/RAG_DEV_AUTO.json')) { Run 'rag_dev' $py @('-B', '-m', 'evaluation.rag.rag_auto_score', '--answers', 'reports/raw/rag/rag-dev-ollama-001', '--questions', 'knowledge/questions.dev.jsonl', '--output', 'reports/rag/RAG_DEV_AUTO.json') }
}

Stage 'rag_test' @('ollama', 'rag_dev') {
    if (!(Test-Path 'reports/raw/rag/rag-test-ollama-001/run.json')) { Invoke-Logged 'rag_test' $py @('-B', '-m', 'evaluation.rag.evaluate_answers', '--questions', 'knowledge/questions.test.jsonl', '--output', 'reports/raw/rag/rag-test-ollama-001', '--seed', '42') | Out-Null }
    if (!(Test-Path 'reports/rag/RAG_TEST_AUTO.json')) { Run 'rag_test' $py @('-B', '-m', 'evaluation.rag.rag_auto_score', '--answers', 'reports/raw/rag/rag-test-ollama-001', '--questions', 'knowledge/questions.test.jsonl', '--output', 'reports/rag/RAG_TEST_AUTO.json') }
}

Stage 'scenarios' @('ollama') {
    if (!(Test-Path 'reports/rag/MULTITURN_SCENARIOS.json')) { Run 'scenarios' $py @('-B', '-m', 'evaluation.rag.run_scenarios', '--output', 'reports/rag/MULTITURN_SCENARIOS.json') }
}

Stage 'tts_clarity' @('export') {
    $deployed = (Get-Content 'models/asr-deploy/DEPLOYED.json' -Raw -Encoding UTF8 | ConvertFrom-Json).ct2_directory
    if (!(Test-Path 'reports/tts/TTS_INTELLIGIBILITY.json')) {
        Run 'tts_clarity' $py @('-B', '-m', 'evaluation.tts.tts_intelligibility', '--model', "deployed=$deployed", '--model', 'pretrained=models/asr-small/536b0662742c02347bc0e980a01041f333bce120', '--output', 'reports/tts/TTS_INTELLIGIBILITY.json')
    }
}

Stage 'e2e' @('ollama', 'export') {
    if (!(Test-Path 'reports/raw/e2e/e2e-test-001/summary.json')) {
        if (Test-Path 'reports/raw/e2e/e2e-test-001') { Rename-Item 'reports/raw/e2e/e2e-test-001' ('e2e-test-001.incomplete-' + (Get-Date -Format 'yyyyMMddHHmmss')) }
        Run 'e2e' $py @('-B', '-m', 'evaluation.latency.e2e_benchmark', '--questions', 'knowledge/questions.test.jsonl', '--output', 'reports/raw/e2e/e2e-test-001')
    }
}

# The results report is rebuilt on every run so it picks up stages completed later.
Remove-Item -LiteralPath (Join-Path $state 'results.done') -ErrorAction SilentlyContinue
Stage 'results' @() { Run 'results' $py @('-B', 'scripts/reporting/build_results_report.py') }

Log "=== finished. Failed stages: $(@($failed.Keys) -join ', ') ==="
Log 'Next: python -m dl_voice_agent.voice console  (see docs/DEMO.md)'
