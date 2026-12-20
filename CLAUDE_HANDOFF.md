# Instructions for Claude on the laptop

Help me run my private Awaaz semester ASR experiment on this Windows laptop tonight. Work in the newly extracted Awaaz-Laptop-Final directory. Use PowerShell. Execute the steps, show live progress, and tell me what completed and what failed. If you cannot keep a terminal running, give me the exact launch command to run myself. Do not fabricate results.

## Boundaries and resume safety

- These are private volunteer voice recordings. Process them locally. Never send audio, transcripts, predictions, identifiers, credentials, or logs to an online service. Do not upload the ZIP to a chatbot or repository. Read only code and aggregate counts for troubleshooting. Do not print references, hypotheses, or tokens. Public dependency and model downloads are expected.
- My RTX 4070 desktop separately runs A3/A4 full Small, A5, A7 and optional experiments. This laptop is assigned Medium LoRA only. Do not run any Small jobs or A7 on this laptop. Do not request Cloudflare credentials. The 519 held-out Awaaz recordings are separate in data/local/held-out-test-v1. Keep them out of training, development, augmentation and model selection. Only the automated final evaluation may transcribe them, after checkpoint selection is frozen. Never download or evaluate FLEURS test.
- Use a fresh short path such as C:\AwaazLocal. Do not overlay this ZIP on an existing working run. If an older package has already started, preserve that run in its original folder and check with me before starting a second queue. Do not edit the runner or change epoch count on resume. Check for an existing training process before launching.
- If prompted for time, use the remaining overnight window. Default to eight hours of runner time and three epochs per stage. The clock begins after environment setup. Downloads within the runner consume that time. A long download or checkpoint can overrun the cutoff. Keep the laptop plugged in, lid open, and ventilated. No shutdown or reboot.

## Preflight

1. Open PowerShell in the extracted folder containing Laptop.ps1. Read the launcher and NightCommon.ps1. Confirm 64-bit Python 3.11 with py -3.11 --version, an NVIDIA GPU with nvidia-smi and adequate free disk with Get-PSDrive C. Allow at least 25 GB free for the virtual environment, model, public files and checkpoints. Confirm the actual GPU model, available memory and BF16 CUDA support. No CPU fallback. Do not change GPU drivers or system policies automatically.
2. Run Get-FileHash .\data\local\overnight-v1\manifest.json -Algorithm SHA256. Expect b3b7855395617165d9f91322cfcdf2af32177ceee213cbec4dfdc938dc74e2ba. Using aggregate counts only, verify train 2500 (1257 mixed, 628 English, 615 Urdu) and dev 478 (240 mixed, 120 English, 118 Urdu). The immutable input includes 1516 bulk-approved train and 307 bulk-approved dev recordings. Preserve their review_method tags. No re-splitting, no new examples and no transcript edits.
3. Run the preflight once. It verifies separate test hashes without decoding audio. It installs the isolated training dependencies and downloads and checks the pinned Medium weights. FLEURS should be absent at this point.

~~~powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\Laptop.ps1 -CheckOnly
~~~

Verify PyTorch 2.8.0+cu128, Transformers 4.57.1, CUDA enabled and the pinned openai/whisper-medium revision abdf7c39ab9d0397620ccaea8974cc764cd0953e. The model.safetensors SHA-256 must be 62f73550fa6db24b0c6f6c5962bd0dae80fa644e93cde9cd9c3792971b47fd28. If the installer uses the fallback requirements, record the versions. Keep authentication and TLS verification intact.

## Start and monitor

~~~powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\Laptop.ps1 -Hours 8 -Epochs 3 -EvalBatch 2
~~~

Only one launcher at a time. Keep it running in a visible terminal. First A5, then F6, then A6. Give priority to finishing A5 even if F6 or A6 cannot finish tonight.

- A5 adapts the original multilingual Whisper Medium to accepted Awaaz training speech. Evaluate the original model first at step zero, then score the entire Awaaz dev split every half epoch. No FLEURS dependency for A5.
- F6 is a separate intermediate model starting again from original Medium. Only when the queue reaches F6, training/night_public.py automatically fetches google/fleurs at revision 70bb2e84b976b7e960aa89f1c648e09c59f894dd, Urdu Pakistan and US English, train and dev only. Preserve the upstream attribution and CC BY 4.0 license. The helper checks eight file hashes, converts to mono 16 kHz PCM16, excludes overlength and duplicate clips, and checks the desktop manifest hash. Expect 4699 train and 660 dev. Never run the generic all-split downloader directly. The expected SHA-256 of the generated data/local/overnight-v1/fleurs.json is 195125dc140a92b2bea2401a541ee14d41dda1696c682fd9981be693463ee6d9. If public downloads fail after A5, keep its outputs, stop the launcher, then retry the public preparation independently after connectivity is back.
- A6 continues the best completed F6 adapter with a fresh optimizer on exactly the same Awaaz data as A5. Never substitute A5 or random weights for missing F6. Do not start F6 or A6 if A5 needs troubleshooting. The runner may continue independent stages after a failure, so inspect error JSONs.
- Preserve seed 42, LoRA rank 16, alpha 32, attention query and value projections, BF16 backbone and FP32 adapters, AdamW peak learning rate 0.0001, batch 1 with accumulation 8, automatic language detection and greedy decoding. Local selection uses mixed WER then macro WER then earlier step. F6 uses pooled public development WER. No forced language. Compare each local result with its step zero baseline and distinguish bulk versus individual review. Do not interpret script variants as conclusive semantic errors.

## Recovery and handoff

For an interrupted FLEURS download, only when the main launcher is stopped and A5 is complete, run from the same directory:

~~~powershell
& .\.venv-train\Scripts\python.exe -u -m training.night_public
~~~

Re-run the same Laptop.ps1 command to resume. If CUDA runs out of memory, close unrelated GPU apps and retry with -EvalBatch 1. Do not silently change LoRA settings or the training batch. If training itself still fails, report the failure. Never delete valid checkpoint files or bypass a mismatched hash.

Check runs\awaaz-night\laptop\results.md, checkpoints.csv, launch.json, per-stage config.json, best.json and done.json, plus any error JSON. Valid recoveries have a matching step JSON and .pt file. The latest two and best checkpoints are retained. Validation blocks are cached every 16 clips. For a graceful stop, create an empty file named STOP in runs\awaaz-night\laptop and wait for the process to exit. Remove only your own STOP marker before resuming. Ctrl+C preserves the last complete save.

Tomorrow, summarize completed stages, selected steps, latest saved steps, baseline and best mixed/Urdu/English/overall WER, CER, training time, and failures. Report percentages in results.md and multiply raw CSV fractions by 100 only once. Keep public F6 metrics separate. Mark unfinished experiments partial. Preserve all weights locally. Return runs\awaaz-night\laptop-summary.zip to me privately for desktop comparison. The summary contains no model weights. If a best model is needed, separately copy its retained .pt, matching step JSON, config.json and best.json through a private transfer. Never invent missing scores. Follow the final evaluation rules below.

## Automatic final evaluation and tomorrow's handoff

Use the updated Laptop.ps1 with NightCommon.ps1 and training/night_final.py. Launching training.overnight directly skips the final stage. The private test directory is data/local/held-out-test-v1 with its own manifest.json and audio/ folder. Its SHA-256 manifest fingerprint is 561afab2ec96b648606fe2bc2cceeeacf14d1c79b5521e27a58bfd473d0cddd1. It contains 254 mixed, 135 English and 130 Urdu clips. No public test split is required.

When the training queue finishes or exhausts its hours, the launcher automatically freezes each fully completed local run's best dev checkpoint in test-selection.json before decoding test audio. If one stage failed, inspect the error log even if completed stages produced scores. Only A5 and A6 qualify on this laptop. F6 is an intermediate public checkpoint. A partial run must finish or early-stop on development data before it qualifies. Never use test feedback to choose a checkpoint, alter a training recipe, decide which stage runs next or tune recognition. Do not pool the duplicate A5 across machines.

The hours setting limits training. Final scoring runs afterward and needs additional time. Leave it running if possible. A manual stop suspends work. Resume an interrupted training queue with the original command. When training is already finished, only to complete missing test blocks, clear your own STOP marker first and run:

~~~powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\Laptop.ps1 -TestOnly
~~~

It validates checkpoint and manifest identity, reuses 16-clip blocks and skips previously scored checkpoints. Never delete a frozen selection, cached result or private prediction to force another test. If any hash differs, stop and report the discrepancy. If using the previous LocalOnly package with an active run, do not launch a second job. After pausing it, verify training/overnight.py is byte-identical to the new package. With a match, add just the held-out directory, training/night_final.py, Laptop.ps1, NightCommon.ps1, CLAUDE_HANDOFF.md and training/night_compare.py to the old working directory. Preserve the original training code, run directory, environment and models. If uncertain, keep the original intact.

Check runs\awaaz-night\laptop\test-results.md and test-results.csv. Each scored run must have 519 predictions, its own test-result.json and the same step and SHA-256 as best.json and test-selection.json. Report mixed, Urdu, English, macro and pooled WER and CER separately from development results. CSV values are fractions. Include approval-method breakdowns and limitations. Preserve the private test prediction cache locally. Transfer only the automatically updated laptop-summary.zip via a private channel for comparison. Do not include audio, references or prediction text in messages.

