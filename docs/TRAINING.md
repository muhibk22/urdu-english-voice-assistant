# Training

Every fine-tuned model starts from the original multilingual `openai/whisper-small` weights at revision `973afd24965f72e36ca33b3055d56a652f456b4d`. None continues from another run. Training runs in `.venv-train` on the GPU.

## Shared settings

| Setting | Value |
|---|---|
| Trainer | Transformers `Seq2SeqTrainer`, task `transcribe`, language prefix per example (`ur` or `en`) |
| Optimizer | Adafactor, learning rate 1e-5, 10 warmup updates, linear decay |
| Precision and memory | BF16 autocast with FP32 weights, gradient checkpointing |
| Batch | 1 with gradient accumulation 8 (588 updates per epoch) |
| Seed | 42 |
| Checkpoint selection | Lowest normalized development WER, early stopping with patience 3 |
| Test data | Never passed to the trainer |

## Runs

| Run | Config | Training audio | Budget | Dev eval every | Selected step | Dev WER |
|---|---|---|---|---|---|---:|
| A0 | none | none | none | none | none | 55.00% |
| A1 run 001 | `fleurs-a1-run-001.json` | clean | 500 | 50 | interrupted before the first checkpoint | none |
| A1 run 002 | `fleurs-a1-run-002.json` | clean | 500 (0.85 epoch) | 50 | 350 | 18.43% |
| A1 run 003 | `fleurs-a1-run-003.json` | clean | 1,764 (3 epochs) | 294 | 1,176 | **17.78%** |
| A2 run 001 | `fleurs-a2-run-001.json` | augmented | 500 (0.85 epoch) | 50 | 350 | 18.98% |

Run 002 is the matched clean control for A2: the two runs differ only in training audio. In run 003, development loss reached its minimum at step 588 and then rose while training loss kept falling. On the four models it compares, [reports/asr/FLEURS_FINAL_CHECKPOINT_DEV.md](../reports/asr/FLEURS_FINAL_CHECKPOINT_DEV.md) shows a trade-off between Urdu and English: no checkpoint is best for both languages.

Each config pins the SHA-256 of its training manifest, so a changed dataset is refused. Treat the configs of completed runs as read-only: each run's `runs/<run-id>/status.json` stores the config hash, and resume checks it.

## Running a training job

```powershell
.\.venv-train\Scripts\python.exe scripts\setup\verify_cuda_training.py
.\.venv-train\Scripts\python.exe -u -m training.run_fleurs_clean --config configs/fleurs-a1-run-003.json --run-id <new-run-id>
```

`run_fleurs_clean` runs four stages in order, stopping at the first failure:

1. Score the pretrained model on dev. `--baseline-from <dir>` reuses an earlier baseline instead.
2. Fine-tune.
3. Score the selected checkpoint on dev.
4. Write the comparison.

| Output | Contents |
|---|---|
| `runs/<run-id>/status.json` | Current stage, config hash, errors |
| `checkpoints/<output>/` | `training_events.jsonl`, `progress.json`, Trainer checkpoints, `selected/` |
| `reports/raw/asr/<run-id>-a0-dev/`, `-a1-dev/` | Predictions for each clip (git-ignored) |
| `reports/<report_directory>/` | `FLEURS_BASELINE_DEV.json`, `FLEURS_CLEAN_DEV_COMPARISON.json`, `FLEURS_CLEAN_RUN.md` |

Run IDs and output folders are exclusive: an existing run is never overwritten. To repeat an experiment, use a new run ID and a copied config with a new `output` and `report_directory`.

A non-finite loss or gradient norm stops training. Checkpoints are saved only after the development evaluation that goes with them.

## Pause and resume

To pause, use `scripts/experiments/pause_whisper_checkpoint.ps1 -Config <config> -RunId <run-id> -CheckpointStep <step> -ProcessIdList <pids>`. It waits until the Trainer has saved the requested checkpoint, then stops only that run's verified process chain. `training.verify_pause` then checks the checkpoint on CPU: file hashes, optimizer, scheduler and RNG state, and model tensors.

```powershell
.\.venv-train\Scripts\python.exe -u -m training.run_fleurs_clean --config <same config> --run-id <same run-id> --resume
```

Resume refuses to continue if the config, the checkpoint hashes or the baseline have changed. It restores the optimizer, scheduler, RNG, data position and early-stopping state. The step budget is a total, not additional steps.

## Analysis plots

```powershell
.\.venv\Scripts\python.exe -m evaluation.asr.analyze_whisper_run --run-id fleurs-clean-002
python scripts\reporting\plot_whisper_analysis.py --run-id fleurs-clean-002
```

Run the plot script in an environment built from `requirements/analysis.lock.txt`. The outputs go to `reports/<run-id>/`.

## Export for the application

The deployed checkpoint is chosen on development data by the rule in `configs/selection_rule.json`, which was registered before A2 training. That rule chose A1 run 003. The `select` and `export` stages of `scripts/run_pipeline.ps1` then do three things:

1. Convert the checkpoint to CTranslate2 (`training.export_whisper`).
2. Compare the CPU INT8 export with the Transformers model on the first 100 dev clips: WER 30.92% vs 29.96%, a difference of +0.96 pp.
3. Write `models/asr-deploy/DEPLOYED.json`, which the application loads by default.

## Smoke checks

- `training.smoke_train` trains a tiny random Whisper for a few steps and reloads the checkpoint. It tests the training mechanics only.
- `tests_training/` covers augmentation, FLEURS validation and checkpoint resume.
