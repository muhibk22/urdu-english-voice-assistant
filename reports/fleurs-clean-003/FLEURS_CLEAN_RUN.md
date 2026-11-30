# Whisper baseline and clean fine tuning

Updated Asia Karachi: 2026-12-01T00:12:00+05:00

Current stage: complete

Run config: `configs/fleurs-a1-run-003.json`

The 660-clip development split is used for baseline scoring and checkpoint selection. The 946-clip test split remains reserved for the final controlled comparison.

Both evaluations use the pinned Transformers backend, greedy automatic-language transcription, the run-configured autocast precision, attention masks and the same normalization. Raw predictions stay under ignored reports/raw.

| Development group | A0 normalized WER | A0 normalized CER | A1 normalized WER | A1 normalized CER |
| --- | --- | --- | --- | --- |
| overall | 55.00% | 38.51% | 17.78% | 6.32% |
| language_group:ur | 112.36% | 91.72% | 29.61% | 10.60% |
| language_group:en | 7.44% | 3.17% | 7.98% | 3.48% |

These are development results, not final test results. No code-switched speech is included in this public dataset.

Job state: `runs/fleurs-clean-003/status.json`

Training checkpoint/progress locations are taken from the run config. See training_events.jsonl, progress.json and Trainer checkpoints in that output directory.

Published FLEURS splits are preserved. Per-clip speaker IDs are unavailable; independent local train/development speaker separation is not claimed.
