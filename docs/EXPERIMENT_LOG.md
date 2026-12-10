# Experiment log

Dated record of the work. Times are Asia/Karachi (UTC+5). Results are in `reports/`.

## 25 November 2026: foundations

- Created a separate project with its own Python 3.11 environment, configuration and data folders.
- Built the ASR scorer. It saves the prediction for each clip, edit counts, timings and provenance (model hash, manifest hash, package versions). A two-clip smoke test (English fixture plus silence) verified the scoring path (`reports/checks/ASR_SMOKE_RESULT.json`).
- Built the application: Silero VAD, faster-whisper, E5 retrieval, bounded history, configurable LLM provider, Piper TTS, LiveKit voice session with barge-in, and per-turn telemetry.
- Wrote 28 source-checked passages for six programmes plus UCAS guidance, with 30 development questions. On dev, retrieval Recall@3 was 0.875 over the 24 answerable questions. All 6 unsupported questions still retrieved passages, so retrieval similarity alone cannot decide whether a question is answerable.
- Added the training workflow (pilot recording, speaker-grouped split, training-only augmentation, Whisper fine-tuning, export) and a tiny-model smoke run (`reports/checks/TRAINING_SMOKE_RESULT.json`).
- Rendered 30 TTS stimuli for listening tests.

## 30 November 2026: data and first fine-tuning

- Downloaded FLEURS `ur_pk` and `en_us` (6,318 clips, all checksum-verified) and audited the structure (`reports/data/FLEURS_DATASET_SUMMARY.json`).
- Converted all clips to PCM16 and froze a manifest of 6,305 eligible clips: 4,699 train, 660 dev, 946 test, 18.79 h. Thirteen clips over 30 s were excluded (`reports/data/FLEURS_PREPARATION_SUMMARY.json`).
- Installed CUDA PyTorch in `.venv-train` and verified BF16 training on the RTX 4070 (`reports/checks/WHISPER_CUDA_ENVIRONMENT.json`). Only about 4 GB of VRAM was free at the time, so the runs use Adafactor, BF16 autocast and gradient checkpointing.
- Pretrained baseline on dev: 55.00% WER. The model wrote 196 of the 267 Urdu clips mainly in Devanagari.
- Run 001 was interrupted during its first dev evaluation, before any checkpoint was saved. Added a checkpoint-verified pause and resume workflow.
- **Run 002** finished at 17:46: 500 updates, best checkpoint at step 350, dev WER 18.43%. Analysis and curves are in `reports/fleurs-clean-002/`.
- Prepared run 003 with a three-epoch budget and a separate report directory, so run 002's outputs could not be overwritten.

## 1 December 2026

- **Run 003** finished at 00:12: 1,764 updates, best checkpoint at step 1,176, dev WER 17.78%. Development loss was lowest at step 588 and rose after that.

## 6 December 2026: comparison and augmentation fixes

- Compared runs 002 and 003 on the same dev clips. Run 003 made 169 fewer Urdu word edits and 70 more English word edits.
- Scored both final checkpoints (steps 500 and 1,764). No checkpoint was best in both languages (`reports/asr/FLEURS_FINAL_CHECKPOINT_DEV.md`).
- Augmentation fix: time stretch is now clamped so that no clip exceeds 30 s. Preparation was verified on all 4,699 training clips.
- Noisy variants of FLEURS test clips now pass the shared manifest validator.

## 7 December 2026: remaining experiment code

- Added the DEMAND noise fetch, with training and test environments kept apart.
- Added the A2 config generator, which refuses any difference from run 002 other than the training audio.
- Added the pre-registered selection rule, the freeze record, synthetic code-switched sets and paired-bootstrap comparisons.
- Added the local Ollama LLM, RAG vs no-RAG collection and automatic scoring, held-out questions, multi-turn scenarios, the TTS round-trip clarity check and the end-to-end benchmark.
- Added `scripts/run_pipeline.ps1`, which runs everything as resumable stages.

## 8 December 2026: full pipeline run

The pipeline started at 02:07 and finished at 14:29, with all 21 stages complete.

- **A2** finished at 04:51: best checkpoint at step 350, dev WER 18.98%.
- **Deployment selection** chose A1 run 003 by the pre-registered rule. It was exported to CTranslate2; the CPU INT8 export is within +0.96 pp WER of the Transformers model.
- **Freeze record** written at 05:40, before any test decode. Held-out decoding finished at 09:54.
- **Held-out ASR**: overall WER A0 45.49%, A1 run 003 15.60%, A2 16.79%. A2 vs run 002: +0.21 pp, 95% CI [−0.12, +0.58].
- **Held-out RAG** (50 questions): fact recall 41.43% → 70.00%; correct "unknown" 33.33% → 66.67%.
- **Pipeline latency**: p50 5.19 s from end of input to synthesised reply.
- First live voice sessions.

## 8–10 December 2026: application

- Added a local web UI with text and push-to-talk turns, RAG / no-RAG / retrieve-only modes, citations and timings.
- Added an optional ElevenLabs TTS provider.
- Ran further live sessions.

## 10 December 2026: repository cleanup

- Removed the legacy material: the inherited baseline package, reference documents and the scraped website copy.
- Grouped reports and scripts by area, split `evaluation/` into `asr`, `rag`, `tts` and `latency`, and moved the shared path helpers into `common/`.
- Rewrote the documentation.
- No experiment settings, prompts, configs of completed runs or result values were changed. Rebuilding `reports/FINAL_RESULTS.md` gives the same content as before.
- Paths and code hashes recorded inside earlier provenance files (for example `FINAL_FREEZE.json` and the FLEURS preparation summary) refer to the layout before this cleanup.
