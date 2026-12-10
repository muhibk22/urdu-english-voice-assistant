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

## 11 December 2026: live call in the web UI

- Replaced push-to-talk with a hands-free call over a WebSocket (`dl_voice_agent/call.py`): Silero VAD ends each turn, Whisper starts during the end-of-speech pause, the LLM reply is streamed and spoken sentence by sentence, and user speech interrupts the reply.
- The web UI loads and warms every model at start-up and keeps the Ollama model loaded (`DL_OLLAMA_KEEP_ALIVE`).
- `TextProvider.stream()` sends the same model settings as `generate()` with streaming on; `generate()`, `Dialogue.answer()` and the evaluations are unchanged.
- Informal check, not the pending live-microphone latency report: a scripted caller streamed Piper-synthesised questions in real time to the WebSocket (RTX 4070, Ollama `qwen2.5:7b`, Piper, warm models). From the end of the question audio to the first reply audio received: 0.95, 1.05, 1.58 and 1.00 s, including the 0.55 s end-of-speech pause. The previous one-shot request took 1.28 to 1.99 s on the same machine, counted from the Stop click. Talking over a reply stopped it 0.35 s later. No human speech or acoustic echo was involved.
- A first run by hand with Gemini (`gemini-3.5-flash-lite`) and ElevenLabs `eleven_v3` was slow and could not be interrupted. Gemini's first text took 1.2 to 12.5 s in that run and 1.3 to 19.9 s in six later requests with the same RAG prompt (setting the minimal thinking level did not help), and the short replies arrived in one or two pieces, so streaming could not start speech earlier. ElevenLabs took about 2 to 5 s per sentence before any audio. Changes:
  - barge-in now counts speech at its own Silero probability (`DL_BARGE_IN_ACTIVATION`, 0.35), allowing dips of up to 0.2 s, because browser echo cancellation turns the user's voice down while the reply plays; the page lowers the reply's volume as soon as the server hears the user
  - LLM, TTS and ASR requests run on the web UI's own thread pool, so stalled cloud requests cannot delay Silero's inference steps
  - a cancelled reply settles history at once, so the next question no longer waits for the abandoned LLM request
  - ElevenLabs uses its streaming endpoint, the next sentence is synthesised while the current one plays, and an optional faster model can be used for English (`DL_ELEVENLABS_FAST_MODEL`)
- Informal checks after these changes, with the same scripted caller (no real microphone, speakers or echo):
  - with Ollama and Piper, end of question audio to first reply audio was 1.00, 1.22, 8.55 and 1.24 s. In the 8.55 s turn (Urdu) the model's first sentence ended 6.1 s into the reply; typed Urdu questions gave first audio after 0.70 to 1.41 s
  - with the LLM delayed by 6 s and every TTS sentence by 2.5 s to imitate the cloud providers, talking over a playing reply stopped it after 0.40 s and over a reply still being generated after 0.33 s. The next reply started 10.4 s after the user stopped, down from 13.2 s, of which 8.5 s was the added delay. A 32 s reply had no silent gaps between sentences
  - ElevenLabs streaming was not measured: the account's quota was used up
- The lower threshold caused false interruptions from background noise in use by hand. Barge-in now confirms with Whisper: after 0.4 s of speech over a reply (Silero probability 0.5, dips up to 0.25 s), the heard audio with a 0.26 s lead-in is transcribed, and the reply stops only if it holds at least one word that is not mostly the reply's own words (echo). A failed check is repeated after each further 0.6 s of sound. The page turns the reply down after 0.15 s of speech and back up if the check fails. Echo is recognised two ways: the transcript is mostly the reply's own words, or the clip's 10 ms loudness envelope correlates at 0.75 or more with the reply audio playing at that moment (searched 1 s either side of the expected position).
- Informal check with the scripted caller (Ollama, Piper, no real microphone): during a playing reply, 0.6 s of loud white noise, six clicks, a cough-like burst, and 2 s of the reply's own audio at half and at full volume (lined up with what was playing, with no echo cancellation) did not interrupt it, in two runs. Spoken "Wait, how many UCAS choices can I make?" interrupted it 1.04 and 1.11 s after it began (previously 0.35 s without the check). Unrelated speech scored up to 0.67 on the loudness match, so the margin below 0.75 is small; a missed check is repeated after 0.6 s more speech.
