# Status

Updated 21 December 2026.

## Local speech study

[Five completed desktop experiments](../reports/SELF_COLLECTED_RESULTS.md) used 3,497 accepted recordings from 42 registered speaker IDs. The public benchmark below predates these runs.

## Proposal modules

| Module | Implementation | Evidence | Status |
|---|---|---|---|
| Speech data preparation and augmentation | `training/prepare_fleurs.py`, `prepare_data.py`, `augment.py`, `evaluation/asr/make_noisy.py`, `derived_sets.py` | `reports/data/`, `tests_training/` | Done |
| Voice activity detection | Silero VAD in `dl_voice_agent/voice.py` (settings `DL_VAD_*`) | Live sessions in `data/sessions/` | Done |
| Multilingual speech recognition | `dl_voice_agent/speech.py` (faster-whisper) | `reports/asr/ASR_TEST_NOISY.json` | Done |
| Speech recognition fine-tuning | `training/train_whisper.py`, `run_fleurs_clean.py`, `export_whisper.py` | `reports/fleurs-*/`, `reports/asr/` | Done |
| Education knowledge base | `knowledge/` | `knowledge/review.jsonl` | Done; 6 passages need a manual recheck |
| Retrieval-augmented generation | `dl_voice_agent/retrieval.py`, `dialogue.py` | `reports/rag/` | Done; human ratings pending |
| Context-aware response generation | `dl_voice_agent/dialogue.py`, `providers.py` | `reports/rag/MULTITURN_SCENARIOS.json` | Done |
| Neural text-to-speech | Piper and ElevenLabs adapters in `dl_voice_agent/speech.py` | `reports/tts/TTS_INTELLIGIBILITY.json` | Done; listener ratings pending |
| Real-time voice interaction | `dl_voice_agent/voice.py` (LiveKit), `webui.py` | Live sessions | Done; live latency report pending |
| Model testing and evaluation | `evaluation/`, `scripts/run_pipeline.ps1` | `reports/FINAL_RESULTS.md` | Done for automatic measures |

All 21 stages of `scripts/run_pipeline.ps1` completed on 8 December 2026. Both test suites pass: 33 app tests and 10 training tests.

## Remaining work

These items need people and cannot be automated.

| Task | Why it matters | Done when |
|---|---|---|
| Live microphone sessions | The proposal requires real-time conversation; live latency needs a speaker. Five sessions are logged so far, with 23 warm successful turns. | `reports/latency/LIVE_LATENCY.json` covers at least 60 warm turns; demo rehearsed ([DEMO](DEMO.md)) |
| Blind ratings of RAG answers by both members | Human reference for relevance and factuality; the automatic scores are proxies | `evaluation.rag.score_answers` report on `reports/raw/rag/rag-test-ollama-001/blind_ratings.csv` (100 rows, currently blank) |
| Recheck 2 unconfirmed and 4 partially confirmed Manchester passages | The automated cross-check could not reach those pages | `knowledge/review.jsonl` updated. If any passage changes, rebuild the index and rerun the retrieval and RAG stages |
| TTS listener ratings (optional, 3–5 listeners) | A human clarity score alongside the ASR round-trip proxy | `evaluation.tts.score_tts` report on `reports/raw/tts/tts-stimuli-001/listener_ratings.csv` |
| Spontaneous speech evaluation | The self-collected corpus uses read prompts | Independent speakers, verified references and consistent decoding |
| Final report and slides | Submission | Draft in [SEMESTER_REPORT_DRAFT.md](SEMESTER_REPORT_DRAFT.md), filled from `reports/FINAL_RESULTS.md` |

## Limitations to report

- FLEURS is read speech, and its English is US-accented; it does not represent Pakistani-accented conversational English.
- The original FLEURS switching test was synthetic. The self-collected study includes 1,751 human-read bilingual clips, including 254 held out for testing.
- FLEURS has no speaker IDs, so the bootstrap intervals are optimistic.
- Much of the Urdu improvement is script and language-ID correction. The forced-language A0 control (43.3% Urdu test WER) separates this from the remaining gain.
- Augmentation (A2) did not improve on its matched clean control. On dev it was slightly worse, and the confidence interval excludes zero.
- RAG measures are automatic proxies until the human ratings are in. On held-out data, unsupported questions were declined correctly 66.7% of the time.
- The pipeline latency figure ends when reply synthesis finishes; it does not measure audio playback.
