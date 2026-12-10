# Evaluation

`scripts/run_pipeline.ps1` produces every reported result. `scripts/reporting/build_results_report.py` then collects them into [reports/FINAL_RESULTS.md](../reports/FINAL_RESULTS.md). That file is generated from the saved JSON files; nothing in it is typed by hand.

## Running the pipeline

```powershell
powershell -ExecutionPolicy Bypass -File scripts\run_pipeline.ps1
powershell -ExecutionPolicy Bypass -File scripts\run_pipeline.ps1 -Only rag_test,results
```

- Each stage writes `runs/pipeline/<stage>.done` when it succeeds and a log to `runs/pipeline/<stage>.log`.
- When you run the script again, completed stages are skipped.
- If a stage fails, the stages that depend on it are skipped; independent stages still run.
- A full run took about 12.5 hours on an RTX 4070, and finished on 8 December 2026.

| Stage | Produces |
|---|---|
| `tests` | Both unit-test suites |
| `noise` | DEMAND training and test noise with provenance |
| `a2_data`, `a2_train` | Augmented training set, A2 run, `reports/fleurs-a2-001/` |
| `a0_hint_dev` | Pretrained model with the language forced, dev |
| `codeswitch_sets`, `codeswitch_dev` | Synthetic switched sets and their dev decodes |
| `select`, `export` | `reports/asr/DEPLOYMENT_SELECTION.json`, CT2 export, `reports/asr/EXPORT_PARITY.json` |
| `noisy_test_set`, `freeze` | Noisy test variants, `reports/asr/FINAL_FREEZE.json` |
| `heldout_asr`, `asr_reports` | Test decodes, `reports/asr/ASR_*.json` |
| `ollama` | Local LLM and `.env` |
| `retrieval_test`, `rag_dev`, `rag_test` | `reports/rag/RETRIEVAL_TEST_RESULT.json`, `RAG_DEV_AUTO.json`, `RAG_TEST_AUTO.json` |
| `scenarios` | `reports/rag/MULTITURN_SCENARIOS.json` |
| `tts_clarity` | `reports/tts/TTS_INTELLIGIBILITY.json` |
| `e2e` | `reports/raw/e2e/e2e-test-001/summary.json` |
| `results` | `reports/FINAL_RESULTS.md` |

## Held-out protocol

1. The deployment rule was registered in `configs/selection_rule.json` before A2 training: lowest pooled dev WER.
2. Before any test decode, `evaluation.asr.freeze` wrote `reports/asr/FINAL_FREEZE.json`. It records the hash of every model's weights, the decoding settings, the normalization version and the test manifests.
3. The decoder refuses test decoding unless the model's weights hash, language policy and test manifest are all listed in the freeze record.
4. Every frozen model is reported on test. None is re-selected using test results.

Raw output paths written inside the freeze record and older raw files date from before the repository was reorganised. Read them as historical. The current file locations are listed in [reports/README.md](../reports/README.md).

## Speech recognition

- **Decoding.** Transformers backend for every model, greedy, automatic language detection. A0 is also decoded with the language forced, as a control.
- **Normalization** `nfc-ascii-lower-punctuation-space-yeh-kaf-digits-v1`:
  - NFC, then lower-case Latin text
  - punctuation becomes a space
  - Arabic yeh and kaf map to their Urdu forms, and digits are unified
  - CER counts spaces
- **Metrics.** Corpus WER and CER by language and condition. A paired bootstrap gives a 95% interval for each difference, resampling a clean clip together with its noisy variants. There are no speaker IDs, so the intervals are optimistic.
- **Conditions.** Clean test; DEMAND noise at 20, 10 and 5 dB, using noise environments never seen in training; synthetic Urdu+English switched clips.

Code: `evaluation/asr/`. Key entry points are `evaluate_whisper_transformers`, `evaluate_asr` (faster-whisper / CT2), `compare_asr_runs`, `freeze` and `select_deployment`.

## Retrieval and answers

- **Retrieval** (`evaluation.rag.evaluate_retrieval`): Recall@3 and MRR on answerable questions, plus how often unsupported questions still return evidence.
- **RAG vs no RAG** (`evaluation.rag.evaluate_answers`, then `rag_auto_score`):
  - The model, temperature (0), seed, history and common rules are identical; only the evidence message differs.
  - Condition order is randomised for each question.
  - Automatic measures: expected-fact recall, correct "unknown" on unsupported questions, over-abstention, numbers not found in the question or the corpus, and whether a cited passage supports the answer.
- **Human ratings**: blind sheet `reports/raw/rag/rag-test-ollama-001/blind_ratings.csv`, scored by `evaluation.rag.score_answers`. The scorer refuses blank or duplicate rows. The condition key is kept separate from the sheet.
- **Multi-turn** (`evaluation.rag.run_scenarios`): 12 scenarios with follow-ups, corrections and unsupported turns, and a history reset between sessions.

## Speech clarity

`evaluation.tts.evaluate_tts` renders 30 Urdu, English and mixed stimuli. `evaluation.tts.tts_intelligibility` then transcribes them with both the deployed and the pretrained ASR and reports CER. This ASR round trip is an objective proxy for intelligibility. Listener ratings are recorded on `reports/raw/tts/tts-stimuli-001/listener_ratings.csv` and scored with `evaluation.tts.score_tts`.

## Latency

- **Pipeline benchmark** (`evaluation.latency.e2e_benchmark`): the 50 held-out questions are synthesised as speech and pushed through ASR, retrieval, LLM and TTS with warm models. It reports p50 and p95 for each stage. The timing runs from the end of the input audio to the end of reply synthesis; audio playback is not included.
- **Live sessions** (`evaluation.latency.session_latency`): reads the logs in `data/sessions/` and measures from VAD end-of-speech to playback start. The results go to `reports/latency/LIVE_LATENCY.json`. `summarize_latency` rejects any boundary that is not audible playback.

## Rebuilding the summary

```powershell
.\.venv\Scripts\python.exe scripts\reporting\build_results_report.py
```

A section whose source file is missing is printed as "not run yet".
