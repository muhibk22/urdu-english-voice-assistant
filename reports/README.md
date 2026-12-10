# Reports

These are the aggregate results committed to the repository. The predictions for each clip, the generated answers, audio stimuli and rating sheets are in `raw/`, which is git-ignored.

Start with [FINAL_RESULTS.md](FINAL_RESULTS.md), which is generated from the files below by `scripts/reporting/build_results_report.py`.

| Folder | Contents |
|---|---|
| `asr/` | `ASR_DEV_*` and `ASR_TEST_*` comparisons with bootstrap intervals; `DEPLOYMENT_SELECTION`; `EXPORT_PARITY`; `FINAL_FREEZE` (written before test decoding, kept byte-for-byte); `FLEURS_FINAL_CHECKPOINT_DEV` |
| `rag/` | `RETRIEVAL_DEV_RESULT`, `RETRIEVAL_TEST_RESULT`, `RAG_DEV_AUTO`, `RAG_TEST_AUTO`, `MULTITURN_SCENARIOS` |
| `tts/` | `TTS_INTELLIGIBILITY` (ASR round-trip CER) |
| `latency/` | `LIVE_LATENCY` (written after the live sessions) |
| `data/` | FLEURS download audit, PCM16 preparation summary, training preflight |
| `checks/` | Environment, CUDA, ASR smoke and training smoke checks |
| `fleurs-clean-002/` | A1 run 002: baseline, dev comparison, run report, analysis and learning curves |
| `fleurs-clean-003/` | A1 run 003: baseline, dev comparison, run report, run setup checks |
| `fleurs-a2-001/` | A2 run 001: baseline, dev comparison, run report |
| `raw/` (ignored) | `asr/`, `rag/`, `tts/`, `e2e/` outputs for each run |

Development results were used for model selection. Only the `ASR_TEST_*`, `RETRIEVAL_TEST_RESULT` and `RAG_TEST_AUTO` files are held-out results.

Some older files record paths from before the repository reorganisation on 10 December 2026. For example, `FINAL_FREEZE.json` refers to `reports/DEPLOYMENT_SELECTION.json`, which is now `reports/asr/DEPLOYMENT_SELECTION.json`.
