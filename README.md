# Urdu-English Education Voice Assistant

> [ASR Lab](docs/ASR_LAB.md) compares A0, A1 run 003 and A2 using automatic language detection. [Personal recording results](reports/checks/CARDS_AUTO_001.md) and [UrduSpeech A3 workflow](docs/A3_EXPERIMENT.md) are separate from the frozen FLEURS results.

A real-time voice assistant that answers university-admissions questions in Urdu, English and mixed Urdu-English speech. It is a deep learning semester project with two research questions:

1. **Speech recognition.** Does fine-tuning multilingual Whisper Small improve recognition of Urdu and English, in clean and noisy audio and across language switches? Does training-time audio augmentation add to that?
2. **Retrieval-augmented generation.** Does giving a fixed language model retrieved, source-checked university passages make its answers more factual, and make it decline unsupported questions instead of guessing?

## Self-collected dataset

[Local speech results](reports/SELF_COLLECTED_RESULTS.md) cover 3,497 accepted recordings from 42 speaker IDs. On 519 held-out recordings, clean Medium LoRA achieved 6.62% overall WER. Augmented Medium LoRA achieved 6.57% mixed-language WER. The gap between the two mixed-language scores was inconclusive. These are scripted admissions prompts. The earlier public benchmark is reported separately below.

## Pipeline

```
microphone → Silero VAD → Whisper Small (fine-tuned, CTranslate2 INT8 on CPU)
           → multilingual E5 retrieval (top-3 of 28 passages)
           → Qwen2.5 7B via Ollama (temperature 0, 6-turn history)
           → Piper neural TTS (Urdu and English voices) → speaker
```

LiveKit handles real-time audio, turn taking and barge-in. The same pipeline is available as a text CLI and as a local web UI with a hands-free call mode, which starts speaking each reply while the rest is still being generated.

## Results

All numbers below are measured. They come from [reports/FINAL_RESULTS.md](reports/FINAL_RESULTS.md), which is generated from the saved result files.

**Speech recognition**: held-out FLEURS test set, 946 clips, WER:

| Model | Urdu | English | Overall | Overall, 5 dB noise |
|---|---:|---:|---:|---:|
| A0: pretrained Whisper Small | 111.64% | 7.08% | 45.49% | 37.91% |
| A0 with the language forced | 43.33% | 7.08% | 20.40% | 21.87% |
| A1 run 002: clean fine-tuning, 500 updates | 33.25% | 6.90% | 16.58% | 18.95% |
| **A1 run 003: clean fine-tuning, 3 epochs (deployed)** | **29.72%** | 7.40% | **15.60%** | **18.29%** |
| A2: augmented, same budget as run 002 | 33.92% | 6.84% | 16.79% | 20.77% |

- Fine-tuning cut overall test WER from 45.5% to 15.6%. Much of the Urdu gain comes from fixing script and language-ID errors: the pretrained model often wrote Urdu in Devanagari.
- Augmentation (A2) did **not** beat its matched clean control (run 002). The change was +0.21 pp WER on test, 95% CI [−0.12, +0.58], and +0.54 pp on development, CI [+0.17, +0.91].
- On synthetic Urdu+English switched clips, held-out WER fell from 108.6% to 64.7%.

**RAG vs no RAG**: 50 held-out questions, same model and settings:

| | No RAG | RAG |
|---|---:|---:|
| Expected-fact recall | 41.43% | 70.00% |
| Correctly says "unknown" on unsupported questions | 33.33% | 66.67% |
| Answers containing unverifiable numbers | 16.00% | 2.00% |

**Speed**: median processing time is 5.2 s from end of input to synthesised reply (ASR 2.7 s, LLM 1.9 s, TTS 0.6 s), on 50 synthetic spoken questions with warm models. That figure does not include audio playback.

These scores are automatic proxies. Human ratings and live-microphone latency are still to do; see [docs/STATUS.md](docs/STATUS.md).

## Repository layout

| Path | Contents |
|---|---|
| `dl_voice_agent/` | The application: configuration, retrieval, dialogue and prompts, LLM providers, Whisper/Piper/ElevenLabs adapters, LiveKit voice agent, CLI, web UI |
| `training/` | FLEURS preparation, augmentation, Whisper fine-tuning, checkpoint resume, CTranslate2 export |
| `evaluation/` | `asr/` WER/CER and comparisons · `rag/` retrieval and answer scoring · `tts/` clarity · `latency/` pipeline and session timing |
| `common/` | Repository root, path guard and file hashing shared by all packages |
| `knowledge/` | Source-checked passages, provenance, review record, dev/test questions, multi-turn scenarios |
| `configs/` | Frozen run configurations and the pre-registered deployment selection rule |
| `scripts/` | `setup/`, `data/`, `knowledge/`, `experiments/`, `reporting/`, and `run_pipeline.ps1` (all experiments, resumable) |
| `reports/` | Aggregate results by area; see [reports/README.md](reports/README.md) |
| `requirements/` | Direct and locked dependencies for the app, training and plotting environments |
| `tests/`, `tests_training/` | Unit and regression tests for the app and training environments |
| `docs/` | Setup, data, training, evaluation, demo, status and the experiment log |

Raw experiment directories are ignored. The historical Lab commit includes 12 OGG files and a transcript report. Check consent before sharing a checkout or its history.

## Quick start

Windows, Python 3.11. See [docs/SETUP.md](docs/SETUP.md) for details and the training environment.

```powershell
.\scripts\setup\setup.ps1 -UseLock
Copy-Item .env.example .env
.\.venv\Scripts\python.exe -m unittest discover -s tests
.\.venv\Scripts\python.exe -m dl_voice_agent.webui          # call + text, http://127.0.0.1:8765 (ASR Lab at /lab)
.\.venv\Scripts\python.exe -m dl_voice_agent.voice console  # microphone
.\.venv\Scripts\python.exe -m dl_voice_agent.cli            # text
```

The default LLM is a local Ollama `qwen2.5:7b`. Gemini and Groq also work: set `DL_LLM_PROVIDER` and the matching API key in `.env`.

## Documentation

- [SETUP](docs/SETUP.md): environments, configuration, running the app
- [DATA](docs/DATA.md): FLEURS preparation, noise, synthetic code-switching, knowledge base
- [TRAINING](docs/TRAINING.md): fine-tuning runs A1 and A2, resume, export
- [EVALUATION](docs/EVALUATION.md): protocol, freeze, metrics, how to reproduce every report
- [DEMO](docs/DEMO.md): live demonstration script
- [ASR LAB](docs/ASR_LAB.md): live side-by-side comparison of pretrained, clean and augmented Whisper
- [STATUS](docs/STATUS.md): what is complete and what remains
- [EXPERIMENT_LOG](docs/EXPERIMENT_LOG.md): dated record of the work
- [Project report, two pages (PDF)](docs/PROJECT_REPORT.pdf)
- [Project overview (PDF)](docs/PROJECT_OVERVIEW.pdf) and [report draft](docs/SEMESTER_REPORT_DRAFT.md)

## Data and licences

- Speech: [Google FLEURS](https://huggingface.co/datasets/google/fleurs) (`ur_pk`, `en_us`), CC BY 4.0.
- Noise: [DEMAND](https://zenodo.org/records/1227121).
- Knowledge base: paraphrased summaries of official university and UCAS pages, each with its source URL and retrieval date. It is not an endorsement by any institution and not a complete admissions guide.
