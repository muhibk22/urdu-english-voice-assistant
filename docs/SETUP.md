# Setup

Run every command from the repository root in PowerShell on Windows. The project uses Python 3.11 and three separate environments, so inference, training and plotting dependencies never conflict.

| Environment | Folder | Requirements | Used for |
|---|---|---|---|
| App | `.venv` | `requirements/app.txt` (lock: `app.lock.txt`) | Voice app, retrieval, evaluation, reports |
| Training | `.venv-train` | `requirements/train.txt` (locks: `train-cuda.lock.txt`, `train-cpu.lock.txt`) | Data preparation, fine-tuning, Transformers decoding |
| Plotting | any | `requirements/analysis.txt` (lock: `analysis.lock.txt`) | `scripts/reporting/plot_whisper_analysis.py` only |

## Install

```powershell
.\scripts\setup\setup.ps1 -UseLock
.\scripts\setup\setup_training.ps1 -UseLock -Cuda
```

- `-UseLock` installs the exact versions behind the reported results. Leave it out to resolve the direct requirements instead.
- `-Cuda` installs PyTorch 2.8.0 built for CUDA 12.8, then checks that a GPU tensor operation works. The reported runs used an RTX 4070 (12 GB).

Check the installation:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests
.\.venv-train\Scripts\python.exe -m unittest discover -s tests_training
.\.venv-train\Scripts\python.exe scripts\setup\verify_cuda_training.py
.\.venv\Scripts\python.exe scripts\setup\verify_environment.py
```

`verify_environment.py` loads Silero VAD and the Piper voice and records package versions to `reports/checks/ENVIRONMENT_VERIFICATION.json`. It lists audio devices but does not record anything.

## Models and assets

These files are git-ignored and must exist locally:

| Path | Contents | How to obtain |
|---|---|---|
| `models/asr-small/<revision>` | Pretrained Whisper Small (CTranslate2) | Downloaded by faster-whisper on first use |
| `models/training/openai--whisper-small/<revision>` | Pretrained Whisper Small (Transformers) | `scripts/setup/fetch_training_assets.py` |
| `models/asr-deploy/` and `DEPLOYED.json` | Exported fine-tuned model used by the app | `export` stage of `scripts/run_pipeline.ps1` |
| `models/*.onnx` | Piper voices `ur_PK-aegis_female-medium`, `en_US-lessac-medium` | [Piper voices](https://huggingface.co/rhasspy/piper-voices) |
| `knowledge/index/e5-v1` | E5 retrieval index | `python -m dl_voice_agent.retrieval --revision 614241f622f53c4eeff9890bdc4f31cfecc418b3` |

If `DEPLOYED.json` is missing, the app falls back to the pretrained Whisper model.

## Configuration

Copy `.env.example` to `.env` and edit it. `.env` is git-ignored; put real keys only there.

| Setting | Default | Purpose |
|---|---|---|
| `DL_LLM_PROVIDER`, `DL_LLM_MODEL` | `ollama`, `qwen2.5:7b` | Text model. `gemini` and `groq` need `GEMINI_API_KEY` or `GROQ_API_KEY` |
| `DL_RAG` | `true` | Turn retrieval on or off |
| `DL_RETRIEVAL_TOP_K`, `DL_RETRIEVAL_THRESHOLD` | `3`, `0.75` | Passages per turn and the minimum similarity |
| `DL_HISTORY_TURNS` | `6` | Conversation turns kept in the prompt |
| `DL_WHISPER_MODEL` | empty (use `DEPLOYED.json`) | ASR model directory |
| `DL_WHISPER_LANGUAGE` | `auto` | `auto`, `ur` or `en` |
| `DL_TTS_PROVIDER` | `piper` | `piper` (local) or `elevenlabs` (cloud; needs `ELEVEN_API_KEY` and a voice ID). In the web UI this is the default; the Voice menu switches between them |
| `DL_ELEVENLABS_MODEL`, `DL_ELEVENLABS_FAST_MODEL` | `eleven_v3`, empty | ElevenLabs model; optional faster model (for example `eleven_flash_v2_5`) for text with no Urdu script |
| `DL_VAD_*` | see file | Silero endpointing thresholds. `DL_VAD_MIN_SILENCE_S` is the pause that ends a turn |
| `DL_BARGE_IN_MIN_S`, `DL_BARGE_IN_ACTIVATION`, `DL_BARGE_IN_MIN_WORDS` | `0.4`, `0.5`, `1` | Web UI call: after this much speech over a reply (at this Silero probability), Whisper checks it; the reply stops only if it holds this many words that are not the reply's own echo. Noise and clicks only turn the reply down for a moment. Lower the probability if talking over the assistant is not noticed; raise the word count if background talk interrupts it |
| `DL_EARLY_ASR_S` | `0.2` | Web UI call: pause after which Whisper starts early |
| `DL_OLLAMA_KEEP_ALIVE` | `30m` | How long Ollama keeps the model loaded between turns |
| `DL_DEMO_ECHO` | `true` | Print the transcript, evidence and timings for each turn in the console |

For a local LLM, install [Ollama](https://ollama.com) and run `ollama pull qwen2.5:7b`. The `ollama` stage of the pipeline script does both and also writes `.env` with these defaults.

## Run the assistant

```powershell
.\.venv\Scripts\python.exe -m dl_voice_agent.webui
.\.venv\Scripts\python.exe -m dl_voice_agent.voice console
.\.venv\Scripts\python.exe -m dl_voice_agent.cli
.\.venv\Scripts\python.exe -m dl_voice_agent.cli --question "What IELTS score does Leeds Computer Science BSc need?"
.\.venv\Scripts\python.exe -m dl_voice_agent.cli --retrieve-only --question "Leeds Computer Science BSc IELTS"
```

- **Web UI** (`http://127.0.0.1:8765`): a hands-free call and typed questions, RAG / no-RAG / retrieve-only modes, sources, citations and per-stage timings. Press **Start call**, talk, and pause: the turn ends by itself, and the reply is spoken sentence by sentence while the rest is still being generated. Talking over the reply stops it. Use headphones, or untick **Interrupt by talking** if the assistant hears itself through the speakers. **Voice** picks the text-to-speech for the next reply: Piper (local, fastest) or ElevenLabs (cloud, needs a key and quota); the browser remembers the choice. The server loads and warms every model at start-up; wait for the status dots to turn green (the ElevenLabs dot is red when no key is set, which matters only if you pick it).
- **Voice console**: microphone conversation through LiveKit, with barge-in. Use headphones so the assistant does not hear itself.
- **CLI**: text conversation. `/reset` clears the history and `/quit` exits. `--no-rag` disables retrieval.

Each voice session writes a local event log under `data/sessions/`, which is git-ignored.
