> Historical branch notes. The [current Lab](docs/ASR_LAB.md) compares A0, A1 run 003 and A2 run 001 automatically. Language hints are separate diagnostics. See the [new 12-card results](reports/checks/CARDS_AUTO_001.md).

# Branch `asr-lab`: ASR Lab, Call-page additions and noise handling

This branch adds a live ASR comparison page and display/usability changes to the call page.
It starts from `main` at `255dfb7` ("Add two-page project report") and is **not merged**.
Nothing on `main` was changed, and **no model was retrained**: every number in the report still
comes from the frozen evaluation on `main`.

Full feature notes and settings are in [docs/ASR_LAB.md](docs/ASR_LAB.md).

## Run it

Same setup as `main` (see [README.md](README.md)), then:

```powershell
Copy-Item .env.example .env        # or merge the new settings below into your existing .env
.\.venv\Scripts\python.exe -m pip install nvidia-cublas-cu12 "nvidia-cudnn-cu12>=9,<10"   # GPU decoding for the lab
.\.venv\Scripts\python.exe -m unittest discover -s tests
.\.venv\Scripts\python.exe -m dl_voice_agent.webui
```

- Call page: <http://127.0.0.1:8765>
- ASR Lab: <http://127.0.0.1:8765/lab> (models load on the first visit; the pretrained Whisper Small is downloaded once if missing)

The app is **not hosted online**. It needs the local Python server, Whisper (GPU recommended),
Ollama and WebSockets, which a static host such as GitHub Pages cannot run.

## What changed

### New: ASR Lab (`/lab`)
`dl_voice_agent/lab.py`, `dl_voice_agent/lab.html`, `dl_voice_agent/lab_cards.json`

- One microphone feeds three Whisper lanes side by side, each with its own model instance:
  **A** pretrained Whisper Small, no language hint; **B** same weights forced to Urdu;
  **C** the deployed fine-tuned model (A1 run 003, `models/asr-deploy`).
- Live partials about once a second; words two partials agree on turn solid, the rest stay grey.
  "How it formed" shows each revision. "Final only" turns partials off.
- Script badge (Urdu / Latin / Devanagari) and Whisper's detected language with probability per lane.
- 16 "read this" cards: 12 app-style questions (4 Urdu, 4 English, 4 code-switched) and
  4 held-out FLEURS test sentences. Each final is scored with the frozen normaliser
  (`evaluation/normalize_text.py`): WER, CER and a word diff. Live "WER so far" while speaking
  (never added to totals).
- One score per card; **Read again** replaces it. Session scoreboard per lane and per category,
  wrong-script count.
- History of the last 30 utterances: listen, re-run through all lanes, drop from the scoreboard.
- Card recordings: `card recordings/1-12.ogg` (one speaker reading cards 1-12) can be played into
  all lanes with **Play** / **Play all**.
- Export as JSON or CSV. Per-lane latency and real-time factor in each lane footer.

### Call page (`webui.html`, `webui.py`, `call.py`)
Display only; the turn logic is unchanged apart from the microphone modes.

- Page tabs, ASR chip (green = fine-tuned loaded, amber = pretrained fallback).
- Script and language badges on transcripts; RAG / No RAG pill and source chips on replies.
- Timing bar showing where the time went before the reply started playing.
- Demo-script checklist from `docs/DEMO.md`.
- **Reply model switch**: local Qwen 2.5 7B (Ollama) or Gemini, per browser (`providers.py`).
  Retrieval, prompt, temperature 0 and history are the same for both; each reply names its model.
- **Microphone modes** (Call page and Lab): *Hands-free* (VAD decides), *Tap to record*
  (Record ... Stop is one turn, pauses don't split it), *Hold to talk* (button or Space).
  Esc / Discard throws a recording away. Turning the mic off mid-utterance now finishes and
  decodes it instead of leaving it open.

### Noise handling (`speech.py`, `call.py`, both pages)
- Stricter VAD for live demos (`DL_VAD_MIN_SPEECH_S=0.25`, `DL_VAD_ACTIVATION=0.6`).
- Minimum utterance (`DL_MIN_UTTERANCE_S`): shorter sounds are ignored and never take a card's score.
- Optional Whisper `vad_filter` (`DL_WHISPER_VAD_FILTER`).
- Browser noise gate: **Calibrate noise** (2 s), then passes sound ~10 dB above the room;
  the room level re-estimates every second from the quietest 20% of the last 8 s.
- Clean-up filters (`DL_ASR_GUARDS`): drop no-speech and low-confidence segments, cut phrases
  looped 3+ times, remove stock phrases like "Thank you." on clips under 3 s.
  Offline evaluation never uses these.

### New settings (`.env.example`)
`DL_LAB_DEVICE`, `DL_LAB_PARTIAL_S`, `DL_LAB_FREE_LLM`, `DL_GEMINI_MODEL`, `DL_GEMINI_THINKING`,
`DL_MIN_UTTERANCE_S`, `DL_WHISPER_VAD_FILTER`, `DL_MAX_RECORDING_S`, `DL_ASR_GUARDS`.
Defaults keep the original behaviour except `DL_ASR_GUARDS=true`.

### Tests, scripts and check outputs
- Tests: `tests/test_lab.py`, `tests/test_manual_record.py`, `tests/test_noise_guards.py`.
  Full suite: 83 tests, all passing on the RTX 4050 laptop (18 Dec 2026).
- `scripts/lab/`: GPU benchmark, Piper smoke test, WebSocket check, Gemini timing check
  (never prints the key), card-recording scorer, FLEURS card builders, test server.
- `reports/checks/LAB_*.json`, `CARD_RECORDINGS.json`; `reports/data/fleurs_*.json`.

## Measured on this branch (RTX 4050 Laptop, 6 GB)

- Lab decode of a 5 s clip: 0.3-0.5 s per lane on GPU (float16), 1.6-5.7 s on CPU (int8)
  (`reports/checks/LAB_BENCHMARK.json`).
- Card recordings 1-12, one speaker, pooled WER (`reports/checks/CARD_RECORDINGS.json`):

| | A: no hint | B: Urdu hint | C: fine-tuned |
|---|---|---|---|
| Urdu cards | 60.5% | **41.9%** | 46.5% |
| English cards | **31.4%** | 108.6% | 40.0% |
| Code-switched cards | 89.5% | **68.4%** | 102.6% |
| All | **61.2%** | 70.7% | 62.9% |

These are a 12-sentence, one-speaker demonstration, **not an evaluation**. The held-out results
remain in `reports/FINAL_RESULTS.md`.

## Limitations and things not fixed

- **The fine-tuned model does not win on live own-voice speech.** On the 12 recorded cards it is
  behind the Urdu-hinted pretrained lane on Urdu and code-switched sentences, and code-switched WER
  is above 100% (inserted words). Training used read FLEURS speech with no code-switched audio, so
  Pakistani-accented, mixed-language questions are out of domain. Not addressed: no retraining was done.
- **Lane B (Urdu hint) breaks English** (108.6% WER): forcing `ur` makes Whisper write English in
  Urdu script. This is expected and shown on purpose.
- **GPU is effectively required for the lab.** On CPU, decodes take 1.6-5.7 s, so live partials fall behind.
- **6 GB VRAM is tight.** Qwen 2.5 7B fits only ~81% on the GPU. The lab unloads it by default
  (`DL_LAB_FREE_LLM=true`), so the first call-page reply after using the lab is slow while Qwen reloads.
- **CUDA libraries are not in the requirements lock.** `nvidia-cublas-cu12` and `nvidia-cudnn-cu12`
  must be installed by hand (command above).
- **History lives in server memory only** (last 30 utterances); a server restart clears it.
  Export JSON/CSV to keep a session.
- **Gemini switch:** needs `GEMINI_API_KEY` in `.env` (never committed). Tested on the free tier only;
  `gemini-3.5-flash` took 48-71 s to first words, so the default is `gemini-3.5-flash-lite`.
  All RAG results in the report were measured with Qwen, not Gemini.
- **Noise gate and VAD do not stop other people talking nearby;** only Hold to talk does.
  The clean-up filters can remove a genuine short "Thank you." on clips under 3 s.
  No speech-enhancement model is used (by design, it would change the evaluated audio).
- **FLEURS card audio (cards 13-16) is not committed** because `*.wav` is git-ignored.
  Regenerate it with `scripts/lab/fleurs_test_cards.py` / `scripts/lab/fleurs_card_audio.py`.
- **Card recordings are one speaker on one laptop microphone.**
- **Windows helper `.bat` files and run logs used during setup are kept local**, not committed.
- **Not hosted online** (see "Run it").
- Inherited from `main` and unchanged: FLEURS is read, US-accented English; the code-switched test set
  is synthetic with switches only between sentences; bootstrap intervals are optimistic (no speaker IDs);
  A2 augmentation did not beat its control; RAG measures are automatic proxies.
