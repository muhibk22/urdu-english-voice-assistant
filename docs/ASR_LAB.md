# ASR Lab

A live comparison page at `http://127.0.0.1:8765/lab`, served by the same web UI as the call page.
One microphone feeds three Whisper decoders side by side:

| Lane | Model | Language | Shows |
|---|---|---|---|
| A | Pretrained Whisper Small (`models/asr-small/…`) | auto | The baseline A0: Urdu often comes out in Devanagari |
| B | A1 run 003, step 1,176 | auto | Clean FLEURS fine-tuning |
| C | A2 run 001, step 350 | auto | Augmented FLEURS fine-tuning |

The Language menu starts a separate session for each mode. Automatic comparison is the default.
Diagnostic modes force Urdu or English across all three models. Export scores before changing mode.
Exports record the mode and cleanup setting. A hint supplies a language token and does not guarantee
a particular alphabet. Keep forced scores out of the automatic ranking.

The lab requires three distinct exports. It stops if a model is missing or cannot load on the
selected device. The assistant's deployed-model record is unchanged. For fresh local exports,
run only the commands whose destination is absent.

~~~powershell
.\.venv\Scripts\python.exe -B -m training.export_whisper --model checkpoints/fleurs-a1-clean-run-003/selected --output models/asr-deploy/A1-run003-ct2-fp16 --quantization float16
.\.venv\Scripts\python.exe -B -m training.export_whisper --model checkpoints/fleurs-a2-augmented-run-001/selected --output models/asr-deploy/A2-run001-ct2-fp16 --quantization float16
~~~

See [paired results](../reports/checks/CARDS_AUTO_001.md) and the [A3 protocol](A3_EXPERIMENT.md).
The offline comparison always scores the 12 files. The interactive lab ignores noise events and
excludes incomplete comparisons. Use the same cleanup setting throughout a session.

Each lane has its own model instance, so no lane waits for another.

## What it does

- **Live partials.** While you speak, every lane re-decodes the growing utterance about once per
  `DL_LAB_PARTIAL_S` seconds. Words two consecutive partials agree on are drawn solid; the rest
  are grey and may still change. "How it formed" lists the partials, marking revisions.
  "Final only" switches the partials off.
- **Script and language badges.** Each lane shows which script it wrote (Urdu, Latin, Devanagari)
  and Whisper's detected language with its probability (or "forced" in diagnostic mode).
- **Read-this cards.** The Lab exposes only the twelve admissions prompts, four per language group.
  The four FLEURS test records stay outside the live card list and playback endpoints.
  With a card active, every final is scored
  against it with the frozen normaliser `evaluation/normalize_text.py`: WER, CER and a word diff
  (substituted, inserted, deleted). Code-switched references keep English words in Latin script.
  The session scoreboard pools WER over all words, per lane and per category, and counts
  wrong-script outputs.
- **One score per card.** A card scores the first utterance spoken while it is on screen, then shows
  "Scored" and stops scoring until **Next card**. **Read again** lets the next utterance replace that
  score. Speech in between appears in the lanes as "not scored".
- **Live scoring.** With a card active, every partial is scored against the part of the card heard
  so far ("WER so far · 6 of 15 words heard"): words not yet spoken are not counted as deletions.
  The per-card table shows an "in progress" row. Live scores never enter the session totals.
- **History and replay.** The last 30 utterances stay in server memory. From History you can listen
  to one, re-run it through all three lanes (with partials at real speed, or finals only), or show
  it again. Re-runs use the card that was active when it was spoken. Untick **Count** to drop an
  utterance from the scoreboard (nothing is deleted); the export records it as `counted: false`.
- **Export.** Download JSON (rows, per-lane summary, all partials) or CSV (one row per utterance and
  lane) from the browser.
- **Latency.** Each lane's footer shows partial count, last decode time and real-time factor.

These live numbers are a demonstration, not an evaluation: one speaker, one microphone, a dozen
sentences. The held-out results are in `reports/FINAL_RESULTS.md`.

## Noise

Four layers, each optional:

1. **Stricter speech detection.** `DL_VAD_MIN_SPEECH_S=0.25` and `DL_VAD_ACTIVATION=0.6` (were 0.05
   and 0.5) so clicks and fans rarely start an utterance.
2. **Minimum utterance.** Sounds with less than `DL_MIN_UTTERANCE_S` (0.5 s) of speech are dropped,
   on the call page and in the lab. In the lab, an utterance with no words in any lane is dropped too;
   either way it is listed as "ignored" and never takes a card's score.
3. **Whisper's own speech filter.** `DL_WHISPER_VAD_FILTER=true` removes noise-only stretches inside
   a clip before decoding, which cuts invented words. The offline evaluation does not use it.
4. **In the browser, on both pages:** *Calibrate noise* records 2 s of the room; the *noise gate*
   then passes only sound about 10 dB above that level (80 ms look-ahead, 400 ms hold). *Push to talk*
   passes audio only while the button or Space is held, the one option that also shuts out other
   people talking nearby. Both settings are remembered by the browser.

No speech-enhancement model is used on purpose: it changes the audio the fine-tuned model was
evaluated on and can raise WER.

## Settings (`.env`)

| Setting | Default | Purpose |
|---|---|---|
| `DL_LAB_DEVICE` | `auto` | `cuda` when a GPU is available, else `cpu`; force either |
| `DL_LAB_COMPUTE_TYPE` | `float16` on GPU, `int8` on CPU | CTranslate2 compute type |
| `DL_LAB_PARTIAL_S` | `1.0` | Seconds between partial decodes |
| `DL_LAB_FREE_LLM` | `true` | Unload the Ollama model when the lab loads, so the GPU memory goes to Whisper. The call page reloads it on its next reply. |

The models load on the first visit to `/lab`; the pretrained model is downloaded once if missing.
GPU decoding needs the CUDA 12 libraries in `.venv`:
`.venv\Scripts\python.exe -m pip install nvidia-cublas-cu12 "nvidia-cudnn-cu12>=9,<10"`.

## Checks

```powershell
.\.venv\Scripts\python.exe -m unittest tests.test_lab             # scoring, scripts, cards
.\.venv\Scripts\python.exe scripts\lab\benchmark_gpu.py           # decode times per lane, GPU and CPU
.\.venv\Scripts\python.exe scripts\lab\smoke_test.py              # every card spoken by Piper, all lanes
.\.venv\Scripts\python.exe scripts\lab\ws_check.py                # with the web UI running: the live WebSocket path
```

On an RTX 4050 Laptop GPU (6 GB), a 5 s utterance decodes in 0.3–0.5 s per lane on the GPU and
1.6–5.7 s on the CPU (`reports/checks/LAB_BENCHMARK.json`).

## Text model switch (call page)

The header switches the reply model between local Qwen 2.5 7B (Ollama) and Gemini, per browser.
Retrieval, prompt, temperature 0 and the conversation history stay the same; each reply names its
model, and the page notes that the report's RAG results were measured with Qwen. Gemini needs
`GEMINI_API_KEY` in `.env` (the button stays off with setup steps until then).

| Setting | Default | Purpose |
|---|---|---|
| `DL_LLM_PROVIDER` | `ollama` | Model the page starts with |
| `DL_OLLAMA_MODEL` | `DL_LLM_MODEL`, else `qwen2.5:7b` | Local model |
| `DL_GEMINI_MODEL` | `gemini-3.5-flash-lite` | Cloud model |
| `DL_GEMINI_THINKING` | `minimal` | Gemini's thinking level; `default` leaves the model's own |

On the free tier (December 2026), first words arrived after about 1.2 s with `gemini-3.5-flash-lite`
and 0.6 s with `gemini-3.1-flash-lite` once warm; `gemini-3.5-flash` took 48–71 s, too slow for a
call. `scripts/lab/gemini_check.py` repeats this check without printing the key.

## Call page additions

Display only; the call logic is unchanged: page tabs, a green or amber ASR chip (fine-tuned loaded
or pretrained fallback), script and language badges on each transcript, a RAG or No RAG pill with
source chips on each reply, a bar showing where the time went before the reply started playing,
and a demo-script checklist from `docs/DEMO.md`.

## Record/Stop, clean-up filters and the self-updating noise gate

- **Microphone mode** (Lab and Call page): *Hands-free* (speech detector decides), *Tap to record*
  (Record … Stop is one utterance, pauses inside it do not split it), *Hold to talk* (button or Space).
  In the Lab, live partials and the card's live WER run while recording; Stop decodes and scores.
  Esc or Discard throws a recording away. Turning the microphone off mid-utterance now finishes and
  decodes it instead of leaving it open.
- **Clean-up filters** (`DL_ASR_GUARDS`, Lab checkbox): drop Whisper's no-speech and low-confidence
  segments (average log-probability under -1.5), cut phrases repeated 3+ times (looping) to one copy, and
  remove stock phrases such as "Thank you." on clips under 3 s. The same filters run on all three lanes;
  each lane shows a "cleaned: …" chip when something was removed. Offline evaluation is not affected.
- **Noise gate**: the room level is re-estimated every second from the quietest 20% of the last 8 s,
  so the gate follows a fan switched on later and works without calibrating (Calibrate still gives it a
  clean start).
