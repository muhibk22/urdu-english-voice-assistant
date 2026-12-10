# Live demonstration

A 3–5 minute voice conversation covering Urdu, English and mixed speech, a follow-up, a correction, an unsupported question and a barge-in.

## Before the demo

1. Check that `models/asr-deploy/DEPLOYED.json` exists, so the app loads the fine-tuned Whisper model and not the pretrained one.
2. Set `.env` to `DL_LLM_PROVIDER=ollama`, `DL_LLM_MODEL=qwen2.5:7b` and `DL_DEMO_ECHO=true`, and make sure Ollama is running.
3. Use headphones so the assistant does not hear itself.
4. Warm up with one throwaway sentence. The first turn loads the models and is slower.

```powershell
.\.venv\Scripts\python.exe -m dl_voice_agent.voice console
```

With `DL_DEMO_ECHO=true`, the console prints for each turn: the transcript, retrieved passage IDs and source URLs, the reply, and stage timings. The web UI (`python -m dl_voice_agent.webui`, then **Start call**) runs the same conversation in a browser and shows the transcript, sources, reply and timings of each turn.

## Script

| # | Say | Shows |
|---|---|---|
| 1 | "مانچسٹر کے بی ایس سی کمپیوٹر سائنس کے لیے آئی بی میں کتنے پوائنٹس چاہئیں؟" | Urdu ASR, retrieval of `man-cs-ib`, an Urdu reply in the Urdu voice |
| 2 | "What about the IELTS requirement for the same course?" | Follow-up resolved from history; an English reply in the English voice |
| 3 | "Sorry, I meant Leeds Computer Science, not Manchester." | Correction; retrieval switches to Leeds |
| 4 | "Leeds Data Science BSc کا UCAS code کیا ہے؟" | Mixed Urdu-English question and reply |
| 5 | "What is the international tuition fee for it in 2027?" | Unsupported: the assistant says it cannot verify this and points to the official page |
| 6 | Interrupt mid-answer: "Wait, how many UCAS choices can I make?" | Barge-in cancels the reply in progress and answers the new question |

## After the demo

```powershell
.\.venv\Scripts\python.exe -m evaluation.latency.session_latency --output reports/latency/LIVE_LATENCY.json
.\.venv\Scripts\python.exe scripts\reporting\build_results_report.py
```

`session_latency` turns the session logs into per-turn latency, from end of speech to playback start. For a reportable figure, collect at least 60 warm turns across Urdu, English and mixed speech. If the output file already exists, choose a new file name.

## Backup

If the microphone or the room fails, show `reports/FINAL_RESULTS.md` and use the text CLI with the same model and retrieval:

```powershell
.\.venv\Scripts\python.exe -m dl_voice_agent.cli
```

If you show a pre-recorded backup video, label it as recorded.
