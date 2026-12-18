"""Fetch the pretrained Whisper Small used by the ASR Lab and time every model on this machine.

Writes reports/checks/LAB_BENCHMARK.json. Run with the app environment:
    .venv\\Scripts\\python.exe scripts\\lab\\benchmark_gpu.py
"""
import json
import os
import sys

sys.stdout.reconfigure(encoding="utf-8")
sys.stderr.reconfigure(encoding="utf-8")
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

import numpy as np  # noqa: E402

from dl_voice_agent.lab import ensure_pretrained, lane_models, load_whisper  # noqa: E402
from dl_voice_agent.speech import PiperTTS  # noqa: E402

result = {"python": sys.version.split()[0]}
try:
    import ctranslate2
    result["ctranslate2"] = ctranslate2.__version__
    result["cuda_devices"] = ctranslate2.get_cuda_device_count()
except Exception as exc:  # noqa: BLE001
    result["cuda_error"] = repr(exc)

print("Fetching pretrained Whisper Small if missing ...", flush=True)
result["pretrained"] = str(ensure_pretrained())

tts = PiperTTS(ROOT/"models/ur_PK-aegis_female-medium.onnx", ROOT/"models/en_US-lessac-medium.onnx")
sentence = "مانچسٹر کے بی ایس سی کمپیوٹر سائنس کے لیے آئی بی میں کتنے پوائنٹس چاہئیں؟"
pcm = np.frombuffer(tts._render(sentence, urdu=True), dtype=np.int16).astype(np.float32) / 32768
audio = np.interp(np.arange(0, len(pcm), tts.sample_rate/16000), np.arange(len(pcm)), pcm).astype(np.float32)
result["audio_s"] = round(len(audio)/16000, 2)

for device in ("cuda", "cpu"):
    if device == "cuda" and not result.get("cuda_devices"):
        continue
    timings = {}
    try:
        for name, path in lane_models().items():
            model, compute = load_whisper(path, device)
            for language in (None, "ur"):
                key = f"{name}:{language or 'auto'}"
                runs = []
                for _ in range(4):
                    started = time.perf_counter()
                    segments, info = model.transcribe(audio, language=language, beam_size=1, temperature=0.0,
                                                      condition_on_previous_text=False)
                    text = " ".join(s.text.strip() for s in segments)
                    runs.append((time.perf_counter()-started)*1000)
                timings[key] = dict(compute=compute, warm_ms=round(min(runs[1:])), first_ms=round(runs[0]),
                                    language=info.language, text=text)
                print(device, key, timings[key], flush=True)
            del model
    except Exception as exc:  # noqa: BLE001
        timings["error"] = repr(exc)
        print(device, "ERROR", exc, flush=True)
    result[device] = timings

try:
    body = json.dumps({"model": "qwen2.5:7b", "prompt": "In two sentences, what is IELTS?", "stream": False,
                       "keep_alive": "5m"}).encode()
    for attempt in ("load", "warm"):
        started = time.perf_counter()
        with urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:11434/api/generate", body,
                                    {"Content-Type": "application/json"}), timeout=300) as r:
            reply = json.loads(r.read())
        result[f"ollama_{attempt}"] = dict(total_s=round(time.perf_counter()-started, 2),
                                          tokens=reply.get("eval_count"),
                                          tokens_per_s=round(reply["eval_count"]/(reply["eval_duration"]/1e9), 1))
    with urllib.request.urlopen("http://127.0.0.1:11434/api/ps", timeout=10) as r:
        result["ollama_ps"] = [dict(size=m.get("size"), size_vram=m.get("size_vram")) for m in json.loads(r.read())["models"]]
except Exception as exc:  # noqa: BLE001
    result["ollama_error"] = repr(exc)

out = ROOT/"reports/checks/LAB_BENCHMARK.json"
out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
print(json.dumps(result, ensure_ascii=False, indent=2))
