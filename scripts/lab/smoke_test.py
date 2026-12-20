"""End-to-end check of the ASR Lab without a microphone: speak every read-this card with Piper,
decode it on all three lanes and score it. Writes reports/checks/LAB_SMOKE.json.

    .venv\\Scripts\\python.exe scripts\\lab\\smoke_test.py
"""
import json
import os
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

import numpy as np  # noqa: E402

from dl_voice_agent.lab import LANES, LabModels, load_cards, score, script_info, wrong_script  # noqa: E402
from dl_voice_agent.speech import PiperTTS  # noqa: E402

models = LabModels()
models.ready.wait()
print("status", json.dumps(models.status(), ensure_ascii=False))
if models.errors:
    sys.exit(1)
tts = PiperTTS(ROOT/"models/ur_PK-aegis_female-medium.onnx", ROOT/"models/en_US-lessac-medium.onnx")
rows, totals = [], {lane.key: [0, 0] for lane in LANES}
for card in load_cards():
    if card.get("source") == "fleurs-test":
        continue
    pcm = np.frombuffer(tts._render(card["text"]), dtype=np.int16).astype(np.float32)/32768
    audio = np.interp(np.arange(0, len(pcm), tts.sample_rate/16000), np.arange(len(pcm)), pcm).astype(np.float32)
    for lane in LANES:
        out = models.decode(lane.key, audio)
        s = score(card["text"], out["text"])
        totals[lane.key][0] += s["errors"]
        totals[lane.key][1] += s["ref_words"]
        rows.append(dict(card=card["id"], lane=lane.key, wer=round(s["wer"], 3), script=script_info(out["text"])["label"],
                         wrong_script=wrong_script(card["text"], out["text"]), decode_ms=out["decode_ms"], text=out["text"]))
        print(card["id"], lane.key, f"WER {s['wer']:.2f}", out["decode_ms"], "ms", out["text"])
summary = {k: round(e/w, 3) for k, (e, w) in totals.items()}
print("pooled WER on synthetic Piper speech:", summary)
(ROOT/"reports/checks/LAB_SMOKE.json").write_text(json.dumps(dict(status=models.status(), pooled_wer=summary, rows=rows),
                                                  ensure_ascii=False, indent=2), encoding="utf-8")
