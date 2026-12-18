"""Score the recorded card readings (folder "card recordings", 1.ogg = card 1, ...) on the three Lab lanes,
decoding each file directly on the server (no browser, no microphone path). Same decode settings as the Lab.
Output: reports/checks/CARD_RECORDINGS.json and a summary on screen.

    .venv\\Scripts\\python.exe scripts\\lab\\score_recordings.py
"""
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.stdout.reconfigure(encoding="utf-8")

from faster_whisper import decode_audio  # noqa: E402

from dl_voice_agent.lab import LANES, lane_models, load_cards, load_whisper, pick_device, score, vad_filter  # noqa: E402
from dl_voice_agent.speech import guard_segments  # noqa: E402

folder = ROOT/os.getenv("DL_LAB_RECORDINGS", "card recordings")
cards = load_cards()
files = {int(f.stem): f for f in folder.iterdir() if f.stem.isdigit()}
device = pick_device()
paths = lane_models()
models = {kind: load_whisper(path, device)[0] for kind, path in paths.items()}
rows, totals = [], {}
for n in sorted(files):
    if not 1 <= n <= len(cards):
        continue
    card, audio = cards[n-1], decode_audio(str(files[n]), sampling_rate=16000)
    row = dict(n=n, card=card["id"], category=card["category"], reference=card["text"], seconds=round(len(audio)/16000, 2), lanes={})
    for lane in LANES:
        segments, info = models[lane.model].transcribe(audio, language=lane.language, task="transcribe", beam_size=1,
                                                       temperature=0.0, condition_on_previous_text=False, vad_filter=vad_filter())
        text, _ = guard_segments(segments, len(audio)/16000)
        s = score(card["text"], text)
        row["lanes"][lane.key] = dict(text=text, language=info.language, wer=s["wer"], cer=s["cer"], errors=s["errors"], ref_words=s["ref_words"])
        for key in (lane.key, f"{lane.key}:{card['category']}"):
            t = totals.setdefault(key, [0, 0])
            t[0] += s["errors"]; t[1] += s["ref_words"]
    rows.append(row)
    print(f"{n:>2} {card['id']:<5} " + "  ".join(f"{k.upper()} {v['wer']*100:5.1f}%" for k, v in row["lanes"].items()) + f"  | C: {row['lanes']['c']['text']}")
pooled = {k: round(e/w, 4) for k, (e, w) in totals.items()}
print("pooled WER:", {k: f"{v*100:.1f}%" for k, v in sorted(pooled.items())})
out = ROOT/"reports/checks/CARD_RECORDINGS.json"
out.write_text(json.dumps(dict(device=device, vad_filter=vad_filter(), rows=rows, pooled=pooled), ensure_ascii=False, indent=1), encoding="utf-8")
print("written", out)
