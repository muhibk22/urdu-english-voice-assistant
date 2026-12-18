"""Drive a running web UI's ASR Lab over its WebSocket like a microphone would: Piper speaks three
read-this cards in real time, then utterance 1 is replayed. Events go to reports/checks/LAB_WS_EVENTS.json.

    (start the web UI first)  .venv\\Scripts\\python.exe scripts\\lab\\ws_check.py
"""
import asyncio
import json
import os
import sys
import time
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

import aiohttp  # noqa: E402
import numpy as np  # noqa: E402

from dl_voice_agent.lab import load_cards  # noqa: E402
from dl_voice_agent.speech import PiperTTS  # noqa: E402

URL = "http://127.0.0.1:8765"


def speech(tts, text):
    pcm = np.frombuffer(tts._render(text), dtype=np.int16).astype(np.float32)
    out = np.interp(np.arange(0, len(pcm), tts.sample_rate/16000), np.arange(len(pcm)), pcm)
    return out.astype(np.int16).tobytes()


async def main():
    tts = PiperTTS(ROOT/"models/ur_PK-aegis_female-medium.onnx", ROOT/"models/en_US-lessac-medium.onnx")
    cards = {c["id"]: c for c in load_cards()}
    events, started = [], time.monotonic()
    async with aiohttp.ClientSession() as session:
        async with session.ws_connect(f"{URL.replace('http', 'ws')}/api/lab", headers={"Origin": URL}) as ws:
            async def reader():
                async for msg in ws:
                    if msg.type == aiohttp.WSMsgType.TEXT:
                        e = json.loads(msg.data)
                        e["_t"] = round(time.monotonic() - started, 2)
                        events.append(e)
                    elif msg.type == aiohttp.WSMsgType.BINARY:
                        events.append({"type": "_binary", "bytes": len(msg.data)})
            task = asyncio.create_task(reader())
            while not any(e["type"] == "status" and e.get("state") == "ready" for e in events):
                await asyncio.sleep(0.5)
            await ws.send_json({"type": "mic", "active": True})
            silence = b"\0\0" * 16000
            for cid in ("ur-1", "en-1", "mx-1"):
                await ws.send_json({"type": "reference", "card": cards[cid]})
                audio = silence + speech(tts, cards[cid]["text"]) + silence*2
                for i in range(0, len(audio), 1280):  # 40 ms frames in real time
                    await ws.send_bytes(audio[i:i+1280])
                    await asyncio.sleep(0.04)
                await asyncio.sleep(2)
            await ws.send_json({"type": "play", "n": 1})
            await ws.send_json({"type": "replay", "n": 1, "partials": True})
            for _ in range(40):
                await asyncio.sleep(0.5)
                if sum(1 for e in events if e["type"] == "utterance_done") >= 4:
                    break
            await ws.close()
            task.cancel()
    (ROOT/"reports/checks/LAB_WS_EVENTS.json").write_text(json.dumps(events, ensure_ascii=False, indent=1), encoding="utf-8")
    kinds = {}
    for e in events:
        kinds[e["type"]] = kinds.get(e["type"], 0) + 1
    print("event counts:", kinds)
    for e in events:
        if e["type"] == "final":
            print(f"#{e['n']} {e['lane']} replay={e['replay']} WER={e.get('score', {}).get('wer')} {e['decode_ms']}ms {e['script']} | {e['text']}")
        if e["type"] == "error":
            print("ERROR", e)


asyncio.run(main())
