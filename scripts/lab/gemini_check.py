"""Check that GEMINI_API_KEY works and time Flash models for a voice reply. Never prints the key.

    .venv\\Scripts\\python.exe scripts\\lab\\gemini_check.py
"""
import os
import sys
import time
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
ROOT = Path(__file__).resolve().parents[2]
from dotenv import load_dotenv  # noqa: E402
load_dotenv(ROOT/".env")
from google import genai  # noqa: E402
from google.genai import types  # noqa: E402

client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"), http_options=types.HttpOptions(timeout=90000))
SYSTEM = "You are a university admissions assistant. Answer in the user's language in at most two short sentences."
QUESTION = "لیڈز یونیورسٹی میں کمپیوٹر سائنس کے لیے آئیلٹس کتنا چاہیے؟"
CASES = [("gemini-3.5-flash-lite", "minimal"), ("gemini-3.5-flash", "minimal"), ("gemini-3.5-flash", "low"),
         ("gemini-3.1-flash-lite", "minimal"), ("gemini-2.5-flash-lite", 0), ("gemini-2.5-flash", 0)]
for model, thinking in CASES:
    tc = types.ThinkingConfig(thinking_budget=thinking) if isinstance(thinking, int) else types.ThinkingConfig(thinking_level=thinking)
    for attempt in (1, 2):
        try:
            config = types.GenerateContentConfig(system_instruction=SYSTEM, temperature=0, max_output_tokens=256, thinking_config=tc)
            started, first, text = time.perf_counter(), None, ""
            for chunk in client.models.generate_content_stream(model=model, contents=QUESTION, config=config):
                if chunk.text:
                    first = first or time.perf_counter() - started
                    text += chunk.text
            total = time.perf_counter() - started
            print(f"{model} thinking={thinking} #{attempt}: first words {first or 0:.2f}s, total {total:.2f}s :: {text.strip()[:90]}", flush=True)
        except Exception as exc:  # noqa: BLE001
            print(f"{model} thinking={thinking} #{attempt}: ERROR {type(exc).__name__} {str(exc)[:160]}", flush=True)
