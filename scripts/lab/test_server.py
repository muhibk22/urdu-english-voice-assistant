"""Run a temporary copy of the web UI on another port and stop it after a while, so changes can be
checked without touching the server that is already running. Output: server_test_log.txt.

    .venv\\Scripts\\python.exe scripts\\lab\\test_server.py [port] [minutes]
"""
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
port = sys.argv[1] if len(sys.argv) > 1 else "8766"
minutes = float(sys.argv[2]) if len(sys.argv) > 2 else 10
with open(ROOT/"server_test_log.txt", "w", encoding="utf-8") as log:
    server = subprocess.Popen([sys.executable, "-u", "-m", "dl_voice_agent.webui", "--port", port], cwd=ROOT,
                              stdout=log, stderr=subprocess.STDOUT, env={**__import__("os").environ, "PYTHONIOENCODING": "utf-8"})
    try:
        server.wait(timeout=minutes*60)
    except subprocess.TimeoutExpired:
        server.terminate()
