"""Local web UI: a hands-free voice call plus typed questions.

The page talks to /api/call (see call.py): microphone audio streams in, Silero VAD ends each turn,
and the reply is spoken sentence by sentence while it is still being generated. /api/turn keeps the
one-shot request (text or a WAV file -> full reply) for scripts.
Everything is configured from .env, exactly as for the CLI and the voice console.

Run: python -m dl_voice_agent.webui   then open http://127.0.0.1:8765
"""
import argparse
import asyncio
import base64
from concurrent.futures import ThreadPoolExecutor
import io
import json
import logging
import os
import threading
import time
import wave
from pathlib import Path

from aiohttp import web
from livekit.plugins import silero  # LiveKit plugins must be imported on the main thread

from common.paths import project_path
from .call import CallSession
from .config import DEPLOYED_ASR_RECORD, Settings, asr_catalog, default_asr_model, vad_options
from .dialogue import GREETING, Dialogue, spoken_text
from .providers import TextProvider
from .retrieval import Retriever

PAGE = Path(__file__).with_name("webui.html")
RECORDING_TYPES = {".ogg": "audio/ogg", ".opus": "audio/ogg", ".wav": "audio/wav", ".mp3": "audio/mpeg",
                   ".m4a": "audio/mp4", ".webm": "audio/webm", ".flac": "audio/flac"}
LAB_PAGE = Path(__file__).with_name("lab.html")
MODES = {"rag", "norag", "retrieve"}
VOICES = ("piper", "elevenlabs")  # TTS providers the page can choose between
logger = logging.getLogger(__name__)


def _short(exc):
    return f"{type(exc).__name__}: {str(exc)[:400]}"


class Engine:
    """Loads and warms every model in the background, so the first turn is as fast as later ones."""

    def __init__(self):
        self.settings = Settings.environment()
        self.asr_name = os.getenv("DL_WHISPER_MODEL") or default_asr_model()
        self.tts_provider = os.getenv("DL_TTS_PROVIDER", "piper").strip().lower()  # the page's default voice
        if self.tts_provider not in VOICES:
            raise ValueError("DL_TTS_PROVIDER must be piper or elevenlabs")
        language = os.getenv("DL_WHISPER_LANGUAGE", "auto").strip()
        self.asr_language = None if language in {"", "auto"} else language
        self.vad_options = vad_options()
        # Slow work (LLM, TTS and ASR requests) gets its own pool: Silero VAD runs its 32 ms inference
        # steps on the event loop's default pool and must never queue behind a stalled cloud request.
        self.pool = ThreadPoolExecutor(max_workers=32, thread_name_prefix="turn")
        self.turn_lock = threading.Lock()
        self.greeting_lock = threading.Lock()
        self.greetings = {}
        self.parts, self.errors, self.events = {}, {}, {}
        self.dialogue = None
        self.llm_error = None
        self.lab = None  # ASR Lab models, loaded on the first visit to /lab
        self.asr_extra, self.asr_extra_errors = {}, {}  # other exported models for the Call page's ASR switch
        self.asr_extra_lock = threading.Lock()
        self.lab_lock = threading.Lock()
        self.providers, self.provider_errors = self._providers()
        self.provider = self.providers.get(self.settings.provider)
        self.llm_error = self.provider_errors.get(self.settings.provider)
        loaders = (("retrieval", self._load_retriever), ("asr", self._load_asr), ("piper", self._load_piper),
                   ("elevenlabs", self._load_elevenlabs), ("vad", self._load_vad), ("llm", self._load_llm))
        for name, loader in loaders:
            self.events[name] = threading.Event()
            threading.Thread(target=self._load, args=(name, loader), daemon=True).start()

    def _providers(self):
        """The text models the call page can switch between: local Qwen through Ollama, and Gemini
        when GEMINI_API_KEY is set. DL_LLM_PROVIDER / DL_LLM_MODEL still choose the default."""
        s = self.settings
        models = {"ollama": os.getenv("DL_OLLAMA_MODEL") or (s.model if s.provider == "ollama" else "") or "qwen2.5:7b",
                  "gemini": os.getenv("DL_GEMINI_MODEL") or (s.model if s.provider == "gemini" else "") or "gemini-3.5-flash-lite"}
        if s.provider not in models:
            models[s.provider] = s.model
        providers, errors = {}, {}
        for name, model in models.items():
            if name == "gemini" and not os.getenv("GEMINI_API_KEY", "").strip():
                errors[name] = "Set GEMINI_API_KEY in .env and restart"
                continue
            try:
                providers[name] = TextProvider(name, model)
            except Exception as exc:
                errors[name] = _short(exc)
        return providers, errors

    def llm_options(self):
        labels = {"ollama": ("Qwen 2.5 7B", "local · Ollama"), "gemini": ("Gemini", "cloud · Google"), "groq": ("Groq", "cloud")}
        options = []
        for name in dict.fromkeys(["ollama", "gemini", self.settings.provider]):
            provider = self.providers.get(name)
            title, where = labels.get(name, (name, ""))
            if name == "ollama" and provider and not provider.model.startswith("qwen2.5:7b"):
                title = provider.model
            if name == "gemini" and provider:
                title = provider.model.replace("gemini-", "Gemini ").replace("-flash-lite", " Flash-Lite").replace("-flash", " Flash")
            options.append(dict(id=name, title=title, where=where, model=provider.model if provider else None,
                                available=provider is not None, error=self.provider_errors.get(name)))
        return options

    def _load(self, name, loader):
        try:
            self.parts[name] = loader()
        except Exception as exc:
            logger.exception("Could not load %s", name)
            self.errors[name] = _short(exc)
        finally:
            self.events[name].set()

    def _load_retriever(self):
        retriever = Retriever(project_path(self.settings.corpus), project_path(self.settings.index))
        retriever.search("warm-up", k=1, threshold=1.0)
        return retriever

    def _load_asr(self):
        from .speech import WhisperSTT
        asr = WhisperSTT(model=str(project_path(self.asr_name)), device=os.getenv("DL_WHISPER_DEVICE", "cpu"),
                         compute_type=os.getenv("DL_WHISPER_COMPUTE_TYPE", "int8"), language=self.asr_language)
        asr._transcribe(_wav(b"\0\0" * 16000, 16000), self.asr_language)  # first decode initialises the GPU kernels
        return asr

    def _load_vad(self):
        return silero.VAD.load(**self.vad_options)

    def _load_llm(self):
        if self.provider is None:
            raise RuntimeError(self.llm_error)
        self.provider.load()
        return self.provider

    def _load_piper(self):
        from .speech import PiperTTS
        tts = PiperTTS(project_path(os.getenv("DL_PIPER_VOICE", "models/ur_PK-aegis_female-medium.onnx")),
                       project_path(os.getenv("DL_PIPER_ENGLISH_VOICE", "models/en_US-lessac-medium.onnx")))
        tts._render("Hello.", urdu=False)
        tts._render("سلام", urdu=True)
        return tts

    def _load_elevenlabs(self):
        from .speech import ElevenLabsTTS
        return ElevenLabsTTS(api_key=os.getenv("ELEVEN_API_KEY", ""), voice_id=os.getenv("DL_ELEVENLABS_VOICE_ID", ""),
                             model=os.getenv("DL_ELEVENLABS_MODEL", "eleven_v3"),
                             sample_rate=int(os.getenv("DL_ELEVENLABS_SAMPLE_RATE", "22050")),
                             fast_model=os.getenv("DL_ELEVENLABS_FAST_MODEL", ""))

    def voices(self):
        """Labels for the page's voice picker."""
        return {"piper": "Piper (local)", "elevenlabs": f"ElevenLabs {os.getenv('DL_ELEVENLABS_MODEL', 'eleven_v3')} (cloud)"}

    def greeting_audio(self, voice=None):
        """The call's opening line, synthesised once per voice and reused."""
        voice = voice or self.tts_provider
        with self.greeting_lock:
            if voice not in self.greetings:
                tts = self.require(voice)
                self.greetings[voice] = (tts._render(GREETING, urdu=True), tts.sample_rate)
            return self.greetings[voice]

    def lab_models(self):
        from .lab import LabModels
        with self.lab_lock:
            if self.lab is None:
                self.lab = LabModels(self)
            return self.lab

    def asr_options(self):
        """Speech models the Call page can switch between: the default one and every export in models/asr-deploy."""
        options, seen = [], set()
        for m in asr_catalog():
            ready = m["path"] == self.asr_name or m["path"] in self.asr_extra
            options.append(dict(id=m["path"], title=m["title"], note=m["note"], loaded=ready,
                                error=self.asr_extra_errors.get(m["path"])))
            seen.add(m["path"])
        if self.asr_name not in seen:
            options.insert(0, dict(id=self.asr_name, title=self.asr_name.split("/")[-1], note="", loaded=True, error=None))
        return options

    def require_asr(self, asr_id=None):
        """The Call page's speech model: the default one, or another export loaded once on first use."""
        if not asr_id or asr_id == self.asr_name:
            return self.require("asr")
        if asr_id not in {m["path"] for m in asr_catalog()}:
            raise RuntimeError(f"Unknown speech model {asr_id}")
        with self.asr_extra_lock:
            if asr_id not in self.asr_extra:
                from .speech import WhisperSTT
                try:
                    asr = WhisperSTT(model=str(project_path(asr_id)), device=os.getenv("DL_WHISPER_DEVICE", "cpu"),
                                     compute_type=os.getenv("DL_WHISPER_COMPUTE_TYPE", "int8"), language=self.asr_language)
                    asr._transcribe(_wav(b"\0\0" * 16000, 16000), self.asr_language)
                except Exception as exc:
                    self.asr_extra_errors[asr_id] = _short(exc)
                    raise
                self.asr_extra[asr_id] = asr
                self.asr_extra_errors.pop(asr_id, None)
            return self.asr_extra[asr_id]

    def require(self, name):
        self.events[name].wait()
        if name in self.errors:
            raise RuntimeError(f"{name} unavailable ({self.errors[name]})")
        return self.parts[name]

    def status(self):
        def state(name):
            if not self.events[name].is_set():
                return "loading"
            return "error" if name in self.errors else "ready"
        s = self.settings
        deployed = project_path(DEPLOYED_ASR_RECORD)
        finetuned = deployed.is_file() and json.loads(deployed.read_text(encoding="utf-8"))["ct2_directory"] == self.asr_name
        return dict(llm=f"{s.provider}:{s.model}", llm_error=self.llm_error, llm_default=s.provider, llm_options=self.llm_options(),
                    asr=self.asr_name, asr_finetuned=finetuned, asr_options=self.asr_options(),
                    asr_device=os.getenv("DL_WHISPER_DEVICE", "cpu"), asr_language=self.asr_language or "auto",
                    tts=self.tts_provider, voices=self.voices(),
                    rag_default=s.rag, top_k=s.top_k, threshold=s.threshold, history_turns=s.history_turns,
                    end_of_speech_s=self.vad_options["min_silence_duration"],
                    components={n: state(n) for n in self.events}, errors=self.errors)

    def reset(self):
        with self.turn_lock:
            if self.dialogue:
                self.dialogue.reset()

    def _dialogue(self):
        if self.provider is None:
            raise RuntimeError(f"LLM not configured ({self.llm_error})")
        if self.dialogue is None:
            s = self.settings
            self.dialogue = Dialogue(self.provider, self.require("retrieval"), s.rag, s.threshold, s.history_turns, s.top_k)
        return self.dialogue

    def turn(self, text=None, wav=None, mode="rag", speak=True, voice=None):
        result = dict(mode=mode)
        with self.turn_lock:
            try:
                if wav is not None:
                    started = time.perf_counter()
                    text, language, _ = self.require("asr")._transcribe(wav, self.asr_language)
                    result.update(transcript=text, asr_language=language, asr_ms=(time.perf_counter()-started)*1000)
                    if not any(ch.isalpha() for ch in text):  # silence often decodes to "." or nothing
                        result["error"] = "No speech recognised. Try again, closer to the microphone."
                        return result
                if mode == "retrieve":
                    started = time.perf_counter()
                    s = self.settings
                    result["passages"] = self.require("retrieval").search(text, k=s.top_k, threshold=s.threshold)
                    result["retrieval_ms"] = (time.perf_counter()-started)*1000
                    return result
                dialogue = self._dialogue()
                dialogue.rag = mode == "rag"
                result.update(dialogue.answer(text))
            except Exception as exc:
                logger.exception("Turn failed")
                result["error"] = _short(exc)
                return result
        if speak:
            try:
                started = time.perf_counter()
                tts = self.require(voice or self.tts_provider)
                pcm = tts._render(spoken_text(result["text"]))
                result["tts_ms"] = (time.perf_counter()-started)*1000
                result["audio"] = base64.b64encode(_wav(pcm, tts.sample_rate)).decode()
            except Exception as exc:
                logger.exception("TTS failed")
                result["tts_error"] = _short(exc)
        return result


def _wav(pcm, rate):
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(rate)
        out.writeframes(pcm)
    return buffer.getvalue()


DEMO_LOGIN_PAGE = """<!doctype html><html><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>Voice assistant demo</title>
<style>body{font-family:system-ui,sans-serif;background:#0f172a;color:#e2e8f0;display:grid;place-items:center;height:100vh;margin:0}
form{background:#1e293b;padding:28px;border-radius:12px;width:min(320px,86vw)}input,button{width:100%;box-sizing:border-box;padding:10px;margin-top:10px;border-radius:8px;border:1px solid #475569;font-size:16px}
button{background:#2563eb;color:white;border:0}p{color:#f87171;margin:8px 0 0}</style></head>
<body><form method="post" action="/demo-login"><b>Urdu-English voice assistant</b><br><small>Enter the demo passcode</small>
<input type="hidden" name="next" value="{next}"><input name="code" type="password" autofocus autocomplete="off">
<button>Open</button>{error}</form></body></html>"""


def make_app(engine, port):
    allowed_origins = {f"http://127.0.0.1:{port}", f"http://localhost:{port}"}
    passcode = os.getenv("DL_DEMO_PASSCODE", "").strip()
    remote_suffix = os.getenv("DL_DEMO_ORIGIN_SUFFIX", ".trycloudflare.com").strip()
    import hashlib, hmac
    token = hashlib.sha256(("dl-demo:" + passcode).encode()).hexdigest() if passcode else ""

    def origin_ok(request):
        origin = request.headers.get("Origin") or ""
        if origin in allowed_origins:
            return True
        # Remote demo (tunnel): only with a passcode set, only https, only the tunnel's domain.
        return bool(passcode) and origin.startswith("https://") and origin.endswith(remote_suffix)

    def signed_in(request):
        return bool(passcode) and hmac.compare_digest(request.cookies.get("dl_demo", ""), token)

    @web.middleware
    async def demo_gate(request, handler):
        if not passcode:
            if "Cf-Connecting-Ip" in request.headers:
                raise web.HTTPForbidden(text="Remote access needs DL_DEMO_PASSCODE")
            return await handler(request)
        if request.path == "/demo-login":
            return await handler(request)
        local = request.remote in ("127.0.0.1", "::1") and "Cf-Connecting-Ip" not in request.headers
        if local or signed_in(request):
            return await handler(request)
        if request.method == "GET" and request.path in ("/", "/lab"):
            html = DEMO_LOGIN_PAGE.replace("{next}", request.path).replace("{error}", "")
            return web.Response(text=html, content_type="text/html")
        raise web.HTTPUnauthorized(text="Demo passcode required")

    async def demo_login(request):
        form = await request.post()
        nxt = form.get("next", "/")
        nxt = nxt if nxt in ("/", "/lab") else "/"
        if passcode and hmac.compare_digest(str(form.get("code", "")).strip(), passcode):
            response = web.HTTPFound(nxt)
            response.set_cookie("dl_demo", token, max_age=12*3600, httponly=True, secure=True, samesite="Lax")
            raise response
        await asyncio.sleep(1.5)
        html = DEMO_LOGIN_PAGE.replace("{next}", nxt).replace("{error}", "<p>Wrong passcode</p>")
        return web.Response(text=html, content_type="text/html", status=401)

    async def page(_):
        return web.FileResponse(PAGE)

    async def status(_):
        return web.json_response(engine.status())

    async def reset(_):
        await asyncio.to_thread(engine.reset)
        return web.json_response({"ok": True})

    async def turn(request):
        mode = request.query.get("mode", "rag")
        if mode not in MODES:
            raise web.HTTPBadRequest(text="mode must be rag, norag or retrieve")
        speak = request.query.get("speak", "1") == "1"
        voice = request.query.get("voice", engine.tts_provider)
        if voice not in VOICES:
            raise web.HTTPBadRequest(text="voice must be piper or elevenlabs")
        if request.content_type == "audio/wav":
            wav = await request.read()
            result = await asyncio.to_thread(engine.turn, wav=wav, mode=mode, speak=speak, voice=voice)
        else:
            text = ((await request.json()).get("text") or "").strip()
            if not text:
                raise web.HTTPBadRequest(text="Empty question")
            result = await asyncio.to_thread(engine.turn, text=text, mode=mode, speak=speak, voice=voice)
        return web.json_response(result, dumps=lambda o: json.dumps(o, ensure_ascii=False))

    async def lab_page(_):
        import re
        from .lab import LANES
        lanes = json.dumps([dict(key=l.key, title=l.title) for l in LANES], ensure_ascii=False)
        html = re.sub(r"/\*LANES\*/.*?/\*END\*/", lambda _m: lanes, LAB_PAGE.read_text(encoding="utf-8"), count=1, flags=re.S)
        return web.Response(text=html, content_type="text/html")

    async def lab_status(_):
        status = engine.lab.status() if engine.lab else {"state": "not_loaded"}
        return web.json_response(status)

    async def lab_cards(_):
        from .lab import load_cards
        return web.json_response([c for c in load_cards() if c.get("source") != "fleurs-test"], dumps=lambda o: json.dumps(o, ensure_ascii=False))

    def recordings_folder():
        return Path(__file__).resolve().parents[1]/os.getenv("DL_LAB_RECORDINGS", "card recordings")

    def recording_files():
        """Recorded card readings: files named 1.ogg, 2.wav, ... in the recordings folder, number n = card n."""
        folder, found = recordings_folder(), {}
        if folder.is_dir():
            for f in folder.iterdir():
                if f.is_file() and f.stem.isdigit() and f.suffix.lower() in RECORDING_TYPES:
                    found.setdefault(int(f.stem), f)
        return found

    async def lab_recordings(_):
        from .lab import load_cards
        cards, files = load_cards(), recording_files()
        listed = [dict(n=n, card=cards[n-1]["id"], name=f.name, bytes=f.stat().st_size)
                  for n, f in sorted(files.items()) if 1 <= n <= len(cards) and cards[n-1].get("source") != "fleurs-test"]
        return web.json_response(dict(folder=recordings_folder().name, files=listed))

    async def lab_recording(request):
        name = request.match_info["n"]
        from .lab import load_cards
        cards = load_cards()
        i = int(name) if name.isdigit() else 0
        f = recording_files().get(i) if 1 <= i <= len(cards) and cards[i-1].get("source") != "fleurs-test" else None
        if f is None:
            raise web.HTTPNotFound(text="No recording with that number")
        return web.FileResponse(f, headers={"Content-Type": RECORDING_TYPES[f.suffix.lower()], "Cache-Control": "no-store"})

    async def lab(request):
        if not origin_ok(request):
            raise web.HTTPForbidden(text="Open the UI from this server's own address")
        from .lab import LabSession, diagnostic_language
        mode = request.query.get("mode", "auto")
        try:
            diagnostic_language(mode)
        except KeyError:
            raise web.HTTPBadRequest(text="Invalid lab mode")
        ws = web.WebSocketResponse(heartbeat=30, max_msg_size=4*1024*1024)
        await ws.prepare(request)
        await LabSession(engine, ws, mode).run()
        return ws

    async def call(request):
        # Browsers do not apply CORS to WebSockets, so refuse pages from any other origin.
        if not origin_ok(request):
            raise web.HTTPForbidden(text="Open the UI from this server's own address")
        ws = web.WebSocketResponse(heartbeat=30, max_msg_size=4*1024*1024)
        await ws.prepare(request)
        await CallSession(engine, ws).run()
        return ws

    app = web.Application(client_max_size=50*1024*1024, middlewares=[demo_gate])
    app.router.add_post("/demo-login", demo_login)
    app.add_routes([web.get("/", page), web.get("/api/status", status), web.get("/api/call", call),
                    web.post("/api/reset", reset), web.post("/api/turn", turn),
                    web.get("/lab", lab_page), web.get("/api/lab/status", lab_status),
                    web.get("/api/lab/cards", lab_cards), web.get("/api/lab", lab),
                    web.get("/api/lab/recordings", lab_recordings), web.get("/api/lab/recordings/{n}", lab_recording)])
    return app


def main():
    parser = argparse.ArgumentParser(description="Local web UI for the education voice assistant")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    engine = Engine()
    print(f"Open http://127.0.0.1:{args.port}  (Ctrl+C to stop)")
    # Loopback only: the microphone needs a secure context, and the UI has no authentication.
    web.run_app(make_app(engine, args.port), host="127.0.0.1", port=args.port, print=None)


if __name__ == "__main__":
    main()
