import asyncio
import io
import json
import logging
import os
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from threading import Lock
import urllib.error
import urllib.request
from time import perf_counter, time
from uuid import uuid4

from faster_whisper import WhisperModel
from livekit import rtc
from livekit.agents import stt, tts
from livekit.agents.language import LanguageCode
from livekit.agents.types import DEFAULT_API_CONNECT_OPTIONS
from piper import PiperVoice


logger = logging.getLogger(__name__)
HALLUCINATIONS = {"thank you", "thanks", "thanks for watching", "thank you for watching", "you", "bye"}


def whisper_transcript_path(session_id: str) -> Path | None:
    directory = os.getenv("DL_WHISPER_LOG_DIR", "data/sessions/transcripts").strip()
    return Path(directory) / f"{session_id}.txt" if directory else None


def build_whisper(
    transcript_path: Path | None = None,
    *,
    language: str | None = None,
    model: str | None = None,
    device: str | None = None,
    compute_type: str | None = None,
) -> "WhisperSTT":
    if language is None:
        language = os.getenv("DL_WHISPER_LANGUAGE", "ur").strip()
    return WhisperSTT(
        model=model or os.getenv("DL_WHISPER_MODEL", "small"),
        device=device or os.getenv("DL_WHISPER_DEVICE", "cpu"),
        compute_type=compute_type or os.getenv("DL_WHISPER_COMPUTE_TYPE", "int8"),
        language=None if language in {"", "auto"} else language,
        transcript_path=transcript_path,
    )


def _add_windows_cuda_bins() -> None:
    if sys.platform != "win32":
        return
    nvidia = Path(sys.prefix) / "Lib" / "site-packages" / "nvidia"
    path = os.environ.get("PATH", "").split(os.pathsep)
    # CTranslate2 needs cuBLAS 12 and cuDNN 9 DLLs. The training environment's CUDA PyTorch already
    # ships them, so reuse that folder instead of installing a second copy.
    project = Path(__file__).resolve().parents[1]
    directories = [Path(os.getenv("DL_CUDA_DLL_DIR", "")) if os.getenv("DL_CUDA_DLL_DIR") else Path(sys.prefix) / "cuda-bin"]
    directories.extend(nvidia / library / "bin" for library in ("cublas", "cudnn", "cuda_nvrtc", "cuda_runtime"))
    for directory in directories:
        if directory.is_dir() and str(directory) not in path:
            path.insert(0, str(directory))
    # Fallback searched last, so this app's own CPU PyTorch DLLs keep priority.
    fallback = project / ".venv-train" / "Lib" / "site-packages" / "torch" / "lib"
    if fallback.is_dir() and str(fallback) not in path:
        path.append(str(fallback))
    os.environ["PATH"] = os.pathsep.join(path)


class WhisperSTT(stt.STT):
    def __init__(
        self,
        model: str,
        device: str,
        compute_type: str,
        language: str | None,
        transcript_path: Path | None = None,
        on_result=None,
    ):
        super().__init__(capabilities=stt.STTCapabilities(streaming=False, interim_results=False))
        self._on_result = on_result
        if device == "cuda":
            _add_windows_cuda_bins()
        self._whisper = WhisperModel(model, device=device, compute_type=compute_type)
        self._language = language
        self._transcript_path = transcript_path
        self._lock = Lock()

    def _transcribe(self, wav: bytes, language: str | None) -> tuple[str, str, float]:
        with self._lock:
            started_wall = time()
            started = perf_counter()
            segments, info = self._whisper.transcribe(
                io.BytesIO(wav), language=language, task="transcribe",
                beam_size=1, condition_on_previous_text=False, temperature=0.0,
            )
            # Drop segments Whisper itself marks as probable non-speech (its standard
            # no_speech_prob/avg_logprob rule), and the stock phrases it invents on very short
            # noise or echo clips ("Thank you.").
            kept = [s for s in segments if not (s.no_speech_prob > 0.6 and s.avg_logprob < -1.0)]
            text = " ".join(segment.text.strip() for segment in kept).strip()
            if info.duration < 1.5 and re.sub(r"[^a-z ]", "", text.lower()).strip() in HALLUCINATIONS:
                text = ""
            decode_ms = (perf_counter() - started) * 1000
            self._log_transcript(text, info.language, decode_ms)
            if self._on_result:
                self._on_result(text, info.language, decode_ms, started_wall, time())
            return text, info.language, decode_ms

    def _log_transcript(self, text: str, language: str, decode_ms: float) -> None:
        path = self._transcript_path
        if path is None:
            return
        timestamp = datetime.now(timezone.utc).isoformat(timespec="milliseconds")
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("a", encoding="utf-8") as log:
                log.write(f"[{timestamp}] [{language}] {text}\t[Whisper {decode_ms:.0f} ms]\n")
        except OSError:
            logger.exception("Could not write Whisper transcript to %s", path)

    async def _recognize_impl(self, buffer, *, language=None, conn_options):
        audio = rtc.combine_audio_frames(buffer)
        hint = language if isinstance(language, str) and language else self._language
        text, detected, decode_ms = await asyncio.to_thread(self._transcribe, audio.to_wav_bytes(), hint)
        return stt.SpeechEvent(
            type=stt.SpeechEventType.FINAL_TRANSCRIPT,
            alternatives=[stt.SpeechData(
                language=LanguageCode(detected), text=text, metadata={"whisper_decode_ms": decode_ms},
            )],
        )


class PiperTTS(tts.TTS):
    def __init__(self, urdu_path: Path, english_path: Path | None = None):
        self._urdu = self._load_voice(urdu_path)
        self._english = self._load_voice(english_path) if english_path else None
        rate = self._urdu.config.sample_rate
        if self._english and self._english.config.sample_rate != rate:
            raise ValueError("The lab's English and Urdu Piper voices must have the same sample rate.")
        super().__init__(capabilities=tts.TTSCapabilities(streaming=False), sample_rate=rate, num_channels=1)
        self._lock = Lock()

    @staticmethod
    def _load_voice(path: Path) -> PiperVoice:
        if not path.is_file() or not Path(f"{path}.json").is_file():
            raise FileNotFoundError(f"Piper needs both {path} and {path}.json. See README.md.")
        return PiperVoice.load(path)

    def _render(self, text: str) -> bytes:
        voice = self._urdu
        if self._english and not re.search(r"[\u0600-\u06ff\u0750-\u077f\u08a0-\u08ff]", text):
            voice = self._english
        with self._lock:
            return b"".join(chunk.audio_int16_bytes for chunk in voice.synthesize(text))

    def synthesize(self, text: str, *, conn_options=DEFAULT_API_CONNECT_OPTIONS) -> tts.ChunkedStream:
        return _PiperStream(tts=self, input_text=text, conn_options=conn_options)


class _PiperStream(tts.ChunkedStream):
    async def _run(self, output_emitter: tts.AudioEmitter) -> None:
        output_emitter.initialize(
            request_id=uuid4().hex, sample_rate=self._tts.sample_rate, num_channels=1,
            mime_type="audio/pcm", frame_size_ms=20,
        )
        pcm = await asyncio.to_thread(self._tts._render, self._input_text)
        if pcm:
            output_emitter.push(pcm)


class ElevenLabsTTS(tts.TTS):
    """ElevenLabs cloud TTS over its REST API, returning raw PCM.

    Urdu needs the Eleven v3 family (Multilingual v2 and Flash v2.5 do not list Urdu).
    The whole reply is synthesised in one request, like the local Piper path.
    """

    def __init__(self, api_key: str, voice_id: str, model: str = "eleven_v3", sample_rate: int = 22050):
        if not api_key:
            raise ValueError("Set ELEVEN_API_KEY in .env")
        if not voice_id:
            raise ValueError("Set DL_ELEVENLABS_VOICE_ID in .env (copy a voice ID from ElevenLabs)")
        super().__init__(capabilities=tts.TTSCapabilities(streaming=False), sample_rate=sample_rate, num_channels=1)
        self._key, self._voice, self._model = api_key, voice_id, model

    def _render(self, text: str) -> bytes:
        url = (f"https://api.elevenlabs.io/v1/text-to-speech/{self._voice}"
               f"?output_format=pcm_{self.sample_rate}")
        body = json.dumps({"text": text, "model_id": self._model}).encode("utf-8")
        request = urllib.request.Request(url, data=body, method="POST", headers={
            "xi-api-key": self._key, "Content-Type": "application/json", "Accept": "audio/pcm"})
        try:
            with urllib.request.urlopen(request, timeout=60) as response:
                return response.read()
        except urllib.error.HTTPError as error:
            detail = error.read().decode("utf-8", "replace")[:300]
            raise RuntimeError(f"ElevenLabs TTS failed ({error.code}): {detail}") from None

    def synthesize(self, text: str, *, conn_options=DEFAULT_API_CONNECT_OPTIONS) -> tts.ChunkedStream:
        return _PiperStream(tts=self, input_text=text, conn_options=conn_options)
