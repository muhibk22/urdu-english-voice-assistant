"""ASR Lab: one microphone, three Whisper decoders side by side.

The main session compares A0 with every exported model in models/asr-deploy (A1, A5, ...) with automatic language
detection. A separate diagnostic session fixes one language across all three.
While the user speaks, every lane re-decodes the growing utterance about once per
DL_LAB_PARTIAL_S seconds (a lane that is still busy skips a round). Words that two consecutive
partial transcripts agree on are marked stable; the rest may still change. When Silero VAD ends
the utterance, each lane decodes it once more for its final transcript. If a read-this card is
active, the finals are scored against it with the repository's frozen text normaliser.

Messages from the browser: binary 16 kHz mono PCM16 microphone audio, and JSON objects with a
"type" of mic, partials, reference, replay or play. Messages to the browser: JSON events; a "audio" event
is followed by one binary PCM16 frame.
"""
import asyncio
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import json
import logging
import os
from pathlib import Path
import threading
import time
import urllib.request

import numpy as np
from aiohttp import WSMsgType
from livekit import rtc
from livekit.agents.vad import VADEventType

from common.paths import project_path
from evaluation.normalize_text import normalize
from .config import PRETRAINED_ASR, asr_catalog
from .speech import guard_segments, guards_on

RATE = 16000
PRETRAINED_REPO = "Systran/faster-whisper-small"
CARDS_PATH = Path(__file__).with_name("lab_cards.json")
HISTORY = 30  # utterances kept in memory for replay
logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Lane:
    key: str
    title: str
    model: str  # "pretrained" or "finetuned"
    language: str | None


MAX_LANES = int(os.getenv("DL_LAB_MAX_LANES", "4"))  # A0 + up to three exported models fit a 6 GB GPU


def build_lanes():
    """Lane A is always pretrained Whisper Small (A0). The next lanes are the exported models in
    models/asr-deploy (deployed A1 first), or the folder names listed in DL_LAB_MODELS, in that order."""
    catalog = {m["id"]: m for m in asr_catalog()}
    wanted = [x.strip() for x in os.getenv("DL_LAB_MODELS", "").split(",") if x.strip()]
    chosen = [catalog[x] for x in wanted if x in catalog] if wanted else list(catalog.values())
    lanes = [Lane("a", "A0 pretrained", "pretrained", None)]
    for model in chosen[:MAX_LANES - 1]:
        lanes.append(Lane(chr(ord("a") + len(lanes)), model["title"], model["id"], None))
    return tuple(lanes)


LANES = build_lanes()


def diagnostic_language(mode):
    return {"auto": None, "diagnostic-ur": "ur", "diagnostic-en": "en"}[mode]


def transcribe(model, audio, language=None, vad=False):
    return model.transcribe(audio, language=language, task="transcribe", beam_size=1,
                            temperature=0.0, condition_on_previous_text=False, vad_filter=vad)


# ---- models ----------------------------------------------------------------------------------------

def ensure_pretrained():
    """The pretrained CTranslate2 Whisper Small the app falls back to, downloaded once if missing."""
    path = project_path(PRETRAINED_ASR)
    if (path/"model.bin").is_file():
        return path
    from faster_whisper.utils import download_model
    revision = path.name
    download_model(PRETRAINED_REPO, output_dir=str(path), revision=revision)
    return path


def finetuned_path():
    path = project_path("models/asr-deploy/A1-run003-ct2-fp16")
    return path if (path/"model.bin").is_file() else None


def lane_models():
    paths = {"pretrained": ensure_pretrained(), **{m["id"]: project_path(m["path"]) for m in asr_catalog()}}
    paths = {lane.model: paths.get(lane.model) for lane in LANES}
    for kind, path in paths.items():
        if not path or not (path/"model.bin").is_file():
            raise FileNotFoundError(f"Missing {kind} export. See docs/ASR_LAB.md")
    return paths


def pick_device():
    wanted = os.getenv("DL_LAB_DEVICE", "auto").strip().lower()
    if wanted in {"cuda", "cpu"}:
        return wanted
    try:
        import ctranslate2
        return "cuda" if ctranslate2.get_cuda_device_count() > 0 else "cpu"
    except Exception:  # noqa: BLE001
        return "cpu"


def load_whisper(path, device):
    from faster_whisper import WhisperModel
    if device == "cuda":
        from .speech import _add_windows_cuda_bins
        _add_windows_cuda_bins()
    compute = os.getenv("DL_LAB_COMPUTE_TYPE") or ("float16" if device == "cuda" else "int8")
    threads = max(2, (os.cpu_count() or 6)//3)
    return WhisperModel(str(path), device=device, compute_type=compute, cpu_threads=threads), compute


# ---- text analysis --------------------------------------------------------------------------------

def _script(ch):
    o = ord(ch)
    if 0x0600 <= o <= 0x06FF or 0x0750 <= o <= 0x077F or 0x08A0 <= o <= 0x08FF or 0xFB50 <= o <= 0xFEFF:
        return "urdu"
    if 0x0900 <= o <= 0x097F:
        return "devanagari"
    if ch.isascii() and ch.isalpha():
        return "latin"
    return None


def script_info(text):
    """Letters per script and a short label such as urdu, latin, urdu+latin or devanagari."""
    counts = {"urdu": 0, "devanagari": 0, "latin": 0}
    for ch in text:
        name = _script(ch)
        if name:
            counts[name] += 1
    total = sum(counts.values())
    present = [s for s in ("urdu", "devanagari", "latin") if total and counts[s] >= max(2, 0.1*total)]
    return {"counts": counts, "label": "+".join(present) or "none"}


def wrong_script(reference, hypothesis):
    """True when the hypothesis leans on a script the reference does not use (and always for Devanagari)."""
    hyp = script_info(hypothesis)
    if "devanagari" in hyp["label"]:
        return True
    if not reference:
        return False
    ref = script_info(reference)["counts"]
    total = sum(hyp["counts"].values()) or 1
    return any(n/total >= 0.2 and ref[s] == 0 for s, n in hyp["counts"].items())


def stable_words(previous, current):
    """Number of leading words two consecutive partial transcripts agree on."""
    a, b = normalize(previous).split(), normalize(current).split()
    n = 0
    while n < min(len(a), len(b)) and a[n] == b[n]:
        n += 1
    return n


def score(reference, hypothesis):
    """WER, CER and a word alignment on normalised text, as the offline evaluation does."""
    import jiwer
    ref, hyp = normalize(reference), normalize(hypothesis)
    ref_words = ref.split()
    if not ref_words:
        return None
    if not hyp:
        return dict(wer=1.0, cer=1.0, errors=len(ref_words), ref_words=len(ref_words), char_edits=len(ref),
                    ref_chars=len(ref), substitutions=0, deletions=len(ref_words), insertions=0,
                    alignment=[{"op": "del", "ref": w} for w in ref_words])
    words = jiwer.process_words(ref, hyp)
    chars = jiwer.process_characters(ref, hyp)
    r, h = words.references[0], words.hypotheses[0]
    alignment = []
    for chunk in words.alignments[0]:
        if chunk.type == "equal":
            alignment += [{"op": "ok", "hyp": w} for w in h[chunk.hyp_start_idx:chunk.hyp_end_idx]]
        elif chunk.type == "substitute":
            alignment += [{"op": "sub", "hyp": hw, "ref": rw} for hw, rw in
                          zip(h[chunk.hyp_start_idx:chunk.hyp_end_idx], r[chunk.ref_start_idx:chunk.ref_end_idx])]
        elif chunk.type == "insert":
            alignment += [{"op": "ins", "hyp": w} for w in h[chunk.hyp_start_idx:chunk.hyp_end_idx]]
        elif chunk.type == "delete":
            alignment += [{"op": "del", "ref": w} for w in r[chunk.ref_start_idx:chunk.ref_end_idx]]
    errors = words.substitutions + words.deletions + words.insertions
    char_edits = chars.substitutions + chars.deletions + chars.insertions
    return dict(wer=errors/len(ref_words), cer=char_edits/max(1, len(ref)), errors=errors, ref_words=len(ref_words),
                char_edits=char_edits, ref_chars=len(ref), substitutions=words.substitutions,
                deletions=words.deletions, insertions=words.insertions, alignment=alignment)


def score_prefix(reference, hypothesis):
    """Live score of a partial transcript: errors only over the part of the card heard so far.

    The reference words after the last word the hypothesis reached are not counted as deletions,
    because the speaker has not said them yet."""
    full = score(reference, hypothesis)
    if full is None:
        return None
    ops = full["alignment"]
    trailing = 0
    while trailing < len(ops) and ops[len(ops) - 1 - trailing]["op"] == "del":
        trailing += 1
    heard = full["ref_words"] - trailing
    if heard <= 0:
        return dict(wer=None, heard=0, total=full["ref_words"], errors=0)
    errors = full["errors"] - trailing
    return dict(wer=errors/heard, heard=heard, total=full["ref_words"], errors=errors)


def has_words(text):
    """True when a transcript holds at least one word of two or more letters (any script)."""
    return any(len(w) >= 2 and any(ch.isalpha() for ch in w) for w in normalize(text).split())


def noise_reason(speech_s, texts, min_speech_s):
    """Why an utterance should be ignored as noise, or None when it is real speech."""
    if speech_s < min_speech_s:
        return f"too short ({speech_s:.2f} s of speech)"
    if not any(has_words(t) for t in texts):
        return "no words recognised"
    return None


def vad_filter():
    return os.getenv("DL_WHISPER_VAD_FILTER", "false").strip().lower() == "true"


def load_cards():
    return json.loads(CARDS_PATH.read_text(encoding="utf-8"))


# ---- shared models ---------------------------------------------------------------------------------

class LabModels:
    """Three lane models, loaded in the background on the first visit to the lab."""

    def __init__(self, engine=None):
        self.engine = engine
        self.device = pick_device()
        self.compute = None
        self.paths = {}
        self.models, self.locks, self.errors = {}, {lane.key: threading.Lock() for lane in LANES}, {}
        self.ready = threading.Event()
        self.pool = ThreadPoolExecutor(max_workers=len(LANES) + 1, thread_name_prefix="lab")
        self.partial_s = float(os.getenv("DL_LAB_PARTIAL_S", "1.0"))
        self.min_speech_s = float(os.getenv("DL_MIN_UTTERANCE_S", "0.5"))
        threading.Thread(target=self._load, daemon=True).start()

    def _load(self):
        try:
            if self.device == "cuda":
                self.free_llm()
            self.paths = lane_models()
            silence = np.zeros(RATE, dtype=np.float32)
            for lane in LANES:
                model, self.compute = load_whisper(self.paths[lane.model], self.device)
                list(model.transcribe(silence, language=lane.language or "en", beam_size=1)[0])  # warm-up
                self.models[lane.key] = model
        except Exception as exc:  # noqa: BLE001
            logger.exception("ASR Lab models failed to load")
            self.errors["models"] = f"{type(exc).__name__}: {str(exc)[:300]}"
        finally:
            self.ready.set()

    def free_llm(self):
        """Ask Ollama to unload its model so all GPU memory goes to the three Whisper lanes."""
        settings = getattr(self.engine, "settings", None)
        if not settings or settings.provider != "ollama" or os.getenv("DL_LAB_FREE_LLM", "true").lower() != "true":
            return
        try:
            body = json.dumps({"model": settings.model, "keep_alive": 0}).encode()
            urllib.request.urlopen(urllib.request.Request(f"{settings.ollama_url}/api/generate", body,
                                   {"Content-Type": "application/json"}), timeout=10).read()
            logger.info("Unloaded %s from Ollama for the ASR Lab", settings.model)
        except Exception as exc:  # noqa: BLE001
            logger.info("Could not unload the Ollama model: %s", exc)

    def status(self, mode="auto"):
        finetuned = finetuned_path()
        return dict(mode=mode, state="loading" if not self.ready.is_set() else ("error" if self.errors else "ready"),
                    errors=self.errors, device=self.device, compute=self.compute, partial_s=self.partial_s,
                    min_speech_s=self.min_speech_s, vad_filter=vad_filter(),
                    finetuned=bool(finetuned), finetuned_name=finetuned.name if finetuned else None,
                    lanes=[dict(key=l.key, title=l.title, model=l.model, language=diagnostic_language(mode) or "auto",
                                path=str(self.paths.get(l.model, "")).replace("\\", "/").split("/models/")[-1])
                           for l in LANES])

    def decode(self, key, audio, guards=True, mode="auto"):
        """Transcribe float32 16 kHz audio on one lane: text, language, probability and timing. With guards,
        Whisper's noise artefacts are cut (see speech.guard_segments) and the reasons are returned."""
        language = diagnostic_language(mode)
        with self.locks[key]:
            started = time.perf_counter()
            segments, info = transcribe(self.models[key], audio, language, vad_filter())
            if guards:
                text, cleaned = guard_segments(segments, len(audio)/RATE)
            else:
                kept = [s for s in segments if not (s.no_speech_prob > 0.6 and s.avg_logprob < -1.0)]
                text, cleaned = " ".join(s.text.strip() for s in kept).strip(), []
            decode_ms = (time.perf_counter() - started)*1000
        return dict(text=text, language=info.language, cleaned=cleaned,
                    guards=guards, mode=mode, probability=None if language else round(info.language_probability, 3),
                    decode_ms=round(decode_ms), rtf=round(decode_ms/1000/max(0.1, len(audio)/RATE), 3))


# ---- one browser connection -----------------------------------------------------------------------

class LabSession:
    def __init__(self, engine, ws, mode="auto"):
        diagnostic_language(mode)
        self.mode = mode
        self.engine, self.ws = engine, ws
        self.models = engine.lab_models()
        self.mic = False
        self.guards = guards_on()  # clean-up of Whisper's noise artefacts, same on all three lanes
        # Manual recording (Record/Stop or hold-to-talk): every frame between start and stop is one
        # utterance and the speech detector is bypassed. None while not recording.
        self.recording = None
        self.max_record_s = float(os.getenv("DL_MAX_RECORDING_S", "60"))
        self.vad = None
        self.partials = True  # "Final only" turns the live partial decodes off
        self.reference = None  # active read-this card
        self.utterance = None
        self.count = 0
        self.history = {}  # utterance number -> (pcm bytes, reference card active when it was spoken)
        self.lane_busy = {lane.key: False for lane in LANES}
        self.last_partial = {}
        self.round_at = 0.0
        self.send_lock = asyncio.Lock()
        self.tasks = set()

    async def _send(self, **event):
        async with self.send_lock:
            if not self.ws.closed:
                await self.ws.send_str(json.dumps(event, ensure_ascii=False))

    async def _send_audio(self, event, pcm):
        async with self.send_lock:
            if not self.ws.closed:
                await self.ws.send_str(json.dumps(event))
                await self.ws.send_bytes(pcm)

    def _job(self, fn, *args):
        return asyncio.get_running_loop().run_in_executor(self.models.pool, fn, *args)

    def _spawn(self, coro):
        task = asyncio.ensure_future(coro)
        self.tasks.add(task)
        task.add_done_callback(self.tasks.discard)
        return task

    async def run(self):
        await self._send(type="status", **self.models.status(self.mode))
        if not self.models.ready.is_set():
            await asyncio.to_thread(self.models.ready.wait)
            await self._send(type="status", **self.models.status(self.mode))
        vad, listener = None, None
        try:
            vad = (await asyncio.to_thread(self.engine.require, "vad")).stream()
            listener = asyncio.create_task(self._listen(vad))
        except RuntimeError as exc:
            await self._send(type="error", message=f"Voice activity detection unavailable: {exc}")
        self.vad = vad
        await self._send(type="guards", active=self.guards)
        try:
            async for message in self.ws:
                if message.type == WSMsgType.BINARY:
                    if self.mic and len(message.data) >= 2:
                        data = message.data[:len(message.data)//2*2]
                        if self.recording is not None:
                            self._record_frame(data)
                        elif vad is not None:
                            vad.push_frame(rtc.AudioFrame(data, RATE, 1, len(data)//2))
                elif message.type == WSMsgType.TEXT:
                    await self._control(json.loads(message.data))
                elif message.type == WSMsgType.ERROR:
                    break
        finally:
            for task in list(self.tasks):
                task.cancel()
            if listener:
                listener.cancel()
                await vad.aclose()

    async def _control(self, message):
        kind = message.get("type")
        if kind == "mic":
            active = bool(message.get("active"))
            if not active and self.recording is not None:
                await self._record("stop")  # turning the microphone off ends the recording and decodes it
            elif not active and self.utterance is not None and self.vad is not None:
                # Mid-utterance: 1 s of silence lets the speech detector end it, so it is decoded and
                # scored instead of being left half-open until the microphone comes back.
                silence = b"\0\0" * 640
                for _ in range(25):
                    self.vad.push_frame(rtc.AudioFrame(silence, RATE, 1, 640))
            self.mic = active
        elif kind == "record":
            await self._record(message.get("state"))
        elif kind == "guards":
            self.guards = bool(message.get("active"))
        elif kind == "partials":
            self.partials = bool(message.get("active"))
        elif kind == "reference":
            card = message.get("card")
            self.reference = card if isinstance(card, dict) and card.get("text") else None
        elif kind == "replay":
            n = message.get("n")
            if n in self.history:
                self._spawn(self._replay(n, bool(message.get("partials", True))))
        elif kind == "play":
            n = message.get("n")
            if n in self.history:
                await self._send_audio({"type": "audio", "n": n, "rate": RATE}, self.history[n][0])  # pcm

    # ---- manual recording ---------------------------------------------------------------------------

    async def _record(self, state):
        if state == "start":
            if not self.mic or self.recording is not None:
                return
            self.count += 1
            self.utterance_reference = self.reference
            self.recording, self.utterance, self.last_partial = bytearray(), None, {}
            self.round_at = time.monotonic()
            await self._send(type="utterance_start", n=self.count, manual=True,
                             reference=self.reference.get("id") if self.reference else None)
            return
        pcm, self.recording = self.recording, None
        if pcm is None:
            return
        n, reference = self.count, getattr(self, "utterance_reference", self.reference)
        if state == "cancel":
            await self._send(type="utterance_done", n=n, ignored=True, reason="discarded", manual=True)
            return
        pcm = bytes(pcm)
        seconds = len(pcm)/2/RATE
        self.history[n] = (pcm, reference, seconds)
        for old in sorted(self.history)[:-HISTORY]:
            del self.history[old]
        self._spawn(self._finals(n, pcm, reference, speech_s=seconds))

    def _record_frame(self, data):
        if len(self.recording) < self.max_record_s*RATE*2:
            self.recording += data
        if (self.partials and time.monotonic() - self.round_at >= self.models.partial_s
                and len(self.recording) >= RATE):
            self.round_at = time.monotonic()
            self._partial_round(self.count, bytes(self.recording))

    # ---- listening --------------------------------------------------------------------------------

    async def _listen(self, vad):
        try:
            async for event in vad:
                if event.type == VADEventType.START_OF_SPEECH:
                    self.count += 1
                    self.utterance_reference = self.reference  # the card on screen when speech began
                    self.utterance = bytearray(b"".join(f.data.tobytes() for f in event.frames))
                    self.last_partial = {}
                    self.round_at = time.monotonic()
                    await self._send(type="utterance_start", n=self.count,
                                     reference=self.reference.get("id") if self.reference else None)
                elif event.type == VADEventType.INFERENCE_DONE and event.speaking and self.utterance is not None:
                    self.utterance += b"".join(f.data.tobytes() for f in event.frames)
                    if (self.partials and time.monotonic() - self.round_at >= self.models.partial_s
                            and len(self.utterance) >= RATE):
                        self.round_at = time.monotonic()
                        self._partial_round(self.count, bytes(self.utterance))
                elif event.type == VADEventType.END_OF_SPEECH:
                    if not event.frames or self.utterance is None:
                        continue
                    pcm = rtc.combine_audio_frames(event.frames).data.tobytes()
                    n, self.utterance = self.count, None
                    reference = getattr(self, "utterance_reference", self.reference)
                    self.history[n] = (pcm, reference, event.speech_duration)
                    for old in sorted(self.history)[:-HISTORY]:
                        del self.history[old]
                    self._spawn(self._finals(n, pcm, reference, speech_s=event.speech_duration))
        except asyncio.CancelledError:
            raise
        except Exception:  # noqa: BLE001
            logger.exception("ASR Lab VAD loop stopped")

    def _partial_round(self, n, pcm):
        audio = np.frombuffer(pcm, dtype=np.int16).astype(np.float32)/32768
        for lane in LANES:
            if not self.lane_busy[lane.key]:
                self.lane_busy[lane.key] = True
                self._spawn(self._partial(lane.key, n, audio, getattr(self, "utterance_reference", None)))

    async def _partial(self, key, n, audio, reference=None):
        try:
            result = await self._job(self.models.decode, key, audio, self.guards, self.mode)
            previous = self.last_partial.get((n, key))
            stable = stable_words(previous["text"], result["text"]) if previous else 0
            revised = bool(previous) and stable < previous.get("stable", 0)
            self.last_partial[(n, key)] = {"text": result["text"], "stable": stable}
            live = await asyncio.to_thread(score_prefix, reference["text"], result["text"]) if reference else None
            await self._send(type="partial", n=n, lane=key, at_s=round(len(audio)/RATE, 2), stable=stable,
                             revised=revised, script=script_info(result["text"])["label"], live_score=live, **result)
        except Exception as exc:  # noqa: BLE001
            logger.exception("Partial decode failed")
            await self._send(type="error", message=f"Lane {key}: {type(exc).__name__}: {exc}")
        finally:
            self.lane_busy[key] = False

    async def _finals(self, n, pcm, reference, replay=False, speech_s=None):
        audio = np.frombuffer(pcm, dtype=np.int16).astype(np.float32)/32768
        duration = round(len(audio)/RATE, 2)
        speech_s = duration if speech_s is None else speech_s
        await self._send(type="utterance_end", n=n, duration_s=duration, speech_s=round(speech_s, 2), replay=replay)
        if speech_s < self.models.min_speech_s:  # a click or a cough: not worth decoding
            await self._send(type="utterance_done", n=n, replay=replay, ignored=True,
                             reason=noise_reason(speech_s, [], self.models.min_speech_s))
            return

        guards = self.guards

        async def one(lane):
            try:
                return lane, await self._job(self.models.decode, lane.key, audio, guards, self.mode)
            except Exception as exc:  # noqa: BLE001
                logger.exception("Final decode failed")
                await self._send(type="error", message=f"Lane {lane.key}: {type(exc).__name__}: {exc}")
                return lane, None

        results = [(lane, r) for lane, r in await asyncio.gather(*(one(lane) for lane in LANES)) if r is not None]
        reason = ("incomplete comparison" if len(results) != len(LANES) else
                  noise_reason(speech_s, [r["text"] for _, r in results], self.models.min_speech_s))
        for lane, result in results:
            event = dict(type="final", n=n, lane=lane.key, duration_s=duration, replay=replay,
                         script=script_info(result["text"])["label"], **result)
            if reference and not reason:
                event["reference"] = {"id": reference.get("id"), "category": reference.get("category")}
                event["score"] = await asyncio.to_thread(score, reference["text"], result["text"])
                event["wrong_script"] = wrong_script(reference["text"], result["text"])
            else:
                event["wrong_script"] = wrong_script("", result["text"])
            await self._send(**event)
        await self._send(type="utterance_done", n=n, replay=replay, ignored=bool(reason), reason=reason)

    async def _replay(self, n, partials):
        pcm, reference, speech_s = self.history[n]
        await self._send(type="replay_start", n=n)
        if partials:
            step = int(self.models.partial_s*RATE)*2
            self.last_partial = {k: v for k, v in self.last_partial.items() if k[0] != n}
            for end in range(RATE*2, len(pcm), step):
                started = time.monotonic()
                audio = np.frombuffer(pcm[:end], dtype=np.int16).astype(np.float32)/32768
                await asyncio.gather(*(self._partial(lane.key, n, audio, reference) for lane in LANES))
                await asyncio.sleep(max(0.0, self.models.partial_s - (time.monotonic() - started)))
        await self._finals(n, pcm, reference, replay=True, speech_s=speech_s)
