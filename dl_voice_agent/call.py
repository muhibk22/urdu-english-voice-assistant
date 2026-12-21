"""Hands-free voice call over a WebSocket.

The browser streams 16 kHz mono PCM16 microphone audio. Silero VAD finds where each utterance
ends, and the turn starts at once: Whisper -> retrieval -> streamed LLM reply. The reply is cut into
sentences; each sentence is synthesised while the previous one plays, and its audio is forwarded
in chunks as the TTS produces it. Speech from the user while the assistant is thinking or talking
cancels the reply (barge-in).

Whisper starts early, as soon as a pause begins, so the transcript is usually ready by the time the
pause is long enough to end the turn. If the user keeps talking, that early transcript is dropped.

A cancelled reply settles the conversation history at once (keeping only what was spoken), so the
next question never waits for an abandoned LLM or TTS request to finish. Slow work runs on the
engine's own thread pool, never on the one Silero VAD uses for its 32 ms inference steps.

Messages from the browser: binary microphone audio, and JSON objects with a "type" of
call, text, settings, record, playback, stop or reset. Messages to the browser: JSON events, each audio
event followed by one binary PCM16 frame.
"""
import asyncio
import functools
import json
import logging
import os
import re
import threading
from collections import deque
import time

import numpy as np
from aiohttp import WSMsgType
from livekit import rtc
from livekit.agents.vad import VADEventType

from .dialogue import GREETING, URDU_SCRIPT, Dialogue, SpeechChunker

RATE = 16000
MODES = {"rag", "norag", "retrieve"}
VOICES = {"piper", "elevenlabs"}
PREFETCH = 2  # sentences being synthesised at once: the one being sent and the next
DUCK_S = 0.15  # speech over the reply after which the page turns the reply down
RECHECK_S = 0.6  # more speech before a failed barge-in check is repeated
ECHO_SHARE = 0.7  # share of heard words found in the reply that marks the sound as echo
ECHO_MATCH = 0.75  # loudness-pattern correlation with the playing reply that marks the sound as echo
WORD = re.compile(r"[^\W\d_]{2,}")  # words of two or more letters, any script
logger = logging.getLogger(__name__)


def _now():
    return time.perf_counter()


def _ms(start, end=None):
    return round(((end or _now()) - start) * 1000)


def _words(text):
    return [w.lower() for w in WORD.findall(text or "")]


def _echo_score(mic, reply, rate, offset):
    """How closely the microphone clip follows the reply audio that was playing at the same time.

    Compares 10 ms loudness envelopes (log RMS) by correlation, at every lag up to 1 s either side of
    where the clip should sit in the reply (offset, in seconds from the start of playback), because
    output and input latency are not known exactly. Echo of the reply scores near 1; the user's voice,
    with or without some echo under it, scores low.
    """
    x = np.frombuffer(mic, dtype=np.int16).astype(np.float32)
    y = np.frombuffer(reply, dtype=np.int16).astype(np.float32)
    if rate != RATE and len(y):
        y = np.interp(np.arange(0, len(y) - 1, rate / RATE), np.arange(len(y)), y)
    start = max(0, int((offset - 1.0) * RATE))
    y = y[start:max(start, int((offset + 1.0) * RATE) + len(x))]

    def envelope(a, hop=160):
        n = len(a) // hop
        return np.log1p(np.sqrt((a[:n * hop].reshape(n, hop) ** 2).mean(axis=1)))

    ex, ey = envelope(x), envelope(y)
    if len(ex) < 20 or len(ey) < len(ex) or ex.std() < 1e-6:
        return 0.0
    ex = (ex - ex.mean()) / ex.std()
    windows = np.lib.stride_tricks.sliding_window_view(ey, len(ex))
    spread = windows.std(axis=1)
    ok = spread > 1e-6
    if not ok.any():
        return 0.0
    scores = ((windows[ok] - windows[ok].mean(axis=1, keepdims=True)) / spread[ok, None] * ex).mean(axis=1)
    return float(scores.max())


def _quiet(future):
    """Mark an abandoned future's error as seen, so asyncio does not warn about it."""
    if not future.cancelled():
        future.exception()


class Turn:
    """One user question and the reply to it."""

    def __init__(self, number, source, previous):
        self.number, self.source, self.previous = number, source, previous
        self.cancel = threading.Event()
        self.released = asyncio.Event()  # history is settled: the next turn may use the dialogue
        self.finished = asyncio.Event()
        self.question = None
        self.remembered = False  # the full reply is in history
        self.spoken = []  # reply sentences whose audio has started to be sent
        self.started = _now()
        self.timings = {}
        self.task = None
        self.wake = None  # ends the wait for the next piece of a reply when the turn is cancelled


class CallSession:
    def __init__(self, engine, ws):
        self.engine, self.ws = engine, ws
        s = engine.settings
        self.dialogue = Dialogue(engine.provider, None, s.rag, s.threshold, s.history_turns, s.top_k)
        self.mode = "rag" if s.rag else "norag"
        self.voice = getattr(engine, "tts_provider", "piper")  # TTS used from the next reply on
        self.asr_id = None  # speech model chosen on the page; None = the engine's default
        self.speak, self.barge_in, self.mic = True, True, False
        # Barge-in: seconds of speech over the reply before Whisper checks it, the Silero probability
        # that counts as speech, and how many words the check must find.
        self.barge_in_s = float(os.getenv("DL_BARGE_IN_MIN_S", "0.4"))
        self.barge_in_threshold = float(os.getenv("DL_BARGE_IN_ACTIVATION", "0.5"))
        self.barge_in_words = int(os.getenv("DL_BARGE_IN_MIN_WORDS", "1"))
        self.recent = deque(maxlen=8)  # last 0.26 s of microphone audio, the lead-in of an interruption
        self.barge_check, self.ducked = None, False
        self.reply_words = set()  # words of the reply being spoken, to recognise its echo
        self.reply_pcm, self.reply_rate, self.reply_turn = bytearray(), RATE, None  # its audio, as sent
        self.playback_t0 = None  # when the browser started playing it
        self._reset_barge_in()
        self.early_asr_s = float(os.getenv("DL_EARLY_ASR_S", "0.2"))
        self.min_speech_s = float(os.getenv("DL_MIN_UTTERANCE_S", "0.0"))  # shorter sounds are not turns
        # Manual recording (Record/Stop or hold-to-talk): the browser decides where a turn starts and ends,
        # so pauses inside it do not split the question. None while not recording.
        self.recording = None
        self.max_record_s = float(os.getenv("DL_MAX_RECORDING_S", "60"))
        self.turn, self.count, self.carry = None, 0, ""
        self.playing = None  # number of the turn whose audio the browser is playing
        self.utterance = None  # PCM16 of the current utterance, rebuilt from the VAD's own frames
        self.early = None  # transcription started during the current pause
        self.greeted = False
        self.send_lock = asyncio.Lock()

    def _job(self, fn, *args):
        """Run blocking work on the engine's pool (the default pool is left to the VAD)."""
        pool = getattr(self.engine, "pool", None)
        return asyncio.get_running_loop().run_in_executor(pool, functools.partial(fn, *args))

    # ---- connection -------------------------------------------------------------------------------

    async def run(self):
        self.vad, listener = None, None
        try:
            vad = await self._job(self.engine.require, "vad")
            self.vad = vad.stream()
            listener = asyncio.create_task(self._listen())
        except RuntimeError as exc:  # typed questions still work without voice activity detection
            await self._send(type="error", message=f"Voice call unavailable: {exc}")
        await self._send(type="ready", mode=self.mode, rate=RATE, listening=self.vad is not None, tts=self.voice,
                         barge_in_min_s=self.barge_in_s, end_of_speech_s=self.engine.vad_options["min_silence_duration"])
        try:
            async for message in self.ws:
                if message.type == WSMsgType.BINARY:
                    self._audio(message.data)
                elif message.type == WSMsgType.TEXT:
                    await self._control(json.loads(message.data))
                elif message.type == WSMsgType.ERROR:
                    break
        finally:
            if self.turn:
                self.turn.cancel.set()
            if listener:
                listener.cancel()
                await self.vad.aclose()

    async def _send(self, **event):
        async with self.send_lock:
            if not self.ws.closed:
                await self.ws.send_str(json.dumps(event, ensure_ascii=False))

    async def _control(self, message):
        kind = message.get("type")
        if kind == "call":
            self.mic = bool(message.get("active"))
            if self.mic and not self.greeted and not self._busy():
                self.greeted = True
                self._start(Turn(self._next(), "greeting", None), text=GREETING)
            elif not self.mic:
                self.recording = None
                await self._interrupt("hangup")
        elif kind == "record":
            await self._record(message.get("state"))
        elif kind == "text":
            text = (message.get("text") or "").strip()
            if text:
                await self._interrupt("text")
                self._start(Turn(self._next(), "text", self.turn), text=text)
        elif kind == "settings":
            if message.get("mode") in MODES:
                self.mode = message["mode"]
            self.speak = bool(message.get("speak", self.speak))
            self.barge_in = bool(message.get("barge_in", self.barge_in))
            if message.get("voice") in VOICES:
                self.voice = message["voice"]
            asr_id = message.get("asr")
            if asr_id and asr_id != (self.asr_id or getattr(self.engine, "asr_name", None)) and hasattr(self.engine, "require_asr"):
                options = {o["id"]: o for o in self.engine.asr_options()}
                if asr_id in options:
                    self.asr_id = asr_id
                    title = options[asr_id]["title"]
                    await self._send(type="asr", asr=asr_id, title=title, loading=not options[asr_id]["loaded"])

                    async def warm():  # load in the background so the call keeps running meanwhile
                        try:
                            await self._job(self.engine.require_asr, asr_id)
                            await self._send(type="asr_ready", asr=asr_id, title=title)
                        except Exception as exc:  # noqa: BLE001
                            if self.asr_id == asr_id:
                                self.asr_id = None
                            await self._send(type="error", message=f"Could not load {title}: {exc}")
                    asyncio.ensure_future(warm()).add_done_callback(_quiet)
            llm = message.get("llm")
            provider = getattr(self.engine, "providers", {}).get(llm)
            if provider is not None and provider is not self.dialogue.provider:
                self.dialogue.provider = provider  # the history is kept: only the text model changes
                await self._send(type="llm", llm=llm, model=provider.model)
        elif kind == "playback":
            if message.get("state") == "start":
                self.playing = message.get("turn")
                if self.playing == self.reply_turn:
                    self.playback_t0 = _now()
            elif self.playing == message.get("turn"):
                self.playing = None
        elif kind == "stop":
            await self._interrupt("stop")
        elif kind == "reset":
            await self._interrupt("reset")
            if self.turn:
                await self.turn.released.wait()  # at most the turn's transcription
            self.dialogue.reset()
            self.carry = ""

    # ---- listening --------------------------------------------------------------------------------

    def _active(self):
        """The current turn, if it is still working and has not been cancelled."""
        turn = self.turn
        return turn if turn and not turn.finished.is_set() and not turn.cancel.is_set() else None

    def _busy(self):
        return self.playing is not None or self._active() is not None

    def _audio(self, data):
        if not self.mic or len(data) < 2:
            return
        if self.recording is not None:  # manual turn: keep everything, the pause detector is bypassed
            if len(self.recording) < self.max_record_s * RATE * 2:
                self.recording += data[:len(data)//2*2]
            return
        if self.vad is None:
            return
        if not self.barge_in and self._busy():
            return  # half duplex: ignore the microphone while the assistant has the floor
        self.vad.push_frame(rtc.AudioFrame(data[:len(data)//2*2], RATE, 1, len(data)//2))

    async def _record(self, state):
        """Record/Stop from the browser: start keeps all audio, stop turns it into one voice turn."""
        if state == "start":
            if not self.mic:
                return
            await self._interrupt("record")  # taking the floor stops the reply being spoken
            self.recording, self.utterance, self.early = bytearray(), None, None
            await self._send(type="user_speaking", manual=True)
            return
        pcm, self.recording = self.recording, None
        if pcm is None:
            return
        seconds = len(pcm) / 2 / RATE
        if state == "cancel":
            await self._send(type="user_silent", reason="cancelled", manual=True)
            return
        if seconds < max(self.min_speech_s, 0.3):
            logger.info("Ignored a %.2f s manual recording", seconds)
            await self._send(type="user_silent", reason="short", manual=True, seconds=round(seconds, 2))
            return
        wav = rtc.AudioFrame(bytes(pcm), RATE, 1, len(pcm)//2).to_wav_bytes()
        transcription = asyncio.ensure_future(self._transcribe(wav))
        self._start(Turn(self._next(), "voice", self.turn), transcription=transcription)

    async def _listen(self):
        try:
            async for event in self.vad:
                if event.type == VADEventType.START_OF_SPEECH:
                    # The VAD's speech buffer so far: prefix padding plus the first speech.
                    self.utterance, self.early = bytearray(b"".join(f.data.tobytes() for f in event.frames)), None
                    await self._send(type="user_speaking")
                elif event.type == VADEventType.INFERENCE_DONE:
                    if event.speaking and self.utterance is not None:
                        self._track_pause(event)
                    await self._track_barge_in(event)
                elif event.type == VADEventType.END_OF_SPEECH:
                    early, self.early, self.utterance = self.early, None, None
                    if not self._busy() and event.frames and event.speech_duration < self.min_speech_s:
                        logger.info("Ignored %.2f s of sound: shorter than DL_MIN_UTTERANCE_S", event.speech_duration)
                        await self._send(type="user_silent", reason="noise")
                        continue
                    if self._busy() or not event.frames:
                        # Too short to count as an interruption (a cough, a click, echo): ignore it.
                        logger.info("Ignored %.2f s of speech while the assistant had the floor", event.speech_duration)
                        await self._send(type="user_silent")
                        continue
                    transcription = early or asyncio.ensure_future(
                        self._transcribe(rtc.combine_audio_frames(event.frames).to_wav_bytes()))
                    self._start(Turn(self._next(), "voice", self.turn), transcription=transcription)
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.exception("VAD loop stopped")

    async def _track_barge_in(self, event):
        """Decide whether the user is really talking over the assistant.

        Speech at the barge-in threshold (dips of up to 0.25 s allowed) is collected with a short
        lead-in. After DUCK_S the page turns the reply down; after barge_in_s Whisper transcribes what
        was heard, and the reply is cut only if that holds real words that are not the assistant's own
        reply coming back through the speakers. Noise, clicks and echo decode to nothing or to the
        reply's words, so they never interrupt. If the check fails while the sound goes on, it is
        repeated with more audio.
        """
        pcm = b"".join(f.data.tobytes() for f in event.frames)
        lead_in = b"".join(self.recent)
        self.recent.append(pcm)
        if not self._busy():
            self._reset_barge_in()
            return
        window = sum(f.samples_per_channel for f in event.frames) / RATE or 0.032
        if event.probability >= self.barge_in_threshold:
            if not self.barge_speech:
                self.barge_audio = bytearray(lead_in)
                self.barge_t0 = _now() - (len(lead_in) + len(pcm)) / 2 / RATE
            self.barge_speech += window
            self.barge_gap = 0.0
        elif self.barge_speech:
            self.barge_gap += window
            if self.barge_gap > 0.25:
                self._reset_barge_in()
                if self.ducked and self.barge_check is None:
                    self.ducked = False
                    await self._send(type="user_silent")
                return
        if not self.barge_speech:
            return
        self.barge_audio += pcm
        if self.barge_speech >= DUCK_S and not self.ducked:
            self.ducked = True
            await self._send(type="user_speaking")
        if self.barge_speech >= self.barge_next and self.barge_check is None:
            self.barge_next = self.barge_speech + RECHECK_S
            self.barge_check = asyncio.ensure_future(self._confirm_barge_in(bytes(self.barge_audio), self.barge_t0))

    def _reset_barge_in(self):
        self.barge_speech = self.barge_gap = 0.0
        self.barge_next = self.barge_in_s
        self.barge_audio = bytearray()

    async def _confirm_barge_in(self, pcm, started):
        match = 0.0
        try:
            wav = rtc.AudioFrame(pcm, RATE, 1, len(pcm)//2).to_wav_bytes()
            transcription = asyncio.ensure_future(self._transcribe(wav))
            if self.playback_t0 is not None:
                match = await self._job(_echo_score, pcm, bytes(self.reply_pcm), self.reply_rate, started - self.playback_t0)
            text, _, _ = await transcription
        except Exception:
            logger.exception("Barge-in check failed")
            text = ""
        finally:
            self.barge_check = None
        heard = _words(text)
        echo = match >= ECHO_MATCH or bool(heard) and sum(w in self.reply_words for w in heard) / len(heard) >= ECHO_SHARE
        if self._busy() and len(heard) >= self.barge_in_words and not echo:
            logger.info("Barge-in (echo match %.2f): %r", match, text)
            self._reset_barge_in()
            self.ducked = False
            await self._interrupt("voice")
            return
        logger.info("Not an interruption (%s, echo match %.2f): %r", "echo of the reply" if echo else "no words", match, text)
        if not self.barge_speech and self.ducked:  # the sound has already stopped
            self.ducked = False
            await self._send(type="user_silent")

    def _track_pause(self, event):
        """Follow the utterance window by window and start Whisper once a pause is long enough."""
        self.utterance += b"".join(f.data.tobytes() for f in event.frames)
        if event.raw_accumulated_silence == 0:
            self.early = None  # still talking, or talking again: an early transcript would be incomplete
        elif self.early is None and event.raw_accumulated_silence >= self.early_asr_s and not self._busy():
            pcm = bytes(self.utterance)
            wav = rtc.AudioFrame(pcm, RATE, 1, len(pcm)//2).to_wav_bytes()
            self.early = asyncio.ensure_future(self._transcribe(wav))
            self.early.add_done_callback(_quiet)

    async def _transcribe(self, wav):
        asr = await self._job(self.engine.require_asr, self.asr_id) if hasattr(self.engine, "require_asr") \
            else await self._job(self.engine.require, "asr")
        return await self._job(asr._transcribe, wav, self.engine.asr_language)

    async def _interrupt(self, reason):
        """Cancel the reply in progress and tell the browser to stop playing it."""
        turn, playing = self._active(), self.playing
        if turn is None and playing is None:
            return
        if turn:
            turn.cancel.set()
            if turn.wake:
                turn.wake()
            if turn.question is not None:
                self._release(turn)
        self.playing = None
        logger.info("Interrupted turn %s (%s)", turn.number if turn else playing, reason)
        await self._send(type="interrupted", turn=turn.number if turn else playing, reason=reason)

    # ---- turns ------------------------------------------------------------------------------------

    def _next(self):
        self.count += 1
        return self.count

    def _start(self, turn, text=None, transcription=None):
        self.turn = turn
        turn.task = asyncio.create_task(self._run(turn, text, transcription))

    def _release(self, turn):
        """Settle history for a turn once: the full reply, the part that was spoken, or (if nothing was
        said yet) its question carried into the user's next utterance."""
        if turn.released.is_set():
            return
        if turn.cancel.is_set() and turn.question and not turn.remembered:
            if turn.spoken:
                self.dialogue.remember(turn.question, " ".join(turn.spoken))
            elif turn.source == "voice":
                self.carry = turn.question  # the user resumed before hearing any reply: one question
        turn.released.set()

    async def _run(self, turn, text, transcription):
        n = turn.number
        try:
            await self._send(type="turn_start", turn=n, source=turn.source, text=text if turn.source != "voice" else None)
            if turn.source == "greeting":
                await self._speak_greeting(turn)
                return
            if transcription is not None:
                text, language, decode_ms = await transcription
                turn.timings.update(asr_ms=round(decode_ms), asr_wait_ms=_ms(turn.started))
                if not any(ch.isalpha() for ch in text):  # silence often decodes to "." or nothing
                    await self._send(type="no_speech", turn=n)
                    return
                await self._send(type="transcript", turn=n, text=text, language=language,
                                 asr_ms=turn.timings["asr_ms"], asr_wait_ms=turn.timings["asr_wait_ms"])
            if turn.previous:
                await turn.previous.released.wait()  # replies share one history, kept in order
            if turn.source == "voice" and self.carry:
                text = f"{self.carry} {text}"
                await self._send(type="question", turn=n, text=text)
            self.carry = ""
            turn.question = text
            if turn.cancel.is_set():
                return
            if self.mode == "retrieve":
                await self._retrieve(turn, text)
            else:
                await self._reply(turn, text)
        except Exception as exc:
            if turn.cancel.is_set():
                logger.info("Cancelled turn %s ended with %s", n, type(exc).__name__)
            else:
                logger.exception("Call turn failed")
                await self._send(type="error", turn=n, message=f"{type(exc).__name__}: {str(exc)[:300]}")
        finally:
            self._release(turn)
            turn.finished.set()

    async def _retrieve(self, turn, text):
        s = self.engine.settings
        started = _now()
        retriever = await self._job(self.engine.require, "retrieval")
        passages = await self._job(retriever.search, text, s.top_k, s.threshold)
        await self._send(type="retrieved", turn=turn.number, passages=passages, retrieval_ms=_ms(started))
        await self._send(type="turn_end", turn=turn.number, timings=turn.timings)

    async def _reply(self, turn, text):
        n = turn.number
        if self.dialogue.provider is None:
            raise RuntimeError(f"LLM not configured ({self.engine.llm_error})")
        self.dialogue.retriever = await self._job(self.engine.require, "retrieval")
        self.dialogue.rag = self.mode == "rag"
        loop = asyncio.get_running_loop()
        pieces = asyncio.Queue()
        job = self._job(self.dialogue.answer_stream, text,
                        lambda piece: loop.call_soon_threadsafe(pieces.put_nowait, piece), turn.cancel.is_set, False)
        job.add_done_callback(lambda future: (pieces.put_nowait(None), _quiet(future)))
        turn.wake = lambda: pieces.put_nowait(None)
        speech = asyncio.Queue()
        speaker = asyncio.create_task(self._speak(turn, speech)) if self.speak else None
        chunker = SpeechChunker()
        try:
            while (piece := await pieces.get()) is not None and not turn.cancel.is_set():
                await self._send(type="delta", turn=n, text=piece)
                for sentence in chunker.push(piece):
                    turn.timings.setdefault("first_sentence_ms", _ms(turn.started))
                    speech.put_nowait(sentence)
            if turn.cancel.is_set():
                return  # a cancelled request may run on for seconds; nothing waits for it
            result = await job
            if turn.cancel.is_set():
                return
            self.dialogue.remember(text, result["text"])
            turn.remembered = True
            self._release(turn)
            for sentence in chunker.flush():
                turn.timings.setdefault("first_sentence_ms", _ms(turn.started))
                speech.put_nowait(sentence)
        finally:
            speech.put_nowait(None)
            if speaker:
                await speaker
        first_token = result["first_token_ms"]
        turn.timings.update(retrieval_ms=round(result["retrieval_ms"]), llm_ms=round(result["generation_ms"]),
                            llm_first_token_ms=None if first_token is None else round(first_token))
        if turn.cancel.is_set():
            return
        await self._send(type="reply", turn=n, model=result["model"], rag=result["rag"], passages=result["passages"],
                         cited_chunk_ids=result["cited_chunk_ids"], invalid_citations=result["invalid_citations"])
        await self._send(type="turn_end", turn=n, timings=turn.timings)

    # ---- speaking ---------------------------------------------------------------------------------

    async def _speak(self, turn, speech):
        """Synthesise sentences in order, the next one while the current one is still being sent, and
        forward each sentence's audio in chunks as the TTS produces it."""
        tts = await self._job(self.engine.require, self.voice)
        self.reply_words = set()
        renders = asyncio.Queue()
        slots = asyncio.Semaphore(PREFETCH)

        async def plan():
            urdu = False
            while (sentence := await speech.get()) is not None:
                if turn.cancel.is_set():
                    continue
                # Once Urdu appears, keep the Urdu voice for the rest of the reply.
                urdu = urdu or bool(URDU_SCRIPT.search(sentence))
                await slots.acquire()
                chunks = asyncio.Queue()
                renders.put_nowait((sentence, chunks))
                render = asyncio.ensure_future(self._render(tts, sentence, urdu, chunks, turn))
                render.add_done_callback(lambda _: slots.release())
            renders.put_nowait(None)

        planner = asyncio.create_task(plan())
        try:
            while (item := await renders.get()) is not None:
                sentence, chunks = item
                started, sent = _now(), False
                while (pcm := await chunks.get()) is not None:
                    if isinstance(pcm, Exception):
                        raise pcm
                    if await self._send_audio(turn, pcm, tts.sample_rate) and not sent:
                        sent = True
                        turn.spoken.append(sentence)
                        self.reply_words.update(_words(sentence))
                turn.timings["tts_ms"] = turn.timings.get("tts_ms", 0) + _ms(started)
        finally:
            planner.cancel()

    async def _render(self, tts, sentence, urdu, chunks, turn):
        """Run the TTS on a worker thread, passing each PCM chunk back to the event loop."""
        loop = asyncio.get_running_loop()

        def put(item):
            loop.call_soon_threadsafe(chunks.put_nowait, item)

        def work():
            pieces = None
            try:
                pieces = tts.pcm_chunks(sentence, urdu) if hasattr(tts, "pcm_chunks") else iter([tts._render(sentence, urdu)])
                for pcm in pieces:
                    if turn.cancel.is_set():
                        break
                    put(pcm)
            except Exception as exc:  # raised by the sender, in sentence order
                put(exc)
            finally:
                if hasattr(pieces, "close"):
                    pieces.close()  # ends the TTS request and releases the voice at once
                put(None)
        await self._job(work)

    async def _speak_greeting(self, turn):
        self.reply_words = set(_words(GREETING))
        if self.speak:
            pcm, rate = await self._job(self.engine.greeting_audio, self.voice)
            await self._send_audio(turn, pcm, rate)
        await self._send(type="turn_end", turn=turn.number, timings={})

    async def _send_audio(self, turn, pcm, rate):
        async with self.send_lock:
            if turn.cancel.is_set() or self.ws.closed or not pcm:
                return False
            turn.timings.setdefault("first_audio_ms", _ms(turn.started))
            if self.reply_turn != turn.number:
                self.reply_pcm, self.reply_turn, self.playback_t0 = bytearray(), turn.number, None
            self.reply_pcm += pcm
            self.reply_rate = rate
            await self.ws.send_str(json.dumps(dict(type="audio", turn=turn.number, rate=rate)))
            await self.ws.send_bytes(pcm)
        return True
