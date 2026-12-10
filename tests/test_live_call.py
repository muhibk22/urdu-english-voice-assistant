import asyncio
import io
from array import array
import json
import threading
import unittest
import urllib.error
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from dl_voice_agent.call import ECHO_MATCH, CallSession, _echo_score
from dl_voice_agent.dialogue import Dialogue, SpeechChunker, messages_for
from dl_voice_agent.providers import TextProvider
from dl_voice_agent.speech import ElevenLabsTTS


def chunks(text, step=3, **options):
    """Feed text to a chunker a few characters at a time, as a streamed reply arrives."""
    chunker, out = SpeechChunker(**options), []
    for i in range(0, len(text), step):
        out += chunker.push(text[i:i+step])
    return out + chunker.flush()


class StreamingProvider:
    model = "test-double-not-a-real-model"

    def __init__(self, pieces, gate=None):
        self.pieces, self.gate, self.calls = pieces, gate, []

    def generate(self, messages):
        self.calls.append(messages)
        return "".join(self.pieces)

    def stream(self, messages, cancelled=lambda: False):
        self.calls.append(messages)
        for i, piece in enumerate(self.pieces):
            if self.gate and i == 1:
                self.gate.wait(5)  # hold the reply after its first piece until the test releases it
            if cancelled():
                return
            yield piece


class FirstCallBlocks(StreamingProvider):
    """The first reply stalls after its first piece, like a slow cloud request; later replies do not."""

    def stream(self, messages, cancelled=lambda: False):
        gate, self.gate = self.gate, None
        yield from StreamingProvider(self.pieces, gate).stream(messages, cancelled)


class FakeRetriever:
    def search(self, query, k=3, threshold=0.75):
        return [dict(chunk_id="one", text="t", source_url="https://example.org", university="U", programme="P",
                     intake="2027", retrieved_date="2026-11-25", score=0.9)]


class FakeTTS:
    sample_rate = 16000

    def __init__(self):
        self.texts = []

    def _render(self, text, urdu=None):
        self.texts.append((text, urdu))
        return b"\x01\x00" * 160


class FakeEngine:
    def __init__(self, provider):
        from dl_voice_agent.config import Settings
        self.settings = Settings(rag=True)
        self.provider, self.llm_error, self.asr_language = provider, None, None
        self.vad_options = dict(min_silence_duration=0.55)
        self.tts, self.cloud_tts = FakeTTS(), FakeTTS()
        self.asr = None

    def require(self, name):
        if name == "vad":
            raise RuntimeError("no VAD in this test")
        return {"retrieval": FakeRetriever(), "piper": self.tts, "elevenlabs": self.cloud_tts, "asr": self.asr}[name]


class FakeSocket:
    closed = False

    def __init__(self):
        self.events, self.audio = [], 0

    async def send_str(self, text):
        self.events.append(json.loads(text))

    async def send_bytes(self, data):
        self.audio += 1

    def kinds(self):
        return [e["type"] for e in self.events]


class ChunkerTests(unittest.TestCase):
    def test_sentences_keep_decimals_and_drop_citations_and_urls(self):
        text = ("For 2027 entry, Leeds asks for IELTS 6.0 overall [lee-cs-english]. "
                "See https://www.leeds.ac.uk/x for details. Anything else?")
        self.assertEqual(chunks(text), ["For 2027 entry,", "Leeds asks for IELTS 6.0 overall .",
                                        "See for details.", "Anything else?"])

    def test_a_citation_is_never_split(self):
        chunker = SpeechChunker()
        self.assertEqual(chunker.push("The answer is yes.[man-cs"), [])
        self.assertEqual(chunker.push("-ib] Next"), ["The answer is yes."])

    def test_urdu_punctuation_ends_pieces(self):
        text = "مانچسٹر کے BSc Computer Science کے لیے، آئی بی میں 37 پوائنٹس درکار ہیں۔[man-cs-ib] کیا آپ کچھ اور جاننا چاہتے ہیں؟"
        self.assertEqual(len(chunks(text, step=2)), 3)

    def test_only_the_first_piece_may_end_at_a_comma(self):
        self.assertEqual(chunks("Yes, you can apply, and the deadline is in January. Good luck."),
                         ["Yes, you can apply,", "and the deadline is in January.", "Good luck."])


class StreamingDialogueTests(unittest.TestCase):
    def test_stream_uses_the_same_prompt_and_records_history(self):
        provider = StreamingProvider(["A test ", "answer [one]"])
        dialogue = Dialogue(provider, FakeRetriever())
        seen = []
        result = dialogue.answer_stream("Question?", seen.append)
        self.assertEqual(seen, ["A test ", "answer [one]"])
        self.assertEqual(result["text"], "A test answer [one]")
        self.assertEqual(result["cited_chunk_ids"], ["one"])
        self.assertFalse(result["interrupted"])
        self.assertEqual(provider.calls[0], messages_for("Question?", [], FakeRetriever().search(""), True))
        self.assertEqual(dialogue.history[-1], {"role": "assistant", "content": "A test answer [one]"})

    def test_a_cancelled_reply_is_left_out_of_history(self):
        dialogue = Dialogue(StreamingProvider(["Part", " two"]), FakeRetriever())
        result = dialogue.answer_stream("Question?", lambda _: None, cancelled=lambda: True)
        self.assertTrue(result["interrupted"])
        self.assertEqual(dialogue.history, [])


class ProviderStreamTests(unittest.TestCase):
    def test_ollama_stream_sends_the_evaluated_options_and_keeps_the_model_loaded(self):
        lines = [json.dumps({"message": {"content": p}}).encode() + b"\n" for p in ("Hel", "lo")]
        sent = []

        def fake_urlopen(request, timeout):
            sent.append(json.loads(request.data))
            return _Response(lines)

        with patch("urllib.request.urlopen", fake_urlopen):
            self.assertEqual(list(TextProvider("ollama", "m").stream([{"role": "user", "content": "x"}])), ["Hel", "lo"])
        self.assertEqual(sent[0]["options"], {"temperature": 0, "seed": 42, "num_predict": 512})
        self.assertTrue(sent[0]["stream"])
        self.assertIn("keep_alive", sent[0])

    def test_generate_request_is_unchanged(self):
        sent = []

        def fake_urlopen(request, timeout):
            sent.append(json.loads(request.data))
            return _Response([json.dumps({"message": {"content": "ok"}}).encode()])

        with patch("urllib.request.urlopen", fake_urlopen):
            self.assertEqual(TextProvider("ollama", "m").generate([]), "ok")
        self.assertEqual(sent[0], dict(model="m", messages=[], stream=False,
                                       options={"temperature": 0, "seed": 42, "num_predict": 512}))


class ElevenLabsTests(unittest.TestCase):
    def setUp(self):
        self.tts = ElevenLabsTTS("key", "voice", fast_model="eleven_flash_v2_5")

    def test_streamed_audio_is_passed_on_in_whole_samples(self):
        sent = []

        def fake_urlopen(request, timeout):
            sent.append((request.full_url, json.loads(request.data)))
            return _Response([b"\x01\x02\x03", b"\x04\x05", b"\x06"])

        with patch("urllib.request.urlopen", fake_urlopen):
            pieces = list(self.tts.pcm_chunks("Hello there."))
            list(self.tts.pcm_chunks("آپ کا شکریہ۔"))
        self.assertTrue(all(len(p) % 2 == 0 for p in pieces))
        self.assertEqual(b"".join(pieces), b"\x01\x02\x03\x04\x05\x06")
        self.assertIn("/stream?", sent[0][0])
        self.assertEqual([body["model_id"] for _, body in sent], ["eleven_flash_v2_5", "eleven_v3"])

    def test_a_used_up_quota_says_how_to_continue(self):
        body = b'{"detail": {"status": "quota_exceeded", "message": "This request exceeds your quota"}}'

        def fake_urlopen(request, timeout):
            raise urllib.error.HTTPError(request.full_url, 401, "Unauthorized", {}, io.BytesIO(body))

        with patch("urllib.request.urlopen", fake_urlopen), self.assertRaisesRegex(RuntimeError, "DL_TTS_PROVIDER=piper"):
            list(self.tts.pcm_chunks("Hello."))


class _Response:
    def __init__(self, lines):
        self.lines = lines
        self.unread = list(lines)

    def read1(self, size=-1):
        return self.unread.pop(0) if self.unread else b""

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def __iter__(self):
        return iter(self.lines)

    def read(self):
        return b"".join(self.lines)


class CallSessionTests(unittest.IsolatedAsyncioTestCase):
    async def test_typed_question_streams_text_then_sentence_audio(self):
        engine = FakeEngine(StreamingProvider(["Leeds asks for 6.0. ", "Each part needs 5.5 [one]."]))
        ws = FakeSocket()
        call = CallSession(engine, ws)
        await call._control({"type": "text", "text": "IELTS for Leeds?"})
        await call.turn.task
        kinds = ws.kinds()  # text and audio are sent by two tasks, so only their counts are fixed
        self.assertEqual(kinds[0], "turn_start")
        self.assertEqual(sorted(kinds[1:-2]), ["audio", "audio", "delta", "delta"])
        self.assertEqual(kinds[-2:], ["reply", "turn_end"])
        self.assertEqual(ws.audio, 2)
        self.assertEqual([t for t, _ in engine.tts.texts], ["Leeds asks for 6.0.", "Each part needs 5.5 ."])
        self.assertEqual(call.dialogue.history[-1]["content"], "Leeds asks for 6.0. Each part needs 5.5 [one].")

    async def test_the_chosen_voice_speaks_the_next_reply(self):
        engine = FakeEngine(StreamingProvider(["One sentence."]))
        call = CallSession(engine, FakeSocket())
        await call._control({"type": "settings", "voice": "elevenlabs"})
        await call._control({"type": "text", "text": "Hi"})
        await call.turn.task
        await call._control({"type": "settings", "voice": "nonsense"})  # ignored
        self.assertEqual(call.voice, "elevenlabs")
        self.assertEqual((len(engine.tts.texts), len(engine.cloud_tts.texts)), (0, 1))

    async def test_interrupting_keeps_only_what_was_spoken(self):
        gate = threading.Event()
        engine = FakeEngine(StreamingProvider(["First sentence here. ", "Second sentence never heard."], gate))
        ws = FakeSocket()
        call = CallSession(engine, ws)
        await call._control({"type": "text", "text": "Tell me more"})
        for _ in range(200):  # wait until the first sentence's audio has been sent
            if ws.audio:
                break
            await asyncio.sleep(0.01)
        await call._control({"type": "stop"})
        gate.set()
        await call.turn.task
        self.assertIn("interrupted", ws.kinds())
        self.assertNotIn("turn_end", ws.kinds())
        self.assertEqual(ws.audio, 1)
        self.assertEqual(call.dialogue.history, [{"role": "user", "content": "Tell me more"},
                                                 {"role": "assistant", "content": "First sentence here."}])

    async def test_the_next_question_does_not_wait_for_an_abandoned_reply(self):
        gate = threading.Event()
        engine = FakeEngine(FirstCallBlocks(["First sentence here. ", "Never heard."], gate))
        ws = FakeSocket()
        call = CallSession(engine, ws)
        try:
            await call._control({"type": "text", "text": "Tell me more"})
            first = call.turn
            for _ in range(200):
                if ws.audio:
                    break
                await asyncio.sleep(0.01)
            await call._control({"type": "text", "text": "Something else"})
            await asyncio.wait_for(call.turn.task, 2)  # the first request is still stalled
            await asyncio.wait_for(first.task, 2)
        finally:
            gate.set()
            await asyncio.sleep(0.05)  # let the abandoned request see that it was cancelled
        self.assertEqual(ws.kinds().count("turn_end"), 1)
        self.assertEqual(call.dialogue.history, [
            {"role": "user", "content": "Tell me more"}, {"role": "assistant", "content": "First sentence here."},
            {"role": "user", "content": "Something else"},
            {"role": "assistant", "content": "First sentence here. Never heard."}])


def window(probability):
    """One 32 ms VAD inference result."""
    return SimpleNamespace(probability=probability, speaking=False,
                           frames=[SimpleNamespace(samples_per_channel=512, data=array("h", [0] * 512))])


class FakeASR:
    def __init__(self, text):
        self.text, self.clips = text, []

    def _transcribe(self, wav, language):
        self.clips.append(wav)
        return self.text, "en", 1.0


class BargeInTests(unittest.IsolatedAsyncioTestCase):
    async def listen(self, probabilities, heard="Wait, stop please", busy=True, reply=""):
        ws = FakeSocket()
        engine = FakeEngine(StreamingProvider([]))
        engine.asr = FakeASR(heard)
        call = CallSession(engine, ws)
        call.playing = 3 if busy else None
        call.reply_words = set(reply.lower().replace(".", "").split())
        for p in probabilities:
            await call._track_barge_in(window(p))
            if call.barge_check:
                await call.barge_check
        self.clips = engine.asr.clips
        return ws.kinds()

    async def test_words_spoken_over_the_reply_interrupt_it(self):
        self.assertEqual(await self.listen([0.6] * 13), ["user_speaking", "interrupted"])  # 0.42 s
        self.assertEqual(len(self.clips), 1)
        self.assertEqual(await self.listen([0.6] * 12), ["user_speaking"])  # 0.38 s: not checked yet
        self.assertEqual(self.clips, [])

    async def test_noise_that_holds_no_words_does_not_interrupt(self):
        self.assertEqual(await self.listen([0.9] * 13 + [0.1] * 10, heard=""), ["user_speaking", "user_silent"])

    async def test_the_reply_heard_through_the_speakers_does_not_interrupt(self):
        kinds = await self.listen([0.9] * 13, heard="IELTS 6.0 overall for Leeds.",
                                  reply="Leeds asks for IELTS 6.0 overall.")
        self.assertNotIn("interrupted", kinds)

    async def test_a_failed_check_is_repeated_while_the_sound_goes_on(self):
        await self.listen([0.9] * 52, heard="")
        self.assertEqual(len(self.clips), 3)  # at 0.4 s, 1.0 s and 1.6 s of speech

    async def test_short_dips_are_bridged_but_a_pause_starts_again(self):
        self.assertEqual(await self.listen([0.6] * 7 + [0.1] * 4 + [0.6] * 6), ["user_speaking", "interrupted"])
        self.assertEqual(await self.listen([0.6] * 7 + [0.1] * 9 + [0.6] * 6),
                         ["user_speaking", "user_silent", "user_speaking"])

    def test_echo_of_the_playing_reply_is_recognised_but_other_speech_is_not(self):
        rng = np.random.default_rng(1)

        def talk(seconds):  # noise shaped like speech: syllables of varying loudness and pauses
            n = int(16000 * seconds)
            shape = np.repeat(rng.choice([0.0, 0.3, 1.0], size=n // 1600 + 1), 1600)[:n]
            return (rng.normal(0, 6000, n) * np.convolve(shape, np.ones(400) / 400, "same")).astype(np.int16)

        reply = talk(6.0)
        echo = (reply[3 * 16000:4 * 16000] * 0.4).astype(np.int16)  # 1 s of the reply, quieter
        user = talk(1.0)
        # The clip starts 3 s into playback; the true lag is unknown to the check, so it is told 2.8 s.
        self.assertGreater(_echo_score(echo.tobytes(), reply.tobytes(), 16000, 2.8), 0.9)
        self.assertLess(_echo_score(user.tobytes(), reply.tobytes(), 16000, 2.8), ECHO_MATCH)
        mixed = (user * 0.8 + echo * 0.5).astype(np.int16)  # the user talking over a quieter echo
        self.assertLess(_echo_score(mixed.tobytes(), reply.tobytes(), 16000, 2.8), ECHO_MATCH)

    async def test_speech_is_ignored_when_the_assistant_is_quiet_or_below_the_threshold(self):
        self.assertEqual(await self.listen([0.9] * 20, busy=False), [])
        self.assertEqual(await self.listen([0.45] * 20), [])


if __name__ == "__main__":
    unittest.main()
