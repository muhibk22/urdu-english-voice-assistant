"""Record/Stop on the Call page: the browser marks where a spoken question starts and ends."""
import io
import unittest
import wave

from dl_voice_agent.call import RATE, CallSession
from tests.test_live_call import FakeEngine, FakeSocket, StreamingProvider


class FakeASR:
    def __init__(self, text="What IELTS score does Leeds ask for?"):
        self.text, self.clips = text, []

    def _transcribe(self, wav, language=None):
        with wave.open(io.BytesIO(wav)) as w:
            self.clips.append(w.getnframes() / w.getframerate())
        return self.text, "en", 12.0


def frames(seconds, loud=True):
    """40 ms PCM16 frames; silent ones stand for a pause in the middle of the question."""
    sample = (1200).to_bytes(2, "little", signed=True) if loud else b"\x00\x00"
    return [sample * 640] * round(seconds / 0.04)


class ManualRecordingTests(unittest.IsolatedAsyncioTestCase):
    def session(self):
        engine = FakeEngine(StreamingProvider(["Leeds asks for 6.0."]))
        engine.asr = FakeASR()
        ws = FakeSocket()
        call = CallSession(engine, ws)
        call.mic = True  # the call is on (set directly: the greeting is not part of these tests)
        return call, ws, engine.asr

    async def test_a_pause_inside_a_recording_does_not_split_the_question(self):
        call, ws, asr = self.session()
        await call._control({"type": "record", "state": "start"})
        for f in frames(1.0) + frames(1.5, loud=False) + frames(1.0):  # a 1.5 s pause would end a hands-free turn
            call._audio(f)
        await call._control({"type": "record", "state": "stop"})
        await call.turn.task
        self.assertEqual(len(asr.clips), 1)
        self.assertAlmostEqual(asr.clips[0], 3.5, delta=0.05)
        self.assertIn("transcript", ws.kinds())
        self.assertEqual(ws.kinds()[0], "user_speaking")
        self.assertIsNone(call.recording)

    async def test_a_very_short_recording_is_not_sent(self):
        call, ws, asr = self.session()
        await call._control({"type": "record", "state": "start"})
        for f in frames(0.12):
            call._audio(f)
        await call._control({"type": "record", "state": "stop"})
        self.assertEqual(ws.events[-1]["reason"], "short")
        self.assertIsNone(call.turn)
        self.assertEqual(asr.clips, [])

    async def test_discard_throws_the_clip_away(self):
        call, ws, asr = self.session()
        await call._control({"type": "record", "state": "start"})
        for f in frames(2.0):
            call._audio(f)
        await call._control({"type": "record", "state": "cancel"})
        self.assertEqual(ws.events[-1]["reason"], "cancelled")
        self.assertIsNone(call.turn)

    async def test_recording_needs_the_call_and_stops_at_hang_up(self):
        call, ws, _ = self.session()
        call.mic = False
        await call._control({"type": "record", "state": "start"})
        self.assertIsNone(call.recording)
        call.mic = True
        await call._control({"type": "record", "state": "start"})
        await call._control({"type": "call", "active": False})
        self.assertIsNone(call.recording)

    async def test_a_recording_is_capped(self):
        call, _, _ = self.session()
        call.max_record_s = 1.0
        await call._control({"type": "record", "state": "start"})
        for f in frames(3.0):
            call._audio(f)
        self.assertLessEqual(len(call.recording), RATE * 2 + 1280)


if __name__ == "__main__":
    unittest.main()
