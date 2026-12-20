"""Whisper clean-up filters (Call page and ASR Lab) and Record/Stop in the ASR Lab."""
import asyncio
import threading
import unittest
from types import SimpleNamespace
from types import SimpleNamespace as Seg

from dl_voice_agent.lab import LANES, RATE, LabSession
from dl_voice_agent.speech import collapse_repeats, guard_segments
from tests.test_live_call import FakeSocket


def seg(text, no_speech=0.1, logprob=-0.3, ratio=1.2):
    return Seg(text=text, no_speech_prob=no_speech, avg_logprob=logprob, compression_ratio=ratio)


class GuardTests(unittest.TestCase):
    def test_loops_are_cut_to_one_copy(self):
        self.assertEqual(collapse_repeats("ہے ہے ہے ہے ہے ہے"), ("ہے", True))
        self.assertEqual(collapse_repeats("I'm going to I'm going to I'm going to apply")[0], "I'm going to apply")

    def test_normal_sentences_are_untouched(self):
        for text in ["Leeds asks for IELTS 6.5 overall", "no no", "لیڈز یونیورسٹی کمپیوٹر سائنس"]:
            self.assertEqual(collapse_repeats(text), (text, False))

    def test_noise_artefacts_are_removed_with_a_reason(self):
        self.assertEqual(guard_segments([seg(" Thank you.")], 1.4), ("", ["stock phrase"]))
        self.assertEqual(guard_segments([seg(" mm", no_speech=0.9, logprob=-1.2)], 2.0), ("", ["no speech"]))
        self.assertEqual(guard_segments([seg(" garbled", logprob=-1.8)], 2.0), ("", ["low confidence"]))
        text, why = guard_segments([seg(" the the the the the the", ratio=3.1)], 4.0)
        self.assertEqual((text, why), ("the", ["looping"]))

    def test_real_speech_keeps_every_word(self):
        segments = [seg(" What IELTS score does Leeds"), seg(" ask for Computer Science?")]
        self.assertEqual(guard_segments(segments, 4.0), ("What IELTS score does Leeds ask for Computer Science?", []))

    def test_a_stock_phrase_inside_a_long_answer_is_kept(self):
        self.assertEqual(guard_segments([seg(" Thank you.")], 5.0)[0], "Thank you.")


class FakeModels:
    """Stands in for the three Whisper lanes: every decode returns the card text."""
    partial_s, min_speech_s, pool = 0.0, 0.5, None

    def __init__(self, text):
        self.text, self.calls, self.ready = text, [], threading.Event()
        self.ready.set()

    def decode(self, key, audio, guards=True, mode="auto"):
        self.calls.append((key, round(len(audio)/RATE, 2), guards))
        return dict(text=self.text, language="en", cleaned=[], probability=None, decode_ms=5, rtf=0.01)

    def status(self, mode="auto"):
        return {}


CARD = {"id": "en-1", "category": "en", "text": "What IELTS score does Leeds ask for"}


def frames(seconds):
    return [(1200).to_bytes(2, "little", signed=True) * 640] * round(seconds / 0.04)


class LabRecordTests(unittest.IsolatedAsyncioTestCase):
    def session(self, text=CARD["text"]):
        models = FakeModels(text)
        lab = LabSession(SimpleNamespace(lab_models=lambda: models), FakeSocket())
        lab.mic, lab.reference = True, CARD
        return lab, lab.ws, models

    async def settle(self, lab):
        while lab.tasks:
            await asyncio.gather(*list(lab.tasks), return_exceptions=True)

    async def test_record_stop_decodes_and_scores_the_whole_clip(self):
        lab, ws, models = self.session()
        await lab._control({"type": "record", "state": "start"})
        for f in frames(2.0):
            lab._record_frame(f)
            await asyncio.sleep(0)
        await lab._control({"type": "record", "state": "stop"})
        await self.settle(lab)
        kinds = ws.kinds()
        self.assertEqual(kinds[0], "utterance_start")
        self.assertIn("partial", kinds)  # live partials run on the recording
        finals = [e for e in ws.events if e["type"] == "final"]
        self.assertEqual(sorted(e["lane"] for e in finals), sorted(l.key for l in LANES))
        self.assertTrue(all(e["score"]["wer"] == 0 for e in finals))
        self.assertEqual(ws.events[-1]["type"], "utterance_done")
        self.assertFalse(ws.events[-1]["ignored"])
        self.assertIn(1, lab.history)  # kept for replay

    async def test_a_recording_of_noise_is_ignored_not_scored(self):
        lab, ws, _ = self.session(text="")
        await lab._control({"type": "record", "state": "start"})
        for f in frames(1.5):
            lab._record_frame(f)
        await lab._control({"type": "record", "state": "stop"})
        await self.settle(lab)
        done = ws.events[-1]
        self.assertTrue(done["ignored"])
        self.assertNotIn("score", [k for e in ws.events if e["type"] == "final" for k in e])

    async def test_discard(self):
        lab, ws, models = self.session()
        await lab._control({"type": "record", "state": "start"})
        for f in frames(1.0):
            lab._record_frame(f)
        await lab._control({"type": "record", "state": "cancel"})
        self.assertEqual(ws.events[-1], {"type": "utterance_done", "n": 1, "ignored": True, "reason": "discarded", "manual": True})
        self.assertNotIn(1, lab.history)

    async def test_turning_the_microphone_off_finishes_the_recording(self):
        lab, ws, _ = self.session()
        await lab._control({"type": "record", "state": "start"})
        for f in frames(1.2):
            lab._record_frame(f)
        await lab._control({"type": "mic", "active": False})
        await self.settle(lab)
        self.assertFalse(lab.mic)
        self.assertIsNone(lab.recording)
        self.assertEqual(len([e for e in ws.events if e["type"] == "final"]), len(LANES))

    async def test_recording_needs_the_microphone(self):
        lab, ws, _ = self.session()
        lab.mic = False
        await lab._control({"type": "record", "state": "start"})
        self.assertIsNone(lab.recording)
        self.assertEqual(ws.events, [])

    async def test_the_clean_up_switch_reaches_every_lane(self):
        lab, ws, models = self.session()
        lab.partials = False
        await lab._control({"type": "guards", "active": False})
        await lab._control({"type": "record", "state": "start"})
        for f in frames(1.0):
            lab._record_frame(f)
        await lab._control({"type": "record", "state": "stop"})
        await self.settle(lab)
        self.assertEqual({g for _, _, g in models.calls}, {False})


if __name__ == "__main__":
    unittest.main()
