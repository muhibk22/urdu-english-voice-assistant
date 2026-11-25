import json
from pathlib import Path
import tempfile
import unittest
import wave

from common.paths import ROOT, digest
from evaluation.asr.evaluate_asr import load_manifest, score
from evaluation.normalize_text import normalize


class EvaluationTests(unittest.TestCase):
    def test_normalization_preserves_urdu_and_switching(self):
        self.assertEqual(normalize("  كيا IELTS، ۱۲٣؟ "), "کیا ielts 123")

    def test_corpus_rate_is_weighted_by_reference_words(self):
        rows = [{"language_group": "en", "transcript": "a", "hypothesis": "x"},
                {"language_group": "en", "transcript": "one two three four", "hypothesis": "one two three four"}]
        self.assertEqual(score(rows)["wer"]["rate"], 0.2)

    def test_silence_is_separate_from_word_denominator(self):
        result = score([{"language_group": "non_speech", "transcript": "", "hypothesis": "invented words"}])
        self.assertIsNone(result["wer"])
        self.assertEqual(result["non_speech_false_transcriptions"], 1)

    def test_manifest_checks_audio_hash_split_leakage_and_paths(self):
        (ROOT / "data").mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=ROOT / "data") as directory:
            directory = Path(directory)
            rows = []
            for index in range(2):
                path = directory / f"{index}.wav"
                with wave.open(str(path), "wb") as audio:
                    audio.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
                    audio.writeframes(bytes([index, 0]) * 16000)
                rows.append(dict(utterance_id=str(index), speaker_id="same-speaker", recording_session_id=str(index),
                    prompt_id=str(index), audio_path=str(path.relative_to(ROOT)), language_group="en", split="pilot",
                    condition="clean", consent_record_id="test", audio_sha256=digest(path), transcript="test",
                    reviewed=True, sample_rate=16000, duration_s=1))
            manifest = directory / "manifest.jsonl"
            def save():
                manifest.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
            save()
            self.assertEqual(len(load_manifest(manifest)), 2)
            rows[1]["split"] = "test"
            save()
            with self.assertRaisesRegex(ValueError, "Split leakage"):
                load_manifest(manifest)
            rows[1]["speaker_id"] = "different-speaker"
            rows[1]["parent_utterance_id"] = "0"
            save()
            with self.assertRaisesRegex(ValueError, "Parent/derivative"):
                load_manifest(manifest)
            rows.pop()
            rows[0]["audio_sha256"] = "bad"
            save()
            with self.assertRaisesRegex(ValueError, "checksum"):
                load_manifest(manifest)
            rows[0]["audio_path"] = "../outside-project/private.wav"
            save()
            with self.assertRaisesRegex(ValueError, "inside the project"):
                load_manifest(manifest)


if __name__ == "__main__":
    unittest.main()
