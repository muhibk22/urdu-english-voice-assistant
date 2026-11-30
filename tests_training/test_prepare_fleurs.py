import hashlib
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import wave

import numpy as np
import soundfile as sf

from evaluation.asr import make_noisy
from common.paths import ROOT, digest
from evaluation.asr.evaluate_asr import load_manifest
from training import prepare_fleurs
from training.fleurs_source import REVISION, validate_public_row
from training.split_data import assign_splits


class FleursPreparationTests(unittest.TestCase):
    def test_public_splits_cannot_be_randomly_reassigned(self):
        with self.assertRaisesRegex(ValueError, "Preserve FLEURS"):
            assign_splits([{"source_dataset": "google/fleurs"}])

    def test_pcm_quantization_bounds_rounding_and_nonfinite(self):
        pcm, clipped, error = prepare_fleurs.quantize_pcm16(np.array([-2., -1., -.1, 0., .1, 1., 2.]))
        self.assertEqual(pcm.tolist(), [-32768, -32768, -3277, 0, 3277, 32767, 32767])
        self.assertEqual(clipped, 3)
        self.assertLessEqual(error, 1/65536)
        with self.assertRaisesRegex(ValueError, "Non-finite"):
            prepare_fleurs.quantize_pcm16(np.array([np.nan]))

    def test_long_clip_filter_and_heldout_duplicate_priority(self):
        rows = [dict(utterance_id="train", split="train", duration_s=30., audio_sha256="same"),
                dict(utterance_id="test", split="test", duration_s=20., audio_sha256="same"),
                dict(utterance_id="long", split="dev", duration_s=30.001, audio_sha256="long"),
                dict(utterance_id="exact", split="dev", duration_s=30., audio_sha256="different")]
        eligible, excluded = prepare_fleurs.select_eligible(rows)
        self.assertEqual({r["utterance_id"] for r in eligible}, {"test", "exact"})
        self.assertEqual({r["reason"] for r in excluded}, {"duration_over_30_seconds", "duplicate_pcm_audio"})

    def test_float_conversion_source_preservation_and_public_manifest(self):
        (ROOT/"data").mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=ROOT/"data") as folder:
            folder = Path(folder)
            source = folder/"audio/en_us/train/a.wav"
            source.parent.mkdir(parents=True)
            sf.write(source, np.linspace(-.8, .8, 1600), 16000, subtype="FLOAT")
            original = source.read_bytes()
            reference = dict(sentence_id="1", transcript="An exact reference", normalized_transcript="an exact reference", num_samples=1600)
            references = {("en_us", "train", "a.wav"): reference}
            item = dict(language="en_us", split="train", audio_path=source.relative_to(ROOT).as_posix(),
                        source_revision=REVISION, raw_transcription=reference["transcript"], upstream_sentence_id="1")
            with patch.object(prepare_fleurs, "DATA", folder):
                row = prepare_fleurs.convert_clip(item, folder/"working", references)
            self.assertEqual(source.read_bytes(), original)
            self.assertEqual(row["source_audio_sha256"], hashlib.sha256(original).hexdigest())
            self.assertIsNone(row["speaker_id"])
            self.assertFalse(row["reviewed"])
            with wave.open(str(ROOT/row["audio_path"]), "rb") as handle:
                self.assertEqual((handle.getsampwidth(), handle.getnframes()), (2, 1600))
            manifest = folder/"manifest.jsonl"
            prepare_fleurs.write_jsonl(manifest, [row])
            with patch("training.fleurs_source.reference_records", return_value=references):
                self.assertEqual(len(load_manifest(manifest)), 1)
            for change in ({"speaker_id": "invented"}, {"reviewed": True}, {"transcript": "Changed"}, {"split": "test"}, {"source_revision": "bad"}):
                with self.assertRaises(ValueError):
                    validate_public_row({**row, **change}, references)

    def test_noisy_fleurs_manifest_accepts_only_supported_test_derivatives(self):
        with tempfile.TemporaryDirectory(dir=ROOT/"data") as directory:
            folder = Path(directory)
            source = folder/"audio/en_us/test/a.wav"
            source.parent.mkdir(parents=True)
            samples = np.arange(1600)
            sf.write(source, .2 * np.sin(samples*.1), 16000, subtype="FLOAT")
            noise, train_noise = folder/"noise.wav", folder/"training-noise.wav"
            sf.write(noise, .1 * np.sin(samples*.3), 16000, subtype="PCM_16")
            sf.write(train_noise, .1 * np.sin(samples*.4), 16000, subtype="PCM_16")
            upstream = dict(sentence_id="1", transcript="A fixture", normalized_transcript="a fixture", num_samples=len(samples))
            references = {("en_us", "test", "a.wav"): upstream, ("en_us", "train", "a.wav"): upstream}
            item = dict(language="en_us", split="test", audio_path=source.relative_to(ROOT).as_posix(),
                        source_revision=REVISION, raw_transcription=upstream["transcript"], upstream_sentence_id="1")
            with patch.object(prepare_fleurs, "DATA", folder):
                original = prepare_fleurs.convert_clip(item, folder/"working", references)
            manifest = folder/"input.jsonl"
            prepare_fleurs.write_jsonl(manifest, [original])
            source_bytes = manifest.read_bytes()
            args = ["make_noisy", "--manifest", str(manifest), "--noise", str(noise),
                    "--training-noise", str(train_noise), "--output", str(folder/"noisy")]
            with patch("training.fleurs_source.reference_records", return_value=references):
                with patch("sys.argv", args):
                    make_noisy.main()
                rows = load_manifest(folder/"noisy/manifest.jsonl")
                self.assertEqual(rows[0], original)
                self.assertEqual({r["condition"] for r in rows}, {"original", "noise_20db", "noise_10db", "noise_5db"})
                for row in rows[1:]:
                    self.assertEqual(row["parent_utterance_id"], original["utterance_id"])
                    self.assertEqual(row["noise_sha256"], digest(noise))
                    self.assertEqual(row["split"], "test")
                    self.assertEqual(row["transcript"], original["transcript"])
                    self.assertTrue(row["evaluation_variant"])
                    self.assertEqual(row["duration_s"], original["duration_s"])
                derivative = rows[1]
                for change in (
                    {"parent_utterance_id": "different"},
                    {"condition": "noise_10db"},
                    {"evaluation_variant": False},
                    {"noise_sha256": "not a checksum"},
                    {"condition": "noise_12db", "utterance_id": original["utterance_id"]+"-12db"},
                    {"source_split": "train", "split": "train",
                     "parent_utterance_id": "fleurs-en_us-train-a", "utterance_id": "fleurs-en_us-train-a-20db"},
                    {"transcript": "Changed"},
                ):
                    with self.subTest(change=change), self.assertRaises(ValueError):
                        validate_public_row({**derivative, **change}, references)
                shorter = folder/"shorter.wav"
                sf.write(shorter, np.sin(samples[:-1] * .3)*.1, 16000, subtype="PCM_16")
                shortened = {**derivative, "audio_path": shorter.relative_to(ROOT).as_posix(), "audio_sha256": digest(shorter)}
                bad_manifest = folder/"bad.jsonl"
                prepare_fleurs.write_jsonl(bad_manifest, [original, shortened])
                with self.assertRaisesRegex(ValueError, "preserve the source frame count"):
                    load_manifest(bad_manifest)
            self.assertEqual(manifest.read_bytes(), source_bytes)
            self.assertEqual(digest(ROOT/original["audio_path"]), original["audio_sha256"])


if __name__ == "__main__":
    unittest.main()
