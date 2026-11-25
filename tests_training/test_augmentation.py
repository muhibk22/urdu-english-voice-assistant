import unittest
import numpy as np
from training.augment import MAX_CLIP_SAMPLES, augment


class AugmentationTests(unittest.TestCase):
    def test_seeded_augmentation_and_peak_control(self):
        audio = np.sin(np.arange(16000)*0.1).astype(np.float32)
        noise = np.random.default_rng(8).normal(0, 0.1, 2000).astype(np.float32)
        left, params = augment(audio, np.random.default_rng(7), noise)
        right, other = augment(audio, np.random.default_rng(7), noise)
        np.testing.assert_array_equal(left, right)
        self.assertEqual(params, other)
        self.assertIn("snr_db", params)
        self.assertLessEqual(float(np.abs(left).max()), 0.991)
        self.assertTrue(np.isfinite(left).all())
        self.assertGreater(len(left), 0)


    def test_long_slowdown_preserves_full_utterance_within_whisper_limit(self):
        for seconds in (27.96, 30.0):
            with self.subTest(seconds=seconds):
                audio = (.1 * np.sin(np.arange(round(seconds * 16000)) * .1)).astype(np.float32)
                rng = np.random.default_rng(0)
                result, params = augment(audio, rng)
                self.assertGreater(round(len(audio) / params["requested_stretch_rate"]), MAX_CLIP_SAMPLES)
                self.assertEqual(len(result), MAX_CLIP_SAMPLES)
                self.assertAlmostEqual(params["stretch_rate"], len(audio) / MAX_CLIP_SAMPLES)
                second, second_params = augment(audio, np.random.default_rng(0))
                self.assertEqual(params, second_params)
                np.testing.assert_array_equal(result, second)

    def test_silent_noise_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "nonzero energy"):
            augment(np.ones(16000, dtype=np.float32), np.random.default_rng(7), np.zeros(16000))


if __name__ == "__main__":
    unittest.main()
